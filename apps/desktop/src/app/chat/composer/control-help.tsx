import { useStore } from '@nanostores/react'
import { useLayoutEffect, useRef, useState } from 'react'

import { getApiRequestConnection } from '@/api/client'
import { routeSessionId } from '@/app/routes'
import { Button } from '@/components/ui/button'
import { type Observation, observeControl } from '@/contrib/semantic-controls'
import { useI18n } from '@/i18n'
import { type ChatMessage, partsText } from '@/lib/chat-messages'
import { relatedControl } from '@/lib/control-help'
import type { HeardReply } from '@/lib/local-voice-live'
import type { StepEvent, StepHost } from '@/lib/presentation-step'
import { $tourActive } from '@/lib/tour/tour-active'
import { activeGatewayProfileKey } from '@/store/gateway'
import { $activeSessionId, $messages } from '@/store/session'

import { ControlGuidance } from './control-guidance'

function route() {
  return { path: window.location.hash.slice(1), key: window.history.state?.key ?? 'default' }
}

function directions(messages: ChatMessage[], row: number, candidates: Observation[]) {
  const i = messages.findLastIndex(message => message.role === 'assistant' && message.rowId === row)
  const answer = messages[i]

  if (!answer || answer.pending || answer.hidden || answer.error || answer.interrupted || answer.recovered) { return }
  const ask = messages.slice(0, i).findLast(message => message.role === 'user')

  if (!ask || ask.hidden || (answer.persistedTurn && answer.persistedTurn.user_row_id !== ask.rowId)) { return }

  return relatedControl(candidates, partsText(ask.parts), partsText(answer.parts))
}

interface Pending { target: string; id: string }

/** One local renderer step per released answer. Nothing in Chat supplies
 * a callback, an argument, permission or a claim about the actual effect. */
function HeardGuidance({ offer, unknown, pause }: { offer: HeardReply; unknown(e: Pending): void; pause(): void }) {
  const messages = useStore($messages)
  const [connection] = useState(getApiRequestConnection)
  const [source] = useState(route)
  const suggested = useRef<string>(undefined)

  const host: StepHost = {
    id: offer.id, signal: offer.signal, expiresAt: offer.expiresAt, route,
    current: () => !offer.signal.aborted && !$tourActive.get() &&
      getApiRequestConnection() === connection && activeGatewayProfileKey() === offer.scope.profile &&
      $activeSessionId.get() === offer.scope.session && routeSessionId(source.path) === offer.scope.session,
    claim: () => route().key === source.key && route().path === source.path && offer.claim(),
    report(event: StepEvent) {
      if (event.event === 'EFFECT_UNKNOWN') { unknown({ target: event.target, id: event.id }) }

      if (event.event === 'CANCELLED_BEFORE_DISPATCH') { pause() }
      const { generation, origin, playedSamples, audibleAt, assistantRowId, scope } = offer

      window.hermesDesktop?.logLine?.('[presentation] ' + JSON.stringify({
        ...event, generation, origin, assistantRowId, epoch: scope.epoch, audibleAt, playedSamples,
        sinceAudible: event.now - audibleAt, related: suggested.current === event.ref
      }))
    }
  }

  if (!host.current()) { return null }

  return <ControlGuidance host={host} interrupt={offer.interrupt} suggest={controls => {
    const item = directions(messages, offer.assistantRowId, controls)
    suggested.current = item?.ref

    return item
  }} />
}

/** A cancelled dispatch has no implied rollback. Only a fresh, visible
 * read of the renderer owner can clear it. Never replay its spoken turn. */
export function ControlHelp({ active, offer }: { active: boolean; offer?: HeardReply }) {
  const [pending, setPending] = useState<Pending>()
  const [retired, setRetired] = useState<string>()
  const [paused, setPaused] = useState(false)
  const [checked, setChecked] = useState<string>()
  const { locale } = useI18n()
  const zh = locale.startsWith('zh')

  // Keep an unresolved effect with its Chat through a reconnect. A spoken
  // interruption revokes the offer immediately, but its feedback must remain.
  useLayoutEffect(() => {
    if (!active || (offer && offer.id !== retired)) {
      setPaused(false)
      setChecked(undefined)
    }
  }, [active, offer, retired])

  if (!active) { return null }

  if (pending) {
    return (
      <div className="flex flex-wrap items-center gap-1 text-xs" role="status">
        <span>{zh ? '无法确认操作结果。继续前请核对当前状态。' : 'Outcome unknown. Check the current state before continuing.'}</span>
        <Button onClick={() => {
          const now = observeControl(pending.target)

          if (!now) {
            setChecked(zh ? '请返回原页面查看该控件。' : 'Return to the original view to check the control.')

            return
          }

          setRetired(offer?.id ?? pending.id)
          setChecked(now.name)
          setPending(undefined)
        }} size="sm" type="button" variant="outline">{zh ? '检查当前状态' : 'Check current state'}</Button>
        {checked && <span>{checked}</span>}
      </div>
    )
  }

  if (offer && offer.id !== retired) {
    return <HeardGuidance key={offer.id} offer={offer} pause={() => {
      setRetired(offer.id)
      setPaused(true)
    }} unknown={item => {
      setChecked(undefined)
      setPending(item)
    }} />
  }

  return <>
    {paused && <span className="text-xs" role="status">{zh ? '引导已暂停。准备好后请重新提问。' : 'Guidance paused. Ask again when ready.'}</span>}
    {checked && <span className="text-xs" role="status">{zh ? '已核对控件' : 'Checked control'} · {checked}</span>}
    <ControlGuidance suggest={() => undefined} />
  </>
}

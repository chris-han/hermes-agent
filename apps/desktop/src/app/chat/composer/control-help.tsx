import { useStore } from '@nanostores/react'
import { useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { getApiRequestConnection } from '@/api/client'
import { routeSessionId } from '@/app/routes'
import { Button } from '@/components/ui/button'
import { type Observation, observeControl } from '@/contrib/semantic-controls'
import { useI18n } from '@/i18n'
import { type ChatMessage, partsText } from '@/lib/chat-messages'
import { relatedControl } from '@/lib/control-help'
import type { HeardReply } from '@/lib/local-voice-live'
import type { EffectReview, StepEvent, StepHost } from '@/lib/presentation-step'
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

interface Surface { id: string; key: string; slot: HTMLElement }
interface Pending {
  id: string
  connection: string | null
  scope: HeardReply['scope']
  source: ReturnType<typeof route>
  review?: EffectReview
}

/** Read the requested effect. A fresh answer may carry the check, never
 * the old permission. A matching label on another mount proves nothing. */
function readOutcome(pending: Pending, offer?: HeardReply, surface?: Surface) {
  const { connection, id, scope, source, review } = pending
  const target = review?.target
  const effect = target?.effect

  if (!review || !target || !effect || !document.hasFocus() || document.hidden || $tourActive.get() ||
    getApiRequestConnection() !== connection || activeGatewayProfileKey() !== scope.profile ||
    $activeSessionId.get() !== scope.session || routeSessionId(source.path) !== scope.session ||
    (offer && (offer.scope.profile !== scope.profile || offer.scope.session !== scope.session))) { return }

  const here = route()

  if (effect.destination) {
    // Only the surface retained by this exact presentation can attest a new
    // destination. Back/Forward and manual opens do not re-create that owner.
    if (here.path !== effect.destination || here.key === source.key ||
      surface?.id !== id || surface.key !== here.key || !surface.slot.isConnected ||
      (review.arrival && review.arrival !== here.key)) { return }
  } else if (surface || here.path !== source.path || here.key !== source.key) { return }

  const actual = observeControl(effect.id)

  if (!actual || actual.id !== effect.id || actual.value !== effect.value ||
    (review.seen && actual.ref !== review.seen)) { return }

  if (actual.id === target.id) {
    if (actual.ref !== target.ref || actual.revision === target.revision || actual.role !== target.role) { return }
  } else if (!review.seen && !effect.destination) {
    // No destination mount was seen before the interruption. The original
    // owner must still describe this same local transition.
    const owner = observeControl(target.id)

    if (!owner || owner.ref !== target.ref || owner.operation !== target.operation ||
      owner.effect?.id !== effect.id || owner.effect.value !== effect.value || owner.effect.destination) { return }
  }

  return actual
}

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
    report(event: StepEvent, review) {
      const { generation, origin, playedSamples, audibleAt, assistantRowId, scope } = offer

      if (event.event === 'EFFECT_UNKNOWN') {
        unknown({ id: event.id, source, scope, connection, review })
      }

      if (event.event === 'CANCELLED_BEFORE_DISPATCH') { pause() }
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
export function ControlHelp({ active, offer, surface }: { active: boolean; offer?: HeardReply; surface?: Surface }) {
  const [pending, setPending] = useState<Pending>()
  const [retired, setRetired] = useState<string>()
  const [paused, setPaused] = useState(false)
  const [checked, setChecked] = useState<{ id: string; text: string }>()
  const [unresolved, setUnresolved] = useState(false)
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

  function status(id: string, content: React.ReactElement) {
    return surface?.id === id && surface.slot.isConnected ? createPortal(content, surface.slot) : content
  }

  if (pending) {
    return status(pending.id,
      <div className="flex flex-wrap items-center gap-1 text-xs" role="status">
        <span>{zh ? '无法确认操作结果。继续前请核对当前状态。' : 'Outcome unknown. Check the current state before continuing.'}</span>
        <Button onClick={() => {
          const now = readOutcome(pending, offer, surface)

          if (!now) {
            setUnresolved(true)

            return
          }

          setRetired(offer?.id ?? pending.id)
          setChecked({ id: pending.id, text: now.value + ' · ' + now.name })
          setPending(undefined)
        }} size="sm" type="button" variant="outline">{zh ? '检查当前状态' : 'Check current state'}</Button>
        {unresolved && <span>{zh ? '请在原视图中核实结果。' : 'The expected result is not visible in the original view.'}</span>}
      </div>
    )
  }

  if (offer && offer.id !== retired) {
    return <HeardGuidance key={offer.id} offer={offer} pause={() => {
      setRetired(offer.id)
      setPaused(true)
    }} unknown={item => {
      setChecked(undefined)
      setUnresolved(false)
      setPending(item)
    }} />
  }

  return <>
    {paused && <span className="text-xs" role="status">{zh ? '引导已暂停。准备好后请重新提问。' : 'Guidance paused. Ask again when ready.'}</span>}
    {checked && status(checked.id, <span className="text-xs" role="status">{zh ? '核对时的状态' : 'State at check'} · {checked.text}</span>)}
    <ControlGuidance suggest={() => undefined} />
  </>
}

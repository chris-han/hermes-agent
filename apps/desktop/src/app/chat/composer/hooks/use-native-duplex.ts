import { useStore } from '@nanostores/react'
import { useCallback, useLayoutEffect, useRef, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { useLiveCapture } from '@/app/session/hooks/use-live-session-refresh'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { inactive, LocalVoice, type NativeView } from '@/lib/local-voice-live'
import { DesktopAudio } from '@/lib/native-duplex-audio'
import { nativeDial, nativeVoiceProjection, resolveNativeVoiceLanguage } from '@/lib/native-duplex-contract'
import { nativeTransport } from '@/lib/native-voice-transport'
import { resolveSiblingWsUrl } from '@/lib/sibling-ws-url'
import { activeGatewayProfileKey } from '@/store/gateway'
import { $nativeVoiceSupply, nativeSupplyKey } from '@/store/native-voice-preflight'
import { $connection } from '@/store/session'
import { $voiceLiveStatus, currentVoiceStatus, refreshVoiceLiveStatus } from '@/store/voice-live'

import { useComposerScope } from '../scope'

export interface FreshVoiceDraft {
  key: string
  create(): Promise<string | null>
}

// The native worker's bootstrap deadline alone is 60s, after resource and
// inventory qualification. Retain one explicit, cancellable intent for the
// bounded full startup rather than requiring a second click during warmup.
const START_DEADLINE_MS = 90_000

interface VoiceStart {
  draft?: string
  attached?: string
  timeout: ReturnType<typeof setTimeout>
}

function readNativeSupply(
  supply: ReturnType<typeof $nativeVoiceSupply.get>, transport: string | null, connectionId: string | null,
  profile: string, locale: string
) {
  return transport && supply?.key === nativeSupplyKey(transport, connectionId, profile, locale)
    ? supply.modelAvailability : 'unknown'
}

function useNativeVoiceScope(locale: string, session?: string | null, draft?: FreshVoiceDraft) {
  const visible = usePaneVisible()
  const connection = useStore($connection)
  const ambient = useStore($apiRequestScope)
  const scope = useComposerScope()
  const profile = scope.profile || ambient.profile || activeGatewayProfileKey()
  const connectionId = scope.connectionId || ambient.connectionId
  useStore($voiceLiveStatus)
  const status = currentVoiceStatus()
  const { address, transportIdentity } = nativeTransport(connection)
  const local = Boolean(address)
  const supply = useStore($nativeVoiceSupply)
  const selected = status?.mode === 'local-duplex'
  const pending = local && !status
  const conversation = status?.inputMode === 'conversation'
  const preference = status?.preference ?? 'follow-ui'
  const sameOwner = profile === activeGatewayProfileKey() && connectionId === ambient.connectionId
  const endpoint = sameOwner ? address : null
  const language = resolveNativeVoiceLanguage(locale, preference)

  const ownerScope = visible && selected && conversation && endpoint && language && transportIdentity
    ? JSON.stringify([transportIdentity, connectionId, profile, locale, preference])
    : null

  const canAttach = Boolean(ownerScope && !session && draft && scope.target === 'main')
  const key = ownerScope && session ? JSON.stringify([ownerScope, session]) : null

  return {
    ambient, canAttach, connection, connectionId, conversation, endpoint, key, language,
    ownerScope, pending, preference, profile, selected, status, transportIdentity,
    supply: readNativeSupply(supply, transportIdentity, connectionId, profile, locale)
  }
}

function nativeControls(
  scope: ReturnType<typeof useNativeVoiceScope>, session: string | null | undefined,
  binding: boolean, observed: { key: string; view: NativeView } | null
) {
  const { canAttach, conversation, endpoint, key, language, pending, preference, selected, status, supply } = scope
  let view: NativeView | undefined

  if ((selected && conversation) || pending) {
    const reason = !endpoint ? 'unsupported' : !language ? 'language' : !session ? 'openChat' : 'starting'
    view = binding ? { ...inactive('starting'), preference, language, active: true,
      preparation: observed?.key === key ? observed?.view.preparation : undefined }
      : observed?.key === key && key ? observed.view : { ...inactive(reason), preference, language, canAttach,
        modelAvailability: !session ? supply : 'unknown' }
  }

  const projection = nativeVoiceProjection(view, canAttach)

  const canStart = selected ? projection.canStart || projection.canAttach
    || Boolean(key && !binding && view?.reason === 'starting' && view.modelAvailability !== 'unavailable')
    : status?.mode === 'gpt-live' ? status.available : undefined

  return { view, canStart }
}

/** Keep an authenticated observer only in the selected local Chat. A different
 * authoritative transport discards the epoch; a presentation-only replay does not. */
export function useNativeDuplex(
  session: string | null | undefined, locale: string, beforeMicOpen: () => Promise<void>,
  draft?: FreshVoiceDraft
) {
  const scope = useNativeVoiceScope(locale, session, draft)
  const { ambient, canAttach, connection, connectionId, endpoint, key, ownerScope, profile, transportIdentity } = scope
  const refreshIdentity = transportIdentity ?? connection
  const [observed, setObserved] = useState<{ key: string; view: NativeView } | null>(null)
  // Observer state changes synchronously, before React commits the next view.
  // A Start gesture must use the current owner, not a prior render's readiness.
  const latestObserved = useRef<{ key: string; view: NativeView } | null>(null)
  const owner = useRef<LocalVoice | null>(null)
  const currentOwnerScope = useRef<string | null>(null)
  const stop = useRef<(() => void) | null>(null)
  const release = useRef(beforeMicOpen)
  release.current = beforeMicOpen

  // One deliberate click may wait for the exact session's authenticated
  // readiness, including while a blank composer creates that session.
  const intent = useRef<VoiceStart | null>(null)
  const [binding, setBinding] = useState<{ request: VoiceStart; created?: string } | null>(null)

  const cancel = useCallback((reason: string) => {
    if (intent.current) {
      window.hermesDesktop?.logLine?.('[native-voice-start] intent-cleared reason=' + reason)
      clearTimeout(intent.current.timeout)
      intent.current = null
      setBinding(null)
    }
  }, [])

  useLayoutEffect(() => {
    currentOwnerScope.current = ownerScope

    return () => {
      currentOwnerScope.current = null
      cancel('scope-changed')
    }
  }, [cancel, ownerScope])

  useLayoutEffect(() => {
    void refreshVoiceLiveStatus().catch(() => undefined)
  }, [ambient.profile, ambient.connectionId, refreshIdentity])

  useLayoutEffect(() => {
    if (!key || !endpoint || !session) { return }
    let disposed = false
    let delay = 1000
    let warning: NativeView['warning']
    let timer: ReturnType<typeof setTimeout>
    const ending = new Set<LocalVoice>()
    let transcriptionState: NativeView['transcriptionState']
    let afterEnd = false

    const changed = (observedView: NativeView) => {
      if (disposed) { return }

      // A second authenticated watcher can arrive before this Chat's End
      // releases its lease. Keep only the explicit, cancellable gesture. A
      // fresh ready status is still required before sending Start or opening audio.
      const view = afterEnd && ending.size && observedView.reason === 'busy'
        ? { ...observedView, reason: 'starting' as const } : observedView

      if (!view.ready && view.reason !== 'starting') { cancel(view.reason) }

      if (view.ready) { delay = 1000 }

      if (view.active) {
        warning = undefined
        afterEnd = false
      }

      if (view.reason === 'microphone' || view.reason === 'overload' || view.reason === 'playback') {
        warning = view.reason
      }

      const nextView = { ...view, afterEnd, transcriptionState }
      const next = { key, view: warning && view.ready ? { ...nextView, warning } : nextView }
      latestObserved.current = next
      setObserved(next)
    }

    const observe = () => {
      if (disposed) { return }

      const live = new LocalVoice({
        changed: view => { if (owner.current === live) { changed(view) } },
        profile, session, locale, beforeMicOpen: () => release.current(),
        audio: () => new DesktopAudio(),
        dial: async () => {
          const fresh = await resolveSiblingWsUrl({ connectionId, profile }, '/api/ws', { native: endpoint })

          if (disposed || owner.current !== live) { throw new Error('Voice scope changed') }
          const { url, protocols } = nativeDial(fresh, endpoint)

          return new WebSocket(url, protocols)
        },
        finalized: state => {
          if (disposed || !ending.delete(live)) { return }
          transcriptionState = ending.size ? 'pending' : state
          const current = latestObserved.current

          if (current?.key !== key) { return }
          const next = { key, view: { ...current.view, transcriptionState } }
          latestObserved.current = next
          setObserved(next)
        },
        disconnected: reason => {
          if (disposed || owner.current !== live) { return }
          owner.current = null

          if (reason === 'unsupported') { return }

          // Recheck the ambient preference if another window switched engines.
          if (reason === 'revoked') { void refreshVoiceLiveStatus().catch(() => undefined) }
          timer = setTimeout(observe, delay)
          delay = Math.min(30_000, 2 * delay)
        }
      })

      owner.current = live
      void live.watch()
    }

    stop.current = () => {
      const previous = owner.current
      owner.current = null
      afterEnd = true

      if (previous?.end()) {
        ending.add(previous)
        transcriptionState = 'pending'
      } else {
        previous?.close()
      }

      clearTimeout(timer)
      changed(inactive('starting'))
      timer = setTimeout(observe, 200)
    }

    changed(inactive('starting'))
    observe()

    return () => {
      disposed = true
      latestObserved.current = null
      clearTimeout(timer)
      owner.current?.close()

      for (const live of ending) { live.close() }
      ending.clear()
      owner.current = null
      stop.current = null
    }
  }, [cancel, connectionId, endpoint, key, locale, profile, session])

  useLayoutEffect(() => {
    if (!binding || intent.current !== binding.request) { return }

    const { request, created } = binding

    if (!session) {
      if (request.attached || (draft && draft.key !== request.draft)) { cancel('draft-changed') }

      return
    }

    request.attached ??= session

    if (request.attached !== session || (created && created !== session)) {
      cancel('session-changed')

      return
    }

    const current = latestObserved.current

    if (created === session && current?.key === key && current.view.ready && owner.current?.start()) {
      cancel('start-sent')
    }
  }, [binding, cancel, draft, key, observed, session])

  const start = useCallback(() => {
    window.hermesDesktop?.logLine?.('[native-voice-start] explicit-start-request')

    if (intent.current) { return false }

    if (!ownerScope || currentOwnerScope.current !== ownerScope) {
      window.hermesDesktop?.logLine?.('[native-voice-start] start-rejected reason=scope')

      return false
    }

    if (session) {
      // An old event callback must not Start a different session, even if the
      // new observer is ready. Before queueing, re-read after any synchronous
      // send failure, which can itself disconnect and revoke readiness.
      if (!key || latestObserved.current?.key !== key) {
        window.hermesDesktop?.logLine?.('[native-voice-start] start-rejected reason=scope')

        return false
      }

      if (owner.current?.start()) { return true }

      const current = latestObserved.current

      if (current?.key !== key || current.view.reason !== 'starting' ||
          current.view.modelAvailability === 'unavailable') {
        window.hermesDesktop?.logLine?.('[native-voice-start] start-rejected reason=' + (current?.view.reason ?? 'scope'))

        return false
      }

      const request: VoiceStart = { attached: session, timeout: setTimeout(() => cancel('timeout'), START_DEADLINE_MS) }
      intent.current = request
      setBinding({ request, created: session })
      window.hermesDesktop?.logLine?.('[native-voice-start] intent-queued')

      return true
    }

    if (!canAttach || !draft || scope.supply === 'unavailable') { return false }

    const request: VoiceStart = { draft: draft.key, timeout: setTimeout(() => cancel('timeout'), START_DEADLINE_MS) }
    intent.current = request
    setBinding({ request })
    window.hermesDesktop?.logLine?.('[native-voice-start] intent-queued')
    void draft.create().then(created => {
      if (intent.current !== request) { return }

      if (created) { setBinding({ request, created }) } else { cancel('draft-create-failed') }
    }).catch(() => {
      if (intent.current === request) { cancel('draft-create-failed') }
    })

    return true
  }, [canAttach, cancel, draft, key, ownerScope, scope.supply, session])

  const end = useCallback(() => {
    if (intent.current) { cancel('end') } else { stop.current?.() }
  }, [cancel])

  const toggleMute = useCallback(() => owner.current?.toggleMute(), [])
  const stopTurn = useCallback(() => owner.current?.stopTurn(), [])
  const { view, canStart } = nativeControls(scope, session, Boolean(binding), observed)
  useLiveCapture(Boolean(view?.capturing))
  const proposal = view?.review
  const hint = view?.controlHint

  const review = useCallback((accept: boolean | 'review') => {
    if (accept === 'review') { owner.current?.reviewCancel(hint) }
    else { owner.current?.review(accept, proposal) }
  }, [proposal, hint])

  return {
    view, selected: scope.selected, pending: scope.pending, local: Boolean(endpoint), canAttach, canStart,
    inputMode: scope.status?.inputMode,
    end, start, stopTurn, toggleMute, review, status: view?.phase ?? 'idle',
    muted: view?.muted ?? false, level: 0 // Non-native indicator only. The native pill owns its meter.
  }
}

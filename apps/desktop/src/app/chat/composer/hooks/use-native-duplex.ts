import { useStore } from '@nanostores/react'
import { useCallback, useLayoutEffect, useRef, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { inactive, LocalVoice, type NativeView } from '@/lib/local-voice-live'
import { DesktopAudio } from '@/lib/native-duplex-audio'
import { nativeDial, nativeVoiceProjection, resolveNativeVoiceLanguage } from '@/lib/native-duplex-contract'
import { isWindowsPlatform } from '@/lib/platform'
import { nativeEndpoint, resolveSiblingWsUrl } from '@/lib/sibling-ws-url'
import { activeGatewayProfileKey } from '@/store/gateway'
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

function useNativeVoiceScope(locale: string, session?: string | null, draft?: FreshVoiceDraft) {
  const visible = usePaneVisible()
  const connection = useStore($connection)
  const ambient = useStore($apiRequestScope)
  const scope = useComposerScope()
  const profile = scope.profile || ambient.profile || activeGatewayProfileKey()
  const connectionId = scope.connectionId || ambient.connectionId
  useStore($voiceLiveStatus)
  const status = currentVoiceStatus()
  const address = window.hermesDesktop && isWindowsPlatform() ? nativeEndpoint(connection) : null
  const local = Boolean(address)
  const selected = status?.mode === 'local-duplex'
  const pending = local && !status
  const conversation = status?.inputMode === 'conversation'
  const preference = status?.preference ?? 'follow-ui'
  const sameOwner = profile === activeGatewayProfileKey() && connectionId === ambient.connectionId
  const endpoint = sameOwner ? address : null
  const language = resolveNativeVoiceLanguage(locale, preference)

  const ownerScope = visible && selected && conversation && endpoint && language
    ? JSON.stringify([endpoint, connectionId, profile, locale, preference])
    : null

  const canAttach = Boolean(ownerScope && !session && draft && scope.target === 'main')
  const key = ownerScope && session ? JSON.stringify([ownerScope, session]) : null

  return {
    ambient, canAttach, connection, connectionId, conversation, endpoint, key, language,
    ownerScope, pending, preference, profile, selected, status
  }
}

function nativeControls(
  scope: ReturnType<typeof useNativeVoiceScope>, session: string | null | undefined,
  binding: boolean, observed: { key: string; view: NativeView } | null
) {
  const { canAttach, conversation, endpoint, key, language, pending, preference, selected, status } = scope
  let view: NativeView | undefined

  if ((selected && conversation) || pending) {
    const reason = !endpoint ? 'unsupported' : !language ? 'language' : !session ? 'openChat' : 'starting'
    view = binding ? { ...inactive('starting'), preference, language, active: true }
      : observed?.key === key && key ? observed.view : { ...inactive(reason), preference, language, canAttach }
  }

  const projection = nativeVoiceProjection(view, canAttach)

  const canStart = selected ? projection.canStart || projection.canAttach
    || Boolean(key && !binding && view?.reason === 'starting' && view.modelAvailability !== 'unavailable')
    : status?.mode === 'gpt-live' ? status.available : undefined

  return { view, canStart }
}

/** Keep an authenticated observer only in the selected local Chat. Each transport
 * replacement discards the voice epoch, even if it resolves to the same Chat. */
export function useNativeDuplex(
  session: string | null | undefined, locale: string, beforeMicOpen: () => Promise<void>,
  draft?: FreshVoiceDraft
) {
  const scope = useNativeVoiceScope(locale, session, draft)
  const { ambient, canAttach, connection, connectionId, endpoint, key, ownerScope, profile } = scope
  const [observed, setObserved] = useState<{ key: string; view: NativeView } | null>(null)
  const owner = useRef<LocalVoice | null>(null)
  const stop = useRef<(() => void) | null>(null)
  const release = useRef(beforeMicOpen)
  release.current = beforeMicOpen

  // One deliberate click may wait for the exact session's authenticated
  // readiness, including while a blank composer creates that session.
  const intent = useRef<VoiceStart | null>(null)
  const [binding, setBinding] = useState<{ request: VoiceStart; created?: string } | null>(null)

  const cancel = useCallback(() => {
    if (intent.current) {
      clearTimeout(intent.current.timeout)
      intent.current = null
      setBinding(null)
    }
  }, [])

  useLayoutEffect(() => cancel, [cancel, connection, ownerScope])

  useLayoutEffect(() => {
    void refreshVoiceLiveStatus().catch(() => undefined)
  }, [ambient.profile, ambient.connectionId, connection])

  useLayoutEffect(() => {
    if (!key || !endpoint || !session) { return }
    let disposed = false
    let delay = 1000
    let warning: NativeView['warning']
    let timer: ReturnType<typeof setTimeout>

    const changed = (view: NativeView) => {
      if (disposed) { return }

      if (!view.ready && view.reason !== 'starting') { cancel() }

      if (view.ready) { delay = 1000 }

      if (view.active) { warning = undefined }

      if (view.reason === 'microphone' || view.reason === 'overload') { warning = view.reason }
      setObserved({ key, view: warning && view.ready ? { ...view, warning } : view })
    }

    const observe = () => {
      if (disposed) { return }

      const live = new LocalVoice({
        changed, profile, session, locale, beforeMicOpen: () => release.current(),
        audio: () => new DesktopAudio(),
        dial: async () => {
          const fresh = await resolveSiblingWsUrl({ connectionId, profile }, '/api/ws', { native: endpoint })

          if (disposed || owner.current !== live) { throw new Error('Voice scope changed') }
          const { url, protocols } = nativeDial(fresh, endpoint)

          return new WebSocket(url, protocols)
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
      owner.current?.close()
      owner.current = null
      clearTimeout(timer)
      changed(inactive('starting'))
      timer = setTimeout(observe, 200)
    }

    changed(inactive('starting'))
    observe()

    return () => {
      disposed = true
      clearTimeout(timer)
      owner.current?.close()
      owner.current = null
      stop.current = null
    }
  }, [cancel, connection, connectionId, endpoint, key, locale, profile, session])

  useLayoutEffect(() => {
    if (!binding || intent.current !== binding.request) { return }

    const { request, created } = binding

    if (!session) {
      if (request.attached || (draft && draft.key !== request.draft)) { cancel() }

      return
    }

    request.attached ??= session

    if (request.attached !== session || (created && created !== session)) {
      cancel()

      return
    }

    if (created === session && observed?.key === key && observed.view.ready && owner.current?.start()) {
      cancel()
    }
  }, [binding, cancel, draft, key, observed, session])

  const start = useCallback(() => {
    window.hermesDesktop?.logLine?.('[native-voice-start] explicit-start-request')
    if (intent.current) { return false }

    if (session) {
      if (owner.current?.start()) { return true }
      const current = observed?.key === key ? observed.view : undefined

      if (!key || (current && (current.reason !== 'starting' ||
          current.modelAvailability === 'unavailable'))) { return false }
      const request: VoiceStart = { attached: session, timeout: setTimeout(cancel, START_DEADLINE_MS) }
      intent.current = request
      setBinding({ request, created: session })

      return true
    }
    if (!canAttach || !draft) { return false }

    const request: VoiceStart = { draft: draft.key, timeout: setTimeout(cancel, START_DEADLINE_MS) }
    intent.current = request
    setBinding({ request })
    void draft.create().then(created => {
      if (intent.current !== request) { return }

      if (created) { setBinding({ request, created }) } else { cancel() }
    }).catch(() => {
      if (intent.current === request) { cancel() }
    })

    return true
  }, [canAttach, cancel, draft, key, observed, session])

  const end = useCallback(() => {
    if (intent.current) { cancel() } else { stop.current?.() }
  }, [cancel])

  const toggleMute = useCallback(() => owner.current?.toggleMute(), [])
  const stopTurn = useCallback(() => owner.current?.stopTurn(), [])
  const review = useCallback((accept: boolean) => owner.current?.review(accept), [])
  const { view, canStart } = nativeControls(scope, session, Boolean(binding), observed)

  return {
    view, selected: scope.selected, pending: scope.pending, local: Boolean(endpoint), canAttach, canStart,
    inputMode: scope.status?.inputMode,
    end, start, stopTurn, toggleMute, review, status: view?.phase ?? 'idle',
    muted: view?.muted ?? false, level: view?.level ?? 0
  }
}

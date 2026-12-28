import { useStore } from '@nanostores/react'
import { useCallback, useLayoutEffect, useRef, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import type { HermesConnection } from '@/global'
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

// Electron republishes the entire connection descriptor for window/chrome
// events and refreshes the log snapshot. Those fields do not replace the
// authenticated backend. Keep all other fields (including unknown future
// authority fields and the native gatewayEndpoint instance/authority epoch).
// Window visibility/minimize changes deliberately remain significant.
const presentationOnlyConnectionFields = new Set([
  'customWindowControls', 'darwinMajor', 'isFullscreen', 'isMaximized',
  'logs', 'nativeOverlayWidth', 'windowButtonPosition'
])

function nativeConnectionIdentity(connection: HermesConnection): string {
  const authority = Object.fromEntries(Object.entries(connection)
    .filter(([field]) => !presentationOnlyConnectionFields.has(field)))

  // IPC republishes new objects; key order is not a transport change either.
  // This identity is local to the renderer and must never be logged or sent.
  return JSON.stringify(authority, (_field, value: unknown) =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(Object.keys(value).sort().map(key => [key, (value as Record<string, unknown>)[key]]))
      : value)
}

function nativeTransport(connection: HermesConnection | null) {
  const address = window.hermesDesktop && isWindowsPlatform() ? nativeEndpoint(connection) : null
  const transportIdentity = address && connection ? nativeConnectionIdentity(connection) : null

  return { address, transportIdentity }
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
    ownerScope, pending, preference, profile, selected, status, transportIdentity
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

    const changed = (view: NativeView) => {
      if (disposed) { return }

      if (!view.ready && view.reason !== 'starting') { cancel(view.reason) }

      if (view.ready) { delay = 1000 }

      if (view.active) { warning = undefined }

      if (view.reason === 'microphone' || view.reason === 'overload') { warning = view.reason }
      const next = { key, view: warning && view.ready ? { ...view, warning } : view }
      latestObserved.current = next
      setObserved(next)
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
      latestObserved.current = null
      clearTimeout(timer)
      owner.current?.close()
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

    if (!canAttach || !draft) { return false }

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
  }, [canAttach, cancel, draft, key, ownerScope, session])

  const end = useCallback(() => {
    if (intent.current) { cancel('end') } else { stop.current?.() }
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

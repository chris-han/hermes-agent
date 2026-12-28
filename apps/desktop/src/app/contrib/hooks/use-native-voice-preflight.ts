import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import type { HermesConnection, HermesWindowState } from '@/global'
import { useI18n } from '@/i18n'
import { resolveNativeVoiceLanguage } from '@/lib/native-duplex-contract'
import { observeNativePreflight } from '@/lib/native-voice-preflight'
import { nativeTransport } from '@/lib/native-voice-transport'
import { isWindowsPlatform } from '@/lib/platform'
import { nativeEndpoint } from '@/lib/sibling-ws-url'
import { $nativeVoiceSupply, nativeSupplyKey } from '@/store/native-voice-preflight'
import { $connection } from '@/store/session'
import { $voiceLiveStatus, currentVoiceStatus, refreshVoiceLiveStatus } from '@/store/voice-live'
import { armWakeWord } from '@/store/wake-word'
import { isMainWindow } from '@/store/windows'

function isForeground(connection: HermesConnection | null) {
  const state = connection as (HermesConnection & HermesWindowState) | null

  return state?.isVisible !== false && state?.isMinimized !== true
}

/** Start only after the authenticated local gateway and selected voice settings exist. */
export function useNativeVoicePreflight(
  open: boolean, profile: string, connectionId: null | string, requestGateway: Parameters<typeof armWakeWord>[0]
) {
  const connection = useStore($connection)
  useStore($voiceLiveStatus)
  const { locale } = useI18n()
  const status = currentVoiceStatus()
  const { address, transportIdentity } = nativeTransport(connection)
  const language = resolveNativeVoiceLanguage(locale, status?.preference)

  const enabled = Boolean(open && isMainWindow() && address && isForeground(connection) &&
    status?.mode === 'local-duplex' && status.inputMode === 'conversation' && language)

  useEffect(() => {
    if (!enabled || !address || !transportIdentity) { return }

    const key = nativeSupplyKey(transportIdentity, connectionId, profile, locale)

    const close = observeNativePreflight({ endpoint: address, profile, connectionId, locale }, modelAvailability => {
      $nativeVoiceSupply.set({ key, modelAvailability })
    })

    return () => { close(); $nativeVoiceSupply.set(null) }
  }, [enabled, address, transportIdentity, profile, connectionId, locale])

  useEffect(() => {
    if (!open) { return }
    const connection = $connection.get()

    if (!isWindowsPlatform() || !nativeEndpoint(connection)) {
      void armWakeWord(requestGateway)

      return
    }

    // A reconnect to a native voice profile can establish availability only.
    // An indeterminate or superseded settings read cannot re-open a microphone.
    let gone = false
    void refreshVoiceLiveStatus().then(status => {
      if (!gone && connection === $connection.get() && status && status.mode !== 'local-duplex') {
        void armWakeWord(requestGateway)
      }
    }).catch(() => undefined)

    return () => { gone = true }
  }, [open, requestGateway])
}

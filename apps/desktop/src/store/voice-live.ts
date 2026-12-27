import { atom } from 'nanostores'

import { getApiRequestConnection } from '@/api/client'
import type { NativeVoicePreference } from '@/lib/native-duplex-contract'
import { fetchVoiceLiveStatus, type VoiceChatMode, type VoiceInputMode, type VoiceLiveStatus } from '@/lib/voice-live'
import { activeGatewayProfileKey, requestGatewayForProfile } from '@/store/gateway'

/** Profile configuration only. A native socket must independently establish readiness. */
export const $voiceLiveStatus = atom<null | VoiceLiveStatus>(null)
export const $savingVoiceChoice = atom(false)
let savingFor = ''

let inflight: null | Promise<null | VoiceLiveStatus> = null
let key = ''

function ownerKey() {
  return JSON.stringify([getApiRequestConnection(), activeGatewayProfileKey()])
}

export function currentVoiceStatus() {
  return key === ownerKey() ? $voiceLiveStatus.get() : null
}

export function refreshVoiceLiveStatus(force = false): Promise<null | VoiceLiveStatus> {
  const scope = ownerKey()

  if (key !== scope) {
    key = scope
    inflight = null
    $voiceLiveStatus.set(null)
  }

  if (!force && inflight) { return inflight }

  const read = fetchVoiceLiveStatus({ profile: activeGatewayProfileKey(), connectionId: getApiRequestConnection() })
    .then(status => {
      if (read !== inflight || scope !== ownerKey()) { return null }
      $voiceLiveStatus.set(status)

      return status
    })
    .finally(() => {
      if (read === inflight) { inflight = null }
    })

  inflight = read

  return read
}

export function selectedVoiceChatMode(status: null | VoiceLiveStatus = currentVoiceStatus()): VoiceChatMode {
  return status?.mode ?? 'chained'
}

/** A late answer must neither write nor select another profile's engine. */
async function setVoiceChoice(name: string, value: string) {
  const scope = ownerKey()

  if (savingFor === scope) { return null }
  savingFor = scope
  $savingVoiceChoice.set(true)

  try {
    await requestGatewayForProfile(activeGatewayProfileKey(), 'config.set', { key: 'voice.' + name, value })

    if (ownerKey() !== scope) { return null }

    return await refreshVoiceLiveStatus(true)
  } finally {
    if (savingFor === scope) {
      savingFor = ''
      $savingVoiceChoice.set(false)
    }
  }
}

export function setVoiceInputMode(input: VoiceInputMode) {
  return setVoiceChoice('input_mode', input)
}

export function setVoiceChatMode(mode: VoiceChatMode) {
  return setVoiceChoice('voice_chat_mode', mode)
}

export function setNativeVoicePreference(preference: NativeVoicePreference) {
  return setVoiceChoice('local_duplex_language', preference)
}

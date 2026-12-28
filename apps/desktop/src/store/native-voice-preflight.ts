import { atom } from 'nanostores'

import type { NativeModelAvailability } from '@/lib/native-duplex-contract'

export const $nativeVoiceSupply = atom<{ key: string; modelAvailability: NativeModelAvailability } | null>(null)

export function nativeSupplyKey(transportIdentity: string, connectionId: string | null, profile: string, locale: string) {
  return JSON.stringify([transportIdentity, connectionId, profile, locale])
}

/** PCM framing and native-Dial validation. No transcript or tool proposal is a wire command. */
export type NativeVoiceLanguage = 'zh' | 'en'
export type NativeVoicePreference = 'follow-ui' | NativeVoiceLanguage
export interface VoiceScope {
  profile: string
  session: string
  epoch: string
}

export const nativeReasons = [
  'ready', 'starting', 'offline', 'memory', 'commit', 'vram', 'disk', 'pressure',
  'device', 'busy', 'revoked', 'unsupported', 'language', 'microphone', 'openChat', 'overload', 'recoveryBlocked'
] as const
export type NativeReason = typeof nativeReasons[number]
export const nativePreparations = ['inventory', 'resources', 'model'] as const
export type NativePreparation = typeof nativePreparations[number]
export type NativeModelAvailability = 'unknown' | 'available' | 'unavailable'
export interface NativeAvailability {
  ready: boolean
  reason: NativeReason
  modelAvailability: NativeModelAvailability
  preparation?: NativePreparation
  language: NativeVoiceLanguage | null
  preference: NativeVoicePreference
}
export interface NativeStatus extends NativeAvailability {
  instance: string
  model: string
}

/** Model supply is independent of actual Start eligibility; attaching a blank
 * Chat is not capture and remains fenced by the subsequent ready handshake. */
export function nativeVoiceProjection(view?: Pick<NativeAvailability, 'ready' | 'modelAvailability'>, canAttach = false) {
  const modelAvailable = view?.modelAvailability === 'available'

  return { modelAvailable, canStart: Boolean(modelAvailable && view?.ready),
    canAttach: canAttach && view?.modelAvailability !== 'unavailable' }
}

export function resolveNativeVoiceLanguage(
  locale: string, preference: NativeVoicePreference = 'follow-ui'
): NativeVoiceLanguage | null {
  if (preference === 'zh' || preference === 'en') { return preference }
  const code = locale.toLowerCase().split(/[-_]/)[0]

  return code === 'zh' || code === 'en' ? code : null
}

export function voicePreference(value: unknown): value is NativeVoicePreference {
  return value === 'zh' || value === 'en' || value === 'follow-ui'
}

export function sameVoiceScope(wire: Record<string, unknown>, owner: VoiceScope) {
  return wire.epoch === owner.epoch && wire.profile === owner.profile && wire.session === owner.session
}

function validNativeModel(
  wire: Record<string, unknown>
): wire is Record<string, unknown> & Pick<NativeStatus, 'model' | 'modelAvailability'> {
  return typeof wire.modelAvailability === 'string' &&
    ['unknown', 'available', 'unavailable'].includes(wire.modelAvailability) &&
    typeof wire.model === 'string' && (!wire.ready || (wire.modelAvailability === 'available' && Boolean(wire.model)))
}

export function acceptNativeStatus(
  value: unknown, owner: VoiceScope, locale: string
): NativeStatus | null {
  if (!value || typeof value !== 'object') { return null }
  const wire = value as Record<string, unknown>

  if (wire.type !== 'voice.status' || !sameVoiceScope(wire, owner) ||
      typeof wire.ready !== 'boolean' || !nativeReasons.some(reason => wire.reason === reason) ||
      wire.ready !== (wire.reason === 'ready') || !voicePreference(wire.preference) ||
      !validNativeModel(wire) || wire.inputHz !== 16000 || wire.outputHz !== 48000 ||
      typeof wire.instance !== 'string' || !wire.instance) { return null }

  const language = resolveNativeVoiceLanguage(locale, wire.preference)
  const preparation = nativePreparations.find(stage => stage === wire.preparation)

  if (wire.preparation != null && (!preparation || wire.reason !== 'starting')) { return null }

  if (wire.language !== language || (wire.ready && !language)) { return null }

  return {
    language, preference: wire.preference, reason: wire.reason as NativeReason,
    instance: wire.instance, model: wire.model, ready: wire.ready,
    modelAvailability: wire.modelAvailability, preparation
  }
}

/** Same origin, webContents-bound native dial and framing as the canonical client. */
export function nativeDial(value: string, registered: string) {
  const url = new URL(value)
  const route = new URL(registered)
  const ticket = url.searchParams.get('ticket')
  const nonce = url.searchParams.get('native_dial')

  if (url.protocol !== 'ws:' || url.username || url.password || url.hash ||
      !['127.0.0.1', '[::1]'].includes(url.hostname) || !url.port ||
      route.origin !== url.origin || route.pathname !== '/api/ws' || url.pathname !== route.pathname ||
      url.searchParams.size !== 2 || !ticket || !/^[\w-]+$/.test(ticket) ||
      !nonce || !/^[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}$/.test(nonce)) {
    throw new Error('Invalid native voice route')
  }

  url.searchParams.delete('ticket')

  return { url: url.toString(), protocols: ['hermes-gateway-v1', 'hermes-duplex-v1', 'hermes-gateway-ticket.' + ticket] }
}

interface InputFrame {
  packet: ArrayBuffer
  level: number
}

const frameSize = 1280
export class NativeFrames {
  private readonly data = new Int16Array(frameSize)
  private offset = 0
  private sequence = 0

  mute() {
    this.data.fill(0)
  }

  push(samples: Float32Array, muted: boolean): InputFrame[] {
    const result: InputFrame[] = []

    if (muted) { this.mute() }

    for (const sample of samples) {
      if (!Number.isFinite(sample)) { throw new Error('Invalid PCM') }
      this.data[this.offset++] = muted ? 0 : Math.min(32767, Math.max(-32768, Math.round(sample * 32768)))

      if (this.offset !== frameSize) { continue }
      const packet = new ArrayBuffer(4 + frameSize * 2)
      const view = new DataView(packet)
      view.setUint32(0, this.sequence++, true)
      let energy = 0

      for (let i = 0; i < frameSize; i++) {
        const x = this.data[i]
        view.setInt16(4 + i * 2, x, true)
        energy += x * x
      }

      // Same scale as the ordinary recorder, measured on the exact outgoing samples.
      const level = Math.min(1, Math.sqrt(energy / frameSize) / (256 * 42))
      result.push({ packet, level })
      this.offset = 0
    }

    return result
  }
}

/** Playback position in the first patch only. Keep 10 ms ahead of even
 * a -66 dBFS peak. No changes to model PCM, speech or later pauses. */
export function playbackLead(pcm: Float32Array) {
  let quiet = 0

  while (quiet < pcm.length && Math.abs(pcm[quiet]) <= 16 / 32768) { quiet++ }

  // Very short leads are better scheduled as they arrive.
  return quiet < 2400 ? 0 : quiet - 480
}

export function decodeVoicePacket(data: ArrayBuffer, generation: number, sequence: number) {
  const view = new DataView(data)

  if (![8 + 3840 * 2, 8 + 7680 * 2].includes(data.byteLength) ||
      view.getUint32(0, true) !== generation || view.getUint32(4, true) !== sequence) {
    throw new Error('Out-of-order voice audio')
  }

  const pcm = new Float32Array((data.byteLength - 8) / 2)

  for (let i = 0; i < pcm.length; i++) { pcm[i] = view.getInt16(8 + i * 2, true) / 32768 }

  return pcm
}

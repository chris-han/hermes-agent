/** PCM framing and native-Dial validation. No transcript or tool proposal is a wire command. */
export type NativeVoiceLanguage = 'zh' | 'en'
export type NativeVoicePreference = 'follow-ui' | NativeVoiceLanguage
// Compatibility display for the known local 4B route before its new status
// field arrives. Not an identity or readiness verdict.
export const NATIVE_MODEL_DISPLAY = 'SemantierLive 4B'
export const NATIVE_MODEL_INVENTORY = '5ddb1997cb6bd430a380294487fcb0b8154d92f280e6e500df7393d5c976e179'
export interface VoiceScope {
  profile: string
  session: string
  epoch: string
}

export const nativeReasons = [
  'ready', 'starting', 'offline', 'memory', 'commit', 'vram', 'disk', 'pressure',
  'device', 'busy', 'revoked', 'unsupported', 'language', 'microphone', 'openChat', 'overload', 'recoveryBlocked'
] as const
// Playback faults originate on this device. The gateway cannot assert them.
export type NativeAudioWarning = 'microphone' | 'overload' | 'playback'
export type NativeReason = typeof nativeReasons[number] | NativeAudioWarning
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
  displayName?: string
  model?: string
}
export interface NativeTranscriptSegment {
  offset_ms: number
  channel: 'microphone' | 'assistant_playback'
  text: string
  boundary_known: boolean
}

export interface NativeTranscript {
  epoch: string
  ended_at: number
  status: 'queued' | 'transcribing' | 'completed' | 'partial' | 'unavailable' | 'cancelled' | 'failed' | 'disabled' | 'busy'
  segments: NativeTranscriptSegment[]
  partial: boolean
  provider?: string
  model?: string
  retain_original: false
}

function validTranscriptSegments(segments: unknown[]): boolean {
  let chars = 0

  for (const item of segments) {
    if (!item || typeof item !== 'object') { return false }
    const segment = item as Record<string, unknown>

    if (typeof segment.offset_ms !== 'number' || !Number.isSafeInteger(segment.offset_ms) || segment.offset_ms < 0 ||
        typeof segment.channel !== 'string' || !['microphone', 'assistant_playback'].includes(segment.channel) ||
        typeof segment.boundary_known !== 'boolean' || typeof segment.text !== 'string') { return false }

    chars += segment.text.length

    if (chars > 48000) { return false }
  }

  return true
}

function validTranscriptSource(v: Record<string, unknown>) {
  return (v.provider == null || typeof v.provider === 'string') &&
    (v.model == null || typeof v.model === 'string')
}

export function acceptNativeTranscript(value: unknown): NativeTranscript | undefined {
  if (!value || typeof value !== 'object') { return undefined }
  const v = value as Record<string, unknown>

  if (typeof v.epoch !== 'string' || !/^[a-f0-9]{32}$/.test(v.epoch) ||
      typeof v.ended_at !== 'number' || !Number.isFinite(v.ended_at) ||
      typeof v.status !== 'string' || !['queued', 'transcribing', 'completed', 'partial', 'unavailable', 'cancelled', 'failed', 'disabled', 'busy'].includes(v.status) ||
      v.retain_original !== false || typeof v.partial !== 'boolean' ||
      !Array.isArray(v.segments) || v.segments.length > 2048) { return undefined }

  if (['queued', 'transcribing', 'disabled', 'busy'].includes(v.status) && (v.segments.length !== 0 || v.partial !== false)) { return undefined }

  if (!validTranscriptSegments(v.segments)) { return undefined }

  if (!validTranscriptSource(v)) { return undefined }

  return v as unknown as NativeTranscript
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

function displayName(value: unknown) {
  return typeof value === 'string' && value.length <= 80 ? { displayName: value } : {}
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
    modelAvailability: wire.modelAvailability, preparation,
    ...displayName(wire.displayName)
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

/** Trim only the first patch. Preserve up to 60 ms of its existing quiet
 * for delivery jitter before a -66 dBFS peak. Later pauses are untouched. */
export function playbackLead(pcm: Float32Array) {
  let quiet = 0

  while (quiet < pcm.length && Math.abs(pcm[quiet]) <= 16 / 32768) { quiet++ }

  return Math.max(0, quiet - 2880)
}

export function decodeVoicePacket(data: ArrayBuffer, generation: number, sequence: number) {
  const view = new DataView(data)

  if (![8 + 6400 * 2, 8 + 7680 * 2].includes(data.byteLength) ||
      view.getUint32(0, true) !== generation || view.getUint32(4, true) !== sequence) {
    throw new Error('Out-of-order voice audio')
  }

  const pcm = new Float32Array((data.byteLength - 8) / 2)

  for (let i = 0; i < pcm.length; i++) { pcm[i] = view.getInt16(8 + i * 2, true) / 32768 }

  return pcm
}

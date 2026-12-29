import type { DuplexAudio } from './native-duplex-audio'
import {
  acceptNativeStatus, decodeVoicePacket, type NativeAvailability, NativeFrames,
  type NativeReason, sameVoiceScope, type VoiceScope
} from './native-duplex-contract'
import type { Heard } from './native-duplex-timing'

export interface NativeView extends NativeAvailability {
  active: boolean
  capturing: boolean
  muted: boolean
  phase: 'idle' | 'listening' | 'speaking' | 'thinking'
  level: number
  elapsedSeconds: number
  canAttach?: boolean
  review?: { action: 'stop' | 'steer'; origin: number; text: string }
  notice?: 'unclear' | 'inChat' | 'delegateSubmitted' | 'delegateRejected' | 'delegateBusy' | 'steerQueued' | 'steerUnavailable'
  warning?: 'microphone' | 'overload'
}

export function inactive(reason: NativeReason): NativeView {
  return {
    ready: false, reason, modelAvailability: 'unknown', preference: 'follow-ui', language: null, active: false, capturing: false,
    muted: false, phase: 'idle', level: 0, elapsedSeconds: 0
  }
}

interface Options {
  profile: string
  session: string
  locale: string
  dial(): Promise<WebSocket>
  audio(): DuplexAudio
  changed(state: NativeView): void
  beforeMicOpen(): Promise<void>
  disconnected?(reason: NativeReason): void
}

/** One socket per scope and Start. Reconnection can only observe availability. */
export class LocalVoice {
  private socket?: WebSocket
  private view = inactive('starting')
  private device?: DuplexAudio
  private readonly scope: VoiceScope
  private readonly frames = new NativeFrames()
  private generation = 0
  private next = 0
  private playing = false
  private closed = false
  private count = 0
  private instance?: string
  private watchdog?: ReturnType<typeof setTimeout>

  constructor(private readonly options: Options) {
    this.scope = { epoch: crypto.randomUUID(), session: options.session, profile: options.profile }
  }

  private update(patch: Partial<NativeView>) {
    this.view = { ...this.view, ...patch }
    this.options.changed(this.view)
  }

  private heartbeat() {
    clearTimeout(this.watchdog)
    this.watchdog = setTimeout(() => this.disconnect('offline'), 15_000)
  }

  async watch() {
    try {
      const socket = await this.options.dial()

      if (this.closed) {
        socket.close()

        return
      }

      this.socket = socket
      this.heartbeat()
      socket.binaryType = 'arraybuffer'

      socket.onopen = () => {
        if (socket.protocol !== 'hermes-duplex-v1') {
          this.disconnect('unsupported')

          return
        }

        this.send('watch', { locale: this.options.locale })
      }

      socket.onmessage = event => {
        if (this.closed) { return }

        try {
          if (event.data instanceof ArrayBuffer) {
            this.output(event.data)

            return
          }

          const msg = JSON.parse(event.data) as Record<string, unknown>

          if (!sameVoiceScope(msg, this.scope)) {
            this.disconnect('revoked')

            return
          }

          this.message(msg)
        } catch {
          this.disconnect('offline')
        }
      }

      socket.onclose = event => this.disconnect(event.code === 4403 ? 'revoked' : 'offline')
      socket.onerror = () => this.disconnect('offline')
    } catch {
      this.disconnect('offline')
    }
  }

  private send(op: string, fields: Record<string, unknown> = {}) {
    if (this.closed || this.socket?.readyState !== 1) { return false }

    try {
      this.socket.send(JSON.stringify({ ...this.scope, type: 'voice.' + op, ...fields }))

      return true
    } catch {
      this.disconnect('offline')

      return false
    }
  }

  start(): boolean {
    if (!this.view.ready || this.view.modelAvailability !== 'available' || this.view.active || !this.send('start')) { return false }
    window.hermesDesktop?.logLine?.('[native-voice-start] start-sent')
    this.update({ active: true, phase: 'idle' })

    return true
  }

  private status(msg: Record<string, unknown>) {
    const status = acceptNativeStatus(msg, this.scope, this.options.locale)

    if (!status || (this.instance && this.instance !== status.instance)) {
      this.disconnect('revoked')

      return
    }

    this.instance = status.instance
    this.heartbeat()

    if (!status.ready && this.view.active) {
      this.disconnect(status.reason)

      return
    }

    this.update(status)
  }

  private beginReply(msg: Record<string, unknown>) {
    if (!this.device || this.playing || msg.generation !== this.generation + 1 ||
        !Number.isSafeInteger(msg.preparationUs) || Number(msg.preparationUs) < 0) {
      throw new Error('Wrong generation')
    }

    this.device.timing.answer(performance.now() - Number(msg.preparationUs) / 1000)
    this.playing = true
    this.generation += 1
    this.next = 0
    this.update({ phase: 'speaking', review: undefined, notice: undefined })
  }

  private finishReply(msg: Record<string, unknown>) {
    if (this.playing && msg.generation === this.generation) {
      this.device?.drain(() => {
        if (!this.playing || msg.generation !== this.generation) { return }
        this.playing = false
        this.send('drained', { generation: this.generation })
        this.listening()
      })
    }
  }

  private yieldReply(msg: Record<string, unknown>) {
    if (msg.generation === this.generation) {
      this.cut(msg.reason === 'model_yield' || msg.reason === 'user_talk_over')
      this.listening()
    }
  }

  private requestReview(msg: Record<string, unknown>, action: 'stop' | 'steer') {
    if (!Number.isSafeInteger(msg.origin) || typeof msg.text !== 'string' || !msg.text) {
      throw new Error('Invalid review')
    }

    this.update({ phase: 'listening', notice: undefined, review: { action, text: msg.text, origin: Number(msg.origin) } })
  }

  private message(msg: Record<string, unknown>) {
    if (msg.type === 'voice.status') {
      this.status(msg)

      return
    }

    if (!this.view.active || !this.view.ready) { throw new Error('Inactive voice') }

    switch (msg.type) {
      case 'voice.started':
        if (msg.language !== this.view.language || this.device) { throw new Error('Stale start') }
        void this.open()

        break

      case 'voice.ended':
        this.disconnect('offline')

        break

      case 'voice.clock':
        if (!this.device) { throw new Error('Missing capture') }
        this.device.timing.heard(msg as unknown as Heard, performance.now())

        break

      case 'voice.reply':
        this.beginReply(msg)

        break

      case 'voice.finished':
        this.finishReply(msg)

        break

      case 'voice.yield':
        this.yieldReply(msg)

        break

      case 'voice.review':
        this.requestReview(msg, 'stop')

        break

      case 'voice.steerReview':
        this.requestReview(msg, 'steer')

        break

      case 'voice.thinking':
        this.update({ review: undefined, phase: 'thinking' })

        break

      case 'voice.listening':
        this.listening()

        break

      case 'voice.unclear':

      case 'voice.inChat':
        this.update({ phase: 'listening', review: undefined, notice: msg.type === 'voice.unclear' ? 'unclear' : 'inChat' })

        break

      default:
        this.delegateNotice(msg.type)
    }
  }

  private delegateNotice(type: unknown) {
    const notices = new Map<unknown, NativeView['notice']>([
      ['voice.delegateSubmitted', 'delegateSubmitted'],
      ['voice.delegateRejected', 'delegateRejected'],
      ['voice.delegateBusy', 'delegateBusy'],
      ['voice.steerQueued', 'steerQueued'],
      ['voice.steerUnavailable', 'steerUnavailable']
    ])

    const notice = notices.get(type)

    if (!notice) { throw new Error('Invalid voice event') }

    this.update({ notice })
  }

  private listening() {
    this.update({ phase: 'listening', review: undefined, notice: undefined })
  }

  private async open() {
    const audio = this.options.audio()
    const started = performance.now()
    this.device = audio

    try {
      await this.options.beforeMicOpen()

      if (this.closed) { return }
      await audio.open(pcm => this.capture(pcm), reason => this.disconnect(reason ?? 'microphone'))

      if (this.closed) { return }
      window.hermesDesktop?.logLine?.('[native-voice-start] capture-open durationMs=' + Math.round(performance.now() - started))
      this.update({ phase: 'listening', capturing: true })
    } catch {
      this.disconnect('microphone')
    }
  }

  private capture(samples: Float32Array) {
    if (this.closed || !this.view.active) { return }

    try {
      for (const { packet, level } of this.frames.push(samples, this.view.muted)) {
        if (this.socket?.readyState !== 1 || this.socket.bufferedAmount > 4 * packet.byteLength) {
          this.disconnect('overload')

          return
        }

        this.socket.send(packet)
        this.update({ level, elapsedSeconds: Math.floor(++this.count * .08) })
      }
    } catch {
      this.disconnect('microphone')
    }
  }

  private output(buffer: ArrayBuffer) {
    if (!this.playing || !this.view.capturing || !this.device) { return }
    const samples = decodeVoicePacket(buffer, this.generation, this.next++)
    this.device.play(samples)
  }

  toggleMute() {
    if (!this.view.capturing) { return }
    const muted = !this.view.muted
    this.frames.mute()
    this.device?.mute(muted)
    this.update({ muted, level: 0 })
  }

  review(accept: boolean, proposal: NativeView['review']) {
    // A click can outlive the rendered proposal, even across a new socket
    // whose frame numbers start over. Bind it to that exact review object.
    if (!proposal || proposal !== this.view.review) { return }
    const action = proposal.action === 'steer' ? 'steer' : 'confirm'
    this.send(accept ? action : 'reject', { origin: proposal.origin })
    this.update({ review: undefined })
  }

  private cut(interrupted = false) {
    if (this.playing) { this.device?.stop(interrupted) }
    this.playing = false
  }

  stopTurn() {
    if (!this.view.active) { return }
    this.cut()
    this.send('abort')
    this.listening()
  }

  private disconnect(reason: NativeReason) {
    if (this.closed) { return }
    this.close()
    this.view = inactive(reason)
    this.options.changed(this.view)
    this.options.disconnected?.(reason)
  }

  close() {
    if (this.closed) { return }
    this.closed = true
    clearTimeout(this.watchdog)
    this.device?.close()
    this.socket?.close()
  }
}

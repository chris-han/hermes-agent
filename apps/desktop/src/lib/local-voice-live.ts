import { atom, type ReadableAtom } from 'nanostores'

import type { DuplexAudio, Playback } from './native-duplex-audio'
import {
  acceptNativeStatus, decodeVoicePacket, type NativeAudioWarning, type NativeAvailability, NativeFrames,
  type NativeReason, sameVoiceScope, type VoiceScope
} from './native-duplex-contract'
import type { Heard } from './native-duplex-timing'

/** A one-use, local correlation, never a transport command or permission. */
export interface HeardReply {
  id: string
  scope: Readonly<VoiceScope>
  origin: number
  generation: number
  assistantRowId: number
  playedSamples: number
  audibleAt: number
  expiresAt: number
  signal: AbortSignal
  claim(): boolean
  interrupt(): void
}

export interface NativeView extends NativeAvailability {
  active: boolean
  capturing: boolean
  muted: boolean
  phase: 'idle' | 'listening' | 'speaking' | 'thinking'
  /** Only the active pill subscribes. PCM and scope transitions stay with LocalVoice. */
  meter: ReadableAtom<{ level: number; elapsedSeconds: number }>
  /** Current generation reached device-clock confirmed voiced playback. */
  playbackConfirmed?: boolean
  /** Present only for a released terminal answer with a complete persisted turn. */
  assistantRowId?: number
  presentation?: HeardReply
  /** This Chat just released Live while its delegated Chat work may still be running. */
  afterEnd?: boolean
  canAttach?: boolean
  controlHint?: { frame: number; requested?: boolean }
  review?: { action: 'stop' | 'steer'; origin: number; text: string; frame?: never }
    | { action: 'stop'; frame: number; origin?: never; text?: never }
  notice?: 'unclear' | 'inChat' | 'delegateSubmitted' | 'delegateRejected' | 'delegateBusy' | 'steerQueued' | 'steerUnavailable'
    | 'taskInChat'
  warning?: NativeAudioWarning
  transcriptionState?: 'pending' | 'disabled' | 'unavailable' | 'busy' | 'failed' | 'cancelled'
}

function newMeter() { return atom({ level: 0, elapsedSeconds: 0 }) }

export function inactive(reason: NativeReason, meter = newMeter()): NativeView {
  return {
    ready: false, reason, modelAvailability: 'unknown', preference: 'follow-ui', language: null, active: false, capturing: false,
    muted: false, phase: 'idle', meter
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
  finalized?(state?: NativeView['transcriptionState']): void
}

// Quiet and muted input still sends 80 ms frames. A healthy socket alone
// cannot prove that capture or an outstanding audio buffer is advancing.
const AUDIO_STALL_MS = 2000

function playbackAdvancing(current: Playback, previous?: Playback) {
  return !previous || current.playedSamples > previous.playedSamples || current.playedSamples >= current.queuedSamples
}

/** One socket per scope and Start. Reconnection can only observe availability. */
export class LocalVoice {
  private socket?: WebSocket
  private readonly meter = newMeter()
  private view = inactive('starting', this.meter)
  private device?: DuplexAudio
  private readonly scope: VoiceScope
  private readonly frames = new NativeFrames()
  private generation = 0
  private latestInput?: number
  private pendingReply?: { origin: number; assistantRowId: number }
  private replyScope?: AbortController
  private replyDeadline?: ReturnType<typeof setTimeout>
  private patchSamples?: number
  private next = 0
  private playing = false
  private progressTimer?: ReturnType<typeof setTimeout>
  private closed = false
  private ending = false
  private count = 0
  private instance?: string
  private watchdog?: ReturnType<typeof setTimeout>
  private captureTimer?: ReturnType<typeof setTimeout>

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
    const { origin, replyKind, preparationUs } = msg

    if (!this.device || this.playing || msg.generation !== this.generation + 1 ||
        !Number.isSafeInteger(origin) || Number(origin) < 0 ||
        (replyKind !== 'direct' && replyKind !== 'progress' && replyKind !== 'result' && replyKind !== 'unavailable') ||
        !Number.isSafeInteger(preparationUs) || Number(preparationUs) < 0 ||
        (replyKind !== 'result' && preparationUs !== 0)) {
      throw new Error('Invalid reply')
    }

    this.retireReply()
    this.generation++
    this.device.timing.answer(performance.now(), {
      origin: Number(origin), generation: this.generation, replyKind, preparationUs: Number(preparationUs)
    })
    this.playing = true
    this.next = 0
    const row = msg.assistantRowId
    const assistantRowId = replyKind === 'result' && typeof row === 'number' && Number.isSafeInteger(row) && row > 0 ? row : undefined

    if (assistantRowId && origin === this.latestInput && !this.view.muted) {
      this.pendingReply = { origin: Number(origin), assistantRowId }
      this.latestInput = undefined
    }

    this.update({ phase: 'speaking', assistantRowId, playbackConfirmed: false, review: undefined, notice: undefined })
  }

  private retireReply() {
    this.pendingReply = undefined
    clearTimeout(this.replyDeadline)
    this.replyScope?.abort()
    this.replyScope = undefined

    if (this.view.presentation) { this.update({ presentation: undefined }) }
  }

  private heardReply(playedSamples: number) {
    if (!this.pendingReply || !this.view.capturing || this.view.muted) { return }
    const { origin, assistantRowId } = this.pendingReply
    this.pendingReply = undefined
    const scope = this.scope
    const generation = this.generation
    const audibleAt = performance.now()
    const expiresAt = audibleAt + 30_000
    const controller = new AbortController()
    this.replyScope = controller
    let claimed = false
    this.replyDeadline = setTimeout(() => this.retireReply(), expiresAt - audibleAt)
    this.update({ presentation: {
      id: crypto.randomUUID(), scope, origin, generation, assistantRowId,
      playedSamples, audibleAt, expiresAt, signal: controller.signal,
      interrupt: () => {
        // A late Stop from an earlier step cannot cut a new utterance.
        if (!controller.signal.aborted && this.generation === generation && this.playing) { this.stopTurn() }
      },
      claim: () => {
        if (claimed || controller.signal.aborted || this.generation !== generation || performance.now() >= expiresAt ||
          !this.view.capturing || this.socket?.readyState !== 1) { return false }

        claimed = true

        return true
      }
    } })
  }

  private presentation(state: 'playing' | 'drained' | 'interrupted', progress: Playback) {
    const { queuedSamples, playedSamples, deviceClock, audible } = progress

    if (this.send('presentation', { generation: this.generation, queuedSamples, playedSamples, deviceClock, audible, state })) {
      if (state !== 'interrupted' && deviceClock && audible && playedSamples > 0) { this.heardReply(playedSamples) }

      return true
    }

    this.disconnect('offline')

    return false
  }

  private progress(generation: number, previous?: Playback, lastAdvance = performance.now()) {
    if (!this.device || !this.playing || this.closed || generation !== this.generation) { return }
    let snapshot: Playback

    try {
      snapshot = this.device.progress()
    } catch {
      return this.disconnect('playback')
    }

    const now = performance.now()

    if (playbackAdvancing(snapshot, previous)) {
      lastAdvance = now
    } else if (now - lastAdvance >= AUDIO_STALL_MS) {
      return this.disconnect('playback')
    }

    const changed = !previous || snapshot.queuedSamples !== previous.queuedSamples ||
      snapshot.playedSamples !== previous.playedSamples

    if (changed && !this.presentation('playing', snapshot)) { return }

    if (!this.view.playbackConfirmed && snapshot.deviceClock && snapshot.audible && snapshot.playedSamples > 0) {
      this.update({ playbackConfirmed: true })
    }

    // The first block may start with quiet PCM. Keep the fast poll through
    // its first voiced window, then resume at most once per native block.
    const startup = !snapshot.audible && snapshot.playedSamples < (this.patchSamples ?? 0)
    this.progressTimer = setTimeout(() => this.progress(generation, snapshot, lastAdvance), startup ? 40 : 160)
  }

  private markProgress(msg: Record<string, unknown>) {
    const { origin, generation } = msg

    if (!this.device || !Number.isSafeInteger(origin) || Number(origin) < 0 ||
        !Number.isSafeInteger(generation) || Number(generation) <= 0 || Number(generation) > this.generation) {
      throw new Error('Invalid progress')
    }

    const correction = this.device.timing.markProgress(Number(origin), Number(generation))

    // Within this capture only, update the matching direct [native-voice-timing]
    // row by (origin, generation). This is a correction, never an extra reply.
    if (correction) { window.hermesDesktop?.logLine?.('[native-voice-progress] ' + JSON.stringify(correction)) }
  }

  private finishReply(msg: Record<string, unknown>) {
    if (!this.playing || msg.generation !== this.generation) { return }
    try {
      // A short reply can schedule its first held buffer only at drain.
      this.device?.drain(snapshot => {
        if (this.closed || !this.playing || msg.generation !== this.generation) { return }
        this.playing = false
        clearTimeout(this.progressTimer)

        if (this.presentation('drained', snapshot) && this.send('drained', { generation: this.generation })) {
          this.listening()
        }
      })
    } catch {
      this.disconnect('playback')
    }
  }

  private yieldReply(msg: Record<string, unknown>) {
    if (msg.generation !== this.generation) { return }
    const playing = this.playing
    this.cut(msg.reason === 'model_yield' || msg.reason === 'user_talk_over')

    if (this.closed) { return }

    // The user may already have stopped this generation locally.
    this.clearControls()

    if (msg.taskInChat === true) { this.update({ notice: 'taskInChat' }) }

    if (playing) { this.listening() }
  }

  private requestReview(msg: Record<string, unknown>, action: 'stop' | 'steer') {
    if (!Number.isSafeInteger(msg.origin) || typeof msg.text !== 'string' || !msg.text) {
      throw new Error('Invalid review')
    }

    this.update({
      phase: 'listening', notice: undefined, controlHint: undefined,
      review: { action, text: msg.text, origin: Number(msg.origin) }
    })
  }

  private endingMessage(msg: Record<string, unknown>) {
    if (msg.type === 'voice.ended' && msg.reason === 'user') {
      const state = msg.transcriptionState

      if (state === 'queued') {
        this.finishEnd()
      } else {
        this.finishEnd(state === 'busy' || state === 'disabled' || state === 'unavailable' || state === 'failed'
          ? state : 'cancelled')
      }
    }
  }

  private message(msg: Record<string, unknown>) {
    if (this.ending) { return this.endingMessage(msg) }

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

        if (msg.onset) {
          this.retireReply()
          this.latestInput = undefined
          this.clearControls()
        }

        if (msg.end) { this.latestInput = Number(msg.frame) }

        break

      case 'voice.reply':
        this.beginReply(msg)

        break

      case 'voice.progress':
        this.markProgress(msg)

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

      default:
        this.handleNotice(msg)
    }
  }

  private clearControls() {
    if (this.view.review || this.view.controlHint) { this.update({ controlHint: undefined, review: undefined }) }
  }

  private handleNotice({ type, frame }: Record<string, unknown>) {
    if (type === 'voice.controlClosed') { return this.clearControls() }

    if (type === 'voice.controlHint' || type === 'voice.cancelReview') {
      if (typeof frame !== 'number' || !Number.isSafeInteger(frame) || frame < 0) {
        throw new Error('Invalid control frame')
      }

      if (this.view.review) { return }

      if (type === 'voice.controlHint') {
        this.update({ controlHint: { frame } })
      } else if (!this.playing && this.view.controlHint?.requested && this.view.controlHint.frame === frame) {
        this.update({ phase: 'listening', notice: undefined, review: { action: 'stop', frame } })
      }

      return
    }

    const notices = new Map<unknown, NativeView['notice']>([
      ['voice.unclear', 'unclear'],
      ['voice.inChat', 'inChat'],
      ['voice.delegateSubmitted', 'delegateSubmitted'],
      ['voice.delegateRejected', 'delegateRejected'],
      ['voice.delegateBusy', 'delegateBusy'],
      ['voice.steerQueued', 'steerQueued'],
      ['voice.steerUnavailable', 'steerUnavailable']
    ])

    const notice = notices.get(type)

    if (!notice) { throw new Error('Invalid voice event') }

    if (notice === 'inChat' || notice === 'steerUnavailable') {
      this.update({ phase: 'listening', controlHint: undefined, review: undefined, notice })
    } else if (notice === 'unclear') {
      this.update({ phase: 'listening', review: undefined, notice })
    } else {
      this.update({ notice })
    }
  }

  private listening() {
    const { notice } = this.view
    const keep = notice === 'inChat' || notice === 'steerUnavailable' || notice === 'taskInChat'
    this.update({ phase: 'listening', playbackConfirmed: false, review: undefined, notice: keep ? notice : undefined })
  }

  private async open() {
    const audio = this.options.audio()
    const started = performance.now()
    this.device = audio

    try {
      await this.options.beforeMicOpen()

      if (this.closed || this.ending) { return }
      await audio.open(pcm => this.capture(pcm), reason => this.disconnect(reason ?? 'microphone'))

      if (this.closed || this.ending) { return audio.close() }

      window.hermesDesktop?.logLine?.('[native-voice-start] capture-open durationMs=' + Math.round(performance.now() - started))
      this.trackCapture()
      this.update({ phase: 'listening', capturing: true })
    } catch {
      this.disconnect('microphone')
    }
  }

  private trackCapture() {
    clearTimeout(this.captureTimer)
    this.captureTimer = setTimeout(() => this.disconnect('overload'), AUDIO_STALL_MS)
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
        this.trackCapture()
        this.meter.set({ level, elapsedSeconds: Math.floor(++this.count * .08) })
      }
    } catch {
      this.disconnect('microphone')
    }
  }

  private output(buffer: ArrayBuffer) {
    if (!this.playing || !this.view.capturing || !this.device) { return }
    const samples = decodeVoicePacket(buffer, this.generation, this.next++)

    if (this.patchSamples !== undefined && this.patchSamples !== samples.length) {
      throw new Error('Native voice rate changed during playback')
    }

    this.patchSamples = samples.length

    try {
      if (this.device.play(samples) === 'overload') { return this.disconnect('overload') }
    } catch {
      return this.disconnect('playback')
    }

    if (this.next === 1) { this.progress(this.generation) }
  }

  toggleMute() {
    if (!this.view.capturing) { return }
    this.retireReply()
    this.latestInput = undefined
    const muted = !this.view.muted
    this.frames.mute()
    this.device?.mute(muted)
    this.meter.set({ ...this.meter.get(), level: 0 })
    this.update({ muted })
  }

  reviewCancel(hint: NativeView['controlHint']) {
    // The first click requests a scoped review only. It never stops audio.
    if (!hint || hint !== this.view.controlHint || hint.requested || this.view.review) { return }

    if (this.send('reviewCancel', { frame: hint.frame })) {
      this.update({ controlHint: { ...hint, requested: true } })
    }
  }

  review(accept: boolean, proposal: NativeView['review']) {
    // A click can outlive the rendered proposal, even across a new socket
    // whose frame numbers start over. Bind it to that exact review object.
    if (!proposal || proposal !== this.view.review) { return }
    const action = proposal.action === 'steer' ? 'steer' : 'confirm'
    const key = proposal.frame === undefined ? { origin: proposal.origin } : { frame: proposal.frame }
    this.send(accept ? action : 'reject', key)
    this.clearControls()
  }

  private cut(interrupted = false) {
    this.retireReply()
    this.latestInput = undefined

    if (!this.playing || !this.device) { return }
    this.playing = false
    clearTimeout(this.progressTimer)
    this.update({ playbackConfirmed: false })
    this.presentation('interrupted', this.device.stop(interrupted))
  }

  stopTurn() {
    if (!this.view.active) { return }
    this.cut()
    this.clearControls()

    if (this.send('abort')) { this.listening() }
  }

  private disconnect(reason: NativeReason) {
    if (this.closed) { return }

    if (this.ending) { return this.finishEnd('cancelled') }

    this.shutdown()
    this.view = inactive(reason)
    this.options.changed(this.view)
    this.options.disconnected?.(reason)
  }

  /** Stop the device now. The socket only acknowledges acceptance into session history. */
  end(): boolean {
    if (this.closed || this.ending || !this.view.active) { return false }
    this.cut()

    if (!this.send('end')) { return false }
    this.ending = true
    clearTimeout(this.captureTimer)
    this.device?.close()
    this.device = undefined
    this.update({ active: false, capturing: false, phase: 'idle', transcriptionState: 'pending' })
    this.heartbeat()

    return true
  }

  private finishEnd(state?: NativeView['transcriptionState']) {
    if (this.closed) { return }
    this.shutdown()
    this.options.finalized?.(state)
  }

  close() {
    if (this.closed) { return }

    if (this.ending) { return this.finishEnd('cancelled') }

    this.cut()
    this.shutdown()
  }

  private shutdown() {
    if (this.closed) { return }
    this.closed = true
    this.retireReply()
    this.playing = false
    clearTimeout(this.progressTimer)
    clearTimeout(this.watchdog)
    clearTimeout(this.captureTimer)
    this.device?.close()
    this.socket?.close()
  }
}

import { playbackLead } from './native-duplex-contract'
import inputModule from './native-duplex-input.ts?worker&url'
import { NativeTiming } from './native-duplex-timing'

export interface Playback {
  queuedSamples: number
  playedSamples: number
  deviceClock: boolean
  audible: boolean
}

/** One explicitly opened microphone. Neither the meter nor the listener creates another capture. */
export interface DuplexAudio {
  readonly timing: NativeTiming
  open(frame: (pcm: Float32Array) => void, lost: (reason?: 'microphone' | 'overload') => void): Promise<void>
  mute(value: boolean): void
  play(pcm: Float32Array): 'overload' | void
  progress(): Playback
  drain(done: (snapshot: Playback) => void): void
  stop(interrupted?: boolean): Playback
  close(): void
}

export class DesktopAudio implements DuplexAudio {
  readonly timing = new NativeTiming()
  private mic?: MediaStream
  private input?: AudioContext
  private output?: AudioContext
  private source?: MediaStreamAudioSourceNode
  private tap?: AudioWorkletNode
  private cancelStart?: () => void
  private resumeAt = 0
  private frames = 0
  private maxLag = 0
  private discontinuities = 0
  private blocks = 0
  private cuts = 0
  private underruns = 0
  private readonly queued = new Set<AudioBufferSourceNode>()
  private done?: (snapshot: Playback) => void
  private tail?: ReturnType<typeof setTimeout>
  private queuedSamples = 0
  private playedSamples = 0
  private completedSamples = 0
  private completedAt = 0
  private readonly spans: { start: number; end: number }[] = []
  private next = 0
  private initial?: { blocks: Float32Array[]; lead: number }
  private leadSamples = 0
  private closed = false

  async open(frame: (pcm: Float32Array) => void, lost: (reason?: 'microphone' | 'overload') => void) {
    if (this.closed || this.input) { throw new Error('Microphone already used') }
    const access = await window.hermesDesktop?.requestMicrophoneAccess?.()

    if (access === false || this.closed || this.input) { throw new Error('Microphone unavailable') }

    const input = new AudioContext({ sampleRate: 16000, latencyHint: 'interactive' })
    this.input = input
    const output = new AudioContext({ sampleRate: 48000, latencyHint: 'interactive' })
    this.output = output

    if (input.sampleRate !== 16000 || output.sampleRate !== 48000) {
      throw new Error('Unsupported PCM rate')
    }

    // Installing the worklet mid-render can skip its first audio quantum.
    await input.suspend()

    if (this.closed) { return }
    await input.audioWorklet.addModule(inputModule)

    if (this.closed) { return }

    const mic = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true }
    })

    if (this.closed || mic.getAudioTracks().length !== 1) {
      for (const track of mic.getTracks()) { track.stop() }
      throw new Error('Inactive or ambiguous microphone')
    }

    this.mic = mic
    const track = mic.getAudioTracks()[0]
    track.onended = track.onmute = () => lost('microphone')
    this.source = input.createMediaStreamSource(mic)

    const tap = new AudioWorkletNode(input, 'hermes-native-input', {
      numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1, channelCountMode: 'explicit', outputChannelCount: [1]
    })

    this.tap = tap
    await this.startClock(input, output, tap)

    if (this.closed) { return }

    if (input.state !== 'running' || output.state !== 'running') { throw new Error('Inactive audio clock') }

    this.listen(tap, input, mic, frame, lost)
    this.source.connect(tap)

    input.onstatechange = output.onstatechange = () => {
      if (!this.closed && (input.state !== 'running' || output.state !== 'running')) { lost() }
    }
  }

  private async startClock(input: AudioContext, output: AudioContext, tap: AudioWorkletNode) {
    // Pull the silent output first. A resumed context alone does not mean
    // that the rendering thread has advanced. No microphone PCM enters yet.
    let timer: ReturnType<typeof setTimeout> | undefined

    const ready = new Promise<void>((resolve, reject) => {
      const fail = () => reject(new Error('Input clock unavailable'))
      this.cancelStart = resolve
      tap.onprocessorerror = tap.port.onmessageerror = fail
      tap.port.onmessage = event => event.data === 'ready' ? resolve() : fail()
      timer = setTimeout(fail, 2000)
    })

    try {
      tap.connect(input.destination)
      await Promise.all([ready, input.resume(), output.resume()])
    } finally {
      clearTimeout(timer)
      this.cancelStart = undefined
    }
  }

  private listen(
    tap: AudioWorkletNode, input: AudioContext, mic: MediaStream,
    frame: (pcm: Float32Array) => void, lost: (reason?: 'microphone' | 'overload') => void
  ) {
    let next: number | undefined
    let failed = false

    const stop = (reason: 'microphone' | 'overload' = 'microphone') => {
      if (failed || this.closed) { return }
      failed = true
      lost(reason)
    }

    tap.onprocessorerror = () => stop()
    tap.port.onmessageerror = () => stop()

    tap.port.onmessage = event => {
      if (this.closed || failed) { return }
      const { position, samples } = event.data ?? {}

      if (!Number.isSafeInteger(position) || position < 0 || (next !== undefined && position !== next) ||
          !(samples instanceof Float32Array) || samples.length !== 1280) {
        this.discontinuities++
        stop()

        return
      }

      const end: number = position + samples.length
      next = end
      const lag = Math.max(0, input.currentTime - end / 16000)
      this.maxLag = Math.max(lag, this.maxLag)

      if (lag > .32) {
        stop('overload')

        return
      }

      // Drop speech queued before a mute/unmute boundary. The renderer
      // independently zeros the outgoing PCM and its meter while muted.
      if (!mic.getAudioTracks()[0].enabled || position < this.resumeAt) { samples.fill(0) }
      this.frames++

      try {
        this.timing.capture(samples, performance.now() - lag * 1000)
      } catch {
        stop('overload')

        return
      }

      frame(samples)
    }
  }

  mute(value: boolean) {
    if (!value && this.input) { this.resumeAt = Math.ceil(this.input.currentTime * 16000) }

    for (const track of this.mic?.getAudioTracks() ?? []) { track.enabled = !value }
  }

  play(pcm: Float32Array): 'overload' | void {
    const ctx = this.output

    if (!ctx || this.closed) { throw new Error('Playback unavailable') }

    if (this.next - ctx.currentTime > .64) { return 'overload' }
    this.blocks++
    this.queuedSamples += pcm.length
    const initial = this.initial

    if (initial) {
      initial.blocks.push(pcm)

      if (pcm.length === 6400 && initial.blocks.length < 3) { return }
      this.initial = undefined
      this.schedule(ctx, initial.blocks, initial.lead)

      return
    }

    // At 1.2× retain three blocks (400 ms before trimming) through the
    // first listener and prompt transitions. A short reply drains early.
    const lead = this.next === 0 ? playbackLead(pcm) : 0

    if (lead || (this.next === 0 && pcm.length === 6400)) {
      this.initial = { blocks: [pcm], lead }

      return
    }

    this.schedule(ctx, [pcm], 0)
  }

  private schedule(ctx: AudioContext, blocks: Float32Array[], lead: number) {
    const length = blocks.reduce((total, block) => total + block.length, 0)
    const buffer = ctx.createBuffer(1, length, 48000)
    const channel = buffer.getChannelData(0)
    let index = 0

    for (const block of blocks) {
      channel.set(block, index)
      index += block.length
    }

    const source = ctx.createBufferSource()
    source.buffer = buffer
    source.connect(ctx.destination)

    source.onended = () => {
      source.disconnect()

      if (this.queued.delete(source)) { this.settle() }
    }

    this.leadSamples += lead

    if (this.next && this.next < ctx.currentTime) { this.underruns++ }
    this.next = Math.max(ctx.currentTime, this.next)
    const offset = lead / 48000
    const { at, device } = this.presentation(ctx, this.next)

    try {
      source.start(this.next, offset)
    } catch (error) {
      // A rejected source cannot be stopped. Keep it out of the close path
      // so an output failure never blocks microphone release.
      source.onended = null
      source.disconnect()
      throw error
    }

    this.queued.add(source)
    // Count only scheduled PCM. Silence trimmed at startup and gaps between
    // buffers have no samples in this timeline.
    const start = Math.round(this.next * 48000)
    const end = start + channel.length - lead
    const last = this.spans.at(-1)

    if (last && last.end === start) { last.end = end }
    else { this.spans.push({ start, end }) }

    this.timing.audio(channel.subarray(lead), at, device)
    this.next += buffer.duration - offset
  }

  private presentation(ctx: AudioContext, time: number) {
    const stamp = ctx.getOutputTimestamp?.()
    const now = performance.now()

    if (stamp && typeof stamp.contextTime === 'number' && typeof stamp.performanceTime === 'number' &&
        stamp.contextTime > 0 && stamp.contextTime <= ctx.currentTime && stamp.performanceTime > 0 &&
        stamp.performanceTime <= now && now - stamp.performanceTime < 250) {
      return { at: stamp.performanceTime + (time - stamp.contextTime) * 1000, device: true, position: stamp.contextTime }
    }

    const delay = (ctx.baseLatency || 0) + (ctx.outputLatency || 0)
    const position = ctx.currentTime - delay

    return { at: now + (time - position) * 1000, device: false, position }
  }

  private sample(position: number, device: boolean): Playback {
    const cursor = Math.floor(position * 48000 + 1e-6)

    while (this.spans.length && cursor >= this.spans[0].end) {
      const span = this.spans.shift()!
      this.completedSamples += span.end - span.start
      this.completedAt = span.end
    }

    const span = this.spans[0]
    const observed = this.completedSamples + (span ? Math.max(0, cursor - span.start) : 0)
    this.playedSamples = Math.max(this.playedSamples, observed)

    return {
      queuedSamples: this.queuedSamples, playedSamples: this.playedSamples,
      audible: this.timing.audible(this.playedSamples),
      deviceClock: device && cursor >= this.completedAt && observed === this.playedSamples
    }
  }

  progress(): Playback {
    const ctx = this.output

    if (!ctx) { return { queuedSamples: 0, playedSamples: 0, deviceClock: false, audible: false } }
    const { device, position } = this.presentation(ctx, ctx.currentTime)

    return this.sample(position, device)
  }

  private report(interrupted: boolean) {
    const ctx = this.output
    const point = ctx && this.presentation(ctx, ctx.currentTime)
    const snapshot = this.sample(point?.position ?? 0, point?.device ?? false)
    const timing = this.timing.finish(point?.at ?? performance.now(), snapshot.deviceClock, interrupted, snapshot.playedSamples)

    if (timing) { window.hermesDesktop?.logLine?.('[native-voice-timing] ' + JSON.stringify(timing)) }
    this.queuedSamples = this.playedSamples = this.completedSamples = 0
    this.spans.length = this.completedAt = 0
    this.next = 0

    return snapshot
  }

  private settle(deadline = performance.now() + 250) {
    if (this.queued.size || !this.done) { return }
    this.progress()

    // onended marks graph completion. Give the output clock a bounded
    // chance to catch up, without manufacturing samples on a stalled clock.
    if (this.spans.length && performance.now() < deadline) {
      this.tail = setTimeout(() => this.settle(deadline), 16)

      return
    }

    const callback = this.done
    this.done = undefined
    callback(this.report(false))
  }

  drain(done: (snapshot: Playback) => void) {
    if (this.done) { return }
    const initial = this.initial
    this.initial = undefined

    if (this.output && initial && !this.closed) { this.schedule(this.output, initial.blocks, initial.lead) }
    this.done = done
    this.settle()
  }

  stop(interrupted = false) {
    if (this.queued.size) { this.cuts++ }
    this.initial = undefined
    this.done = undefined
    clearTimeout(this.tail)

    for (const source of this.queued) {
      source.onended = null
      source.stop()
      source.disconnect()
    }

    this.queued.clear()

    return this.report(interrupted)
  }

  close() {
    if (this.closed) { return }
    this.closed = true
    this.cancelStart?.()
    this.stop()

    if (this.tap) {
      this.tap.onprocessorerror = null
      this.tap.port.onmessage = this.tap.port.onmessageerror = null
      this.tap.port.close()
      this.tap.disconnect()
    }

    this.source?.disconnect()

    for (const track of this.mic?.getTracks() ?? []) {
      track.onended = track.onmute = null
      track.stop()
    }

    for (const ctx of [this.input, this.output]) {
      if (ctx) {
        ctx.onstatechange = null
        void ctx.close().catch(() => undefined)
      }
    }

    if (this.tap) {
      // One local aggregate per explicit capture, without PCM, speech, device or chat identifiers.
      const { frames, blocks, cuts, underruns, discontinuities } = this

      const stats = {
        ...this.timing.summary(), frames, blocks, cuts, underruns, discontinuities, leadSamples: this.leadSamples,
        maxDeliveryMs: Math.ceil(this.maxLag * 1000)
      }

      window.hermesDesktop?.logLine?.('[native-voice] ' + JSON.stringify(stats))
    }
  }
}

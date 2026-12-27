/** Capture and rendering use one monotonic clock. Keep durations and counts only. */
export interface Heard {
  frame: number
  onset: boolean
  echo: boolean
  end: boolean
  processingUs: number
  synthesisUs: number
  first: boolean
}

interface Signal {
  first: number
  last: number
}

function signal(pcm: Float32Array, rate: number, startMs: number): Signal | undefined {
  const width = rate / 100
  let result: Signal | undefined

  for (let i = 0; i + width <= pcm.length; i += width) {
    let energy = 0

    for (let j = i; j < i + width; j++) { energy += pcm[j] * pcm[j] }

    if (energy <= .01 ** 2 * width) { continue }

    const at = startMs + i * 1000 / rate
    result ??= { first: at, last: at }
    result.last = at + 10
  }

  return result
}

class Durations {
  private readonly bins = new Map<number, number>()
  count = 0

  push(ms: number) {
    // Round upwards at 0.1 ms resolution. Bound storage on arbitrarily long calls.
    const key = ms > 30000 ? Infinity : Math.ceil(ms * 10)
    this.bins.set(key, (this.bins.get(key) ?? 0) + 1)
    this.count++
  }

  levels() {
    if (!this.count) { return null }
    const ordered = [...this.bins].sort(([a], [b]) => a - b)

    function at(rank: number) {
      for (const [value, count] of ordered) {
        if (rank < count) { return value }
        rank -= count
      }

      return Infinity
    }

    return [.5, .95, .99].map(q => {
      const p = (this.count - 1) * q
      const left = at(Math.floor(p))
      const right = at(Math.ceil(p))

      return Number.isFinite(right) ? Math.ceil(left + (right - left) * (p - Math.floor(p))) / 10 : null
    })
  }
}

interface Reply {
  resultMs: number
  input?: Signal
  audibleMs?: number
  deviceClock?: boolean
}

export class NativeTiming {
  private readonly queue = new Durations()
  private readonly hot = new Durations()
  private readonly pending: { end: number; voice?: Signal }[] = []
  private readonly context: (Signal | undefined)[] = []
  private speaking = false
  private spoken?: Signal
  private completed?: Signal
  private reply?: Reply
  private echoFrames = 0
  private signalFrames = 0
  private totalBlocks = 0

  capture(samples: Float32Array, end: number) {
    if (this.pending.length >= 64) { throw new Error('Unacknowledged input') }
    const voice = signal(samples, 16000, end - 80)

    if (voice) { this.signalFrames++ }
    this.pending.push({ end, voice })
  }

  heard(tick: Heard, now: number) {
    if (tick.frame !== this.queue.count || !this.pending.length ||
        !Number.isSafeInteger(tick.processingUs) || tick.processingUs < 0 ||
        !Number.isSafeInteger(tick.synthesisUs) || tick.synthesisUs < 0 ||
        [tick.first, tick.echo, tick.onset, tick.end].some(value => typeof value !== 'boolean')) {
      throw new Error('Invalid microphone receipt')
    }

    const input = this.pending.shift()!
    // Upper bound includes both loopback hops and local scheduling, without
    // subtracting an assumed device delay or comparing two clock origins.
    this.queue.push(Math.max(0, now - input.end - tick.processingUs / 1000))

    if (tick.synthesisUs) {
      this.totalBlocks++

      if (!tick.first) { this.hot.push(tick.synthesisUs / 1000) }
    }

    if (tick.echo) { this.echoFrames++ }

    if (tick.onset) {
      this.speaking = true
      this.completed = undefined
      // The detector may confirm after the first non-silent samples.
      // Include the same five pre-roll frames as the acoustic owner.
      this.spoken = this.context.find(value => value !== undefined)
      this.context.length = 0
    } else if (tick.echo) {
      // An isolated copy of playback separates earlier energy from
      // the next near-end voice, even when both fit in the pre-roll.
      this.context.length = 0
    } else if (!this.speaking) {
      this.context.push(input.voice)

      if (this.context.length > 5) { this.context.shift() }
    }

    if (this.speaking && !tick.echo && input.voice) {
      this.spoken ??= input.voice
      this.spoken.last = input.voice.last
    }

    if (tick.end) {
      this.speaking = false
      this.completed = this.spoken
      this.spoken = undefined
    }
  }

  answer(resultMs: number) {
    this.speaking = false
    this.reply = { resultMs, input: this.completed }
    this.completed = undefined
    this.spoken = undefined
  }

  audio(pcm: Float32Array, scheduledMs: number, deviceClock: boolean) {
    const reply = this.reply

    if (!reply || reply.audibleMs !== undefined) { return }
    const voice = signal(pcm, 48000, scheduledMs)

    if (voice) {
      reply.audibleMs = voice.first
      reply.deviceClock = deviceClock
    }
  }

  finish(stopMs: number, deviceClock: boolean, interrupted: boolean) {
    const reply = this.reply
    this.reply = undefined

    if (!reply) { return }
    const { audibleMs, input, resultMs } = reply

    const elapsed = (start?: number) => (
      start === undefined || audibleMs === undefined ? null : Math.round(audibleMs - start)
    )

    return {
      deviceClock: Boolean(reply.deviceClock && deviceClock),
      inputMs: input ? Math.round(input.last - input.first) : null,
      fromStartMs: elapsed(input?.first), fromEndMs: elapsed(input?.last), fromResultMs: elapsed(resultMs),
      cutMs: interrupted && this.spoken && audibleMs !== undefined ? Math.round(stopMs - this.spoken.first) : null
    }
  }

  summary() {
    return {
      heard: this.queue.count, outstanding: this.pending.length, signalFrames: this.signalFrames,
      echoFrames: this.echoFrames, totalBlocks: this.totalBlocks,
      queueUpperMs: this.queue.levels(), hot: this.hot.count, hotMs: this.hot.levels()
    }
  }
}

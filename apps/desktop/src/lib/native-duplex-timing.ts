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

export interface ReplyStamp {
  generation: number
  origin: number
  replyKind: 'direct' | 'progress' | 'result' | 'unavailable'
  preparationUs: number
}

interface CompletedInput {
  signal?: Signal
  replied: boolean
  audible: boolean
}

interface Reply extends ReplyStamp {
  receivedMs: number
  match?: CompletedInput
  scheduledSamples: number
  voicedThrough?: number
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
  // A spoken acknowledgement and its later result can straddle another
  // input. Never borrow a newer turn's clock when the original is missing.
  private readonly completed = new Map<number, CompletedInput>()
  private delegatedOrigin?: number
  private delegationGeneration = 0
  private readonly direct = new Map<number, number>()
  private completedInputs = 0
  private repliedInputs = 0
  private audibleInputs = 0
  private unmatchedReplies = 0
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

    if (tick.end) { this.completeInput(tick.frame) }
  }

  private completeInput(frame: number) {
    this.speaking = false
    this.completedInputs++
    this.completed.set(frame, { signal: this.spoken, replied: false, audible: false })
    this.spoken = undefined

    // Retain a pending task's acoustic origin across intervening sounds.
    if (this.completed.size > 16) {
      const frames = this.completed.keys()
      const oldest = frames.next().value!
      this.completed.delete(oldest === this.delegatedOrigin ? frames.next().value! : oldest)
    }
  }

  answer(receivedMs: number, stamp: ReplyStamp) {
    const match = this.completed.get(stamp.origin)

    if (!match) { this.unmatchedReplies++ }
    else if (!match.replied) {
      match.replied = true
      this.repliedInputs++
    }

    // The socket enforces consecutive generations. Keep only the last 16
    // candidates for a tool proposal that arrives after speech started.
    this.direct.delete(stamp.generation - 16)

    if (stamp.replyKind === 'direct') { this.direct.set(stamp.generation, stamp.origin) }
    else { this.delegationGeneration = stamp.generation }

    if (stamp.replyKind === 'progress') { this.delegatedOrigin = stamp.origin }
    else if (stamp.origin === this.delegatedOrigin) { this.delegatedOrigin = undefined }

    this.reply = { ...stamp, receivedMs, scheduledSamples: 0, match }
  }

  markProgress(origin: number, generation: number) {
    if (this.direct.get(generation) !== origin) { return }
    this.direct.delete(generation)

    // A late correction can relabel a settled timing, never replace a
    // newer delegation's input clock or reopen a completed task.
    if (generation > this.delegationGeneration) {
      this.delegationGeneration = generation
      this.delegatedOrigin = origin
    }

    if (this.reply?.generation === generation) {
      this.reply.replyKind = 'progress'

      return
    }

    return { origin, generation, replyKind: 'progress' as const }
  }

  audio(pcm: Float32Array, scheduledMs: number, deviceClock: boolean) {
    const reply = this.reply

    if (!reply || reply.audibleMs !== undefined) { return }
    const voice = signal(pcm, 48000, scheduledMs)

    if (voice) {
      reply.audibleMs = voice.first
      // Energy is measured in 10 ms windows. Require that first full window
      // to have played, excluding the lead trimmed by the audio renderer.
      reply.voicedThrough = reply.scheduledSamples + Math.round((voice.first - scheduledMs) * 48) + 480
      reply.deviceClock = deviceClock
    }

    reply.scheduledSamples += pcm.length
  }

  audible(playedSamples: number) {
    const through = this.reply?.voicedThrough

    return through !== undefined && playedSamples >= through
  }

  finish(stopMs: number, deviceClock: boolean, interrupted: boolean, playedSamples: number) {
    const reply = this.reply

    if (!reply) { return }
    const audibleMs = this.audible(playedSamples) ? reply.audibleMs : undefined
    this.reply = undefined
    const { match, origin, generation, replyKind, receivedMs, preparationUs } = reply
    const input = match?.signal

    if (match && !match.audible && audibleMs !== undefined) {
      match.audible = true
      this.audibleInputs++
    }

    const elapsed = (start?: number) => (
      start === undefined || audibleMs === undefined ? null : Math.round(audibleMs - start)
    )

    return {
      origin, generation, replyKind, interrupted, playedSamples, inputMatched: Boolean(match),
      deviceClock: Boolean(reply.deviceClock && deviceClock),
      inputMs: input ? Math.round(input.last - input.first) : null,
      fromStartMs: elapsed(input?.first), fromEndMs: elapsed(input?.last),
      // Local voice.reply arrival is observable. The Gateway supplies only
      // elapsed preparation time, so terminal latency excludes socket transit.
      fromResultMs: elapsed(receivedMs),
      fromTerminalEstimateMs: replyKind === 'result' ? elapsed(receivedMs - preparationUs / 1000) : null,
      cutMs: interrupted && this.spoken && audibleMs !== undefined ? Math.round(stopMs - this.spoken.first) : null
    }
  }

  summary() {
    return {
      heard: this.queue.count, outstanding: this.pending.length, signalFrames: this.signalFrames,
      echoFrames: this.echoFrames, totalBlocks: this.totalBlocks,
      // Acoustic coverage includes silent and unanswered turns. It does not
      // classify the content of a response or the intent of the input.
      completedInputs: this.completedInputs, repliedInputs: this.repliedInputs,
      audibleInputs: this.audibleInputs, unmatchedReplies: this.unmatchedReplies,
      queueUpperMs: this.queue.levels(), hot: this.hot.count, hotMs: this.hot.levels()
    }
  }
}

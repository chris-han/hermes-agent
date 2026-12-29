import { describe, expect, it } from 'vitest'

import { NativeTiming } from './native-duplex-timing'

const pulse = (frame: number, onset = false, end = false, echo = false) => ({
  frame, onset, end, echo, processingUs: 17000, synthesisUs: 0, first: false
})

describe('monotonic duplex timing', () => {
  it('uses the same frames and rejects any gap or replay in the heard clock', () => {
    const clock = new NativeTiming()
    const pcm = new Float32Array(1280)

    clock.capture(pcm, 90)
    expect(() => clock.heard(pulse(1), 100)).toThrow()
    clock.heard(pulse(0), 113)
    expect(() => clock.heard(pulse(0), 115)).toThrow()

    for (let i = 1; i < 100; i++) {
      const end = 90 + i * 80
      clock.capture(pcm, end)
      clock.heard({ ...pulse(i), synthesisUs: 60000 + i * 1000, first: i === 1 }, end + 17 + i)
    }

    expect(clock.summary()).toMatchObject({
      heard: 100, outstanding: 0, signalFrames: 0, queueUpperMs: [49.5, 94.1, 98.1],
      hotMs: [110.5, 154.2, 158.1], hot: 98, totalBlocks: 99
    })
  })

  it('matches real energy windows, reply and overlapping voice without leaking any audio', () => {
    const clock = new NativeTiming()
    const voice = new Float32Array(1280).fill(.125, 160, 480)
    const blank = new Float32Array(1280)

    for (let i = 0; i <= 13; i++) {
      clock.capture(i === 0 ? voice : blank, (i + 1) * 80)
      clock.heard(pulse(i, i === 0, i === 13), (i + 1) * 80 + 20)
    }

    clock.answer(1300, { generation: 1, origin: 13, replyKind: 'direct', preparationUs: 0 })
    clock.audio(new Float32Array(7680), 1500, true)
    clock.audio(new Float32Array(7680).fill(.15, 960), 1660, true)
    clock.capture(voice, 1800)
    clock.heard(pulse(14, false, false, true), 1820)
    clock.capture(voice, 1880)
    clock.heard(pulse(15, true), 1900)
    const result = clock.finish(2200, true, true, 15360)
    expect(result).toMatchObject({
      inputMs: 20, fromStartMs: 1670, fromEndMs: 1650, fromResultMs: 380, cutMs: 390, deviceClock: true
    })
    expect(clock.summary()).toMatchObject({ echoFrames: 1, signalFrames: 3 })
    expect(JSON.stringify([clock.summary(), result])).not.toContain('0.125')
    expect(clock.finish(2300, true, true, 0)).toBeUndefined()
  })

  it('keeps progress and the result on their input despite an intervening voice or echo', () => {
    const clock = new NativeTiming()
    const voice = new Float32Array(1280).fill(.2)
    const words = new Float32Array(7680).fill(.2)
    clock.capture(voice, 80)
    clock.heard(pulse(0, true, true), 100)
    clock.answer(130, { generation: 1, origin: 0, replyKind: 'progress', preparationUs: 0 })
    clock.audio(words, 180, true)
    expect(clock.finish(340, true, false, 7680)).toMatchObject({
      origin: 0, generation: 1, replyKind: 'progress', fromEndMs: 100, fromTerminalEstimateMs: null
    })

    clock.capture(voice, 370)
    clock.heard(pulse(1, false, false, true), 390)
    clock.capture(voice, 450)
    clock.heard(pulse(2, true, true), 470)
    clock.answer(600, { generation: 2, origin: 0, replyKind: 'result', preparationUs: 71000 })
    clock.audio(words, 650, false)
    expect(clock.finish(820, false, false, 7680)).toMatchObject({
      origin: 0, generation: 2, replyKind: 'result', fromEndMs: 570, fromResultMs: 50,
      fromTerminalEstimateMs: 121, deviceClock: false
    })
    clock.answer(850, { generation: 3, origin: 40, replyKind: 'unavailable', preparationUs: 0 })
    clock.audio(words, 900, true)
    expect(clock.finish(1100, true, false, 7680)).toMatchObject({ fromEndMs: null, fromTerminalEstimateMs: null })
  })

  it('links a late tool start only to its direct reply, including after drain', () => {
    const clock = new NativeTiming()
    const direct = { origin: 13, replyKind: 'direct' as const, preparationUs: 0 }
    clock.answer(100, { ...direct, generation: 1 })
    clock.audio(new Float32Array(7680).fill(.1), 120, true)
    expect(clock.markProgress(14, 1)).toBeUndefined()
    expect(clock.markProgress(13, 2)).toBeUndefined()
    expect(clock.finish(300, true, false, 7680)).toMatchObject({ replyKind: 'direct', fromResultMs: 20 })
    clock.answer(320, { ...direct, generation: 2, replyKind: 'result', preparationUs: 9000 })
    expect(clock.markProgress(13, 1)).toEqual({ origin: 13, generation: 1, replyKind: 'progress' })
    expect(clock.markProgress(13, 1)).toBeUndefined()
    expect(clock.markProgress(13, 2)).toBeUndefined()
    clock.audio(new Float32Array(7680).fill(.1), 350, true)
    expect(clock.finish(520, true, false, 7680)).toMatchObject({ replyKind: 'result', fromTerminalEstimateMs: 39 })
    expect(clock.markProgress(13, 2)).toBeUndefined()
  })

  it.each(['progress', 'during', 'after'])('retains the delegated origin when linked %s', phase => {
    const clock = new NativeTiming()
    const voice = new Float32Array(1280).fill(.1)
    clock.capture(voice, 80)
    clock.heard(pulse(0, true, true), 95)
    clock.answer(110, { generation: 1, origin: 0, replyKind: phase === 'progress' ? 'progress' : 'direct', preparationUs: 0 })
    clock.audio(voice, 115, true)

    if (phase === 'during') { expect(clock.markProgress(0, 1)).toBeUndefined() }

    expect(clock.finish(150, true, false, 1280)).toMatchObject({
      replyKind: phase === 'after' ? 'direct' : 'progress', fromEndMs: 35
    })

    if (phase === 'after') { expect(clock.markProgress(0, 1)?.replyKind).toBe('progress') }
    expect(clock.markProgress(0, 1)).toBeUndefined()

    for (let frame = 1; frame <= 20; frame++) {
      clock.capture(voice, (frame + 1) * 80)
      clock.heard(pulse(frame, true, true), (frame + 1) * 80 + 15)
    }

    clock.answer(1700, { generation: 2, origin: 0, replyKind: 'result', preparationUs: 10000 })
    clock.audio(voice, 1750, true)
    expect(clock.finish(1800, true, false, 1280)).toMatchObject({ inputMatched: true, fromEndMs: 1670 })
    expect(clock.summary()).toMatchObject({ completedInputs: 21, repliedInputs: 1, unmatchedReplies: 0 })
  })

  it('keeps a newer task pinned when a prior timing is corrected', () => {
    const clock = new NativeTiming()
    const voice = new Float32Array(1280).fill(.1)

    for (let frame = 0; frame <= 20; frame++) {
      const end = (frame + 1) * 80
      clock.capture(voice, end)
      clock.heard(pulse(frame, true, true), end + 5)

      if (frame <= 1) {
        clock.answer(end + 10, { generation: frame + 1, origin: frame, replyKind: frame ? 'progress' : 'direct', preparationUs: 0 })
        clock.finish(end + 20, false, false, 0)
      }

      if (frame === 2) { expect(clock.markProgress(0, 1)?.replyKind).toBe('progress') }
    }

    clock.answer(1700, { generation: 3, origin: 1, replyKind: 'result', preparationUs: 4000 })
    clock.audio(voice, 1750, true)
    expect(clock.finish(1800, true, false, 1280)).toMatchObject({ inputMatched: true, fromEndMs: 1590 })
  })

  it('keeps missing or silent replies visible in the acoustic input denominator', () => {
    const clock = new NativeTiming()
    const quiet = new Float32Array(1280)
    const voice = new Float32Array(1280).fill(.1)

    for (let frame = 0; frame < 3; frame++) {
      clock.capture(frame ? voice : quiet, (frame + 1) * 80)
      clock.heard(pulse(frame, true, true), (frame + 1) * 80 + 10)
    }

    clock.answer(275, { generation: 1, origin: 0, replyKind: 'direct', preparationUs: 0 })
    expect(clock.finish(280, false, true, 0)).toMatchObject({ inputMs: null, fromEndMs: null })
    clock.answer(300, { generation: 2, origin: 1, replyKind: 'progress', preparationUs: 0 })
    clock.audio(voice, 310, true)
    clock.finish(340, true, false, 1280)
    clock.answer(400, { generation: 3, origin: 1, replyKind: 'result', preparationUs: 2000 })
    clock.audio(voice, 410, true)
    clock.finish(440, true, false, 1280)
    clock.answer(450, { generation: 4, origin: 99, replyKind: 'unavailable', preparationUs: 0 })
    clock.finish(460, false, false, 0)
    expect(clock.summary()).toMatchObject({ completedInputs: 3, repliedInputs: 2, audibleInputs: 1, unmatchedReplies: 1 })
  })

  it('does not label scheduled words audible if only the previous silence played', () => {
    const clock = new NativeTiming()
    clock.answer(1, { generation: 1, origin: 0, replyKind: 'direct', preparationUs: 0 })
    clock.audio(new Float32Array(7680).fill(.1, 4800), 50, true)
    expect(clock.finish(200, true, true, 4800)).toMatchObject({ fromResultMs: null, cutMs: null })
  })

  it('counts pre-onset energy in the five captured context frames and excludes echo', () => {
    const clock = new NativeTiming()
    const blank = new Float32Array(1280)
    const voice = blank.slice().fill(.125, 960)

    clock.answer(1, { generation: 1, origin: 0, replyKind: 'direct', preparationUs: 0 })
    clock.audio(new Float32Array(7680).fill(.15), 100, true)

    for (let i = 0; i <= 7; i++) {
      clock.capture([1, 2, 4, 7].includes(i) ? voice : blank, (i + 1) * 80)
      clock.heard(pulse(i, i === 7, false, i === 3), (i + 1) * 80 + 20)
    }

    expect(clock.finish(762, true, true, 7680)?.cutMs).toBe(382)
  })

  it('distinguishes an estimate or a cancelled silent prefix from actual speech', () => {
    const clock = new NativeTiming()

    clock.answer(20, { generation: 1, origin: 0, replyKind: 'direct', preparationUs: 0 })
    clock.audio(new Float32Array(7680), 30, false)
    expect(clock.finish(50, false, true, 0)).toMatchObject({ deviceClock: false, fromResultMs: null, cutMs: null })
    expect(clock.summary().hotMs).toBeNull()
  })
})

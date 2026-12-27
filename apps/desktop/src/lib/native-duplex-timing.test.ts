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

    clock.answer(1300)
    clock.audio(new Float32Array(7680), 1500, true)
    clock.audio(new Float32Array(7680).fill(.15, 960), 1660, true)
    clock.capture(voice, 1800)
    clock.heard(pulse(14, false, false, true), 1820)
    clock.capture(voice, 1880)
    clock.heard(pulse(15, true), 1900)
    const result = clock.finish(2200, true, true)
    expect(result).toMatchObject({
      inputMs: 20, fromStartMs: 1670, fromEndMs: 1650, fromResultMs: 380, cutMs: 390, deviceClock: true
    })
    expect(clock.summary()).toMatchObject({ echoFrames: 1, signalFrames: 3 })
    expect(JSON.stringify([clock.summary(), result])).not.toContain('0.125')
    expect(clock.finish(2300, true, true)).toBeUndefined()
  })

  it('counts pre-onset energy in the five captured context frames and excludes echo', () => {
    const clock = new NativeTiming()
    const blank = new Float32Array(1280)
    const voice = blank.slice().fill(.125, 960)

    clock.answer(1)
    clock.audio(new Float32Array(7680).fill(.15), 100, true)

    for (let i = 0; i <= 7; i++) {
      clock.capture([1, 2, 4, 7].includes(i) ? voice : blank, (i + 1) * 80)
      clock.heard(pulse(i, i === 7, false, i === 3), (i + 1) * 80 + 20)
    }

    expect(clock.finish(762, true, true)?.cutMs).toBe(382)
  })

  it('distinguishes an estimate or a cancelled silent prefix from actual speech', () => {
    const clock = new NativeTiming()

    clock.answer(20)
    clock.audio(new Float32Array(7680), 30, false)
    expect(clock.finish(50, false, true)).toMatchObject({ deviceClock: false, fromResultMs: null, cutMs: null })
    expect(clock.summary().hotMs).toBeNull()
  })
})

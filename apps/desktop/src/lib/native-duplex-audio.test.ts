import { afterEach, describe, expect, it, vi } from 'vitest'

import { DesktopAudio } from './native-duplex-audio'
import { playbackLead } from './native-duplex-contract'

function rig(signalReady = true) {
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() })
  const track = { enabled: true, onended: null, stop: vi.fn() }
  const mic = { getAudioTracks: () => [track], getTracks: () => [track] }
  const getUserMedia = vi.fn().mockResolvedValue(mic)
  const access = vi.fn().mockResolvedValue(true)
  const logLine = vi.fn()
  const source = node()
  const port = { close: vi.fn(), onmessage: null as null | ((arg: { data: unknown }) => void) }
  const addModule = vi.fn().mockResolvedValue(undefined)
  const tap = { ...node(), port }
  const contexts: Context[] = []

  function buffer(size: number) {
    const data = new Float32Array(size)

    return { duration: size / 48000, getChannelData: (_channel: number) => data }
  }

  const createOutput = () => ({
    ...node(), start: vi.fn(), stop: vi.fn(), buffer: null as ReturnType<typeof buffer> | null,
    onended: null as null | (() => void)
  })

  const starts: ReturnType<typeof createOutput>[] = []

  class Context {
    currentTime = 0
    baseLatency = 0
    outputLatency = 0
    getOutputTimestamp = vi.fn<() => AudioTimestamp>(() => ({}))
    state = 'running'
    audioWorklet = { addModule }
    destination = node()
    sampleRate: number
    suspend = vi.fn().mockResolvedValue(undefined)
    resume = vi.fn(async () => {
      if (this.sampleRate === 16000 && signalReady) { port.onmessage?.({ data: 'ready' }) }
    })
    close = vi.fn().mockResolvedValue(undefined)
    createMediaStreamSource = vi.fn(() => source)
    createBuffer = (_channels: number, size: number) => buffer(size)
    createBufferSource() {
      const output = createOutput()
      starts.push(output)

      return output
    }
    constructor(options: AudioContextOptions) { this.sampleRate = options.sampleRate!; contexts.push(this) }
  }

  vi.stubGlobal('hermesDesktop', { requestMicrophoneAccess: access, logLine })
  vi.stubGlobal('navigator', { mediaDevices: { getUserMedia } })
  vi.stubGlobal('AudioContext', Context)
  vi.stubGlobal('AudioWorkletNode', class { constructor() { return tap } })
  const collect = vi.fn()
  const lost = vi.fn()
  const audio = new DesktopAudio()

  const feed = (position: number, delay = 0) => {
    contexts[0].currentTime = (position + 1280) / 16000 + delay
    port.onmessage?.({ data: { position, samples: new Float32Array(1280).fill(.125) } })
  }

  return { access, getUserMedia, track, collect, audio, lost, addModule, source, tap, feed, contexts, port, logLine, starts }
}

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('one native duplex input clock', () => {
  it('connects the microphone only after the silent worklet reports its own advancing clock', async () => {
    const r = rig(false)
    const opening = r.audio.open(r.collect, r.lost)
    await vi.waitFor(() => expect(r.tap.connect).toHaveBeenCalledOnce())
    const [input, output] = r.contexts
    expect(r.access).toHaveBeenCalledBefore(input.suspend)
    expect(input.suspend).toHaveBeenCalledBefore(r.addModule)
    expect(r.addModule).toHaveBeenCalledBefore(r.getUserMedia)
    expect(r.tap.connect).toHaveBeenCalledWith(input.destination)
    expect(r.tap.connect).toHaveBeenCalledBefore(input.resume)
    expect(output.resume).toHaveBeenCalledOnce()
    expect(r.source.connect).not.toHaveBeenCalled()
    r.port.onmessage?.({ data: 'ready' })
    await opening
    expect(r.source.connect).toHaveBeenCalledWith(r.tap)
    expect(r.collect).not.toHaveBeenCalled()
    expect(r.lost).not.toHaveBeenCalled()
    r.feed(1408)
    expect(r.collect).toHaveBeenCalledOnce()
    r.audio.close()
  })

  it('releases the device and never connects it after End during clock startup', async () => {
    const r = rig(false)
    const opening = r.audio.open(r.collect, r.lost)
    await vi.waitFor(() => expect(r.tap.connect).toHaveBeenCalledOnce())
    const late = r.port.onmessage
    r.audio.close()
    await opening
    late?.({ data: 'ready' })
    expect(r.source.connect).not.toHaveBeenCalled()
    expect(r.track.stop).toHaveBeenCalledOnce()
    expect(r.lost).not.toHaveBeenCalled()
  })

  it('fails closed on unexpected input before readiness', async () => {
    const r = rig(false)
    const opening = r.audio.open(r.collect, r.lost)
    await vi.waitFor(() => expect(r.tap.connect).toHaveBeenCalledOnce())
    r.feed(0)
    await expect(opening).rejects.toThrow()
    expect(r.source.connect).not.toHaveBeenCalled()
    expect(r.collect).not.toHaveBeenCalled()
    r.audio.close()
  })

  it('releases input after the output device refuses to start a sample buffer', async () => {
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    const output = r.contexts[1]
    const source = output.createBufferSource()
    source.start.mockImplementation(() => { throw new Error('Unsupported format') })
    source.stop.mockImplementation(() => { throw new Error('Cannot stop an unstarted source') })
    vi.spyOn(output, 'createBufferSource').mockReturnValueOnce(source)

    expect(() => r.audio.play(new Float32Array(7680).fill(.25))).toThrow('Unsupported format')
    r.audio.close()
    expect(source.disconnect).toHaveBeenCalledOnce()
    expect(source.stop).not.toHaveBeenCalled()
    expect(r.track.stop).toHaveBeenCalledOnce()
    expect(r.contexts.every(ctx => ctx.close.mock.calls.length === 1)).toBe(true)
  })

  it('stops startup if the rendering thread never signals readiness', async () => {
    vi.useFakeTimers()
    const r = rig(false)
    const opening = r.audio.open(r.collect, r.lost)
    const failed = expect(opening).rejects.toThrow('Input clock unavailable')
    await vi.advanceTimersByTimeAsync(2100)
    await failed
    expect(r.source.connect).not.toHaveBeenCalled()
    r.audio.close()
    expect(r.track.stop).toHaveBeenCalledOnce()
  })

  it('does not acquire the microphone if End interrupts worklet loading', async () => {
    const r = rig()
    let finish!: () => void
    r.addModule.mockImplementationOnce(() => new Promise<void>(resolve => { finish = resolve }))
    const opening = r.audio.open(r.collect, r.lost)
    await vi.waitFor(() => expect(r.addModule).toHaveBeenCalledOnce())
    r.audio.close()
    finish()
    await opening
    expect(r.getUserMedia).not.toHaveBeenCalled()
    expect(r.contexts[0].resume).not.toHaveBeenCalled()
    expect(r.contexts[0].close).toHaveBeenCalledOnce()
  })

  it('reports local playback pressure before scheduling any excess block', async () => {
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    r.contexts[1].currentTime = 1
    const patch = new Float32Array(6400).fill(.05)

    for (let i = 0; i < 5; i++) {
      expect(r.audio.play(patch)).toBeUndefined()
    }

    const count = r.starts.length
    expect(r.audio.play(patch)).toBe('overload')
    expect(r.starts).toHaveLength(count)
    expect(r.audio.progress().queuedSamples).toBe(5 * patch.length)
    r.audio.close()
  })

  it('schedules three accelerated blocks together and drops unpresented ones on a cut', async () => {
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    const speaker = r.contexts[1]
    const fast = new Float32Array(6400).fill(.05)
    speaker.currentTime = 1
    r.audio.play(fast)
    r.audio.play(fast)
    expect(r.starts).toHaveLength(0)
    expect(r.audio.stop(true)).toMatchObject({ queuedSamples: 12800, playedSamples: 0 })
    r.audio.play(new Float32Array(6400))
    r.audio.play(fast)
    speaker.currentTime = 1.2
    r.audio.play(fast)
    expect(r.starts).toHaveLength(1)
    expect(r.starts[0].buffer?.duration).toBeCloseTo(.4)
    expect(r.starts[0].start).toHaveBeenCalledWith(1.2, 3520 / 48000)
    const data = r.starts[0].buffer!.getChannelData(0)
    expect(data[6399]).toBe(0)
    expect(data[6400]).toBeCloseTo(.05)
    expect(data[19199]).toBeCloseTo(.05)
    r.audio.stop()
    r.audio.play(fast)
    r.audio.play(fast)
    r.audio.drain(vi.fn())
    expect(r.starts).toHaveLength(2)
    expect(r.starts[1].buffer?.duration).toBeCloseTo(12800 / 48000)
    r.audio.close()
  })

  it('keeps up to 60 ms of the leading quiet without inserting silence or cutting speech', () => {
    const block = new Float32Array(7680)
    expect(playbackLead(block)).toBe(4800)
    block[2881] = .1
    expect(playbackLead(block)).toBe(1)
    block[2880] = .1
    expect(playbackLead(block)).toBe(0)
    block[2400] = .1
    expect(playbackLead(block)).toBe(0)
    block[0] = .1
    expect(playbackLead(block)).toBe(0)
  })

  it('keeps a prefetched block and a scheduling margin only at the start', async () => {
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    const speaker = r.contexts[1]
    speaker.currentTime = 1
    const leading = new Float32Array(7680).fill(2 / 32768)
    leading[7200] = 17 / 32768
    r.audio.play(leading)
    expect(r.starts).toHaveLength(0)
    speaker.currentTime = 1.04
    const voice = new Float32Array(7680).fill(.1)
    r.audio.play(voice)
    expect(r.starts).toHaveLength(1)
    const first = r.starts[0]
    expect(first.start).toHaveBeenCalledWith(1.04, .09)
    const pcm = first.buffer!.getChannelData(0)
    expect(pcm.length).toBe(15360)
    expect(pcm[7200]).toBe(17 / 32768)
    expect(pcm[7680]).toBeCloseTo(.1)
    // 160 ms native cadence plus 40 ms delivery jitter still leaves a gap-free queue.
    speaker.currentTime = 1.24
    r.audio.play(leading)
    expect(r.starts[1].start.mock.calls[0][0]).toBeCloseTo(1.27)
    expect(r.starts[1].start.mock.calls[0][1]).toBe(0)
    r.audio.stop()
    expect(first.stop).toHaveBeenCalledOnce()
    r.audio.close()
  })

  it('counts held PCM, excludes trimmed samples and separates output progress from queueing', async () => {
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    const ctx = r.contexts[1]
    ctx.currentTime = 1
    r.audio.timing.answer(1, { generation: 1, origin: 0, replyKind: 'direct', preparationUs: 0 })
    r.audio.play(new Float32Array(7680))
    expect(r.audio.progress()).toMatchObject({ queuedSamples: 7680, playedSamples: 0, audible: false })
    expect(r.audio.stop()).toMatchObject({ queuedSamples: 7680, playedSamples: 0, audible: false })
    r.audio.timing.answer(2, { generation: 2, origin: 3, replyKind: 'direct', preparationUs: 0 })
    r.audio.play(new Float32Array(7680))
    r.audio.play(new Float32Array(7680).fill(.1))
    ctx.currentTime = 1.16
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: 1.0625, performanceTime: performance.now() })
    expect(r.audio.progress()).toEqual({ queuedSamples: 15360, playedSamples: 3000, deviceClock: true, audible: false })
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: 1.05, performanceTime: performance.now() })
    expect(r.audio.progress().playedSamples).toBe(3000)
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: 1 + 3359 / 48000, performanceTime: performance.now() })
    expect(r.audio.progress()).toMatchObject({ playedSamples: 3359, audible: false })
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: 1.07, performanceTime: performance.now() })
    expect(r.audio.progress()).toMatchObject({ playedSamples: 3360, audible: true })
    ctx.currentTime = 1.25
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: 1.23, performanceTime: performance.now() })
    const done = vi.fn()
    r.audio.drain(done)
    r.starts[0].onended!()
    expect(done).toHaveBeenCalledWith({ queuedSamples: 15360, playedSamples: 10560, deviceClock: true, audible: true })
    r.audio.close()
  })

  it('excludes output latency and gaps when only the estimated clock is available', async () => {
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    const ctx = r.contexts[1]
    ctx.currentTime = 1
    ctx.baseLatency = .01
    ctx.outputLatency = .015
    r.audio.timing.answer(1, { generation: 1, origin: 0, replyKind: 'direct', preparationUs: 0 })
    r.audio.play(new Float32Array(7680).fill(.1))
    ctx.currentTime = 1.06
    expect(r.audio.progress()).toEqual({ queuedSamples: 7680, playedSamples: 1680, deviceClock: false, audible: true })
    ctx.currentTime = 1.4
    r.audio.play(new Float32Array(7680).fill(.1))
    ctx.currentTime = 1.425
    expect(r.audio.stop(true)).toEqual({ queuedSamples: 15360, playedSamples: 7680, deviceClock: false, audible: true })
    expect(r.audio.progress().queuedSamples).toBe(0)
    r.audio.close()
  })

  it('does not relabel an estimate as observed when a device clock comes back behind it', async () => {
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    const ctx = r.contexts[1]
    ctx.currentTime = 1
    r.audio.play(new Float32Array(7680).fill(.1))
    ctx.currentTime = 1.16
    expect(r.audio.progress()).toMatchObject({ playedSamples: 7680, deviceClock: false })
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: 1.12, performanceTime: performance.now() })
    expect(r.audio.progress()).toMatchObject({ playedSamples: 7680, deviceClock: false })
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: 1.16, performanceTime: performance.now() })
    expect(r.audio.progress()).toMatchObject({ playedSamples: 7680, deviceClock: true })
    r.audio.close()
  })

  it('waits for the device tail after rendering ends, and cancels that wait on a cut', async () => {
    vi.useFakeTimers()
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    const ctx = r.contexts[1]
    ctx.currentTime = 1
    await vi.advanceTimersByTimeAsync(1)
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: .98, performanceTime: performance.now() })
    const pcm = new Float32Array(7680).fill(.1)
    r.audio.timing.answer(1, { generation: 1, origin: 0, replyKind: 'direct', preparationUs: 0 })
    r.audio.play(pcm)
    const done = vi.fn()
    r.audio.drain(done)
    ctx.currentTime = 1.16
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: 1.14, performanceTime: performance.now() })
    r.starts[0].onended!()
    expect(done).not.toHaveBeenCalled()
    ctx.currentTime = 1.19
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: 1.17, performanceTime: performance.now() })
    await vi.advanceTimersByTimeAsync(35)
    expect(done).toHaveBeenCalledWith({ queuedSamples: 7680, playedSamples: 7680, deviceClock: true, audible: true })

    r.audio.play(pcm)
    r.audio.drain(done)
    ctx.currentTime = 1.35
    ctx.getOutputTimestamp.mockReturnValue({ contextTime: 1.33, performanceTime: performance.now() })
    r.starts[1].onended!()
    expect(r.audio.stop(true).playedSamples).toEqual(6720)
    await vi.advanceTimersByTimeAsync(350)
    expect(done).toHaveBeenCalledOnce()
    r.audio.close()
  })

  it('drops unscheduled startup silence on interruption and never loses a short response', async () => {
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    const quiet = new Float32Array(7680)
    const immediate = new Float32Array(7680).fill(.05)
    r.audio.play(quiet)
    r.audio.stop()
    r.audio.play(immediate)
    expect(r.starts).toHaveLength(1)
    expect(r.starts[0].start).toHaveBeenCalledWith(0, 0)
    r.audio.stop()
    r.audio.timing.answer(1, { generation: 1, origin: 0, replyKind: 'direct', preparationUs: 0 })
    r.audio.play(quiet)
    const done = vi.fn()
    r.audio.drain(done)
    expect(done).not.toHaveBeenCalled()
    expect(r.starts).toHaveLength(2)
    r.contexts[1].currentTime = .06
    r.starts[1].onended!()
    expect(done).toHaveBeenCalledOnce()
    expect(done).toHaveBeenCalledWith({ queuedSamples: 7680, playedSamples: 2880, audible: false, deviceClock: false })
    r.audio.close()
  })

  it('opens a single permissioned device, bounds queued samples and disconnects the same track', async () => {
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    expect(r.getUserMedia).toHaveBeenCalledOnce()
    expect(r.addModule).toHaveBeenCalledOnce()
    expect(r.contexts.map(c => c.sampleRate)).toEqual([16000, 48000])
    expect(r.source.connect).toHaveBeenCalledOnce()
    r.feed(640)
    expect(r.collect).toHaveBeenCalledOnce()
    expect(r.collect.mock.calls[0][0][3]).toBe(.125)
    r.audio.mute(true)
    expect(r.track.enabled).toBe(false)
    r.feed(1920)
    expect(r.collect.mock.calls[1][0].some(Boolean)).toBe(false)
    r.audio.mute(false)
    r.feed(3200)
    expect(r.lost).not.toHaveBeenCalled()
    r.feed(5760)
    expect(r.lost).toHaveBeenCalledOnce()
    expect(r.collect).toHaveBeenCalledTimes(3)
    r.audio.close()
    r.audio.close()
    expect(r.track.stop).toHaveBeenCalledOnce()
    expect(r.port.close).toHaveBeenCalledOnce()
    expect(r.logLine).toHaveBeenCalledOnce()
    expect(r.logLine.mock.calls[0][0]).not.toContain('0.125')
  })

  it('fails closed on capture backlog and never creates a device after permission refusal', async () => {
    const denied = rig()
    denied.access.mockResolvedValueOnce(false)
    await expect(denied.audio.open(denied.collect, denied.lost)).rejects.toThrow()
    expect(denied.getUserMedia).not.toHaveBeenCalled()
    expect(denied.contexts).toHaveLength(0)
    const r = rig()
    await r.audio.open(r.collect, r.lost)
    r.feed(0, .321)
    expect(r.lost).toHaveBeenCalledOnce()
    expect(r.collect).not.toHaveBeenCalled()
    r.audio.close()
  })
})

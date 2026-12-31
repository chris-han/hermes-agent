import { afterEach, describe, expect, it, vi } from 'vitest'

import { nativeCopy } from '../i18n/native-voice'

import { LocalVoice, type NativeView } from './local-voice-live'
import type { Playback } from './native-duplex-audio'
import { NativeTiming } from './native-duplex-timing'

const route = { session: 'current', profile: 'work' }

async function setup() {
  vi.useFakeTimers()
  const commands: unknown[] = []
  const state: NativeView[] = []
  const finalized = vi.fn()

  const socket = {
    bufferedAmount: 0,
    readyState: 1,
    protocol: 'hermes-duplex-v1',
    send: (item: string | ArrayBuffer) => commands.push(typeof item === 'string' ? JSON.parse(item) : item),
    close: vi.fn()
  } as unknown as WebSocket

  const device = {
    timing: new NativeTiming(),
    progress: vi.fn(() => ({ queuedSamples: 7680, playedSamples: 0, deviceClock: false, audible: false })),
    open: vi.fn().mockResolvedValue(undefined), play: vi.fn(), drain: vi.fn<(done: (snapshot: Playback) => void) => void>(),
    stop: vi.fn(() => ({ queuedSamples: 7680, playedSamples: 960, deviceClock: true, audible: true })),
    mute: vi.fn(), close: vi.fn()
  }

  const live = new LocalVoice({
    ...route, locale: 'zh-CN', changed: view => state.push({ ...view }), dial: async () => socket,
    beforeMicOpen: async () => {}, audio: () => device, finalized
  })

  await live.watch()
  socket.onopen?.call(socket, {} as Event)
  const base = { ...commands[0] as Record<string, unknown> }
  delete base.locale

  const post = (value: Record<string, unknown> | ArrayBuffer) => socket.onmessage?.call(socket, {
    data: value instanceof ArrayBuffer ? value : JSON.stringify({ ...base, ...value })
  } as MessageEvent)

  const status = {
    type: 'voice.status', modelAvailability: 'available', model: 'native', instance: 'gateway', language: 'zh', preference: 'follow-ui',
    reason: 'ready', ready: true, inputHz: 16000, outputHz: 48000
  }

  return { live, device, socket, post, status, state, commands, finalized }
}

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('same-turn presentation evidence', () => {
  it.each(['onset', 'stop', 'end', 'disconnect', 'mute', 'yield', 'new reply', 'expiry', 'guidance stop'])(
    'offers one heard result and invalidates it on %s', async reason => {
      const { live, post, status, device, socket, state } = await setup()
      post(status)
      live.start()
      post({ type: 'voice.started', language: 'zh' })
      await vi.advanceTimersByTimeAsync(1)

      const clock = (frame: number, onset: boolean, end: boolean) => {
        device.timing.capture(new Float32Array(1280).fill(.4), performance.now())
        post({ type: 'voice.clock', frame, onset, end, processingUs: 2, synthesisUs: 0, first: false, echo: false })
      }

      clock(0, true, false)
      clock(1, false, true)
      post({ type: 'voice.reply', generation: 1, origin: 1, replyKind: 'result', preparationUs: 0, assistantRowId: 53 })
      const packet = new ArrayBuffer(15368)
      new DataView(packet).setUint32(0, 1, true)
      post(packet)
      expect(state.at(-1)?.presentation).toBeUndefined()
      device.progress.mockReturnValue({ queuedSamples: 7680, playedSamples: 480, deviceClock: true, audible: false })
      await vi.advanceTimersByTimeAsync(180)
      expect(state.at(-1)?.presentation).toBeUndefined()
      const heard = { queuedSamples: 7680, playedSamples: 1040, deviceClock: true, audible: true }
      device.progress.mockReturnValue(heard)
      await vi.advanceTimersByTimeAsync(180)
      const offer = state.at(-1)?.presentation
      expect(offer).toMatchObject({ origin: 1, generation: 1, assistantRowId: 53, playedSamples: 1040, scope: route })
      expect(offer?.claim()).toBe(true)
      expect(offer?.claim()).toBe(false)

      if (reason === 'guidance stop') {
        offer?.interrupt()
        offer?.interrupt()
        expect(device.stop).toHaveBeenCalledTimes(1)
        expect(offer?.signal.aborted).toBe(true)
        expect(state.at(-1)?.presentation).toBeUndefined()
        expect(state.at(-1)?.capturing).toBe(true)
        live.close()

        return
      }

      post({ type: 'voice.finished', generation: 1 })
      device.drain.mock.calls[0][0]({ ...heard, playedSamples: 7680 })
      expect(state.at(-1)?.presentation).toBe(offer)

      if (reason === 'onset') { clock(2, true, false) }

      if (reason === 'stop') { live.stopTurn() }

      if (reason === 'end') { live.end() }

      if (reason === 'disconnect') { socket.onclose?.call(socket, {} as CloseEvent) }

      if (reason === 'mute') { live.toggleMute() }

      if (reason === 'yield') { post({ type: 'voice.yield', generation: 1, reason: 'user_talk_over' }) }

      if (reason === 'new reply') {
        post({ type: 'voice.reply', generation: 2, origin: 1, replyKind: 'direct', preparationUs: 0 })
        offer?.interrupt()
        expect(device.stop).not.toHaveBeenCalled()
      }

      if (reason === 'expiry') { await vi.advanceTimersByTimeAsync(60_000) }
      expect(offer?.signal.aborted).toBe(true)
      expect(state.at(-1)?.presentation).toBeUndefined()
      live.close()
    }
  )

  it('cannot borrow a stale origin or a direct reply to explain a new action', async () => {
    const { live, post, state, status, device } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    device.progress.mockReturnValue({ queuedSamples: 7680, playedSamples: 480, deviceClock: true, audible: true })
    post({ type: 'voice.reply', generation: 1, origin: 21, replyKind: 'result', preparationUs: 0, assistantRowId: 10 })
    const packet = new ArrayBuffer(15368)
    new DataView(packet).setUint32(0, 1, true)
    post(packet)
    expect(state.at(-1)?.playbackConfirmed).toBe(true)
    expect(state.at(-1)?.presentation).toBeUndefined()
    live.close()
  })
})

describe('released voice row identity', () => {
  it.each(['frozen clock', 'device exception'] as const)(
    'stops a connected reply on %s even as microphone delivery continues', async failure => {
      const { live, post, status, state, device, socket, commands } = await setup()
      post(status)
      live.start()
      post({ type: 'voice.started', language: 'zh' })
      await vi.advanceTimersByTimeAsync(1)
      post({ type: 'voice.reply', generation: 1, origin: 21, replyKind: 'direct', preparationUs: 0 })
      const packet = new ArrayBuffer(15368)
      new DataView(packet).setUint32(0, 1, true)

      if (failure === 'device exception') {
        device.play.mockImplementationOnce(() => { throw new Error('Unsupported sample format') })
      }

      post(packet)
      const send = device.open.mock.calls[0][0]

      for (let i = 0; i < 28 && state.at(-1)?.capturing; i++) {
        send(new Float32Array(1280))
        post(status)
        await vi.advanceTimersByTimeAsync(80)
      }

      expect(state.at(-1)).toMatchObject({ active: false, capturing: false, reason: 'playback' })
      expect(nativeCopy('en').reason.playback).toMatch(/output device/i)
      expect(nativeCopy('zh-CN').reason.playback).toContain('输出设备')
      expect(socket.close).toHaveBeenCalledOnce()
      expect(device.close).toHaveBeenCalledOnce()
      const count = commands.length
      post({ type: 'voice.finished', generation: 1 })
      post(packet)
      await vi.advanceTimersByTimeAsync(3000)
      expect(commands).toHaveLength(count)
      expect(device.play).toHaveBeenCalledOnce()
      expect(device.drain).not.toHaveBeenCalled()
    }
  )

  it('closes on playback pressure and distinguishes it from a broken connection', async () => {
    const { live, post, status, state, device, socket } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(10)
    post({ type: 'voice.reply', generation: 1, origin: 15, replyKind: 'direct', preparationUs: 0 })
    device.play.mockReturnValueOnce('overload')
    const chunk = new ArrayBuffer(15368)
    new DataView(chunk).setUint32(0, 1, true)
    post(chunk)

    expect(state.at(-1)).toMatchObject({ active: false, reason: 'overload' })
    expect(device.close).toHaveBeenCalledOnce()
    expect(socket.close).toHaveBeenCalledOnce()
  })

  it.each(['direct', 'progress', 'result'])('links only a released terminal result for %s', async replyKind => {
    const { live, post, status, state, device } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    post({ type: 'voice.reply', generation: 1, origin: 21, replyKind, preparationUs: 0, assistantRowId: 153 })
    expect(state.at(-1)?.assistantRowId).toBe(replyKind === 'result' ? 153 : undefined)
    const packet = new ArrayBuffer(15368)
    new DataView(packet).setUint32(0, 1, true)
    post(packet)
    expect(state.at(-1)?.playbackConfirmed).toBe(false)
    device.progress.mockReturnValue({ queuedSamples: 7680, playedSamples: 960, deviceClock: true, audible: true })
    await vi.advanceTimersByTimeAsync(80)
    expect(state.at(-1)?.playbackConfirmed).toBe(true)
    live.close()
  })
})

describe('local voice device lease', () => {
  it('completes explicit End from scoped status only; never reads a latest transcript body', async () => {
    const { live, post, status, finalized, state } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    expect(live.end()).toBe(true)
    expect(state.at(-1)?.transcriptionState).toBe('pending')
    post({ type: 'voice.ended', reason: 'user', transcriptionState: 'queued' })
    expect(finalized).toHaveBeenCalledTimes(1)
    expect(finalized).toHaveBeenCalledWith(undefined)
  })

  it.each(['busy', 'disabled', 'unavailable', 'failed'])('reports the exact immediate End status %s', async transcriptionState => {
    const { live, post, status, finalized, device } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    expect(live.end()).toBe(true)
    post({ type: 'voice.ended', reason: 'user', transcriptionState })
    expect(finalized).toHaveBeenCalledWith(transcriptionState)
    expect(device.close).toHaveBeenCalledOnce()
  })

  it('stays passive on readiness and on recovery, waits for user and server, closes on revocation', async () => {
    const { live, device, post, status, commands, socket, state } = await setup()
    expect(live.start()).toBe(false)
    post(status)
    expect(commands).toHaveLength(1)
    expect(device.open).not.toHaveBeenCalled()
    expect(live.start()).toBe(true)
    expect(commands[1]).toMatchObject({ type: 'voice.start', session: route.session })
    expect(device.open).not.toHaveBeenCalled()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    expect(device.open).toHaveBeenCalledOnce()
    const send = device.open.mock.calls[0][0]
    const beforeFrame = state.length
    send(new Float32Array(1280).fill(.09))
    expect(commands[2]).toBeInstanceOf(ArrayBuffer)
    expect(state).toHaveLength(beforeFrame)
    expect(state.at(-1)?.meter.get().level).toBeGreaterThan(0)
    live.toggleMute()
    send(new Float32Array(1280).fill(.09))
    expect(state.at(-1)?.meter.get().level).toBe(0)
    expect(new Int16Array(commands[3] as ArrayBuffer, 4).some(Boolean)).toBe(false)
    post({ ...status, ready: false, reason: 'vram' })
    expect(device.close).toHaveBeenCalledOnce()
    expect(socket.close).toHaveBeenCalled()
    post(status)
    expect(device.open).toHaveBeenCalledOnce()
    expect(state.at(-1)?.active).toBe(false)
    live.close()
  })

  it('never starts from a status or a server-only started packet', async () => {
    const { device, live, post, status } = await setup()
    post(status)
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(2)
    expect(device.open).not.toHaveBeenCalled()
    live.close()
  })

  it('cancels the old playback and keeps the same microphone after real yield', async () => {
    const { live, device, post, status, state, commands } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(10)
    post({ type: 'voice.reply', generation: 1, origin: 15, replyKind: 'direct', preparationUs: 0 })
    post({ type: 'voice.delegateSubmitted' })
    expect(state.at(-1)?.notice).toBe('delegateSubmitted')
    expect(state.at(-1)?.phase).toBe('speaking')
    expect(state.at(-1)?.playbackConfirmed).toBe(false)
    post({ type: 'voice.delegateRejected' })
    expect(state.at(-1)?.notice).toBe('delegateRejected')
    expect(device.close).not.toHaveBeenCalled()
    const chunk = new ArrayBuffer(15368)
    new DataView(chunk).setUint32(0, 1, true)
    post(chunk)
    expect(device.play).toHaveBeenCalledOnce()
    expect(commands.at(-1)).toMatchObject({ type: 'voice.presentation', generation: 1, state: 'playing', playedSamples: 0, audible: false })
    post({ type: 'voice.yield', generation: 1, reason: 'model_yield', taskInChat: true })
    expect(commands.at(-1)).toMatchObject({
      type: 'voice.presentation', generation: 1, state: 'interrupted', queuedSamples: 7680, playedSamples: 960, deviceClock: true, audible: true
    })
    expect(state.at(-1)?.notice).toBe('taskInChat')
    expect(device.stop).toHaveBeenCalledOnce()
    expect(device.close).not.toHaveBeenCalled()
    expect(state.at(-1)?.phase).toBe('listening')
    post({ type: 'voice.review', origin: 19, text: '停止这项任务' })
    expect(state.at(-1)?.review?.origin).toBe(19)
    live.review(true, state.at(-1)?.review)
    expect(commands.at(-1)).toMatchObject({ type: 'voice.confirm', origin: 19 })
    expect(commands.at(-1)).not.toHaveProperty('text')
    live.close()
  })

  it('sends only the reviewed origin to steer, separate from stop confirmation', async () => {
    const { live, device, post, status, state, commands } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(10)
    post({ type: 'voice.reply', generation: 1, origin: 15, replyKind: 'direct', preparationUs: 0 })
    post({ type: 'voice.finished', generation: 1 })
    const [drained] = device.drain.mock.calls[0]
    drained({ queuedSamples: 0, playedSamples: 0, deviceClock: false, audible: false })
    expect(commands.at(-2)).toMatchObject({ type: 'voice.presentation', generation: 1, state: 'drained', playedSamples: 0, audible: false })
    expect(commands.at(-1)).toMatchObject({ type: 'voice.drained', generation: 1 })
    const text = '只说火车的优点。'
    post({ type: 'voice.steerReview', origin: 57, text })
    expect(state.at(-1)?.review).toEqual({ action: 'steer', origin: 57, text })
    const before = commands.length
    const viewed = state.at(-1)?.review
    live.review(true, viewed)
    live.review(true, viewed)
    expect(commands.at(-1)).toMatchObject({ type: 'voice.steer', origin: 57 })
    expect(commands.at(-1)).not.toHaveProperty('text')
    expect(commands).toHaveLength(before + 1)
    post({ type: 'voice.steerQueued' })
    expect(state.at(-1)?.notice).toBe('steerQueued')
    post({ type: 'voice.steerReview', origin: 87, text })
    live.review(true, viewed)
    expect(commands).toHaveLength(before + 1)
    expect(state.at(-1)?.review?.origin).toBe(87)
    live.review(false, state.at(-1)?.review)
    expect(commands.at(-1)).toMatchObject({ type: 'voice.reject', origin: 87 })
    post({ type: 'voice.steerUnavailable' })
    expect(state.at(-1)?.notice).toBe('steerUnavailable')
    live.close()
  })

  it('reports progress once per advance and records the cut before abort even when a late yield follows', async () => {
    const { live, device, post, status, state, commands } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    post({ type: 'voice.reply', generation: 1, origin: 21, replyKind: 'progress', preparationUs: 0 })
    const packet = new ArrayBuffer(15368)
    new DataView(packet).setUint32(0, 1, true)
    post(packet)
    const before = commands.length
    device.progress.mockReturnValue({ queuedSamples: 7680, playedSamples: 480, deviceClock: true, audible: false })
    await vi.advanceTimersByTimeAsync(80)
    expect(commands.at(-1)).toMatchObject({ type: 'voice.presentation', state: 'playing', playedSamples: 480, audible: false })
    expect(state.at(-1)?.playbackConfirmed).toBe(false)
    device.progress.mockReturnValue({ queuedSamples: 7680, playedSamples: 960, deviceClock: true, audible: true })
    await vi.advanceTimersByTimeAsync(40)
    expect(commands.at(-1)).toMatchObject({ type: 'voice.presentation', state: 'playing', playedSamples: 960, audible: true })
    expect(state.at(-1)?.playbackConfirmed).toBe(true)
    await vi.advanceTimersByTimeAsync(350)
    expect(commands.length).toBe(before + 2)
    post({ type: 'voice.finished', generation: 1 })
    const [late] = device.drain.mock.calls[0]
    live.stopTurn()
    expect(commands.at(-2)).toMatchObject({ type: 'voice.presentation', state: 'interrupted', playedSamples: 960 })
    expect(commands.at(-1)).toMatchObject({ type: 'voice.abort' })
    const final = commands.length
    late({ queuedSamples: 7680, playedSamples: 7680, deviceClock: true, audible: true })
    post({ type: 'voice.yield', generation: 1, reason: 'stopped', taskInChat: true })
    post({ type: 'voice.listening' })
    expect(state.at(-1)?.notice).toBe('taskInChat')
    post({ type: 'voice.controlHint', frame: 47 })
    expect(state.at(-1)?.controlHint).toEqual({ frame: 47 })
    expect(nativeCopy('en').taskInChat).toContain('doesn’t cancel')
    expect(nativeCopy('zh-CN').taskInChat).toContain('不会取消')
    expect(nativeCopy('en').controlHint).toContain('Chat')
    expect(nativeCopy('zh-CN').controlHint).toContain('对话')
    post({ type: 'voice.inChat' })
    expect(state.at(-1)?.notice).toBe('inChat')
    expect(state.at(-1)?.controlHint).toBeUndefined()
    await vi.advanceTimersByTimeAsync(500)
    expect(commands).toHaveLength(final)
    expect(device.stop).toHaveBeenCalledOnce()
    live.close()
  })

  it('reports an explicit cut before close and ignores stale callbacks after revocation', async () => {
    for (const revoked of [true, false]) {
      const { live, device, post, status, state, commands } = await setup()
      post(status)
      live.start()
      post({ type: 'voice.started', language: 'zh' })
      await vi.advanceTimersByTimeAsync(1)
      post({ type: 'voice.reply', generation: 1, origin: 1, replyKind: 'direct', preparationUs: 0 })
      const packet = new ArrayBuffer(15368)
      new DataView(packet).setUint32(0, 1, true)
      post(packet)
      post({ type: 'voice.finished', generation: 1 })
      const [late] = device.drain.mock.calls[0]
      const before = commands.length

      if (revoked) {
        post({ ...status, session: 'changed' })
        expect(state.at(-1)?.reason).toBe('revoked')
      } else {
        live.close()
        expect(commands.at(-1)).toMatchObject({ type: 'voice.presentation', state: 'interrupted' })
      }

      late({ queuedSamples: 7680, playedSamples: 7680, deviceClock: true, audible: true })
      await vi.advanceTimersByTimeAsync(500)
      expect(commands).toHaveLength(before + (revoked ? 0 : 1))
      expect(device.close).toHaveBeenCalledOnce()
    }
  })

  it('backfills a settled direct timing once without speaking again or changing the live review', async () => {
    const { live, device, post, status, state, commands } = await setup()
    const logLine = vi.fn()
    vi.stubGlobal('hermesDesktop', { logLine })
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    post({ type: 'voice.reply', generation: 1, origin: 21, replyKind: 'direct', preparationUs: 0 })
    post({ type: 'voice.finished', generation: 1 })
    expect(device.timing.finish(100, false, false, 0)?.replyKind).toBe('direct')
    device.drain.mock.calls[0][0]({ queuedSamples: 0, playedSamples: 0, deviceClock: false, audible: false })
    post({ type: 'voice.review', origin: 31, text: '停止这项任务' })
    const previous = state.at(-1)
    const count = commands.length
    logLine.mockClear()
    post({ type: 'voice.progress', origin: 22, generation: 1 })
    expect(logLine).not.toHaveBeenCalled()
    post({ type: 'voice.progress', origin: 21, generation: 1 })
    post({ type: 'voice.progress', origin: 21, generation: 1 })
    expect(logLine).toHaveBeenCalledOnce()
    expect(logLine).toHaveBeenCalledWith('[native-voice-progress] ' + JSON.stringify({
      origin: 21, generation: 1, replyKind: 'progress'
    }))
    expect(state.at(-1)).toBe(previous)
    expect(commands).toHaveLength(count)
    expect(device.play).not.toHaveBeenCalled()
    post({ type: 'voice.unclear' })
    expect(state.at(-1)).toMatchObject({ phase: 'listening', notice: 'unclear', review: undefined })
    live.close()
  })

  it('keeps a neutral hint through rejected proposals and playback, then requires two separate decisions', async () => {
    const { live, device, post, status, state, commands } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    const count = commands.length
    post({ type: 'voice.controlHint', frame: 41 })
    const hint = state.at(-1)?.controlHint
    expect(hint).toEqual({ frame: 41 })
    post({ type: 'voice.delegateRejected' })
    post({ type: 'voice.reply', generation: 1, origin: 41, replyKind: 'direct', preparationUs: 0 })
    expect(state.at(-1)?.controlHint).toBe(hint)
    expect(commands).toHaveLength(count)
    live.reviewCancel(hint)
    live.reviewCancel(hint)
    expect(commands).toHaveLength(count + 1)
    expect(commands.at(-1)).toMatchObject({ type: 'voice.reviewCancel', frame: 41 })
    expect(device.stop).not.toHaveBeenCalled()
    post({ type: 'voice.finished', generation: 1 })
    device.drain.mock.calls[0][0]({ queuedSamples: 0, playedSamples: 0, deviceClock: false, audible: false })
    post({ type: 'voice.cancelReview', frame: 41 })
    const review = state.at(-1)?.review
    expect(review).toEqual({ action: 'stop', frame: 41 })
    live.review(true, review)
    live.review(true, review)
    expect(commands.at(-1)).toMatchObject({ type: 'voice.confirm', frame: 41 })
    expect(commands.at(-1)).not.toHaveProperty('origin')
    expect(commands).toHaveLength(count + 4)
    expect(state.at(-1)?.controlHint).toBeUndefined()
    live.close()
  })

  it('retires manual choices at onset or settlement and never lets a hint replace model review', async () => {
    const { live, device, post, status, state, commands } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    post({ type: 'voice.controlHint', frame: 13 })
    const old = state.at(-1)?.controlHint
    expect(old).toBeDefined()
    live.reviewCancel(old)
    post({ type: 'voice.cancelReview', frame: 13 })
    const proposal = state.at(-1)?.review
    const count = commands.length
    device.timing.capture(new Float32Array(1280), 80)
    post({ type: 'voice.clock', frame: 0, onset: true, end: false, first: false, echo: false, processingUs: 5, synthesisUs: 0 })
    expect(state.at(-1)?.review).toBeUndefined()
    live.review(true, proposal)
    post({ type: 'voice.controlHint', frame: 30 })
    live.reviewCancel(old)
    post({ type: 'voice.controlClosed' })
    expect(state.at(-1)?.controlHint).toBeUndefined()
    post({ type: 'voice.cancelReview', frame: 13 })
    expect(state.at(-1)?.review).toBeUndefined()
    post({ type: 'voice.review', origin: 39, text: '请停止' })
    post({ type: 'voice.controlHint', frame: 40 })
    expect(state.at(-1)?.review).toEqual({ origin: 39, action: 'stop', text: '请停止' })
    expect(state.at(-1)?.controlHint).toBeUndefined()
    expect(commands).toHaveLength(count)
    live.close()
  })

  it('rejects a reply with no acoustic origin before playback starts', async () => {
    const { live, device, post, status, state } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    post({ type: 'voice.reply', generation: 1, replyKind: 'direct', preparationUs: 0 })
    expect(state.at(-1)?.active).toBe(false)
    expect(device.close).toHaveBeenCalledOnce()
    expect(device.play).not.toHaveBeenCalled()
  })

  it('reports a device error if the held first samples fail when draining a short reply', async () => {
    const { live, post, status, state, device, commands } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    post({ type: 'voice.reply', generation: 1, origin: 21, replyKind: 'direct', preparationUs: 0 })
    const packet = new ArrayBuffer(12808)
    new DataView(packet).setUint32(0, 1, true)
    post(packet)
    device.drain.mockImplementationOnce(() => { throw new Error('Output unavailable') })
    post({ type: 'voice.finished', generation: 1 })
    expect(state.at(-1)).toMatchObject({ active: false, capturing: false, reason: 'playback' })
    expect(device.close).toHaveBeenCalledOnce()
    expect(commands).not.toContainEqual(expect.objectContaining({ type: 'voice.drained' }))
  })

  it('never reports drain or revives listening if the final receipt fails', async () => {
    const { live, device, post, status, state, socket, commands } = await setup()
    post(status)
    live.start()
    post({ type: 'voice.started', language: 'zh' })
    await vi.advanceTimersByTimeAsync(1)
    post({ type: 'voice.reply', generation: 1, origin: 0, replyKind: 'result', preparationUs: 15000 })
    post({ type: 'voice.finished', generation: 1 })
    const [drained] = device.drain.mock.calls[0]
    const before = commands.length
    socket.send = vi.fn(() => { throw new Error('offline') })
    drained({ queuedSamples: 0, playedSamples: 0, deviceClock: false, audible: false })
    expect(state.at(-1)).toMatchObject({ active: false, phase: 'idle', reason: 'offline' })
    expect(commands).toHaveLength(before)
    expect(device.close).toHaveBeenCalledOnce()
    expect(socket.send).toHaveBeenCalledOnce()
  })

  it('expires stale readiness and cannot revive an old tab or owner', async () => {
    const { live, device, post, status, state } = await setup()
    post(status)
    post({ ...status, session: 'elsewhere' })
    expect(state.at(-1)?.ready).toBe(false)
    expect(live.start()).toBe(false)
    await vi.advanceTimersByTimeAsync(16000)
    expect(device.open).not.toHaveBeenCalled()
    live.close()
  })
})

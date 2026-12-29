import { afterEach, describe, expect, it, vi } from 'vitest'

import { LocalVoice, type NativeView } from './local-voice-live'
import { NativeTiming } from './native-duplex-timing'

const route = { session: 'current', profile: 'work' }

async function setup() {
  vi.useFakeTimers()
  const commands: unknown[] = []
  const state: NativeView[] = []

  const socket = {
    bufferedAmount: 0,
    readyState: 1,
    protocol: 'hermes-duplex-v1',
    send: (item: string | ArrayBuffer) => commands.push(typeof item === 'string' ? JSON.parse(item) : item),
    close: vi.fn()
  } as unknown as WebSocket

  const device = {
    timing: new NativeTiming(),
    open: vi.fn().mockResolvedValue(undefined), play: vi.fn(), drain: vi.fn(), stop: vi.fn(),
    mute: vi.fn(), close: vi.fn()
  }

  const live = new LocalVoice({
    ...route, locale: 'zh-CN', changed: view => state.push({ ...view }), dial: async () => socket,
    beforeMicOpen: async () => {}, audio: () => device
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

  return { live, device, socket, post, status, state, commands }
}

afterEach(() => {
  vi.useRealTimers()
})

describe('local voice device lease', () => {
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
    send(new Float32Array(1280).fill(.09))
    expect(commands[2]).toBeInstanceOf(ArrayBuffer)
    expect(state.at(-1)?.level).toBeGreaterThan(0)
    live.toggleMute()
    send(new Float32Array(1280).fill(.09))
    expect(state.at(-1)?.level).toBe(0)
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
    post({ type: 'voice.reply', generation: 1, preparationUs: 12000 })
    post({ type: 'voice.delegateSubmitted' })
    expect(state.at(-1)?.notice).toBe('delegateSubmitted')
    expect(state.at(-1)?.phase).toBe('speaking')
    post({ type: 'voice.delegateRejected' })
    expect(state.at(-1)?.notice).toBe('delegateRejected')
    expect(device.close).not.toHaveBeenCalled()
    const chunk = new ArrayBuffer(15368)
    new DataView(chunk).setUint32(0, 1, true)
    post(chunk)
    expect(device.play).toHaveBeenCalledOnce()
    post({ type: 'voice.yield', generation: 1, reason: 'model_yield' })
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
    post({ type: 'voice.reply', generation: 1, preparationUs: 12000 })
    post({ type: 'voice.finished', generation: 1 })
    const [drained] = device.drain.mock.calls[0] as unknown as [() => void]
    drained()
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

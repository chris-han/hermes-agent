import { afterEach, expect, it, vi } from 'vitest'

afterEach(() => vi.unstubAllGlobals())

it('assembles one unbroken frame from render quanta and stops at a gap without padding', async () => {
  const postMessage = vi.fn()
  const register = vi.fn()
  vi.stubGlobal('AudioWorkletProcessor', class { port = { postMessage } })
  vi.stubGlobal('registerProcessor', register)
  vi.stubGlobal('sampleRate', 16000)
  await import('./native-duplex-input')
  expect(register.mock.calls[0][0]).toBe('hermes-native-input')
  vi.stubGlobal('currentFrame', 0)
  const node = new register.mock.calls[0][1]()
  expect(node.process([[]])).toBe(true)
  expect(postMessage).not.toHaveBeenCalled()
  vi.stubGlobal('currentFrame', 128)
  expect(node.process([[]])).toBe(true)
  expect(postMessage).not.toHaveBeenCalled()
  vi.stubGlobal('currentFrame', 1280)
  expect(node.process([[]])).toBe(true)
  expect(postMessage).toHaveBeenCalledWith('ready')
  vi.stubGlobal('currentFrame', 1408)
  expect(node.process([[]])).toBe(true)
  expect(postMessage).toHaveBeenCalledOnce()
  postMessage.mockClear()

  for (let i = 0; i < 11; i++) {
    vi.stubGlobal('currentFrame', 1536 + 128 * i)
    expect(node.process([[new Float32Array(128).fill(i / 16)]])).toBe(true)
  }

  expect(postMessage).toHaveBeenCalledOnce()
  const { samples, position } = postMessage.mock.calls[0][0]
  expect(position).toBe(1536)
  expect(samples).toHaveLength(1280)
  expect(samples[1279]).toBe(9 / 16)
  expect(postMessage.mock.calls[0][1]).toEqual([samples.buffer])
  vi.stubGlobal('currentFrame', 1536 + 12 * 128)
  expect(node.process([[new Float32Array(128)]])).toBe(false)
  expect(postMessage).toHaveBeenLastCalledWith(null)
})

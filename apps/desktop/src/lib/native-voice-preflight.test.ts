import { afterEach, describe, expect, it, vi } from 'vitest'

import { observeNativePreflight } from './native-voice-preflight'

const url = 'ws://127.0.0.1:5151/api/ws?native_dial=01234567-1234-1234-1234-123456789abc&ticket=one'
const route = { endpoint: url, profile: 'work', connectionId: null, locale: 'en' }
const dial = vi.hoisted(() => vi.fn(async () => ''))
vi.mock('./sibling-ws-url', () => ({ resolveSiblingWsUrl: dial }))

class Socket {
  protocol = 'hermes-duplex-v1'
  sent: Record<string, unknown>[] = []
  close = vi.fn()
  onopen?: () => void
  onmessage?: (event: { data: string }) => void
  onclose?: (event: { code: number }) => void
  constructor() { sockets.push(this) }
  send(value: string) { this.sent.push(JSON.parse(value)) }
  post(value: object) { this.onmessage?.({ data: JSON.stringify({ ...this.sent[0], ...value }) }) }
}
const sockets: Socket[] = []
let visibility: DocumentVisibilityState = 'visible'

function setup() {
  vi.useFakeTimers()
  vi.stubGlobal('WebSocket', Socket)
  vi.spyOn(document, 'visibilityState', 'get').mockImplementation(() => visibility)
  dial.mockResolvedValue(url)
}

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  sockets.length = 0
  visibility = 'visible'
})

describe('native profile preflight', () => {
  it('only watches by profile, publishes supply not capture, and closes while hidden', async () => {
    setup()
    const supply = vi.fn()
    const close = observeNativePreflight(route, supply)
    await vi.advanceTimersByTimeAsync(1)
    const first = sockets[0]
    first.onopen?.()
    expect(first.sent).toEqual([{ type: 'voice.preflight', profile: 'work', locale: 'en', epoch: expect.any(String) }])
    first.post({ type: 'voice.preflight.status', instance: 'gateway', modelAvailability: 'available' })
    expect(supply).toHaveBeenLastCalledWith('available')
    expect(first.sent).toHaveLength(1)
    visibility = 'hidden'
    document.dispatchEvent(new Event('visibilitychange'))
    expect(first.close).toHaveBeenCalledOnce()
    expect(supply).toHaveBeenLastCalledWith('unknown')
    first.post({ type: 'voice.preflight.status', instance: 'gateway', modelAvailability: 'available' })
    expect(supply).toHaveBeenLastCalledWith('unknown')
    visibility = 'visible'
    document.dispatchEvent(new Event('visibilitychange'))
    await vi.advanceTimersByTimeAsync(1)
    expect(sockets).toHaveLength(2)
    close()
    expect(sockets[1].close).toHaveBeenCalledOnce()
  })

  it('never dials on a hidden window, and rejects profile/instance changes without retry', async () => {
    setup()
    visibility = 'hidden'
    const close = observeNativePreflight(route)
    await vi.advanceTimersByTimeAsync(10)
    expect(sockets).toHaveLength(0)
    visibility = 'visible'
    document.dispatchEvent(new Event('visibilitychange'))
    await vi.advanceTimersByTimeAsync(1)
    sockets[0].onopen?.()
    sockets[0].post({ type: 'voice.preflight.status', instance: 'gateway', profile: 'other', modelAvailability: 'available' })
    expect(sockets[0].close).toHaveBeenCalledOnce()
    await vi.advanceTimersByTimeAsync(30_000)
    expect(sockets).toHaveLength(1)
    close()
  })

  it('a closed owner cannot use its late ticket to open a socket', async () => {
    setup()
    let release!: (value: string) => void
    dial.mockImplementationOnce(() => new Promise(resolve => { release = resolve }))
    const close = observeNativePreflight(route)
    close()
    release(url)
    await vi.advanceTimersByTimeAsync(1)
    expect(sockets).toHaveLength(0)
  })
})

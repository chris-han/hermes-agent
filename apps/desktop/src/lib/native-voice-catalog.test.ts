import { afterEach, describe, expect, it, vi } from 'vitest'

import { NATIVE_MODEL_INVENTORY } from './native-duplex-contract'
import { checkCatalog, requestNativeVoices } from './native-voice-catalog'

const address = 'ws://127.0.0.1:5151/api/ws?native_dial=01234567-1234-1234-1234-123456789abc&ticket=one'
const route = { endpoint: address, connectionId: null, profile: 'work', locale: 'zh-CN' }
const resolve = vi.hoisted(() => vi.fn(async () => ''))
vi.mock('./sibling-ws-url', () => ({ resolveSiblingWsUrl: resolve }))
const voice = { id: 'clara', label: 'Clara', style: 'Clear · Composed · Even pace', preview: true, bytes: 2252800, state: 'bundled' }
const settings = { selected: 'clara', voices: [voice], reason: 'idle', rate: 1.2 }
const sockets: Socket[] = []

class Socket {
  protocol = 'hermes-duplex-v1'
  sent: Record<string, unknown>[] = []
  close = vi.fn()
  onopen?: () => void
  onmessage?: (event: { data: unknown }) => void
  onclose?: () => void
  constructor() { sockets.push(this) }
  send(value: string) { this.sent.push(JSON.parse(value)) }
  post(value: object) {
    this.onmessage?.({ data: JSON.stringify({ ...this.sent[0], model: NATIVE_MODEL_INVENTORY, instance: 'one', ...value }) })
  }
}

function setup() {
  vi.useFakeTimers()
  resolve.mockResolvedValue(address)
  vi.stubGlobal('WebSocket', Socket)

  return new AbortController()
}

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  sockets.length = 0
})

describe('Live settings is an authenticated profile operation', () => {
  it('rejects stale readiness, duplicate ids, unqualified packs, lengths and labels', () => {
    expect(checkCatalog(settings)).toMatchObject(settings)
    expect(checkCatalog({ ...settings, rate: 1 }).rate).toBe(1)

    for (const data of [
      ...[undefined, false, '1', 1.1, 0, Infinity].map(rate => ({ ...settings, rate })),
      { ...settings, reason: 'invented' }, { ...settings, voices: [voice, voice] },
      { ...settings, reason: 'ready', selected: null },
      ...[{ id: '..' }, { label: '' }, { style: '' }, { style: '<a>' }, { style: 'X'.repeat(65) }, { state: 'ready' }, { bytes: 0 }, { preview: 1 }]
        .map(change => ({ ...settings, voices: [{ ...voice, ...change }] }))
    ]) {
      expect(() => checkCatalog(data)).toThrow()
    }
  })

  it('reads status without opening a mic, playback context or model watcher', async () => {
    const control = setup()
    const request = requestNativeVoices(route, 'list', '', control.signal)
    await vi.advanceTimersByTimeAsync(1)
    const live = sockets[0]!
    live.onopen!()
    expect(live.sent).toEqual([{ type: 'voice.catalog', epoch: expect.any(String), profile: 'work', locale: 'zh-CN', action: 'list', voice: '' }])
    live.post({ type: 'voice.catalog.status', ...settings })
    await expect(request).resolves.toMatchObject(settings)
    expect(live.close).toHaveBeenCalledOnce()
  })

  it('cancels an in-flight pack and never commits a late completion', async () => {
    const control = setup()
    const progress = vi.fn()
    const request = requestNativeVoices(route, 'download', 'adrian', control.signal, progress)
    await vi.advanceTimersByTimeAsync(1)
    const live = sockets[0]!
    live.onopen!()
    live.post({ type: 'voice.progress', received: 128, total: 2252800 })
    expect(progress).toHaveBeenCalledWith(128, 2252800)
    control.abort()
    live.post({ type: 'voice.staged' })
    await expect(request).rejects.toThrow()
    expect(live.sent).toHaveLength(1)
  })

  it('commits only the complete current pack once', async () => {
    const control = setup()
    const request = requestNativeVoices(route, 'download', 'adrian', control.signal)
    await vi.advanceTimersByTimeAsync(1)
    const live = sockets[0]!
    live.onopen!()
    live.post({ type: 'voice.progress', received: 2252800, total: 2252800 })
    live.post({ type: 'voice.staged' })
    expect(live.sent[1]).toEqual({ type: 'voice.commit', epoch: live.sent[0]!.epoch })
    live.post({ type: 'voice.installed' })
    await expect(request).resolves.toBeUndefined()
  })

  it.each([{ profile: 'other' }, { epoch: 'old' }, { model: 'untrusted' }, { voice: 'other' }])('refuses changed %o', async changed => {
    const control = setup()
    const request = requestNativeVoices(route, 'list', '', control.signal)
    await vi.advanceTimersByTimeAsync(1)
    sockets[0]!.onopen!()
    sockets[0]!.post({ type: 'voice.catalog.status', ...settings, ...changed })
    await expect(request).rejects.toThrow()
  })

  it.each(['end', 'revoke', 'blocked'])('releases verified preview resources at %s', async reason => {
    const control = setup()
    vi.useRealTimers()
    const channel = new Float32Array(2)
    let started!: () => void
    const playing = new Promise<void>(resolve => { started = resolve })

    const node = {
      connect: vi.fn(), disconnect: vi.fn(), onended: null as null | (() => void),
      start() {
        started()

        if (reason === 'blocked') { throw new Error('Output unavailable') }
      },
      stop: vi.fn(() => {
        if (reason === 'blocked') { throw new Error('Never started') }
      })
    }

    const close = vi.fn(async () => {})
    const create = vi.fn(() => ({ getChannelData: () => channel }))
    vi.stubGlobal('AudioContext', class {
      createBuffer = create
      close = close
      resume = async () => {}
      createBufferSource = () => node
    })
    const request = requestNativeVoices(route, 'preview', 'clara', control.signal)
    await vi.waitFor(() => expect(sockets).toHaveLength(1))
    const live = sockets[0]!
    live.onopen!()
    const data = new Int16Array([-32768, 16384]).buffer
    const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', data))
    const sha256 = Array.from(hash, byte => byte.toString(16).padStart(2, '0')).join('')
    live.post({ type: 'voice.preview', size: data.byteLength, sha256 })
    live.onmessage!({ data })
    await playing
    expect(create).toHaveBeenCalledWith(1, 2, 48000)
    expect(Array.from(channel)).toEqual([-1, 0.5])

    if (reason === 'end') {
      node.onended!()
      await expect(request).resolves.toBeUndefined()
    } else {
      if (reason === 'revoke') { live.onclose!() }
      await expect(request).rejects.toThrow()
    }

    expect(node.stop).toHaveBeenCalledTimes(reason === 'blocked' ? 0 : 1)
    expect(node.disconnect).toHaveBeenCalledOnce()
    expect(node.onended).toBeNull()
    expect(close).toHaveBeenCalledOnce()
    expect(live.close).toHaveBeenCalledOnce()
  })

  it('does not play a preview with a mismatched digest', async () => {
    const control = setup()
    const audio = vi.fn()
    vi.stubGlobal('AudioContext', audio)
    const request = requestNativeVoices(route, 'preview', 'clara', control.signal)
    await vi.advanceTimersByTimeAsync(1)
    const live = sockets[0]!
    live.onopen!()
    live.post({ type: 'voice.preview', size: 4, sha256: '0'.repeat(64) })
    live.onmessage!({ data: new ArrayBuffer(4) })
    await expect(request).rejects.toThrow()
    expect(audio).not.toHaveBeenCalled()
  })
})

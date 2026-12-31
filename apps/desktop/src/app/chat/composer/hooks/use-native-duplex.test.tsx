import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $nativeVoiceSupply } from '@/store/native-voice-preflight'
import { $connection } from '@/store/session'

import { useNativeDuplex } from './use-native-duplex'

const audio = vi.hoisted(() => ({
  close: vi.fn(), open: vi.fn(), mute: vi.fn(), play: vi.fn(), stop: vi.fn(), drain: vi.fn()
}))

const pane = vi.hoisted(() => ({ visible: true, draftReady: true }))
vi.mock('@/components/pane-shell/pane-visibility', () => ({ usePaneVisible: () => pane.visible }))
vi.mock('@/lib/native-duplex-audio', () => ({ DesktopAudio: class { constructor() { return audio } } }))
vi.mock('@/api/client', async () => ({
  $apiRequestScope: (await import('nanostores')).atom({ profile: 'work', connectionId: null })
}))
vi.mock('@/store/session', async () => ({ $connection: (await import('nanostores')).atom(null) }))
vi.mock('@/store/voice-live', async () => {
  const store = (await import('nanostores')).atom({ mode: 'local-duplex', inputMode: 'conversation', preference: 'follow-ui' })

  return { $voiceLiveStatus: store, currentVoiceStatus: () => store.get(), refreshVoiceLiveStatus: vi.fn(async () => {}) }
})
vi.mock('@/store/gateway', () => ({ activeGatewayProfileKey: () => 'work' }))
vi.mock('@/lib/platform', () => ({ isWindowsPlatform: () => true }))
vi.mock('../scope', () => ({ useComposerScope: () => ({ target: 'main' }) }))

class Wire {
  protocol = 'hermes-duplex-v1'
  readyState = 1
  close = vi.fn()
  sent: Record<string, unknown>[] = []
  onopen?: () => void
  onmessage?: (event: { data: string }) => void
  constructor() { sockets.push(this) }
  frames: ArrayBuffer[] = []
  send(value: string | ArrayBuffer) {
    if (typeof value === 'string') { this.sent.push(JSON.parse(value)) }
    else { this.frames.push(value) }
  }
  message(msg: object) {
    this.onmessage?.({ data: JSON.stringify({ ...this.sent[0], ...msg }) })
  }
  ready() {
    this.onopen?.()
    this.status('ready')
  }
  status(reason: 'ready' | 'busy') {
    this.message({
      type: 'voice.status', modelAvailability: 'available', instance: 'abc', language: 'zh', model: 'test', preference: 'follow-ui',
      ready: reason === 'ready', reason, inputHz: 16000, outputHz: 48000
    })
  }
}
const sockets: Wire[] = []

function nativeDesktop(create?: () => Promise<string | null>) {
  vi.useFakeTimers()
  vi.stubGlobal('WebSocket', Wire)
  const base = 'ws://127.0.0.1:5151/api/ws?native_dial='
  const conn = { wsUrl: base + 'unminted', profile: 'work', mode: 'local' }
  vi.stubGlobal('hermesDesktop', {
    getConnection: async () => conn,
    getGatewayWsUrl: async () => base + crypto.randomUUID() + '&ticket=one'
  })
  $connection.set(conn as NonNullable<ReturnType<typeof $connection.get>>)

  return renderHook((session: string) => useNativeDuplex(session, 'zh-CN', async () => {},
    create && !session && pane.draftReady ? { key: 'new', create } : undefined), { initialProps: create ? '' : 'a' })
}

afterEach(() => {
  cleanup()
  $nativeVoiceSupply.set(null)
  pane.visible = true
  pane.draftReady = true
  vi.unstubAllGlobals()
  vi.useRealTimers()
  vi.clearAllMocks()
  sockets.length = 0
})

describe('native voice on the current Composer', () => {
  it('retains one explicit request across actual cold preparation phases, without capture', async () => {
    const { result } = nativeDesktop()
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const socket = sockets[0]
    socket.onopen?.()

    const status = { type: 'voice.status', modelAvailability: 'unknown', instance: 'abc', language: 'zh',
      model: 'test', preference: 'follow-ui', ready: false, reason: 'starting', inputHz: 16000, outputHz: 48000 }

    act(() => socket.message({ ...status, preparation: 'inventory' }))
    act(() => expect(result.current.start()).toBe(true))
    expect(result.current.view?.preparation).toBe('inventory')
    act(() => socket.message({ ...status, modelAvailability: 'available', preparation: 'model' }))
    expect(result.current.view?.preparation).toBe('model')
    expect(socket.sent.map(msg => msg.type)).toEqual(['voice.watch'])
    expect(audio.open).not.toHaveBeenCalled()
    act(() => socket.message({ ...status, modelAvailability: 'available', ready: true, reason: 'ready' }))
    expect(socket.sent.map(msg => msg.type)).toEqual(['voice.watch', 'voice.start'])
    expect(audio.open).not.toHaveBeenCalled()
  })

  it('binds both manual clicks to their own call even when another chat repeats the frame number', async () => {
    const { result, rerender } = nativeDesktop()

    async function offer() {
      await act(async () => { await vi.advanceTimersByTimeAsync(2) })
      const wire = sockets.at(-1)!

      await act(async () => {
        wire.ready()
        result.current.start()
        wire.message({ type: 'voice.started', language: 'zh' })
        wire.message({ type: 'voice.controlHint', frame: 42 })
      })

      return wire
    }

    const previous = await offer()
    const oldHint = result.current.review
    act(() => oldHint('review'))
    expect(previous.sent.at(-1)).toMatchObject({ type: 'voice.reviewCancel', frame: 42 })
    act(() => previous.message({ type: 'voice.cancelReview', frame: 42 }))
    const oldDecision = result.current.review

    rerender('b')
    const current = await offer()
    expect(current).not.toBe(previous)
    act(() => oldHint('review'))
    expect(current.sent.at(-1)?.type).toBe('voice.start')
    act(() => result.current.review('review'))
    act(() => current.message({ type: 'voice.cancelReview', frame: 42 }))
    act(() => oldDecision(true))
    expect(current.sent.at(-1)?.type).toBe('voice.reviewCancel')
    act(() => result.current.review(false))
    expect(current.sent.at(-1)).toMatchObject({ type: 'voice.reject', frame: 42 })
    expect(audio.stop).not.toHaveBeenCalled()
  })

  it('releases the active epoch and watcher when a mounted pane hides', async () => {
    const { result, rerender } = nativeDesktop()
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    await act(async () => {
      sockets[0].ready()
      result.current.start()
      sockets[0].message({ type: 'voice.started', language: 'zh' })
    })
    expect(audio.open).toHaveBeenCalledOnce()
    pane.visible = false
    rerender('a')
    expect(audio.close).toHaveBeenCalledOnce()
    expect(sockets[0].close).toHaveBeenCalledOnce()
    expect(result.current.view?.ready).toBe(false)
    expect(result.current.start()).toBe(false)
    pane.visible = true
    rerender('a')
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    act(() => sockets[1].ready())
    expect(sockets[1].sent.map(msg => msg.type)).toEqual(['voice.watch'])
    expect(audio.open).toHaveBeenCalledOnce()
  })

  it('binds one deliberate click in a fresh chat to its first authenticated readiness only', async () => {
    const create = vi.fn(async () => 'created')
    const { result, rerender } = nativeDesktop(create)
    expect(create).not.toHaveBeenCalled()
    expect(result.current.canAttach).toBe(true)
    await act(async () => {
      expect(result.current.start()).toBe(true)
      expect(result.current.start()).toBe(false)
    })
    expect(create).toHaveBeenCalledOnce()
    expect(result.current.view).toMatchObject({ active: true, ready: false, capturing: false })
    rerender('created')
    await act(async () => { await vi.advanceTimersByTimeAsync(3) })
    const [wire] = sockets
    act(() => wire.ready())
    expect(wire.sent.map(msg => msg.type)).toEqual(['voice.watch', 'voice.start'])
    expect(wire.sent[1].session).toBe('created')
    expect(audio.open).not.toHaveBeenCalled()
    await act(async () => { wire.message({ type: 'voice.started', language: 'zh' }) })
    expect(audio.open).toHaveBeenCalledOnce()
  })

  it('retains the explicit draft Start across the creation-route transient', async () => {
    let complete!: (id: string) => void
    const { result, rerender } = nativeDesktop(() => new Promise(resolve => { complete = resolve }))
    act(() => { expect(result.current.start()).toBe(true) })
    pane.draftReady = false
    rerender('')
    expect(result.current.view?.active).toBe(true)
    await act(async () => { complete('created') })
    rerender('created')
    await act(async () => { await vi.advanceTimersByTimeAsync(3) })
    act(() => sockets[0].ready())
    expect(sockets[0].sent.map(msg => msg.type)).toEqual(['voice.watch', 'voice.start'])
    expect(audio.open).not.toHaveBeenCalled()
  })

  it('waits for both the real owner and the matching route when session creation resolves last', async () => {
    let complete!: (id: string) => void
    const { result, rerender } = nativeDesktop(() => new Promise(resolve => { complete = resolve }))
    act(() => { result.current.start() })
    rerender('created')
    await act(async () => { await vi.advanceTimersByTimeAsync(5) })
    const [wire] = sockets
    act(() => wire.ready())
    expect(wire.sent).toHaveLength(1)
    await act(async () => { complete('created') })
    expect(wire.sent.map(msg => msg.type)).toEqual(['voice.watch', 'voice.start'])
  })

  it.each(['end', 'hidden', 'different', 'timeout', 'loss'])(
    'cancels pending capture before a late fresh chat handshake after %s', async cause => {
      const { result, rerender } = nativeDesktop(async () => 'created')
      await act(async () => { expect(result.current.start()).toBe(true) })

      if (cause === 'end') { act(() => result.current.end()) }

      if (cause === 'hidden') {
        pane.visible = false
        rerender('')
        pane.visible = true
      }

      if (cause === 'different') { rerender('other') }

      if (cause === 'timeout') { await act(async () => { await vi.advanceTimersByTimeAsync(90_001) }) }
      rerender('created')
      await act(async () => { await vi.advanceTimersByTimeAsync(5) })
      const wire = sockets.at(-1)!

      if (cause === 'loss') {
        act(() => {
          wire.onopen?.()
          wire.message({ type: 'voice.status', modelAvailability: 'available', instance: 'abc', language: 'zh', model: 'test',
            preference: 'follow-ui', ready: false, reason: 'memory', inputHz: 16000, outputHz: 48000 })
        })
      }

      act(() => wire.ready())
      expect(wire.sent.some(msg => msg.type === 'voice.start')).toBe(false)
      expect(audio.open).not.toHaveBeenCalled()
      expect(result.current.view?.active).toBe(false)
    }
  )

  it('one deliberate click waits for one authenticated handshake and cannot follow a chat change with an open mic', async () => {
    const { result, rerender } = nativeDesktop()
    expect(result.current.canStart).toBe(true)
    act(() => { expect(result.current.start()).toBe(true) })
    expect(audio.open).not.toHaveBeenCalled()
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const [first] = sockets
    act(() => first.ready())
    expect(first.sent[0]).toMatchObject({ session: 'a', profile: 'work', locale: 'zh-CN' })
    expect(first.sent.map(msg => msg.type)).toEqual(['voice.watch', 'voice.start'])
    expect(audio.open).not.toHaveBeenCalled()
    await act(async () => {
      first.message({ type: 'voice.started', language: 'zh' })
    })
    expect(audio.open).toHaveBeenCalledOnce()
    rerender('b')
    expect(audio.close).toHaveBeenCalledOnce()
    expect(result.current.view?.ready).toBe(false)
    await act(async () => { await vi.advanceTimersByTimeAsync(5) })
    act(() => sockets[1].ready())
    expect(sockets[1].sent).toHaveLength(1)
    expect(sockets[1].sent[0]).toMatchObject({ type: 'voice.watch', session: 'b' })
    expect(audio.open).toHaveBeenCalledOnce()
  })

  it('keeps one explicit cold Start through sixty seconds of authenticated readiness heartbeats', async () => {
    const { result } = nativeDesktop()
    act(() => { expect(result.current.start()).toBe(true) })
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const [wire] = sockets
    wire.onopen?.()

    for (let i = 0; i < 21; i++) {
      await act(async () => {
        wire.message({ type: 'voice.status', modelAvailability: 'available', instance: 'abc', language: 'zh', model: 'test',
          preference: 'follow-ui', ready: false, reason: 'starting', inputHz: 16000, outputHz: 48000 })
        await vi.advanceTimersByTimeAsync(3000)
      })
      expect(result.current.view?.active).toBe(true)
    }

    expect(audio.open).not.toHaveBeenCalled()
    act(() => wire.ready())
    expect(wire.sent.filter(msg => msg.type === 'voice.start')).toHaveLength(1)
    await act(async () => { wire.message({ type: 'voice.started', language: 'zh' }) })
    expect(audio.open).toHaveBeenCalledOnce()
  })

  it('passively observes the selected Chat before the first gesture without starting capture', async () => {
    const { result } = nativeDesktop()
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const [wire] = sockets
    act(() => wire.ready())
    const connection = $connection.get()!
    act(() => $connection.set({ ...connection, logs: ['new presentation snapshot'], isMaximized: true }))
    await act(async () => { await vi.advanceTimersByTimeAsync(5) })
    expect(sockets).toHaveLength(1)
    expect(wire.sent.map(msg => msg.type)).toEqual(['voice.watch'])
    expect(result.current.view).toMatchObject({ ready: true, active: false })
    expect(audio.open).not.toHaveBeenCalled()
  })

  it('keeps the single cold Start across equivalent connection and window descriptor publications', async () => {
    const { result } = nativeDesktop()
    const connection = $connection.get()!
    // The first Start's render and the connection republish can be one batch.
    act(() => {
      expect(result.current.start()).toBe(true)
      $connection.set({ ...connection, logs: ['new snapshot'], isMaximized: true })
    })
    expect(result.current.view).toMatchObject({ active: true, ready: false, capturing: false })
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const [wire] = sockets
    act(() => $connection.set({ ...connection, nativeOverlayWidth: 3, windowButtonPosition: { x: 7, y: 4 } }))
    act(() => wire.ready())
    expect(sockets).toHaveLength(1)
    expect(wire.sent.map(msg => msg.type)).toEqual(['voice.watch', 'voice.start'])
    expect(audio.open).not.toHaveBeenCalled()
    await act(async () => { wire.message({ type: 'voice.started', language: 'zh' }) })
    expect(audio.open).toHaveBeenCalledOnce()
    act(() => $connection.set({ ...connection, logs: ['later snapshot'] }))
    expect(result.current.view?.capturing).toBe(true)
    expect(wire.close).not.toHaveBeenCalled()
  })

  it.each(['instance', 'authority', 'visibility'])(
    'cancels the earlier cold Start on actual descriptor %s change at the same endpoint', async changed => {
      const { result } = nativeDesktop()
      const base = $connection.get()!
      const gatewayEndpoint = { profile_id: 'work', instance_id: 'alpha', authority_epoch: 7 }
      const first = { ...base, gatewayEndpoint, isVisible: true }
      act(() => $connection.set(first))
      await act(async () => { await vi.advanceTimersByTimeAsync(2) })
      const oldWire = sockets.at(-1)!
      const oldStart = result.current.start
      act(() => { expect(oldStart()).toBe(true) })

      const replacement = changed === 'instance' ? { ...first, gatewayEndpoint: { ...gatewayEndpoint, instance_id: 'beta' } }
        : changed === 'authority' ? { ...first, gatewayEndpoint: { ...gatewayEndpoint, authority_epoch: 8 } }
          : { ...first, isVisible: false }

      act(() => $connection.set(replacement))
      await act(async () => { await vi.advanceTimersByTimeAsync(2) })
      const newWire = sockets.at(-1)!
      expect(newWire).not.toBe(oldWire)
      expect(oldWire.close).toHaveBeenCalledOnce()
      act(() => newWire.ready())
      act(() => { expect(oldStart()).toBe(false) })
      expect(newWire.sent.map(msg => msg.type)).toEqual(['voice.watch'])
      expect(audio.open).not.toHaveBeenCalled()
    }
  )

  it('preserves authority identity when nested IPC descriptor keys are reordered', async () => {
    const { result } = nativeDesktop()
    const base = $connection.get()!
    const first = { ...base, gatewayEndpoint: { profile_id: 'work', instance_id: 'alpha', authority_epoch: 7 } }
    act(() => $connection.set(first))
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const wire = sockets.at(-1)!
    act(() => { expect(result.current.start()).toBe(true) })
    act(() => $connection.set({ ...base, gatewayEndpoint: { authority_epoch: 7, instance_id: 'alpha', profile_id: 'work' } } as typeof first))
    act(() => wire.ready())
    expect(wire.sent.map(msg => msg.type)).toEqual(['voice.watch', 'voice.start'])
    expect(audio.open).not.toHaveBeenCalled()
  })

  it('retains one warm restart gesture after End before the new observer view commits', async () => {
    const { result } = nativeDesktop()
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const [first] = sockets
    await act(async () => {
      first.ready()
      result.current.start()
      first.message({ type: 'voice.started', language: 'zh' })
    })
    expect(audio.open).toHaveBeenCalledOnce()

    // The previously rendered callback still sees ready until React commits
    // End. The actual LocalVoice owner has already been synchronously retired.
    const oldStart = result.current.start
    act(() => {
      result.current.end()
      expect(oldStart()).toBe(true)
      expect(oldStart()).toBe(false)
    })
    expect(first.sent.at(-1)?.type).toBe('voice.end')
    expect(audio.close).toHaveBeenCalledOnce()
    expect(first.close).not.toHaveBeenCalled()
    act(() => first.message({ type: 'voice.ended', reason: 'user', transcriptionState: 'queued' }))
    expect(first.close).toHaveBeenCalledOnce()
    expect(result.current.view).toMatchObject({ active: true, ready: false, capturing: false })
    await act(async () => { await vi.advanceTimersByTimeAsync(205) })
    const second = sockets[1]
    act(() => second.ready())
    expect(second.sent.map(msg => msg.type)).toEqual(['voice.watch', 'voice.start'])
    expect(audio.open).toHaveBeenCalledOnce()
    await act(async () => { second.message({ type: 'voice.started', language: 'zh' }) })
    expect(audio.open).toHaveBeenCalledTimes(2)
    expect(first.close).toHaveBeenCalledOnce()
    expect(audio.close).toHaveBeenCalledOnce()
    expect(second.close).not.toHaveBeenCalled()
    expect(result.current.view).toMatchObject({ active: true, capturing: true })
  })

  it('accepts a restart during lease release and ignores the old End acknowledgement during capture', async () => {
    const { result } = nativeDesktop()
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const [first] = sockets
    await act(async () => {
      first.ready()
      result.current.start()
      first.message({ type: 'voice.started', language: 'zh' })
    })
    act(() => result.current.end())
    expect(audio.close).toHaveBeenCalledOnce()
    expect(result.current.canStart).toBe(true)
    await act(async () => { await vi.advanceTimersByTimeAsync(205) })
    const second = sockets[1]
    act(() => {
      second.onopen?.()
      second.status('busy')
    })
    expect(result.current.canStart).toBe(true)
    act(() => { expect(result.current.start()).toBe(true) })
    expect(second.sent.map(msg => msg.type)).toEqual(['voice.watch'])
    act(() => second.status('ready'))
    expect(second.sent.map(msg => msg.type)).toEqual(['voice.watch', 'voice.start'])
    await act(async () => second.message({ type: 'voice.started', language: 'zh' }))
    act(() => first.message({ type: 'voice.ended', reason: 'user', transcriptionState: 'queued' }))
    expect(result.current.view).toMatchObject({ active: true, capturing: true, phase: 'listening' })
    expect(audio.open).toHaveBeenCalledTimes(2)
    expect(audio.close).toHaveBeenCalledOnce()
  })

  it('does not queue a Start on a busy device without a local End', async () => {
    const { result } = nativeDesktop()
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    act(() => {
      sockets[0].onopen?.()
      sockets[0].status('busy')
    })
    expect(result.current.canStart).toBe(false)
    act(() => { expect(result.current.start()).toBe(false) })
    act(() => sockets[0].status('ready'))
    expect(sockets[0].sent.map(msg => msg.type)).toEqual(['voice.watch'])
  })

  it('refuses an old session Start callback after another Chat becomes ready', async () => {
    const { result, rerender } = nativeDesktop()
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    act(() => sockets[0].ready())
    const oldStart = result.current.start

    rerender('b')
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const second = sockets[1]
    act(() => second.ready())
    act(() => { expect(oldStart()).toBe(false) })
    expect(second.sent.map(msg => msg.type)).toEqual(['voice.watch'])
    expect(audio.open).not.toHaveBeenCalled()

    act(() => { expect(result.current.start()).toBe(true) })
    expect(second.sent.map(msg => msg.type)).toEqual(['voice.watch', 'voice.start'])
    expect(second.sent[1].session).toBe('b')
  })

  it.each(['end', 'memory', 'transport'])(
    'clears a queued warm restart on %s without auto-capture on a later ready', async cause => {
      const { result } = nativeDesktop()
      await act(async () => { await vi.advanceTimersByTimeAsync(2) })
      const [first] = sockets
      await act(async () => {
        first.ready()
        result.current.start()
        first.message({ type: 'voice.started', language: 'zh' })
      })
      expect(audio.open).toHaveBeenCalledOnce()

      act(() => {
        const readyStart = result.current.start
        result.current.end()
        expect(readyStart()).toBe(true)
      })

      if (cause === 'end') { act(() => result.current.end()) }

      if (cause === 'transport') {
        const conn = $connection.get()
        act(() => $connection.set(null))
        act(() => $connection.set(conn))
      }

      await act(async () => { await vi.advanceTimersByTimeAsync(205) })
      const wire = sockets.at(-1)!

      if (cause === 'memory') {
        act(() => {
          wire.onopen?.()
          wire.message({ type: 'voice.status', modelAvailability: 'available', instance: 'abc', language: 'zh', model: 'test',
            preference: 'follow-ui', ready: false, reason: 'memory', inputHz: 16000, outputHz: 48000 })
        })
      }

      act(() => wire.ready())
      expect(wire.sent.some(msg => msg.type === 'voice.start')).toBe(false)
      expect(audio.open).toHaveBeenCalledOnce()
    }
  )

  it.each(['stalled', 'non-finite'] as const)(
    'retires %s microphone delivery despite healthy status and fences old frames until explicit restart', async failure => {
      const { result } = nativeDesktop()
      await act(async () => { await vi.advanceTimersByTimeAsync(2) })
      const [first] = sockets
      await act(async () => {
        first.ready()
        expect(result.current.start()).toBe(true)
        first.message({ type: 'voice.started', language: 'zh' })
      })
      const send = audio.open.mock.calls[0][0]
      const silence = new Float32Array(1280)

      // Quiet PCM is still progress and must not time out. Status alone isn't PCM.
      for (let i = 0; i < 28; i++) {
        await act(async () => {
          send(silence)
          await vi.advanceTimersByTimeAsync(80)
        })
      }

      expect(result.current.view?.capturing).toBe(true)
      expect(first.frames).toHaveLength(28)

      if (failure === 'stalled') {
        for (let i = 0; i < 5; i++) {
          await act(async () => {
            first.status('ready')
            await vi.advanceTimersByTimeAsync(400)
          })
        }
      } else {
        act(() => send(new Float32Array(1280).fill(NaN)))
      }

      const reason = failure === 'stalled' ? 'overload' : 'microphone'
      expect(result.current.view).toMatchObject({ active: false, capturing: false, reason })
      expect(audio.close).toHaveBeenCalledOnce()
      expect(first.close).toHaveBeenCalledOnce()
      await act(async () => { await vi.advanceTimersByTimeAsync(1100) })
      const second = sockets[1]
      act(() => second.ready())
      expect(result.current.view).toMatchObject({ active: false, ready: true, warning: reason })
      expect(second.sent).toHaveLength(1)
      expect(second.sent[0].epoch).not.toEqual(first.sent[0].epoch)
      expect(audio.open).toHaveBeenCalledOnce()

      await act(async () => {
        expect(result.current.start()).toBe(true)
        second.message({ type: 'voice.started', language: 'zh' })
      })
      act(() => {
        send(silence)
        first.message({ type: 'voice.finished', generation: 1 })
        first.status('busy')
        audio.open.mock.calls[1][0](silence)
      })
      expect(result.current.view).toMatchObject({ active: true, capturing: true })
      expect(first.frames).toHaveLength(28)
      expect(second.frames).toHaveLength(1)
      expect(new DataView(second.frames[0]).getUint32(0, true)).toBe(0)
      expect(second.sent.filter(message => message.type === 'voice.start')).toHaveLength(1)
      expect(audio.play).not.toHaveBeenCalled()
    }
  )

  it('keeps a microphone refusal visible on passive recovery until a deliberate Start', async () => {
    const { result } = nativeDesktop()
    audio.open.mockRejectedValueOnce(new Error('denied'))
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const [first] = sockets
    await act(async () => {
      first.ready()
      result.current.start()
      first.message({ type: 'voice.started', language: 'zh' })
    })
    expect(result.current.view?.reason).toBe('microphone')
    await act(async () => { await vi.advanceTimersByTimeAsync(1500) })
    act(() => sockets[1].ready())
    expect(audio.open).toHaveBeenCalledOnce()
    expect(result.current.view).toMatchObject({ active: false, ready: true, warning: 'microphone' })
    expect(sockets[1].sent).toHaveLength(1)
    act(() => { expect(result.current.start()).toBe(true) })
    expect(result.current.view?.warning).toBeUndefined()
  })

  it('ends immediately on a transport change and waits for another explicit Start after recovery', async () => {
    const { result } = nativeDesktop()
    await act(async () => { await vi.advanceTimersByTimeAsync(2) })
    const [first] = sockets
    await act(async () => {
      first.ready()
      result.current.start()
      first.message({ type: 'voice.started', language: 'zh' })
    })
    expect(result.current.view?.capturing).toBe(true)
    act(() => first.message({
      type: 'voice.status', modelAvailability: 'available', instance: 'abc', language: 'zh', model: 'test', preference: 'follow-ui',
      ready: false, reason: 'memory', inputHz: 16000, outputHz: 48000
    }))
    expect(result.current.view).toMatchObject({ ready: false, reason: 'memory', active: false })
    expect(audio.close).toHaveBeenCalledOnce()
    await act(async () => { await vi.advanceTimersByTimeAsync(4000) })
    act(() => sockets[1].ready())
    expect(result.current.view).toMatchObject({ ready: true, active: false })
    expect(audio.open).toHaveBeenCalledOnce()
    act(() => $connection.set(null))
    expect(sockets[1].close).toHaveBeenCalled()
    expect(result.current.view?.ready).toBe(false)
  })
})

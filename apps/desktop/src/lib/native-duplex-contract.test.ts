import { describe, expect, it } from 'vitest'

import { nativeModelLabel } from '@/i18n/native-voice'

import {
  acceptNativeStatus,
  acceptNativeTranscript,
  decodeVoicePacket,
  NATIVE_MODEL_INVENTORY,
  nativeDial,
  NativeFrames,
  nativePreparations,
  resolveNativeVoiceLanguage
} from './native-duplex-contract'

const owner = { profile: 'work', session: 'chat-3', epoch: 'f0e9d222-8c31-4298-9755-03611a4a17f2' }

const ready = {
  type: 'voice.status', ...owner, ready: true, reason: 'ready', language: 'zh', modelAvailability: 'available',
  model: 'voice-v1', instance: 'runtime-a', preference: 'follow-ui', inputHz: 16000, outputHz: 48000
}

describe('native duplex boundaries', () => {
  it('requires a real ready handshake on the selected chat and never silently chooses English', () => {
    expect(resolveNativeVoiceLanguage('zh-Hant-TW', 'follow-ui')).toBe('zh')
    expect(resolveNativeVoiceLanguage('en_US', 'follow-ui')).toBe('en')
    expect(resolveNativeVoiceLanguage('fr', 'follow-ui')).toBeNull()
    expect(resolveNativeVoiceLanguage('fr', 'zh')).toBe('zh')
    expect(acceptNativeStatus(ready, owner, 'zh')).toMatchObject({ ready: true })

    for (const wrong of [
      { profile: 'other' }, { session: 'other' }, { epoch: 'old' }, { instance: '' },
      { reason: 'memory' }, { language: 'en' }, { outputHz: 24000 }, { ready: 'true' },
      { type: 'tool_call' }, { modelAvailability: 'unknown' }, { modelAvailability: 'unavailable' }
    ]) {
      expect(acceptNativeStatus({ ...ready, ...wrong }, owner, 'zh')).toBeNull()
    }

    expect(acceptNativeStatus({ ...ready, ready: false, reason: 'playback' }, owner, 'zh')).toBeNull()
    expect(acceptNativeStatus({ ...ready, ready: false, reason: 'memory' }, owner, 'zh'))
      .toMatchObject({ ready: false, reason: 'memory' })
  })

  it('never treats dictation startup as duplex readiness', () => {
    expect(nativePreparations).toEqual(['inventory', 'resources', 'model'])
    expect(acceptNativeStatus({ ...ready, preparation: 'witness' }, owner, 'zh')).toBeNull()
  })

  it('offers the single-use grant as a subprotocol on exactly the existing local dial', () => {
    const url = 'ws://127.0.0.1:15755/api/ws?native_dial=' + owner.epoch
    const dial = nativeDial(url + '&ticket=example_42', 'ws://127.0.0.1:15755/api/ws')
    expect(dial.url).toBe(url)
    expect(dial.protocols).toEqual(['hermes-gateway-v1', 'hermes-duplex-v1', 'hermes-gateway-ticket.example_42'])

    for (const invalid of [url, url + '&ticket=x&ticket=y', url + '&token=x&ticket=y',
      url.replace('127.0.0.1', 'example.org') + '&ticket=x',
      url.replace('15755', '15756') + '&ticket=x', url.replace('/api/ws', '/other') + '&ticket=x']) {
      expect(() => nativeDial(invalid, url)).toThrow()
    }
  })

  it('measures the exact 80 ms input PCM across callback boundaries and zeroes a muted capture', () => {
    const frames = new NativeFrames()
    const half = new Float32Array(640).fill(0.125)
    expect(frames.push(half, false)).toEqual([])
    const [first] = frames.push(half, false)
    expect(first.packet.byteLength).toBe(2564)
    expect(new DataView(first.packet).getUint32(0, true)).toBe(0)
    expect(new DataView(first.packet).getInt16(4, true)).toBe(4096)
    expect(first.level).toBeCloseTo(16 / 42)
    expect(frames.push(half, false)).toEqual([])
    const [muted] = frames.push(half, true)
    expect(new DataView(muted.packet).getUint32(0, true)).toBe(1)
    expect(new Uint8Array(muted.packet, 4).some(Boolean)).toBe(false)
    expect(muted.level).toBe(0)
    expect(frames.push(new Float32Array(1280), false)[0].level).toBe(0)
  })

  it('rejects malformed, old-turn and reordered output before playout', () => {
    const frame = new ArrayBuffer(8 + 7680 * 2)
    const header = new DataView(frame)
    header.setUint32(0, 4, true)
    header.setUint32(4, 17, true)
    header.setInt16(8, -4096, true)
    expect(decodeVoicePacket(frame, 4, 17)[0]).toBe(-0.125)
    const fast = frame.slice(0, 8 + 6400 * 2)
    expect(decodeVoicePacket(fast, 4, 17)).toHaveLength(6400)
    expect(() => decodeVoicePacket(fast.slice(0, -2), 4, 17)).toThrow()
    expect(() => decodeVoicePacket(frame, 5, 17)).toThrow()
    expect(() => decodeVoicePacket(frame, 4, 18)).toThrow()
    expect(() => decodeVoicePacket(frame.slice(0, 11), 4, 17)).toThrow()
  })
})


describe('native post-session wire', () => {
  it('keeps known native model display distinct from readiness and different inventory', () => {
    const native = { ready: false, reason: 'starting' as const, modelAvailability: 'unknown' as const,
      preference: 'follow-ui' as const, language: null }

    expect(nativeModelLabel('zh', native)).toContain('SemantierLive 4B')
    expect(nativeModelLabel('zh', native)).toContain('尚未核验')
    expect(nativeModelLabel('en', { ...native, model: NATIVE_MODEL_INVENTORY,
      displayName: 'AmphionLive 4B' })).toContain('SemantierLive 4B')
    expect(nativeModelLabel('en', { ...native, model: 'different' })).not.toContain('SemantierLive 4B')
  })

  it('requires real status and channel enum strings, not coercible JSON values', () => {
    const receipt = {
      epoch: 'a'.repeat(32), ended_at: 1, status: 'completed',
      segments: [{ offset_ms: 0, channel: 'microphone', text: 'fixture', boundary_known: true }],
      partial: false, retain_original: false
    }

    expect(acceptNativeTranscript(receipt)).toEqual(receipt)
    expect(acceptNativeTranscript({ ...receipt, status: ['completed'] })).toBeUndefined()
    expect(acceptNativeTranscript({ ...receipt, segments: [{ ...receipt.segments[0], channel: ['microphone'] }] })).toBeUndefined()
  })
})

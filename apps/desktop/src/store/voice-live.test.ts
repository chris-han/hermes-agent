import { describe, expect, it, vi } from 'vitest'

const request = vi.fn(async (_profile: string, _method: string, _params?: Record<string, unknown>) => undefined)

vi.mock('@/store/gateway', () => ({
  activeGatewayProfileKey: () => 'work',
  requestGatewayForProfile: request
}))

let connection = 'local'
const read = vi.fn().mockResolvedValue(null)
vi.mock('@/api/client', () => ({ getApiRequestConnection: () => connection }))
vi.mock('@/lib/voice-live', () => ({ fetchVoiceLiveStatus: (...args: unknown[]) => read(...args) }))

const {
  $voiceLiveStatus, $savingVoiceChoice, refreshVoiceLiveStatus, selectedVoiceChatMode, setNativeVoicePreference, setVoiceChatMode, setVoiceInputMode
} = await import('./voice-live')

describe('setVoiceChatMode', () => {
  it('saves the chosen microphone action separately from the conversation engine', async () => {
    const status = { mode: 'local-duplex', preference: 'zh', inputMode: 'dictation', available: false }
    read.mockResolvedValueOnce(status)
    await setVoiceInputMode('dictation')
    expect(request).toHaveBeenCalledWith('work', 'config.set', { key: 'voice.input_mode', value: 'dictation' })
    expect($voiceLiveStatus.get()).toMatchObject(status)
  })

  it('holds the microphone while a profile choice is being committed and read back', async () => {
    let done!: (status: object) => void
    const reply = new Promise(resolve => { done = resolve })
    read.mockReturnValueOnce(reply)
    const change = setVoiceInputMode('conversation')
    await Promise.resolve()
    expect($savingVoiceChoice.get()).toBe(true)
    done({ mode: 'local-duplex', inputMode: 'conversation' })
    await change
    expect($savingVoiceChoice.get()).toBe(false)
  })

  it('keeps the local choice when it is unavailable and re-reads an explicit language on the owner', async () => {
    const selected = { mode: 'local-duplex', preference: 'zh', available: false }
    read.mockResolvedValueOnce(selected)
    await setNativeVoicePreference('zh')

    expect(request).toHaveBeenCalledWith('work', 'config.set', { key: 'voice.local_duplex_language', value: 'zh' })
    expect(selectedVoiceChatMode()).toBe('local-duplex')
    expect($voiceLiveStatus.get()).toMatchObject(selected)
  })

  it('isolates a delayed read from another connection even if the profile name is the same', async () => {
    let finish!: (status: object) => void
    read.mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
    const old = refreshVoiceLiveStatus()
    connection = 'next'
    read.mockResolvedValueOnce({ mode: 'local-duplex' })
    await refreshVoiceLiveStatus()
    finish({ mode: 'chained' })
    await old
    expect(selectedVoiceChatMode()).toBe('local-duplex')
  })

  it('routes the write through the viewed profile, not the bare active socket', async () => {
    await setVoiceChatMode('gpt-live')

    // `config.set` is profile-scoped on the backend: an unscoped write on the
    // shared-primary route edits the LAUNCH profile's config.yaml (#125969 class).
    expect(request).toHaveBeenCalledWith('work', 'config.set', { key: 'voice.voice_chat_mode', value: 'gpt-live' })
  })
})

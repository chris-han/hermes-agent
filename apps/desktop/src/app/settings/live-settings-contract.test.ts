import { describe, expect, it } from 'vitest'

import { legacyLiveSettingsSearch, liveFieldVisible } from './live-settings-contract'

describe('Voice > Live settings', () => {
  it('does not offer cloud voice ids as native voice choices', () => {
    expect(liveFieldVisible('voice.voice_chat_mode', 'local-duplex')).toBe(true)
    expect(liveFieldVisible('voice.gpt_live.voice', 'local-duplex')).toBe(false)
    expect(liveFieldVisible('voice.gpt_live.instructions', 'chained')).toBe(false)
    expect(liveFieldVisible('voice.gpt_live.voice', 'gpt-live')).toBe(true)
    expect(liveFieldVisible('tts.openai.voice', 'gpt-live')).toBe(false)
  })

  it('preserves a field deep link without redirecting unrelated Voice controls', () => {
    const relocated = new URLSearchParams(legacyLiveSettingsSearch('?tab=config%3Avoice&page=conversation&field=voice.gpt_live.voice&profile=p')!)
    expect(relocated.get('tab')).toBe('config:voice')
    expect(relocated.get('profile')).toBe('p')
    expect(relocated.get('field')).toBe('voice.gpt_live.voice')
    expect(relocated.get('page')).toBe('live')
    expect(legacyLiveSettingsSearch('?tab=config%3Avoice&page=transcription&field=stt.provider')).toBeNull()
    expect(legacyLiveSettingsSearch('?' + relocated.toString())).toBeNull()
  })

  it.each(['', '&page=general', '&page=general&field=voice.voice_chat_mode'])('keeps a saved standalone link %s', suffix => {
    const relocated = new URLSearchParams(legacyLiveSettingsSearch('?tab=config%3Alive&profile=work' + suffix)!)
    expect(relocated.get('tab')).toBe('config:voice')
    expect(relocated.get('page')).toBe('live')
    expect(relocated.get('profile')).toBe('work')

    if (suffix.includes('field=')) { expect(relocated.get('field')).toBe('voice.voice_chat_mode') }
    expect(legacyLiveSettingsSearch('?' + relocated.toString())).toBeNull()
  })

})

import { describe, expect, it } from 'vitest'

import { legacyLiveSettingsSearch, liveFieldVisible } from './live-settings-contract'

describe('standalone Live settings', () => {
  it('does not offer cloud voice ids as native voice choices', () => {
    expect(liveFieldVisible('voice.voice_chat_mode', 'local-duplex')).toBe(true)
    expect(liveFieldVisible('voice.gpt_live.voice', 'local-duplex')).toBe(false)
    expect(liveFieldVisible('voice.gpt_live.instructions', 'chained')).toBe(false)
    expect(liveFieldVisible('voice.gpt_live.voice', 'gpt-live')).toBe(true)
    expect(liveFieldVisible('tts.openai.voice', 'gpt-live')).toBe(false)
  })

  it('preserves a field deep link without redirecting unrelated Voice controls', () => {
    const relocated = new URLSearchParams(legacyLiveSettingsSearch('?tab=config%3Avoice&page=conversation&field=voice.gpt_live.voice&profile=p')!)
    expect(relocated.get('tab')).toBe('config:live')
    expect(relocated.get('profile')).toBe('p')
    expect(relocated.get('field')).toBe('voice.gpt_live.voice')
    expect(relocated.get('page')).toBe('general')
    expect(legacyLiveSettingsSearch('?tab=config%3Avoice&page=transcription&field=stt.provider')).toBeNull()
    expect(legacyLiveSettingsSearch('?tab=config%3Alive&field=voice.gpt_live.voice')).toBeNull()
  })

})

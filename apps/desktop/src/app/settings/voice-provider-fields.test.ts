import { describe, expect, it } from 'vitest'

import { FREE_INPUT_KEYS, SECTIONS } from './constants'
import { voiceProviderKeys } from './voice-provider-fields'

const voiceKeys = SECTIONS.find(s => s.id === 'voice')?.keys ?? []
const liveKeys = SECTIONS.find(s => s.id === 'live')?.keys ?? []

describe('voiceProviderKeys', () => {
  it('covers every built-in TTS provider the Capabilities picker offers', () => {
    // Every provider key the backend TOOL_CATEGORIES["tts"] rows can carry
    // (tts_provider values) must resolve to at least one config field, so the
    // Capabilities panel never renders a silently-empty settings block.
    for (const provider of [
      'edge',
      'openai',
      'xai',
      'elevenlabs',
      'mistral',
      'gemini',
      'kittentts',
      'piper',
      'deepinfra',
      'minimax'
    ]) {
      expect(voiceProviderKeys('tts', provider).length, provider).toBeGreaterThan(0)
    }
  })

  it('scopes to the exact provider segment (no prefix bleed)', () => {
    expect(voiceProviderKeys('tts', 'mini')).toEqual([])
    expect(voiceProviderKeys('stt', 'openai')).toEqual(['stt.openai.model', 'stt.openai.streaming_model'])
  })
})

describe('voice field option coverage', () => {
  it('puts every free-input voice field in exactly its owning settings section', () => {
    for (const key of FREE_INPUT_KEYS) {
      const live = key.startsWith('voice.gpt_live.')
      expect(live ? liveKeys : voiceKeys, key).toContain(key)
      expect(live ? voiceKeys : liveKeys, key).not.toContain(key)
    }
  })
})

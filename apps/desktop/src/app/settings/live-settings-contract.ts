/** A separate Live surface; ordinary STT/TTS config remains owned by Voice. */
export const LIVE_FIELDS = ['voice.voice_chat_mode', 'voice.gpt_live.voice', 'voice.gpt_live.instructions'] as const

/** Cloud voice IDs are not native SemantierLive voice IDs. */
export function liveFieldVisible(key: string, mode: unknown): boolean {
  if (key === LIVE_FIELDS[0]) { return true }
  const normalized = typeof mode === 'string' ? mode.trim().toLowerCase().replaceAll('_', '-') : ''

  return (normalized === 'gpt-live' || normalized === 'gptlive' || normalized === 'live') &&
    (key === LIVE_FIELDS[1] || key === LIVE_FIELDS[2])
}

/** Preserve old deep links to fields moved out of Voice. Never rewrite STT/TTS links. */
export function legacyLiveSettingsSearch(search: string): string | null {
  const params = new URLSearchParams(search)

  if (params.get('tab') !== 'config:voice' ||
      !LIVE_FIELDS.some(field => field === params.get('field'))) { return null }

  params.set('tab', 'config:live')
  params.set('page', 'general')

  return '?' + params.toString()
}

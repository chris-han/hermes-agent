/** Schema fields rendered on Voice > Live. The scoped controls have their own rows. */
export const LIVE_FIELDS = ['voice.voice_chat_mode', 'voice.gpt_live.voice', 'voice.gpt_live.instructions'] as const
export const liveVoiceControl = 'voice.local_duplex_voice'
export const LIVE_CONTROLS = ['voice.local_duplex_rate', liveVoiceControl, 'stt.post_model', 'stt.post_session'] as const

/** Cloud voice IDs are not native SemantierLive voice IDs. */
export function liveFieldVisible(key: string, mode: unknown): boolean {
  if (key === LIVE_FIELDS[0]) { return true }
  const normalized = typeof mode === 'string' ? mode.trim().toLowerCase().replaceAll('_', '-') : ''

  return (normalized === 'gpt-live' || normalized === 'gptlive' || normalized === 'live') &&
    (key === LIVE_FIELDS[1] || key === LIVE_FIELDS[2])
}

/** Preserve standalone bookmarks and older Voice field links, including profile and search targets. */
export function legacyLiveSettingsSearch(search: string): string | null {
  const params = new URLSearchParams(search)

  const tab = params.get('tab')

  if (tab !== 'config:live' && (tab !== 'config:voice' || params.get('page') === 'live' ||
      !LIVE_FIELDS.some(field => field === params.get('field')))) { return null }

  params.set('tab', 'config:voice')
  params.set('page', 'live')

  return '?' + params.toString()
}

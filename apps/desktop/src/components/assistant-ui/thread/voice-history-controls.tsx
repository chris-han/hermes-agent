import { useI18n } from '@/i18n'

import { useTranscriptWindow } from './transcript-window'

/** Independent receipt paging, never consumes the physical Chat history cursor. */
export function VoiceHistoryControls() {
  const { voiceHistory } = useTranscriptWindow()
  const { locale } = useI18n()
  if (!voiceHistory || (!voiceHistory.hasOlder && !voiceHistory.loading && !voiceHistory.error)) { return null }
  const zh = /^zh(?:[-_]|$)/i.test(locale)
  return <div className="py-1 text-xs text-muted-foreground" data-slot="voice-history-controls">
    {voiceHistory.loading ? <span role="status">{zh ? '载入语音会话…' : 'Loading voice sessions…'}</span>
      : voiceHistory.error ? <span role="status">{zh ? '语音会话记录暂时不可用' : 'Voice session history unavailable'}</span>
        : <button className="cursor-pointer hover:text-foreground focus-visible:outline" onClick={() => void voiceHistory.loadOlder()}
          type="button">{zh ? '更早的语音会话' : 'Earlier voice sessions'}</button>}
  </div>
}

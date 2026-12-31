import { useActivityDock } from '@/components/chat/composer-activity'
import { useI18n } from '@/i18n'

import { DirectAgentAvatar } from './agent-avatar'

/** Actual native playback phase only; not a synthetic assistant message. */
export function NativeVoiceSpeaking({ enabled }: { enabled: boolean }) {
  const dock = useActivityDock()
  const { locale } = useI18n()
  if (!enabled || !dock) { return null }
  const speaking = dock.voiceActive && dock.nativeAssistantSpeaking
  const preparing = dock.voiceActive && dock.nativeAssistantPreparing
  const pending = dock.nativeTranscriptPending
  if (!speaking && !preparing && !pending) { return null }
  const zh = /^zh(?:[-_]|$)/i.test(locale)
  return <div
    className="flex min-w-0 flex-col self-start py-1"
    data-slot="native-voice-speaking"
    data-voice-reply={speaking || preparing ? '' : undefined}
    role="status"
  >
    {(speaking || preparing) && <><DirectAgentAvatar /><span className="text-xs text-muted-foreground">{speaking
      ? (zh ? '助手语音回复播放中' : 'Assistant voice reply playing')
      : (zh ? '助手准备播报' : 'Assistant preparing playback')}</span></>}
    {pending && <span className="text-xs text-muted-foreground">{zh ? '语音会话 · 转写中…' : 'Voice session · Transcribing…'}</span>}
  </div>
}

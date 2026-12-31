import { useState } from 'react'

import { SCAFFOLD_LABEL_CLASS, SCAFFOLD_META_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import type { VoiceSessionRecord } from '@/lib/voice-session-record'

import { DirectAgentAvatar } from './agent-avatar'
import type { DirectReply } from './use-voice-canvas'

function durationLabel(seconds: number) {
  const whole = Math.floor(seconds)

  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`
}

const transcriptLabels = {
  queued: ['Queued for transcription', '等待转写'],
  transcribing: ['Transcribing in background', '后台转写中'],
  completed: ['Transcription complete', '转写完成'],
  disabled: ['Transcription disabled', '本次未启用转写'],
  busy: ['Local transcription was busy', '本地转写繁忙，本次未转写'],
  unavailable: ['Local transcription unavailable', '本地转写不可用'],
  cancelled: ['Transcription cancelled', '转写已取消'],
  failed: ['Transcription failed', '转写失败'],
  partial: ['Partial transcription', '部分转写']
} satisfies Record<VoiceSessionRecord['status'], [string, string]>

function transcriptStatus(record: VoiceSessionRecord, zh: boolean) {
  if (record.status === 'completed' && !record.segments.length) {
    return zh ? '未检测到语音' : 'No speech detected'
  }

  const status = record.status === 'completed' && record.partial ? 'partial' : record.status

  return transcriptLabels[status][zh ? 1 : 0]
}

const replyStatus = {
  drained: ['Playback finished', '播放完成'],
  interrupted: ['Playback interrupted', '播放已打断'],
  incomplete: ['Playback unconfirmed', '播放未确认']
}

function DirectReplies({ replies, zh }: { replies?: DirectReply[]; zh: boolean }) {
  if (!replies?.length) { return null }

  return (
    <details className="mt-2 text-sm" data-slot="native-voice-replies">
      <summary className="cursor-pointer text-muted-foreground">
        {zh ? '助手生成的回复原文' : 'Original assistant replies'}
      </summary>
      {replies.map(({ text, state }, index) => (
        <div className="mt-2 whitespace-pre-wrap wrap-anywhere" key={index}>
          <span className="block text-xs text-muted-foreground">{replyStatus[state][zh ? 1 : 0]}</span>
          {text}
        </div>
      ))}
    </details>
  )
}

export function VoiceSessionRecordRow({ record, replies }: { record: VoiceSessionRecord; replies?: DirectReply[] }) {
  const [open, setOpen] = useState(false)
  const { locale } = useI18n()
  const zh = /^zh(?:[-_]|$)/i.test(locale)
  const status = transcriptStatus(record, zh)

  const seconds = record.duration_ms !== undefined ? record.duration_ms / 1000
    : record.started_at !== undefined ? record.ended_at - record.started_at : undefined

  const end = new Date(record.ended_at * 1000)
  const timeLabel = new Intl.DateTimeFormat(zh ? 'zh-CN' : 'en', { hour: '2-digit', minute: '2-digit' }).format(end)

  return (
    <div className="flex w-full min-w-0 flex-col self-start py-1 pl-(--message-text-indent)" data-slot="native-voice-session">
      <div data-conversation-scaffold="">
        <ScaffoldRow onToggle={() => setOpen(value => !value)} open={open}
          trailing={<time className={SCAFFOLD_META_CLASS} dateTime={end.toISOString()}>{timeLabel}</time>}>
          <span className={SCAFFOLD_LABEL_CLASS}>{zh ? '语音会话' : 'Voice session'}</span>
          {seconds !== undefined && <span className={SCAFFOLD_META_CLASS}>· {durationLabel(seconds)}</span>}
          <span className={SCAFFOLD_META_CLASS}>· {status}</span>
        </ScaffoldRow>
      </div>
      {open && <div className="mt-2 min-w-0 space-y-2" data-slot="native-voice-session-expanded">
        <p className="text-xs text-muted-foreground">{zh ? '独立转写，未保留原始录音' : 'Independent transcript · Original audio was not saved'}</p>
        {record.segments.length === 0 && record.status !== 'queued' && record.status !== 'transcribing' && <p className="text-xs text-muted-foreground">{zh ? '没有可显示的语音片段' : 'No transcript segments available'}</p>}
        <ol className="grid gap-3">
          {record.segments.map((part, index) => (
            <li className="min-w-0 whitespace-pre-wrap wrap-anywhere"
              data-slot={part.channel === 'assistant_playback' ? 'native-voice-playback' : undefined}
              key={`${part.offset_ms}-${part.channel}-${index}`}>
              {part.channel === 'assistant_playback' && <DirectAgentAvatar />}
              <span className="block text-xs text-muted-foreground">
                ~{durationLabel(part.offset_ms / 1000)} · {part.channel === 'microphone'
                  ? (zh ? '用户麦克风输入' : 'User microphone input')
                  : (zh ? '助手播放音频' : 'Assistant playback audio')}
                {!part.boundary_known && (zh ? ' · 边界未确认' : ' · boundary unconfirmed')}
              </span>
              <span className="text-foreground">{part.text}</span>
            </li>
          ))}
        </ol>
        <DirectReplies replies={replies} zh={zh} />
      </div>}
    </div>
  )
}

import { useI18n } from '@/i18n'
import type { NativeView } from '@/lib/local-voice-live'

/** Independent local transcript, not an input action or a second chat turn. */
export function NativeTranscriptPanel({ view }: { view?: NativeView }) {
  const { locale } = useI18n()
  const chinese = /^zh(?:[-_]|$)/i.test(locale)
  const state = view?.transcriptionState
  const receipt = view?.latestTranscript

  if (!state && !receipt) { return null }

  const status = state === 'pending' ? (chinese ? '结束后转写中…' : 'Transcribing after End…')
    : state === 'busy' ? (chinese ? '已有本地转写任务，本次未转写' : 'Local transcription busy; not transcribed')
      : state === 'disabled' ? (chinese ? '本次未启用转写' : 'Transcription disabled for this session')
        : state === 'cancelled' ? (chinese ? '本次转写已取消或中断' : 'Transcription cancelled or disconnected')
          : receipt?.status === 'unavailable' ? (chinese ? '本地转写模型不可用' : 'Local transcription unavailable')
            : receipt?.status === 'failed' ? (chinese ? '本地转写失败，原始音频未保留' : 'Local transcription failed; no original recording retained')
            : receipt?.partial ? (chinese ? '部分完成：存在未确认、截断或失败片段' : 'Partial: unconfirmed, truncated or failed segments')
              : receipt?.status === 'completed' ? (chinese ? '最近一次对话转写完成' : 'Latest session transcription complete')
                : (chinese ? '最近一次转写' : 'Latest transcription')

  return (
    <div className="px-2 py-1 text-xs text-muted-foreground" data-slot="native-transcript">
      <span role="status">{status}</span>
      {receipt && (
        <details className="mt-1">
          <summary className="cursor-pointer text-foreground">
            {chinese ? '查看最近一次转写（不保留原始录音）' : 'View latest transcript (no original recording retained)'}
          </summary>
          {(receipt.provider || receipt.model) && <p className="mt-1">{receipt.provider} · {receipt.model}</p>}
          <ol className="mt-2 grid max-h-48 gap-2 overflow-y-auto">
            {receipt.segments.map((part, i) => (
              <li className="whitespace-pre-wrap" key={`${part.offset_ms}-${part.channel}-${i}`}>
                <span className="block font-mono text-muted-foreground">
                  ~{Math.floor(part.offset_ms / 1000)}s · {part.channel === 'microphone'
                    ? (chinese ? '麦克风输入' : 'Microphone input')
                    : (chinese ? '助手播放音频' : 'Assistant playback audio')}
                  {!part.boundary_known && (chinese ? ' · 边界未确认' : ' · boundary unconfirmed')}
                </span>
                <span className="text-foreground">{part.text}</span>
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  )
}

import { useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { useActivityDock } from '@/components/chat/composer-activity'
import { useI18n } from '@/i18n'

import { DirectAgentAvatar } from './agent-avatar'

/** Only observe this thread during a correlated result. Chat hydration and
 * playback can arrive in either order, including a virtualized row remount. */
function useReplyRow(id?: number) {
  const anchor = useRef<HTMLDivElement>(null)
  const [row, setRow] = useState<HTMLElement | null>(null)

  useLayoutEffect(() => {
    const content = anchor.current?.closest('[data-slot="aui_thread-content"]')

    if (!content || !id) { return }

    const find = () => {
      const rows = content.querySelectorAll<HTMLElement>(
        '[data-slot="aui_assistant-message-root"][data-agent-response][data-chat-row="' + id + '"]'
      )

      const candidate = rows.length === 1 ? rows[0] : null
      const group = candidate?.closest('[data-slot="aui_response-group"]') ?? candidate

      setRow(group?.querySelector('[data-slot="aui_assistant-avatar"]') ? candidate : null)
    }

    const observer = new MutationObserver(find)
    observer.observe(content, { subtree: true, childList: true, attributeFilter: ['data-chat-row', 'data-agent-response'] })
    find()

    return () => observer.disconnect()
  }, [id])

  return { anchor, row: id && row?.isConnected && row.dataset.chatRow === String(id) ? row : null }
}

function playbackLabel(dock: ReturnType<typeof useActivityDock>, zh: boolean) {
  if (!dock?.voiceActive) { return }

  if (dock.nativeAssistantSpeaking) { return zh ? '助手语音回复播放中' : 'Assistant voice reply playing' }

  if (dock.nativeAssistantPreparing) { return zh ? '助手准备播报' : 'Assistant preparing playback' }
}

/** Actual native playback phase only; not a synthetic assistant message. */
export function NativeVoiceSpeaking({ enabled }: { enabled: boolean }) {
  const dock = useActivityDock()
  const { locale } = useI18n()
  const zh = /^zh(?:[-_]|$)/i.test(locale)
  const label = enabled && playbackLabel(dock, zh)
  const { anchor, row } = useReplyRow(label ? dock?.nativeAssistantRow : undefined)
  const pending = enabled && dock?.nativeTranscriptPending

  if (!label && !pending) { return null }

  const status = <div
    className="flex min-w-0 flex-col self-start py-1"
    data-slot="native-voice-speaking"
    data-voice-linked={row ? '' : undefined}
    data-voice-reply={label ? '' : undefined}
    ref={anchor}
    role="status"
  >
    {label && <>{!row && <DirectAgentAvatar />}<span className="text-xs text-muted-foreground">{label}</span></>}
    {pending && <span className="text-xs text-muted-foreground">{zh ? '语音会话 · 转写中…' : 'Voice session · Transcribing…'}</span>}
  </div>

  return row ? createPortal(status, row.querySelector('[data-slot="aui_assistant-message-content"]') ?? row) : status
}

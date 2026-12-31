import { createContext, type FC, type ReactNode, useCallback, useContext, useId, useLayoutEffect, useState } from 'react'
import { createPortal } from 'react-dom'

import { useI18n } from '@/i18n'
import { useTheme } from '@/themes'

type Activity = {
  voiceActive: boolean
  nativeAssistantRow?: number
  nativeAssistantSpeaking?: boolean
  nativeAssistantPreparing?: boolean
  nativeTranscriptPending?: boolean
}
type Dock = Activity & { element: HTMLDivElement }
const ActivityDock = createContext<Dock | null>(null)
const ConnectDock = createContext<((dock: Dock | null) => void) | null>(null)
type AssistantWait = { owner: string; label: string; generic: boolean }
const AssistantWaitContext = createContext<AssistantWait | null>(null)
const PublishAssistantWait = createContext<((owner: string, label: string | null, generic: boolean) => void) | null>(null)

// Belongs to one ChatView, even if two panes show the same stored session.
// Portals follow the same dock when the user pops the composer out.
export function ComposerActivityProvider({ children }: { children: ReactNode }) {
  const [dock, setDock] = useState<Dock | null>(null)
  const [assistantWait, setAssistantWait] = useState<AssistantWait | null>(null)

  // A stale indicator unmount cannot clear a newer wait in the same ChatView.
  const publish = useCallback((owner: string, label: string | null, generic: boolean) => {
    setAssistantWait(current => label !== null ? { owner, label, generic } : current?.owner === owner ? null : current)
  }, [])

  return (
    <ConnectDock.Provider value={setDock}>
      <ActivityDock.Provider value={dock}>
        <PublishAssistantWait.Provider value={publish}>
          <AssistantWaitContext.Provider value={assistantWait}>{children}</AssistantWaitContext.Provider>
        </PublishAssistantWait.Provider>
      </ActivityDock.Provider>
    </ConnectDock.Provider>
  )
}

export function ComposerActivityAnchor({ voiceActive, nativeAssistantRow, nativeAssistantSpeaking, nativeAssistantPreparing, nativeTranscriptPending }: Activity) {
  const connect = useContext(ConnectDock)

  const attach = useCallback(
    (element: HTMLDivElement | null) => connect?.(element ? { element, voiceActive, nativeAssistantRow, nativeAssistantSpeaking, nativeAssistantPreparing, nativeTranscriptPending } : null),
    [connect, voiceActive, nativeAssistantRow, nativeAssistantSpeaking, nativeAssistantPreparing, nativeTranscriptPending]
  )

  return <div data-glass-opaque="" data-slot="composer-activity" ref={attach} />
}

export const useActivityDock = () => useContext(ActivityDock)

// Resolve the one Workspace adapter at build time. Standalone Agent checkouts
// keep the named status and a static mark without a second animation package.
interface WorkspaceThinkingProps {
  fallbackOnly: boolean
  kind: 'shaping'
  label: string
  size: 20 | 64
  themeId: 'semantier' | 'semantier-light'
}

const [ThinkingActivityIndicator] = Object.values(
  import.meta.glob<FC<WorkspaceThinkingProps>>(
    '../../../../../../hermes-workspace/src/screens/chat/components/thinking-activity-indicator.tsx',
    { eager: true, import: 'ThinkingActivityIndicator' }
  )
)

export const ThreadThinking: FC<{ label: string; size?: 20 | 64 }> = ({ label, size = 64 }) => {
  const { renderedMode } = useTheme()

  return (
    <span aria-hidden="true" className="inline-flex shrink-0" data-slot="aui_thread-thinking">
      {ThinkingActivityIndicator ? (
        <ThinkingActivityIndicator
          fallbackOnly={typeof CanvasRenderingContext2D === 'undefined'}
          kind="shaping"
          label={label}
          size={size}
          themeId={renderedMode === 'dark' ? 'semantier' : 'semantier-light'}
        />
      ) : (
        <span className="size-3 rounded-full bg-current" data-slot="aui_static-thinking" />
      )}
    </span>
  )
}

// One dock owns visible and accessible status. A real independent assistant
// wait may contribute its label while native voice owns the same surface.
export function ComposerActivity({
  assistantWait = false,
  backdrop,
  children,
  label,
  preparing = false,
  thinking = false,
  timer,
  voice = false
}: {
  assistantWait?: boolean
  backdrop?: ReactNode
  children?: ReactNode
  label?: string
  preparing?: boolean
  thinking?: boolean
  timer?: ReactNode
  voice?: boolean
}) {
  const dock = useActivityDock()
  const wait = useContext(AssistantWaitContext)
  const publish = useContext(PublishAssistantWait)
  const owner = useId()
  const element = dock?.element
  const { locale, t } = useI18n()
  const generic = locale === 'zh' ? '正在思考' : t.composer.thinking
  const text = label || `${generic}…`
  const waitLabel = label || generic

  useLayoutEffect(() => {
    if (!assistantWait || !element || !publish) { return }
    publish(owner, waitLabel, !label)

    return () => publish(owner, null, false)
  }, [assistantWait, element, label, owner, publish, waitLabel])

  const visibleText = voice && wait && wait.label !== text && !(thinking && wait.generic)
    ? `${text} · ${wait.label}`
    : text

  if (!dock) {
    return voice ? (
      <span className="sr-only" role="status">
        {text}
      </span>
    ) : null
  }

  if (dock.voiceActive !== voice) {
    return null
  }

  return createPortal(
    <div
      aria-label={visibleText}
      aria-live="polite"
      data-slot={voice ? 'composer-voice-status' : 'aui_response-loading'}
      role="status"
    >
      {voice && backdrop}
      {(voice ? preparing : thinking) && <ThreadThinking label={text} size={20} />}
      {voice ? <span className="truncate">{visibleText}</span> : children ?? (
        <span className="truncate" data-activity-label={thinking ? text : undefined}>
          {text}
        </span>
      )}
      {timer}
    </div>,
    dock.element
  )
}

import { createContext, type FC, type ReactNode, useCallback, useContext, useState } from 'react'
import { createPortal } from 'react-dom'

import { useI18n } from '@/i18n'
import { useTheme } from '@/themes'

type Dock = { element: HTMLDivElement; voiceActive: boolean }
const ActivityDock = createContext<Dock | null>(null)
const ConnectDock = createContext<((dock: Dock | null) => void) | null>(null)

// Belongs to one ChatView, even if two panes show the same stored session.
// Portals follow the same dock when the user pops the composer out.
export function ComposerActivityProvider({ children }: { children: ReactNode }) {
  const [dock, setDock] = useState<Dock | null>(null)

  return (
    <ConnectDock.Provider value={setDock}>
      <ActivityDock.Provider value={dock}>{children}</ActivityDock.Provider>
    </ConnectDock.Provider>
  )
}

export function ComposerActivityAnchor({ voiceActive }: { voiceActive: boolean }) {
  const connect = useContext(ConnectDock)

  const attach = useCallback(
    (element: HTMLDivElement | null) => connect?.(element ? { element, voiceActive } : null),
    [connect, voiceActive]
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

// A single source supplies both the spoken label and the visible status.
// A live voice session owns this position until its controls are released.
export function ComposerActivity({
  children,
  label,
  thinking = false,
  timer,
  voice = false
}: {
  children?: ReactNode
  label?: string
  thinking?: boolean
  timer?: ReactNode
  voice?: boolean
}) {
  const dock = useActivityDock()
  const { locale, t } = useI18n()
  const text = label || (locale === 'zh' ? '正在思考…' : `${t.composer.thinking}…`)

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
      aria-label={text}
      aria-live="polite"
      data-slot={voice ? 'composer-voice-status' : 'aui_response-loading'}
      role="status"
    >
      {thinking && <ThreadThinking label={text} size={20} />}
      {children ?? (
        <span className="truncate" data-activity-label={thinking ? text : undefined}>
          {text}
        </span>
      )}
      {timer}
    </div>,
    dock.element
  )
}

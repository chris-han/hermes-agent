import { useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { type FC, type ReactNode, useEffect, useMemo, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { activitySignature, toolNarratesWait, TURN_QUIET_S } from '@/components/assistant-ui/thread/turn-activity'
import { toolPresentVerb } from '@/components/assistant-ui/tool/run-summary'
import { useElapsedSeconds } from '@/components/chat/activity-timer'
import { ActivityTimerText } from '@/components/chat/activity-timer-text'
import { SCAFFOLD_LABEL_CLASS } from '@/components/chat/scaffold-row'
import { Codicon } from '@/components/ui/codicon'
import { StatusPulse } from '@/components/ui/status-pulse'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { sessionBackgroundResume } from '@/store/background-delegation'
import { sessionCompacting } from '@/store/compaction'
import { sessionAwaitingInput } from '@/store/prompts'
import { parseModelLoadWait, sessionProviderWait } from '@/store/provider-wait'
import { $showReasoning } from '@/store/reasoning-disclosure'
import { type DraftingTool, sessionDraftingTool } from '@/store/tool-drafting'
import { useTheme } from '@/themes'

// A status line is scaffolding like any other — "Editing" while the model
// drafts a call is the same kind of line as "Explored 3 files" once it has run,
// and reads as one continuous column only if it shares their type and colour.
const StatusRow: FC<{ children: ReactNode; label: string } & React.ComponentPropsWithoutRef<'div'>> = ({
  children,
  label,
  className,
  ...rest
}) => (
  <div
    aria-label={label}
    aria-live="polite"
    className={cn(
      'flex min-w-0 max-w-full items-center gap-1.5 self-start leading-(--conversation-line-height)',
      'text-(--conversation-scaffold-text)',
      className
    )}
    data-conversation-scaffold=""
    role="status"
    {...rest}
  >
    {children}
  </div>
)

// Fixed label while auto-compaction runs — decoupled from backend status text.
const COMPACTION_LABEL = 'Summarizing thread'

const HintText: FC<{ children: ReactNode }> = ({ children }) => (
  <span className={cn(SCAFFOLD_LABEL_CLASS, 'shimmer min-w-0 flex-1 truncate')}>{children}</span>
)

/** Wait hint with a real progress bar for managed-local model loads and
 * prompt processing. The percents come from llama-server itself (per-tensor
 * load callback / live prefill counter, via the gateway's wait frames), so a
 * determinate bar is honest — a 40s cold load or a long prefill reads as
 * visible progress instead of an alarming stall. */
const WaitHint: FC<{ hint: string }> = ({ hint }) => {
  const { t } = useI18n()
  const load = parseModelLoadWait(hint)

  if (!load) {
    return <HintText>{hint}</HintText>
  }

  const label =
    load.kind === 'load' ? t.assistant.thread.loadingLocalModel(load.model) : t.assistant.thread.processingPrompt

  return <ProgressHint label={label} percent={load.percent} />
}

const ProgressHint: FC<{ label: string; percent: null | number }> = ({ label, percent }) => (
  <span className="flex min-w-0 flex-1 items-center gap-2">
    <span className={cn(SCAFFOLD_LABEL_CLASS, 'shimmer min-w-0 shrink truncate')}>{label}</span>
    {percent !== null && (
      <>
        <span className="h-1 w-24 shrink-0 overflow-hidden rounded-full bg-(--ui-bg-tertiary)">
          <span
            className="block h-full rounded-full bg-primary transition-[width] duration-500"
            style={{ width: `${Math.max(2, percent)}%` }}
          />
        </span>
        <span className={cn(SCAFFOLD_LABEL_CLASS, 'shrink-0 tabular-nums')}>{percent}%</span>
      </>
    )}
  </span>
)

/** These indicators render inside whichever transcript mounted them, so every
 *  session-scoped signal comes from that surface's view — a tile must never
 *  show the primary chat's compaction, prompt-wait, or turn timer. */
function useThreadSessionStatus() {
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId)
  // The same turn-busy the composer's arc border and Stop button read. The
  // message-level `running` flag is a weaker signal: it goes false in the gaps
  // between bubbles (a sealed interim row, a settled turn the backend hasn't
  // finished with), which is exactly when the transcript used to fall silent
  // while the app still said it was working.
  const busy = useStore(view.$busy)
  const turnStartedAt = useStore(view.$turnStartedAt)
  const compacting = useStore(useMemo(() => sessionCompacting(sessionId), [sessionId]))
  const drafting = useStore(useMemo(() => sessionDraftingTool(sessionId), [sessionId]))
  const providerWait = useStore(useMemo(() => sessionProviderWait(sessionId), [sessionId]))
  // A pending clarify / approval / sudo / secret means the turn is paused on the
  // user, not working — so don't resurrect the "thinking" timer while they
  // decide (matches the pet's awaitingInput pose taking priority over busy).
  const awaitingInput = useStore(useMemo(() => sessionAwaitingInput(sessionId), [sessionId]))

  return {
    awaitingInput,
    busy,
    compacting,
    drafting,
    providerWait,
    // Epoch ms this surface's turn began, or undefined between turns. The
    // origin for anything measuring the WHOLE turn rather than one phase of
    // it — including the first seconds of a brand-new chat, where the value is
    // seeded at submit and there is no runtime session to key off yet.
    turnStartedAt: turnStartedAt ?? undefined
  }
}

// Long enough that a tool whose arguments arrive in a few frames never gets to
// strobe a label, short enough that a real wait is named almost immediately.
const DRAFTING_REVEAL_MS = 200

/**
 * What to call the wait, if it deserves a name. Compaction outranks a draft —
 * it's rarer, slower, and explains a transcript that looks like it reset.
 */
function useStatusHint(compacting: boolean, drafting: DraftingTool | null, providerWait: string): string {
  const [revealed, setRevealed] = useState(false)
  const name = drafting?.name ?? ''

  useEffect(() => {
    setRevealed(false)

    if (!name) {
      return
    }

    const id = window.setTimeout(() => setRevealed(true), DRAFTING_REVEAL_MS)

    return () => window.clearTimeout(id)
  }, [name])

  if (compacting) {
    return COMPACTION_LABEL
  }

  if (providerWait) {
    return providerWait
  }

  return revealed && name ? toolPresentVerb(name) : ''
}

// Resolve the one Workspace adapter at build time. Standalone Agent checkouts
// keep the named status and a static mark without a second animation package.
interface WorkspaceThinkingProps {
  fallbackOnly: boolean
  kind: 'shaping'
  label: string
  size: 64
  themeId: 'semantier' | 'semantier-light'
}

const [ThinkingActivityIndicator] = Object.values(
  import.meta.glob<FC<WorkspaceThinkingProps>>(
    '../../../../../../../hermes-workspace/src/screens/chat/components/thinking-activity-indicator.tsx',
    { eager: true, import: 'ThinkingActivityIndicator' }
  )
)

const ThreadThinking: FC<{ label: string }> = ({ label }) => {
  const { renderedMode } = useTheme()

  return (
    <span aria-hidden="true" className="inline-flex shrink-0" data-slot="aui_thread-thinking">
      {ThinkingActivityIndicator ? (
        <ThinkingActivityIndicator
          fallbackOnly={typeof CanvasRenderingContext2D === 'undefined'}
          kind="shaping"
          label={label}
          size={64}
          themeId={renderedMode === 'dark' ? 'semantier' : 'semantier-light'}
        />
      ) : (
        <span className="size-3 rounded-full bg-current" data-slot="aui_static-thinking" />
      )}
    </span>
  )
}

export const CenteredThreadSpinner: FC = () => {
  const { t } = useI18n()

  return (
    <div
      aria-label={t.assistant.thread.loadingSession}
      className="pointer-events-none absolute inset-0 z-1 grid place-items-center"
      role="status"
    >
      <ThreadThinking label={t.assistant.thread.loadingSession} />
    </div>
  )
}

export const ResponseLoadingIndicator: FC = () => {
  const { t } = useI18n()
  const { compacting, drafting, providerWait, turnStartedAt } = useThreadSessionStatus()
  const elapsed = useElapsedSeconds(true, undefined, turnStartedAt)
  const hint = useStatusHint(compacting, drafting, providerWait)

  return (
    <StatusRow data-slot="aui_response-loading" label={hint || t.assistant.thread.loadingResponse}>
      <ThreadThinking label={hint || t.assistant.thread.loadingResponse} />
      {hint ? <WaitHint hint={hint} /> : null}
      <ActivityTimerText aria-hidden={true} seconds={elapsed} />
    </StatusRow>
  )
}

// The parent is idle while its delegated children work. Name that wait rather
// than echoing the child's CLI thinking spinner as if this thread were running.
export const BackgroundResumeNotice: FC = () => {
  const { t } = useI18n()
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId)
  const busy = useStore(view.$busy)
  const resume = useStore(useMemo(() => sessionBackgroundResume(sessionId), [sessionId]))

  if (busy || !resume) {
    return null
  }

  const label = t.assistant.thread.resumeWhenBackgroundDone(resume.count)

  return (
    <StatusRow className="pl-(--message-text-indent)" data-slot="aui_background-resume" label={label}>
      <Codicon name="sync" size="0.875rem" />
      <span className={cn(SCAFFOLD_LABEL_CLASS, 'min-w-0 truncate')}>{label}</span>
    </StatusRow>
  )
}

// Hands a turn back from the user, re-arming the quiet mark: see the call site.
function useHandBackQuiet(
  awaitingInput: boolean,
  turnStartedAt: number | undefined,
  setQuietSince: (since: number) => void
) {
  const [handBack, setHandBack] = useState({ awaitingInput, turnStartedAt })

  if (handBack.awaitingInput !== awaitingInput || handBack.turnStartedAt !== turnStartedAt) {
    setHandBack({ awaitingInput, turnStartedAt })

    if (turnStartedAt !== undefined && turnStartedAt !== handBack.turnStartedAt) {
      setQuietSince(turnStartedAt)
    } else if (handBack.awaitingInput && !awaitingInput) {
      setQuietSince(Date.now())
    }
  }
}

interface TurnActivityRowProps {
  active: boolean
  elapsed: number
  hint: string
}

const TurnActivityRow: FC<TurnActivityRowProps> = ({ active, elapsed, hint }) => {
  const { t } = useI18n()

  return (
    <StatusRow
      className={cn(!active && 'sr-only')}
      data-slot="aui_turn-activity"
      data-state={active ? 'active' : 'idle'}
      label={active ? hint || 'Semantier is working' : ''}
    >
      {active && (
        <>
          <StatusPulse
            aria-hidden="true"
            className="dither inline-block size-3 rounded-[2px] text-midground/80"
            kind="opacity"
          />
          {hint ? <WaitHint hint={hint} /> : null}
          <ActivityTimerText aria-hidden={true} seconds={elapsed} />
        </>
      )}
    </StatusRow>
  )
}

// Tail activity row. The pre-first-token spinner goes away once content flows,
// but a turn keeps working through gaps it produces nothing during — between
// one tool result landing and the next call arriving, while the provider
// thinks, while a sealed bubble waits on the next one. The composer's arc
// border and Stop button are lit through all of it; the transcript used to be
// silent for most of it, and those seconds went uncounted.
//
// So this row follows the SAME busy signal the composer does, and times every
// gap from the moment the turn last showed something rather than from its own
// mount. What it doesn't do is double-narrate: a tool call in flight already
// carries its own row and timer.
//
// Subscribes to the activity signal ITSELF (rather than taking it as a prop)
// so that per-token updates re-render only this leaf, not the whole
// AssistantMessage subtree.
export const TurnActivityIndicator: FC<{ thinking?: boolean }> = ({ thinking = false }) => {
  // Same rule the reasoning disclosure renders by (message-parts.tsx).
  const showReasoning = useStore($showReasoning)
  const activity = useAuiState(s => activitySignature(s.message.content, showReasoning))

  // Timestamp of the last visible progress, held from the moment the quiet
  // spell qualifies. Holding the timestamp (not a boolean) is what lets the
  // timer read "quiet for 12s" rather than the age of this component, which is
  // the whole turn so far.
  const [quietSince, setQuietSince] = useState<number | undefined>(undefined)
  const { awaitingInput, busy, compacting, drafting, providerWait, turnStartedAt } = useThreadSessionStatus()
  const hint = useStatusHint(compacting, drafting, providerWait)

  // A tool run at the tail already narrates the wait — its summary counts the
  // calls, its ticker names the current one, and it carries its own timer. A
  // second spinner under that adds a line and says nothing new. Silent tools
  // (`todo`, reactions) render nothing, so they narrate nothing.
  const toolNarrating = useAuiState(s => toolNarratesWait(s.message.content))

  // Streaming can lead busy by one view flush on the first turn of a fresh
  // chat. Honor that lead only while this session still has an armed turn
  // clock: a pending bubble can outlive the backend's busy=false settle and
  // must not keep its tail timer running after the turn ends.
  const messageRunning = useAuiState(s => s.message.status?.type === 'running')
  const working = busy || (messageRunning && turnStartedAt !== undefined)

  useEffect(() => {
    setQuietSince(undefined)
    const seenAt = Date.now()
    const id = window.setTimeout(() => setQuietSince(seenAt), TURN_QUIET_S * 1000)

    return () => window.clearTimeout(id)
  }, [activity])

  // The user handing the turn back is progress too: a hidden setup prompt
  // starts a fresh turn under the card it answers, and an answered question
  // card resumes the turn it paused. Neither is a gap between two quick calls,
  // so the wait after it shows at once, timed from that moment, the way a
  // normal send's row does.
  useHandBackQuiet(awaitingInput, turnStartedAt, setQuietSince)

  // Every second the app claims to be working belongs to something. A named
  // wait says what it is straight away; an unnamed gap has to go quiet for
  // TURN_QUIET_S first, or a run of quick calls would strobe a row between
  // each one. The two exemptions are waits already accounted for elsewhere: a
  // question the user is answering, and a tool call carrying its own timer.
  const active = working && !awaitingInput && !toolNarrating && (Boolean(hint) || quietSince !== undefined)

  // Compaction owns the whole turn, so it keeps counting from the turn's start;
  // anything else counts from the moment the turn last produced something — the
  // gap's own mark, or the draft's, whichever named the wait first.
  const elapsed = useElapsedSeconds(
    active,
    undefined,
    compacting ? turnStartedAt : (quietSince ?? drafting?.since ?? turnStartedAt)
  )

  // Once the row has been shown, keep its live region mounted across
  // quiet/working flips: remounting a role="status" node makes screen readers
  // re-announce it on every gap (#46225). While idle it is visually hidden
  // (sr-only, not display:none, so it stays in the accessibility tree) and
  // empty and unlabelled — the pulse and timer only mount while active, so an idle window
  // holds no pulse beat.
  const [everActive, setEverActive] = useState(false)

  if (active && !everActive) {
    setEverActive(true)
  }

  // A reply that has only thought so far, with the thinking not drawn, has
  // still put nothing on screen: it keeps the pre-first-token row.
  if (thinking && !showReasoning) {
    return <ResponseLoadingIndicator />
  }

  if (!active && !everActive) {
    return null
  }

  return <TurnActivityRow active={active} elapsed={elapsed} hint={hint} />
}

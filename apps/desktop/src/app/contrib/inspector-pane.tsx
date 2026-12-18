import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { $paneVisible } from '@/components/pane-shell/tree/store'
import { getLogs, getSessionMessages, type ProfileScope } from '@/hermes'
import type { ChatMessage } from '@/lib/chat-messages'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { assertSessionOwnerResolved } from '@/store/session-owner-resolution'
import { profileScopeForSessionOwner } from '@/store/session-request-router'
import { $focusedSessionState, knownOwnerForSession } from '@/store/session-states'
import type { SessionMessage, SessionMessagesResponse } from '@/types/hermes'

const PAGE_SIZE = 64

interface TraceStep {
  label: string
  detail?: string
  duration?: number
  category?: 'Tool' | 'Model observation' | 'Supplier'
  row: Pick<SessionMessage, 'id' | 'timestamp' | 'tool_call_id' | 'display_kind' | 'finish_reason'>
}

function messageText(row: SessionMessage): string {
  const value = row.display_content ?? row.content

  return typeof value === 'string' ? value : value == null ? '' : JSON.stringify(value)
}

function retainedTurns(rows: SessionMessage[], sessionId: string): TraceStep[][] {
  const messages = rows.filter(row => row.session_id === sessionId && row.display_kind !== 'hidden')
  const turns: TraceStep[][] = []
  let steps: TraceStep[] = []
  const calls = new Map<string, { name: string; timestamp?: number }>()

  for (const row of messages) {
    if (row.role === 'user') {
      steps = row.display_kind ? [] : [{ label: 'Prompt', detail: messageText(row), row }]

      if (steps.length) {
        turns.push(steps)
      }
      calls.clear()
    } else if (
      steps.length &&
      row.role === 'assistant' &&
      !row.display_kind &&
      Array.isArray(row.tool_calls) &&
      row.tool_calls.length > 0
    ) {
      for (const call of row.tool_calls) {
        const name = call?.function?.name
        const id = call?.id

        if (typeof id === 'string' && id && typeof name === 'string' && name && !calls.has(id)) {
          calls.set(id, { name, timestamp: row.timestamp })
          steps.push({
            label: `Call · ${name}`,
            detail: typeof call.function.arguments === 'string' ? call.function.arguments : undefined,
            row: { ...row, tool_call_id: id }
          })
        }
      }
    } else if (steps.length && row.role === 'tool' && row.tool_call_id && calls.has(row.tool_call_id)) {
      const call = calls.get(row.tool_call_id)!
      steps.push({
        label: `Result · ${call.name}`,
        detail: messageText(row),
        row,
        duration: elapsed(call.timestamp, row.timestamp),
        category: 'Tool'
      })
      calls.delete(row.tool_call_id)
    } else if (steps.length && row.display_kind === 'failed_turn') {
      steps.push({ label: 'Failed turn', detail: messageText(row), row })
    } else if (steps.length && row.role === 'assistant' && !row.display_kind && row.finish_reason === 'stop') {
      steps.push({ label: 'Final response', detail: messageText(row), row })
    }
  }

  return turns
}

function elapsed(start?: number, end?: number): number | undefined {
  if (
    typeof start === 'number' &&
    typeof end === 'number' &&
    Number.isFinite(start) &&
    Number.isFinite(end) &&
    start > 0 &&
    end >= start
  ) {
    return end - start
  }
}

function liveSteps(messages: ChatMessage[]): TraceStep[] {
  const start = messages.findLastIndex(message => message.role === 'user' && !message.hidden)

  if (start < 0) {
    return []
  }
  const prompt = messages[start]

  const steps: TraceStep[] = [
    {
      label: 'Prompt',
      row: { id: prompt.rowId, timestamp: prompt.timestamp },
      detail: prompt.parts.flatMap(part => (part.type === 'text' ? [part.text] : [])).join('')
    }
  ]

  for (const message of messages.slice(start + 1)) {
    if (message.role !== 'assistant' || message.hidden) {
      continue
    }

    for (const part of message.parts) {
      if (part.type !== 'tool-call' && part.type !== 'reasoning' && part.type !== 'text') {
        continue
      }
      steps.push({
        label:
          part.type === 'tool-call'
            ? part.toolName
            : part.type === 'reasoning'
              ? 'Reasoning observed'
              : 'Response observed',
        detail: part.type === 'text' ? part.text : undefined,
        row: { id: part.sourceRowId, timestamp: part.timestamp },
        duration: elapsed(part.timestamp, part.completedAt),
        category: part.type === 'tool-call' ? 'Tool' : 'Model observation'
      })
    }
  }

  return steps
}

function durationText(seconds: number): string {
  return `${seconds.toFixed(3)} s`
}

function recordedTime(timestamp?: number): string {
  if (typeof timestamp !== 'number' || !Number.isFinite(timestamp) || timestamp <= 0) {
    return 'Time unavailable'
  }

  return new Date(timestamp * 1000).toISOString()
}

interface Trace {
  turns: TraceStep[][]
  logs: string[]
  awaitingCoreTurn?: boolean
  coreActivity?: SessionMessagesResponse['core_activity']
}

async function readTrace(sessionId: string, scope: ProfileScope): Promise<Trace> {
  assertSessionOwnerResolved(knownOwnerForSession(sessionId), { method: 'Inspector', sessionId })
  const page = await getSessionMessages(
    sessionId,
    scope,
    { limit: PAGE_SIZE, order: 'latest' },
    { passive: true, inspectActivity: true }
  )

  const turns =
    page.session_id === sessionId && page.pagination?.order === 'latest' ? retainedTurns(page.messages, sessionId) : []

  const steps = turns.at(-1) ?? []
  const awaitingCoreTurn = page.session_id === sessionId && page.core_history && page.messages.length === 0
  const coreActivity =
    page.session_id === sessionId && page.pagination?.order === 'latest' ? page.core_activity : undefined

  if (coreActivity && steps.length) {
    const recorded = coreActivity.items.flatMap((item): TraceStep[] => {
      if (item.source !== 'billing_wire_receipt' && item.source !== 'native_progress') {
        return []
      }
      const timestamp = item.captured_at ? Date.parse(item.captured_at) / 1000 : undefined

      const duration =
        typeof item.duration_ms === 'number' && Number.isFinite(item.duration_ms) && item.duration_ms >= 0
          ? item.duration_ms / 1000
          : undefined

      const supplier = item.source === 'billing_wire_receipt'

      return [
        {
          label: supplier ? `Supplier · ${item.model ?? 'Model'}` : `Tool · ${item.tool_name ?? 'Result'}`,
          detail: supplier ? 'Physical send claim to final receipt' : 'Recorded native tool duration',
          row: { timestamp },
          duration,
          category: supplier ? 'Supplier' : 'Tool'
        }
      ]
    })

    if (recorded.length) {
      turns[turns.length - 1] = [
        steps[0],
        ...recorded,
        ...steps.slice(1).filter(step => step.label === 'Final response' || step.label === 'Failed turn')
      ]
    }

    return { turns, logs: [], coreActivity }
  }

  // Logs identify the session. Only attach them where the retained page and
  // the log both identify a single turn and the log names that exact prompt.
  if (
    steps.at(-1)?.row.finish_reason !== 'stop' ||
    page.messages.length >= PAGE_SIZE ||
    page.messages.filter(row => row.role === 'user').length !== 1
  ) {
    return { turns, logs: [], awaitingCoreTurn }
  }

  const log = await getLogs({ file: 'agent', search: `[${sessionId}]`, lines: 40 }, scope, { passive: true }).catch(
    () => null
  )

  const lines = (log?.lines ?? []).filter(line => line.includes(`[${sessionId}]`))
  const starts = lines.filter(line => line.includes('agent.turn_context: conversation turn:'))
  const ends = lines.filter(line => line.includes('agent.conversation_loop: Turn ended:'))

  if (starts.length !== 1 || ends.length !== 1 || !starts[0].includes(`msg='${steps[0].detail}'`)) {
    return { turns, logs: [] }
  }

  const start = lines.indexOf(starts[0])
  const end = lines.indexOf(ends[0])

  return { turns, logs: end > start ? lines.slice(start, end + 1) : [] }
}

function InspectorDisclosureSummary({ label, className }: { label: string; className: string }) {
  return <summary className={`cursor-pointer ${className}`}>{label}</summary>
}

export function InspectorPane() {
  const sessionId = useStore($focusedStoredSessionId)
  const live = useStore($focusedSessionState)
  const running = live?.storedSessionId === sessionId && live?.turnLive
  const messageCount = live?.storedSessionId === sessionId ? live?.messages.length : 0
  const visible = useStore($paneVisible('inspector'))
  const ambient = useStore($apiRequestScope)
  const [selected, setSelected] = useState<{ key: string; promptId: TraceStep['row']['id'] }>()
  const [result, setResult] = useState<{ key: string; trace?: Trace }>()
  const scope = profileScopeForSessionOwner(knownOwnerForSession(sessionId))
  const connectionId = scope && typeof scope === 'object' ? scope.connectionId : ambient.connectionId
  const profile = scope && typeof scope === 'object' ? scope.profile : (scope ?? ambient.profile)
  const key = JSON.stringify([connectionId, profile, sessionId])

  useEffect(() => {
    if (!visible || !sessionId) {
      return
    }

    let current = true
    let refreshTimer: ReturnType<typeof setTimeout> | undefined

    const read = async () => {
      try {
        const trace = await readTrace(sessionId, { connectionId, profile })

        if (current) {
          setResult({ key, trace })

          if (
            trace.awaitingCoreTurn ||
            trace.coreActivity?.state === 'accepted' ||
            trace.coreActivity?.state === 'running'
          ) {
            refreshTimer = setTimeout(() => void read(), 1000)
          }
        }
      } catch {
        if (current) {
          setResult({ key })
        }
      }
    }

    void read()

    return () => {
      current = false
      clearTimeout(refreshTimer)
    }
  }, [connectionId, key, messageCount, profile, running, sessionId, visible])

  const current = result?.key === key ? result : undefined
  const trace = current?.trace
  const retained = trace?.turns ?? []
  const liveTurn = running && sessionId && live ? liveSteps(live.messages) : []
  const retainedPrompt = retained.at(-1)?.[0].row
  const livePrompt = liveTurn[0]?.row
  const samePrompt = livePrompt?.id != null && livePrompt.id === retainedPrompt?.id
  const turns = liveTurn.length ? [...retained.slice(0, samePrompt ? -1 : retained.length), liveTurn] : retained
  const latest = turns.length - 1

  const selectedIndex =
    selected?.key === key && selected.promptId != null
      ? turns.findIndex(turn => turn[0].row.id === selected.promptId)
      : -1

  const turnIndex = selectedIndex < 0 ? latest : selectedIndex
  const steps = turns[turnIndex] ?? []
  const last = steps.at(-1)?.row
  const coreState = turnIndex === latest && !running ? trace?.coreActivity?.state : undefined
  const activeTurn = turnIndex === latest && (running || coreState === 'accepted' || coreState === 'running')
  const failed = last?.display_kind === 'failed_turn' || coreState === 'failed'
  const finished = last?.finish_reason === 'stop' || coreState === 'completed'
  const hasTerminalTranscriptRow = last?.display_kind === 'failed_turn' || last?.finish_reason === 'stop'
  const total = hasTerminalTranscriptRow ? elapsed(steps[0]?.row.timestamp, last?.timestamp) : undefined
  const maxDuration = Math.max(0.001, ...steps.map(step => step.duration ?? 0))

  const status = !sessionId
    ? 'Open a chat to inspect its activity.'
    : !current && !liveTurn.length
      ? 'Reading retained evidence…'
      : !trace && !liveTurn.length
        ? 'Retained evidence could not be read. Reopen Inspector to retry.'
        : !steps.length && !running
          ? 'No turn is available in the retained history.'
          : ''

  return (
    <section aria-label="Execution trace" className="h-full min-h-0 overflow-y-auto px-3 py-3 text-sm">
      <h2 className="mb-1 font-medium">Execution trace</h2>
      {status ? (
        <p className="text-muted-foreground" role="status">
          {status}
        </p>
      ) : (
        (trace || liveTurn.length > 0) && (
          <>
            {turns.length > 1 && (
              <label className="mb-2 grid gap-1 text-xs">
                Turn
                <select
                  className="w-fit rounded border bg-background"
                  onChange={event => setSelected({ key, promptId: turns[Number(event.target.value)]?.[0].row.id })}
                  value={turnIndex}
                >
                  {turns.map((_, index) => (
                    <option key={index} value={index}>
                      Turn {index + 1}
                      {index === latest ? ' (latest)' : ''}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <p className="mb-3 text-xs text-muted-foreground">
              {activeTurn
                ? 'Running'
                : failed
                  ? 'Failed'
                  : finished
                    ? 'Complete'
                    : coreState === 'uncertain'
                      ? 'Outcome uncertain'
                      : 'Completion unrecorded'}
              {' · '}
              {total === undefined ? 'Total duration unavailable' : `Observed total ${durationText(total)}`}
            </p>
            {steps.some(step => step.duration !== undefined) && (
              <div
                aria-label="Observed activity durations in execution order"
                className="mb-3 min-w-0 overflow-x-auto"
                role="group"
              >
                <ol className="flex w-max gap-1">
                  {steps.map(({ category, duration }, index) => (
                    <li
                      aria-label={`Activity ${index + 1}: ${category ? category + ', ' : ''}${duration === undefined ? 'duration unavailable' : durationText(duration)}`}
                      className="grid w-7 justify-items-center text-[10px]"
                      key={index}
                    >
                      <div aria-hidden="true" className="flex h-10 w-full items-end border-b">
                        {duration !== undefined && (
                          <span
                            className={category === 'Tool' ? 'w-full bg-(--ui-green)' : 'w-full bg-(--ui-blue)'}
                            style={{ height: `${(duration / maxDuration) * 100}%` }}
                          />
                        )}
                      </div>
                      <span aria-hidden="true">{index + 1}</span>
                    </li>
                  ))}
                </ol>
              </div>
            )}
            <ol className="space-y-2">
              {steps.map(({ label, detail, duration, row }, index) => (
                <li className="min-w-0" key={index}>
                  <div className="grid grid-cols-[minmax(0,1fr)_auto] gap-3">
                    <details className="min-w-0">
                      <InspectorDisclosureSummary
                        className="[overflow-wrap:anywhere]"
                        label={`${index + 1}. ${label}`}
                      />
                      <p className="my-1 text-xs text-muted-foreground [overflow-wrap:anywhere]">
                        {recordedTime(row.timestamp)} · Row {row.id ?? 'unavailable'}
                        {row.tool_call_id && ` · Call ${row.tool_call_id}`}
                      </p>
                      <pre className="whitespace-pre-wrap text-xs [overflow-wrap:anywhere]">
                        {detail || 'Content unavailable'}
                      </pre>
                    </details>
                    <span className="text-xs tabular-nums text-muted-foreground">
                      {duration === undefined ? 'Duration unavailable' : durationText(duration)}
                    </span>
                  </div>
                </li>
              ))}
            </ol>
            <details className="mt-4 border-t border-border pt-2">
              <InspectorDisclosureSummary className="font-medium" label="Agent log" />
              {!running && turnIndex === latest && !!trace?.logs.length ? (
                <>
                  <p className="mt-2 text-xs text-muted-foreground">Timestamps shown as recorded in the agent log.</p>
                  <pre className="mt-2 whitespace-pre-wrap text-xs [overflow-wrap:anywhere]">
                    {trace.logs.join('\n')}
                  </pre>
                </>
              ) : (
                <p className="mt-2 text-xs text-muted-foreground">Turn-correlated log details are unavailable.</p>
              )}
            </details>
          </>
        )
      )}
    </section>
  )
}

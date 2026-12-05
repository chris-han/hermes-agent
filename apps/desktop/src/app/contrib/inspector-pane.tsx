import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { $paneVisible } from '@/components/pane-shell/tree/store'
import { Codicon } from '@/components/ui/codicon'
import { getLogs, getSessionMessages, type ProfileScope } from '@/hermes'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { assertSessionOwnerResolved } from '@/store/session-owner-resolution'
import { profileScopeForSessionOwner } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'
import type { SessionMessage } from '@/types/hermes'

const PAGE_SIZE = 64

interface TraceStep {
  label: string
  detail?: string
  row: SessionMessage
}

function messageText(row: SessionMessage): string {
  const value = row.display_content ?? row.content

  return typeof value === 'string' ? value : value == null ? '' : JSON.stringify(value)
}

function retainedTrace(rows: SessionMessage[], sessionId: string): TraceStep[] {
  const messages = rows.filter(row => row.session_id === sessionId && row.display_kind !== 'hidden')
  let steps: TraceStep[] = []
  let latest: TraceStep[] = []
  const calls = new Map<string, string>()
  let resultCount = 0

  for (const row of messages) {
    if (row.role === 'user') {
      steps = row.display_kind ? [] : [{ label: 'Prompt', detail: messageText(row), row }]
      calls.clear()
      resultCount = 0
    } else if (steps.length && row.role === 'assistant' && !row.display_kind && Array.isArray(row.tool_calls)) {
      for (const call of row.tool_calls) {
        const name = call?.function?.name
        const id = call?.id

        if (typeof id === 'string' && id && typeof name === 'string' && name && !calls.has(id)) {
          calls.set(id, name)
          steps.push({
            label: `Call · ${name}`,
            detail: typeof call.function.arguments === 'string' ? call.function.arguments : undefined,
            row: { ...row, tool_call_id: id }
          })
        }
      }
    } else if (steps.length && row.role === 'tool' && row.tool_call_id && calls.has(row.tool_call_id)) {
      steps.push({ label: `Result · ${calls.get(row.tool_call_id)}`, detail: messageText(row), row })
      calls.delete(row.tool_call_id)
      resultCount++
    } else if (row.role === 'tool' || row.display_kind === 'failed_turn') {
      steps = []
    } else if (steps.length && row.role === 'assistant' && !row.display_kind && row.finish_reason === 'stop') {
      if (resultCount && !calls.size && messageText(row)) {
        latest = [...steps, { label: 'Final response', detail: messageText(row), row }]
      }

      steps = []
    }
  }

  return latest
}

function recordedTime(timestamp?: number): string {
  if (typeof timestamp !== 'number' || !Number.isFinite(timestamp) || timestamp <= 0) {
    return 'Time unavailable'
  }

  return new Date(timestamp * 1000).toISOString()
}

interface Trace {
  steps: TraceStep[]
  logs: string[]
}

async function readTrace(sessionId: string, scope: ProfileScope): Promise<Trace> {
  assertSessionOwnerResolved(knownOwnerForSession(sessionId), { method: 'Inspector', sessionId })
  const page = await getSessionMessages(sessionId, scope, { limit: PAGE_SIZE, order: 'latest' }, { passive: true })

  const steps =
    page.session_id === sessionId && page.pagination?.order === 'latest' ? retainedTrace(page.messages, sessionId) : []

  // Logs identify the session. Only attach them where the retained page and
  // the log both identify a single turn and the log names that exact prompt.
  if (
    !steps.length ||
    page.messages.length >= PAGE_SIZE ||
    page.messages.filter(row => row.role === 'user').length !== 1
  ) {
    return { steps, logs: [] }
  }

  const log = await getLogs({ file: 'agent', search: `[${sessionId}]`, lines: 40 }, scope, { passive: true }).catch(
    () => null
  )

  const lines = (log?.lines ?? []).filter(line => line.includes(`[${sessionId}]`))
  const starts = lines.filter(line => line.includes('agent.turn_context: conversation turn:'))
  const ends = lines.filter(line => line.includes('agent.conversation_loop: Turn ended:'))

  if (starts.length !== 1 || ends.length !== 1 || !starts[0].includes(`msg='${steps[0].detail}'`)) {
    return { steps, logs: [] }
  }

  const start = lines.indexOf(starts[0])
  const end = lines.indexOf(ends[0])

  return { steps, logs: end > start ? lines.slice(start, end + 1) : [] }
}

function InspectorDisclosureSummary({ label, className }: { label: string; className: string }) {
  return (
    <summary
      className={`flex cursor-pointer list-none items-center gap-1.5 [&::-webkit-details-marker]:hidden ${className}`}
    >
      <Codicon className="shrink-0 group-open/disclosure:rotate-90" name="chevron-right" size="0.75rem" />
      {label}
    </summary>
  )
}

export function InspectorPane() {
  const sessionId = useStore($focusedStoredSessionId)
  const visible = useStore($paneVisible('inspector'))
  const ambient = useStore($apiRequestScope)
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
    setResult(undefined)
    void readTrace(sessionId, { connectionId, profile }).then(
      trace => {
        if (current) {
          setResult({ key, trace })
        }
      },
      () => {
        if (current) {
          setResult({ key })
        }
      }
    )

    return () => {
      current = false
    }
  }, [connectionId, key, profile, sessionId, visible])

  const current = result?.key === key ? result : undefined
  const trace = current?.trace

  const status = !sessionId
    ? 'Open a chat to inspect a completed turn.'
    : !current
      ? 'Reading retained evidence…'
      : !trace
        ? 'Retained evidence could not be read. Reopen Inspector to retry.'
        : !trace.steps.length
          ? 'No completed tool-using turn is available in the retained history.'
          : ''

  return (
    <section aria-label="Execution trace" className="h-full min-h-0 overflow-y-auto px-3 py-3 text-sm">
      <h2 className="mb-1 font-medium">Execution trace</h2>
      {status ? (
        <p className="text-muted-foreground" role="status">
          {status}
        </p>
      ) : (
        trace && (
          <>
            <p className="mb-3 text-xs text-muted-foreground">Latest retained tool-using turn · Chronological order</p>
            <ol className="ml-1 space-y-3 border-l border-border pl-3">
              {trace.steps.map(({ label, detail, row }, index) => (
                <li
                  className="relative min-w-0 before:absolute before:top-2 before:-left-[16px] before:size-[7px] before:rounded-full before:bg-foreground/50"
                  key={index}
                >
                  <p className="font-medium [overflow-wrap:anywhere]">{label}</p>
                  {row.tool_call_id ? (
                    <details className="group/disclosure mt-0.5">
                      <InspectorDisclosureSummary className="text-xs text-muted-foreground" label="Recorded evidence" />
                      <p className="my-1 text-xs text-muted-foreground [overflow-wrap:anywhere]">
                        {recordedTime(row.timestamp)} · Row {row.id ?? 'unavailable'} · Call {row.tool_call_id}
                      </p>
                      <pre className="whitespace-pre-wrap text-xs [overflow-wrap:anywhere]">
                        {detail || 'Content unavailable'}
                      </pre>
                    </details>
                  ) : (
                    <>
                      <p className="whitespace-pre-wrap [overflow-wrap:anywhere]">{detail}</p>
                      <p className="text-xs text-muted-foreground">{recordedTime(row.timestamp)}</p>
                    </>
                  )}
                </li>
              ))}
            </ol>
            <details className="group/disclosure mt-4 border-t border-border pt-2">
              <InspectorDisclosureSummary className="font-medium" label="Agent log" />
              {trace.logs.length ? (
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

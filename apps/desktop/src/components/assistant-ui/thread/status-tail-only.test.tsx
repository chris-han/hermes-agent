// The thinking indicator may only ever render at the TAIL of
// the thread. A message stuck status:running mid-transcript — however it got
// there (missed settle event, steer race, upstream state bug) — must render
// its content with no spinner: a live indicator above a later user message
// reads as the agent answering out of order.
import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { type ThreadMessage } from '@assistant-ui/react'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { stubThreadEnvironment, ThreadRuntime, userMessage } from '../test-utils'

import { Thread } from '.'

const createdAt = new Date('2026-05-01T00:00:00.000Z')
stubThreadEnvironment()

afterEach(() => {
  cleanup()
})

const assistantMetadata = {
  unstable_state: null,
  unstable_annotations: [],
  unstable_data: [],
  steps: [],
  custom: {}
}

function assistant(id: string, text: string, running: boolean): ThreadMessage {
  return {
    id,
    role: 'assistant',
    content: text ? [{ type: 'text', text }] : [],
    status: running ? { type: 'running' } : { type: 'complete', reason: 'stop' },
    createdAt,
    metadata: assistantMetadata
  } as ThreadMessage
}

const Harness = ({ messages, loading }: { messages: ThreadMessage[]; loading?: 'session' }) => (
  <ThreadRuntime messages={messages}>
    <Thread loading={loading} />
  </ThreadRuntime>
)

function expectSingleThinkingMark(status: HTMLElement) {
  const marks = status.querySelectorAll('[data-slot="aui_thread-thinking"]')

  const paired = existsSync(
    resolve(dirname(fileURLToPath(import.meta.url)), '../../../../../../../hermes-workspace/package.json')
  )

  expect(marks).toHaveLength(1)
  expect(marks[0].getAttribute('aria-hidden')).toBe('true')
  expect(status.querySelector('svg')).toBeNull()

  if (paired) {
    expect(
      marks[0].querySelectorAll('[data-thinking-activity-kind="shaping"][data-thinking-activity-size="64"]')
    ).toHaveLength(1)
  } else {
    // A standalone Agent checkout has no Workspace adapter.
    expect(marks[0].querySelector('[data-slot="aui_static-thinking"]')).toBeTruthy()
  }
}

describe('thinking indicator is tail-only', () => {
  it('announces session loading once and removes the centered mark when the session arrives', async () => {
    const { container, rerender } = render(<Harness loading="session" messages={[]} />)
    expectSingleThinkingMark(await screen.findByRole('status', { name: 'Loading session' }))

    rerender(<Harness messages={[userMessage('u1', 'question'), assistant('a1', 'answered', false)]} />)
    await screen.findByText('answered')
    expect(screen.queryByRole('status', { name: 'Loading session' })).toBeNull()
    expect(container.querySelector('[data-slot="aui_thread-thinking"]')).toBeNull()
  })

  it('shows the loading indicator on a running placeholder at the tail', async () => {
    const { container } = render(<Harness messages={[userMessage('u1', 'question'), assistant('a1', '', true)]} />)

    await waitFor(() => expect(container.querySelector('[data-slot="aui_response-loading"]')).toBeTruthy())
    expectSingleThinkingMark(screen.getByRole('status', { name: 'Semantier is loading a response' }))
  })

  it('never shows an indicator on a stale running message mid-transcript', async () => {
    // A stranded pending bubble from an earlier turn, then a newer exchange.
    const { container } = render(
      <Harness
        messages={[
          userMessage('u1', 'first question'),
          assistant('a1', '', true),
          userMessage('u2', 'second question'),
          assistant('a2', 'answered', false)
        ]}
      />
    )

    await screen.findByText('answered')

    expect(container.querySelector('[data-slot="aui_response-loading"]')).toBeNull()
    expect(container.querySelector('[data-slot="aui_turn-activity"]')).toBeNull()
    expect(container.querySelector('[data-slot="aui_thread-thinking"]')).toBeNull()
  })
})

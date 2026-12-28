import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import type { ThreadMessage } from '@assistant-ui/react'
import { cleanup, render, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { ComposerActivity, ComposerActivityAnchor, ComposerActivityProvider } from '@/components/chat/composer-activity'

import { assistantMessage, stubThreadEnvironment, ThreadRuntime, userMessage } from '../test-utils'

import { Thread } from '.'

beforeEach(stubThreadEnvironment)
afterEach(cleanup)

const paired = existsSync(
  resolve(dirname(fileURLToPath(import.meta.url)), '../../../../../../../hermes-workspace/package.json')
)

const waiting = { ...assistantMessage(), content: [], status: { type: 'running' } } as ThreadMessage
const question = userMessage('u1', 'First question')
const avatar = '[data-avatar-artwork-id="fidelis-greeting"]'
const floating = '[data-slot="composer-activity"]'

function Surface({
  messages,
  voice = false,
  voiceLabel,
  loading
}: {
  messages: ThreadMessage[]
  voice?: boolean
  voiceLabel?: string
  loading?: 'session' | 'response'
}) {
  return (
    <ComposerActivityProvider>
      <ThreadRuntime messages={messages}>
        <Thread loading={loading} />
        <div data-slot="composer-dock">
          <ComposerActivityAnchor voiceActive={voice} />
          {voiceLabel && <ComposerActivity label={voiceLabel} thinking={voiceLabel === 'Thinking'} voice />}
          <button type="button">Stop</button>
        </div>
      </ThreadRuntime>
    </ComposerActivityProvider>
  )
}

it('shows one compact wait over its own composer and removes it on handback and settlement', async () => {
  const { container, rerender } = render(<Surface messages={[question, waiting]} />)
  const dock = container.querySelector<HTMLElement>(floating)!
  const status = await within(dock).findByRole('status', { name: /Thinking/ })
  expect(status.textContent).toContain('Thinking')
  // History scrolls behind this label even on a translucent window.
  expect(status.closest('[data-glass-opaque]')).not.toBeNull()
  expect(
    status.querySelector(paired ? '[data-thinking-activity-size="20"]' : '[data-slot="aui_static-thinking"]')
  ).toBeTruthy()
  expect(container.querySelectorAll('[data-slot="aui_thread-thinking"]')).toHaveLength(1)
  expect(container.querySelector(avatar)).toBeNull()
  expect(container.querySelector('[data-role="assistant"] [role="status"]')).toBeNull()
  rerender(<Surface messages={[question, waiting]} voice />)
  expect(container.querySelector('[data-slot="aui_thread-thinking"]')).toBeNull()
  rerender(<Surface messages={[question, assistantMessage()]} />)
  await waitFor(() => expect(container.textContent).toContain('done'))
  expect(dock.childElementCount).toBe(0)

  if (paired) {
    const face = container.querySelector(avatar)
    expect(face?.getAttribute('width')).toBe('26')
    expect(face?.closest('[data-role="assistant"]')).toBeTruthy()
  }
})

it('places a loading history cue at the same compact dock and yields to voice', async () => {
  const { container, rerender } = render(<Surface loading="session" messages={[]} />)
  const dock = container.querySelector<HTMLElement>(floating)!
  const status = await within(dock).findByRole('status')
  expect(status.querySelector(paired ? '[data-thinking-activity-size="20"]' : '[data-slot="aui_static-thinking"]')).toBeTruthy()
  expect(container.querySelector('[data-slot="thread"] [data-slot="aui_thread-thinking"]')).toBeNull()

  rerender(<Surface loading="session" messages={[]} voice voiceLabel="Listening" />)
  expect(await within(dock).findByRole('status', { name: 'Listening' })).toBeTruthy()
  expect(container.querySelectorAll('[data-slot="aui_thread-thinking"]')).toHaveLength(0)
  expect(dock.querySelectorAll('[role="status"]')).toHaveLength(1)

  rerender(<Surface loading="session" messages={[]} voice voiceLabel="Thinking" />)
  expect(await within(dock).findByRole('status', { name: 'Thinking' })).toBeTruthy()
  expect(container.querySelectorAll('[data-slot="aui_thread-thinking"]')).toHaveLength(0)
  expect(dock.querySelectorAll('[role="status"]')).toHaveLength(1)
})

it('never sends waits to a sibling composer or keeps an old placeholder active', async () => {
  const { container } = render(
    <>
      <Surface messages={[question, waiting, userMessage('later', 'Next question')]} />
      <Surface messages={[question, waiting]} />
    </>
  )

  const docks = container.querySelectorAll(floating)
  await waitFor(() => expect(docks[1].querySelector('[data-slot="aui_thread-thinking"]')).toBeTruthy())
  expect(docks[0].childElementCount).toBe(0)
  expect(container.querySelectorAll('[data-slot="aui_thread-thinking"]')).toHaveLength(1)
})

it('marks the responding agent once across a continued reply without relabelling another bot', async () => {
  const reply = assistantMessage()
  const more = { ...reply, id: 'a2', content: [{ type: 'text', text: 'Continued' }] } as ThreadMessage
  const { container, rerender } = render(<Surface messages={[question, reply, more]} />)
  await waitFor(() => expect(container.textContent).toContain('Continued'))
  expect(container.querySelectorAll(avatar)).toHaveLength(paired ? 1 : 0)
  expect(container.querySelector('[data-role="user"] svg[data-avatar-artwork-id]')).toBeNull()
  expect(container.querySelectorAll('[data-agent-response]')).toHaveLength(paired ? 2 : 0)

  const bot = {
    ...reply,
    metadata: { ...reply.metadata, custom: { botAuthor: { displayName: 'Other bot' } } }
  } as ThreadMessage

  rerender(<Surface messages={[question, bot]} />)
  await waitFor(() => expect(container.textContent).toContain('Other bot'))
  expect(container.querySelector(avatar)).toBeNull()
})

it('combines a real assistant wait with voice text in one status and no second animation', async () => {
  const messages = [question, waiting]
  const { container, rerender } = render(<Surface messages={messages} />)
  const dock = container.querySelector<HTMLElement>(floating)!
  await within(dock).findByRole('status', { name: /Thinking/ })

  for (const label of ['Listening', 'Thinking', 'Speaking', 'Muted']) {
    rerender(<Surface messages={messages} voice voiceLabel={label} />)
    const combined = label === 'Thinking' ? label : label + ' · Thinking'
    const status = await within(dock).findByRole('status', { name: combined })
    expect(status.textContent).toBe(combined)
    expect(dock.querySelectorAll('[role="status"]')).toHaveLength(1)
    expect(container.querySelector('[data-slot="aui_response-loading"]')).toBeNull()
    expect(container.querySelectorAll('[data-slot="aui_thread-thinking"]')).toHaveLength(0)
    expect(within(container).getByRole('button', { name: 'Stop' }).parentElement?.textContent).toBe(combined + 'Stop')
  }

  rerender(<Surface messages={[question, assistantMessage()]} voice voiceLabel="Listening" />)
  expect(await within(dock).findByRole('status', { name: 'Listening' })).toBeTruthy()
  rerender(<Surface messages={[question, assistantMessage()]} />)
  await waitFor(() => expect(dock.childElementCount).toBe(0))
  expect(container.querySelector('[data-slot="composer-voice-status"]')).toBeNull()
})

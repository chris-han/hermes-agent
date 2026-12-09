import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { InspectorPane } from './inspector-pane'

const fixture = vi.hoisted(() => ({
  connectionId: 'first',
  sessionId: 'session',
  livePromptId: 30,
  getSessionMessages: vi.fn(),
}))

vi.mock('@nanostores/react', () => ({ useStore: (read: () => unknown) => read() }))
vi.mock('@/api/client', () => ({ $apiRequestScope: () => ({ connectionId: fixture.connectionId, profile: 'default' }) }))
vi.mock('@/components/pane-shell/tree/store', () => ({ $paneVisible: () => () => true }))
vi.mock('@/hermes', () => ({ getLogs: vi.fn(), getSessionMessages: fixture.getSessionMessages }))
vi.mock('@/store/session-focus', () => ({ $focusedStoredSessionId: () => fixture.sessionId }))
vi.mock('@/store/session-owner-resolution', () => ({ assertSessionOwnerResolved: vi.fn() }))
vi.mock('@/store/session-request-router', () => ({ profileScopeForSessionOwner: () => undefined }))
vi.mock('@/store/session-states', () => ({
  knownOwnerForSession: () => undefined,
  $focusedSessionState: () => ({
    storedSessionId: fixture.sessionId,
    turnLive: true,
    messages: [{ role: 'user', rowId: fixture.livePromptId, timestamp: 100, parts: [{ type: 'text', text: 'Live prompt' }] }],
  }),
}))

afterEach(cleanup)

it('deduplicates by durable prompt and clears the selected turn across connections', async () => {
  fixture.getSessionMessages.mockImplementation(async () => ({
    session_id: fixture.sessionId,
    pagination: { order: 'latest' },
    messages: [10, 20].map(id => ({ id, role: 'user', session_id: fixture.sessionId, content: 'Retained prompt', timestamp: 100 })),
  }))
  const view = render(<InspectorPane />)

  await waitFor(() => expect(screen.getAllByRole('option')).toHaveLength(3))
  fixture.livePromptId = 20
  view.rerender(<InspectorPane />)
  expect(screen.getAllByRole('option')).toHaveLength(2)
  fireEvent.change(screen.getByRole('combobox'), { target: { value: '0' } })
  expect((screen.getByRole('combobox') as HTMLSelectElement).value).toBe('0')

  fixture.connectionId = 'second'
  view.rerender(<InspectorPane />)
  await waitFor(() => expect((screen.getByRole('combobox') as HTMLSelectElement).value).toBe('1'))
})

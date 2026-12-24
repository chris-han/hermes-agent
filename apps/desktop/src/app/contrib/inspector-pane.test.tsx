import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { InspectorPane } from './inspector-pane'

const fixture = vi.hoisted(() => ({
  connectionId: 'first',
  sessionId: 'session',
  livePromptId: 30,
  timedParts: false,
  running: true,
  getSessionMessages: vi.fn(),
}))

vi.mock('@nanostores/react', () => ({ useStore: (read: () => unknown) => read() }))
vi.mock('@/api/client', () => ({ $apiRequestScope: () => ({ connectionId: fixture.connectionId, profile: 'default' }) }))
vi.mock('@/components/pane-shell/tree/store', () => ({ $paneVisible: () => () => true }))
vi.mock('./operations-preview-rail', () => ({ OperationsPreviewInspectorSlot: () => null, useOperationsPreviewLocation: () => false }))
vi.mock('@/hermes', () => ({ getLogs: vi.fn(), getSessionMessages: fixture.getSessionMessages }))
vi.mock('@/store/session-focus', () => ({ $focusedStoredSessionId: () => fixture.sessionId }))
vi.mock('@/store/session-owner-resolution', () => ({ assertSessionOwnerResolved: vi.fn() }))
vi.mock('@/store/session-request-router', () => ({ profileScopeForSessionOwner: () => undefined }))
vi.mock('@/store/session-states', () => ({
  knownOwnerForSession: () => undefined,
  $focusedSessionState: () => ({
    storedSessionId: fixture.sessionId,
    turnLive: fixture.running,
    messages: [
      { role: 'user', rowId: fixture.livePromptId, timestamp: 100, parts: [{ type: 'text', text: 'Live prompt' }] },
      ...(fixture.timedParts ? [{
        role: 'assistant',
        parts: [
          { type: 'tool-call', toolName: 'Read', timestamp: 101, completedAt: 103 },
          { type: 'reasoning', text: 'Private reasoning', timestamp: 103, completedAt: 104 },
        ],
      }] : []),
    ],
  }),
}))

afterEach(() => {
  cleanup()
  fixture.timedParts = false
  fixture.running = true
})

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

it('shows separately labeled tool and model observations with a shared duration scale', async () => {
  fixture.timedParts = true
  fixture.getSessionMessages.mockResolvedValue({ session_id: fixture.sessionId, pagination: { order: 'latest' }, messages: [] })
  render(<InspectorPane />)

  const tool = await screen.findByLabelText('Activity 2: Tool, 2.000 s')
  const model = screen.getByLabelText('Activity 3: Model observation, 1.000 s')

  expect(tool.querySelector('[data-asimov-type=machine-meta]')?.textContent).toBe('2')
  expect(screen.getByText('2.000 s').getAttribute('data-asimov-type')).toBe('machine-value')
  expect(screen.getByRole('heading', { name: 'Execution trace' }).getAttribute('data-asimov-type')).toBe('trace-heading')
  expect(tool.querySelector('[style]')?.getAttribute('style')).toContain('100%')
  expect(model.querySelector('[style]')?.getAttribute('style')).toContain('50%')
  expect(screen.getByLabelText('Activity 1: duration unavailable').querySelector('[style]')).toBeNull()
  expect(screen.queryByText('Private reasoning')).toBeNull()
})

it('uses authoritative retained supplier and tool timing each time Inspector opens', async () => {
  fixture.running = false
  fixture.getSessionMessages.mockClear().mockResolvedValue({
    session_id: fixture.sessionId, pagination: { order: 'latest' },
    messages: [{ role: 'user', session_id: fixture.sessionId, content: 'Retained', id: 100 }],
    core_activity: { turnId: 'turn', state: 'uncertain', items: [
      { kind: 'model_call', source: 'billing_wire_receipt', duration_ms: 1535.124, model: 'DeepSeek' },
      { kind: 'tool_result', source: 'native_progress', duration_ms: 172, tool_name: 'terminal' },
    ] },
  })
  const first = render(<InspectorPane />)
  await screen.findByLabelText('Activity 2: Supplier, 1.535 s')
  expect(screen.getByLabelText('Activity 3: Tool, 0.172 s')).toBeDefined()
  expect(screen.getByText(/Outcome uncertain.*Total duration unavailable/)).toBeDefined()
  first.unmount()
  render(<InspectorPane />)
  await screen.findByLabelText('Activity 2: Supplier, 1.535 s')
  expect(fixture.getSessionMessages).toHaveBeenCalledTimes(2)
})

it('follows an empty signed Core conversation through live activity and completion', async () => {
  fixture.running = false

  const snapshot = (state: string, items: unknown[]) => ({
    session_id: fixture.sessionId, pagination: { order: 'latest' },
    core_history: true,
    messages: [{ role: 'user', session_id: fixture.sessionId, content: 'Core Chat', id: 100 }],
    core_activity: { turnId: 'turn', state, items },
  })

  const measured = [
    { kind: 'model_call', source: 'billing_wire_receipt', duration_ms: 1751.736, model: 'DeepSeek' },
    { kind: 'tool_result', source: 'native_progress', duration_ms: 329, tool_name: 'terminal' },
    { kind: 'model_call', source: 'billing_wire_receipt', duration_ms: 588.869, model: 'DeepSeek' },
  ]

  fixture.getSessionMessages.mockReset()
    .mockResolvedValueOnce({ session_id: fixture.sessionId, pagination: { order: 'latest' }, core_history: true, messages: [] })
    .mockResolvedValueOnce(snapshot('running', measured.slice(0, 2)))
    .mockResolvedValue(snapshot('completed', measured))
  render(<InspectorPane />)
  await screen.findByText('No turn is available in the retained history.')
  await screen.findByText(/Running.*Total duration unavailable/, {}, { timeout: 2500 })
  expect(screen.getByLabelText('Activity 3: Tool, 0.329 s')).toBeDefined()
  await screen.findByText(/^Complete · Total duration unavailable/, {}, { timeout: 2500 })
  expect(screen.getByLabelText('Activity 4: Supplier, 0.589 s')).toBeDefined()
  expect(fixture.getSessionMessages).toHaveBeenCalledTimes(3)
})

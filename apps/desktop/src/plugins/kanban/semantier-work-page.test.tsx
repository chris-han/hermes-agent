import type * as PluginSdk from '@hermes/plugin-sdk'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useSearchParams } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal() as typeof PluginSdk
  return { ...sdk, useI18n: () => ({ locale: 'en' }) }
})

import { SemantierWorkPage } from './semantier-work-page'

type DesktopWorkspaceApi = NonNullable<NonNullable<Window['hermesDesktop']>['workspace']>

const scope = { userId: 'user-a', workspaceId: 'workspace-a', organizationId: 'org-a' }
const identity = {
  authenticated: true,
  organization_id: scope.organizationId,
  workspace: { id: scope.workspaceId },
  user: { user_id: scope.userId, workspace_id: scope.workspaceId }
}
const work = {
  id: 'work-a', title: 'Prepare approved source brief', status: 'ready' as const,
  accountable_owner: { user_id: scope.userId }, responsible_executor: { kind: 'workspace_worker' },
  input: { description: 'Use approved sources.' }, comments: [], references: [], history: [{ event: 'admitted' }]
}
const schedule = {
  ...work, id: 'schedule-a', title: 'Check scheduled source updates', status: 'scheduled',
  schedule: { kind: 'once' as const, version: 3, revision: 1, scheduled_at: '2026-12-09T01:00:00.000Z', paused: false },
  occurrences: []
}

let api: Partial<DesktopWorkspaceApi>

beforeEach(() => {
  api = {
    defaultOrigin: 'https://cloud.example',
    identity: vi.fn().mockResolvedValue(identity),
    onIdentityChanged: vi.fn(() => () => undefined),
    listCoreWork: vi.fn().mockResolvedValue([work]),
    listCoreMeetings: vi.fn().mockResolvedValue([]),
    listScheduledWork: vi.fn().mockResolvedValue({ items: [] }),
    createScheduledWork: vi.fn().mockRejectedValueOnce(new Error('Connection lost')).mockResolvedValue(schedule),
    scheduledWorkAction: vi.fn().mockResolvedValue(schedule),
    executeCoreWork: vi.fn().mockResolvedValue({ ...work, status: 'running' }),
    cancelCoreWork: vi.fn().mockResolvedValue({ ...work, status: 'cancelled' })
  }
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { workspace: api } })
})

afterEach(() => cleanup())

async function openKanban() {
  renderPage()
  let view: HTMLSelectElement | null = null
  await waitFor(() => {
    view = document.querySelector<HTMLSelectElement>('[data-slot="work-semantic-footer"] select')
    expect(view).toBeTruthy()
  })
  fireEvent.change(view!, { target: { value: 'kanban' } })
  await screen.findByText('Prepare approved source brief')
}

function RouteQueryProbe() {
  const [params] = useSearchParams()
  return <output data-testid="work-route-query">{params.toString()}</output>
}

function renderPage(entry = '/kanban') {
  return render(
    <MemoryRouter initialEntries={[entry]}>
      <SemantierWorkPage />
      <RouteQueryProbe />
    </MemoryRouter>
  )
}

it('loads source-backed Work, Schedules and Execution history from the signed Desktop bridge', async () => {
  renderPage()
  await screen.findByText('Prepare approved source brief')
  expect(api.identity).toHaveBeenCalledWith('https://cloud.example')
  expect(api.listCoreWork).toHaveBeenCalledWith('https://cloud.example', scope)
  expect(api.listScheduledWork).toHaveBeenCalledWith('https://cloud.example', scope)

  const view = document.querySelector<HTMLSelectElement>('[data-slot="work-semantic-footer"] select')!
  fireEvent.change(view, { target: { value: 'history' } })
  await screen.findByText(/"event":"admitted"/)
  fireEvent.change(view, { target: { value: 'schedules' } })
  await screen.findByText('No schedules in this workspace.')
})

it('restores deep-linked view and selection and keeps later view changes in the route', async () => {
  renderPage('/kanban?view=history&work=work-a&filter=delegated&q=approved')
  await screen.findByText(/"event":"admitted"/)
  expect((document.querySelector<HTMLSelectElement>('[data-slot="work-semantic-footer"] select'))?.value).toBe('history')
  expect(screen.getByTestId('work-route-query').textContent).toContain('work=work-a')
  fireEvent.change(document.querySelector<HTMLSelectElement>('[data-slot="work-semantic-footer"] select')!, {
    target: { value: 'list' }
  })
  await waitFor(() => expect(screen.getByTestId('work-route-query').textContent).toContain('view=list'))
  expect(screen.getByTestId('work-route-query').textContent).toContain('filter=delegated')
  expect(screen.getByTestId('work-route-query').textContent).toContain('q=approved')
})

it('places governed Core Meeting decisions in Needs you', async () => {
  const meeting = {
    id: 'meeting:case-a', title: 'Review project time', kind: 'meeting' as const, negotiation_id: 'case-a',
    responsibility_id: 'responsibility-a', status: 'awaiting_requester_decision', lifecycle_state: 'REQUIRE_USER',
    checkpoint_version: 7, revoked: false, accountable_owner: { user_id: scope.userId },
    responsible_executor: { kind: 'meeting_domain' }, comments: [], references: [], history: [],
    decision_options: { original: { start_time: '2026-12-09T09:00:00+08:00', end_time: '2026-12-09T10:00:00+08:00', timezone: 'Asia/Shanghai' }, candidates: [] }
  }
  api.listCoreMeetings = vi.fn().mockResolvedValue([meeting])
  await openKanban()
  await screen.findByText('Review project time')
  expect(screen.getByText('Needs you · 1')).toBeTruthy()
})

it('retries uncertain schedule creation with the identical request ID and body', async () => {
  await openKanban()
  fireEvent.click(screen.getByRole('button', { name: 'Schedule work' }))

  const dialog = await screen.findByRole('dialog')
  fireEvent.change(within(dialog).getByLabelText('Title'), { target: { value: 'Check scheduled source updates' } })
  fireEvent.change(within(dialog).getByLabelText('Description'), { target: { value: 'Read current approved sources.' } })
  fireEvent.change(within(dialog).getByLabelText('Run at (ISO date and time with UTC offset)'), { target: { value: '2026-12-09T09:00:00+08:00' } })
  fireEvent.click(within(dialog).getByRole('button', { name: 'Create' }))
  await screen.findByText(/Connection lost/)
  fireEvent.click(within(dialog).getByRole('button', { name: 'Retry same request' }))

  await waitFor(() => expect(api.createScheduledWork).toHaveBeenCalledTimes(2))
  const first = vi.mocked(api.createScheduledWork!).mock.calls[0]
  const second = vi.mocked(api.createScheduledWork!).mock.calls[1]
  expect(first).toEqual(second)
  expect(first[0]).toBe('https://cloud.example')
  expect(first[1]).toEqual(scope)
  expect(first[2]).toMatchObject({
    title: 'Check scheduled source updates',
    input: { instruction: 'Read current approved sources.' },
    scheduled_at: '2026-12-09T01:00:00.000Z'
  })
})

import { useMemo } from 'react'

import { SemantierWorkPage, type WorkPageApi } from './semantier-work-page'

type FixtureIdentity = Awaited<ReturnType<WorkPageApi['identity']>>
type FixtureScope = Parameters<WorkPageApi['listCoreWork']>[1]
type FixtureWork = Awaited<ReturnType<WorkPageApi['listCoreWork']>>[number]
type FixtureMeeting = Awaited<ReturnType<WorkPageApi['listCoreMeetings']>>[number]
type FixtureSchedule = Awaited<ReturnType<WorkPageApi['listScheduledWork']>>['items'][number]

const fixtureIdentity: FixtureIdentity = {
  authenticated: true,
  organization_id: 'fixture-organization',
  user: { user_id: 'fixture-owner', workspace_id: 'fixture-workspace' },
  workspace: { id: 'fixture-workspace' }
}
const fixtureScope: FixtureScope = {
  userId: 'fixture-owner',
  workspaceId: 'fixture-workspace',
  organizationId: 'fixture-organization'
}

function fixtureRecords() {
  const work: FixtureWork[] = [
    {
      id: 'fixture-work-owner-decision',
      title: 'Confirm the source documents before sharing the brief',
      status: 'waiting_for_owner',
      accountable_owner: { user_id: fixtureScope.userId },
      responsible_executor: { kind: 'workspace_worker' },
      input: { description: 'Review the selected source set before any external effect.', deadline_at: '2026-12-10' },
      result: {}, execution: {}, comments: [],
      references: [{ ref: 'fixture://source-pack/weekly-brief', label: 'Fixture source pack' }],
      history: [{ event: 'local_fixture.responsibility_admitted', at: '2026-12-08T01:00:00Z' }]
    },
    {
      id: 'fixture-work-delegated',
      title: 'Prepare the weekly source check',
      status: 'ready',
      accountable_owner: { user_id: fixtureScope.userId },
      responsible_executor: { kind: 'workspace_worker' },
      input: { description: 'Read the approved source collection and summarize changes.' },
      result: {}, execution: {}, comments: [], references: [],
      history: [{ event: 'local_fixture.responsibility_admitted', at: '2026-12-08T01:10:00Z' }]
    }
  ]
  const meetings: FixtureMeeting[] = [
    {
      id: 'meeting:fixture-review', title: 'Review project timing', kind: 'meeting', negotiation_id: 'fixture-review',
      responsibility_id: 'fixture-meeting-responsibility', status: 'awaiting_requester_decision',
      lifecycle_state: 'REQUIRE_USER', checkpoint_version: 7, revoked: false,
      accountable_owner: { user_id: fixtureScope.userId }, responsible_executor: { kind: 'meeting_domain' },
      decision_options: {
        original: { start_time: '2026-12-10T09:00:00+08:00', end_time: '2026-12-10T10:00:00+08:00', timezone: 'Asia/Shanghai' },
        candidates: [{ slot_id: 'fixture-slot-1', start_time: '2026-12-10T10:00:00+08:00', end_time: '2026-12-10T11:00:00+08:00', timezone: 'Asia/Shanghai' }]
      },
      comments: [], references: [], history: [{ event: 'local_fixture.meeting_proposal_received', at: '2026-12-08T01:15:00Z' }]
    }
  ]
  const schedules: FixtureSchedule[] = [
    {
      id: 'fixture-scheduled-work', title: 'Check approved source updates', status: 'scheduled',
      accountable_owner: { user_id: fixtureScope.userId }, responsible_executor: { kind: 'workspace_worker' },
      input: { instruction: 'Read the approved source collection and report material updates.' },
      result: {}, execution: {}, comments: [], references: [],
      history: [{ event: 'local_fixture.schedule_admitted', at: '2026-12-08T01:20:00Z' }],
      schedule: { kind: 'once', version: 3, revision: 1, scheduled_at: '2026-12-09T09:00:00+08:00', paused: false },
      occurrences: [{
        id: 'fixture-occurrence-1', title: 'Check approved source updates', status: 'completed',
        accountable_owner: { user_id: fixtureScope.userId }, responsible_executor: { kind: 'workspace_worker' },
        input: {}, result: { summary: 'Local fixture run; no real source was read.' }, execution: {},
        comments: [], references: [], history: [{ event: 'local_fixture.attempt_recorded', at: '2026-12-08T01:25:00Z' }],
        schedule: { version: 1, revision: 1, scheduled_at: '2026-12-08T01:20:00Z', paused: false }
      }]
    }
  ]
  return { work, meetings, schedules }
}

export function createSemantierWorkPageFixtureApi(): WorkPageApi {
  const records = fixtureRecords()
  const identity = async () => fixtureIdentity
  return {
    defaultOrigin: 'fixture://local-review',
    identity,
    login: identity,
    onIdentityChanged: () => () => undefined,
    listCoreWork: async () => structuredClone(records.work),
    listCoreMeetings: async () => structuredClone(records.meetings),
    listScheduledWork: async () => ({ items: structuredClone(records.schedules) }),
    createCoreWork: async (_origin, _scope, input) => {
      const item: FixtureWork = {
        id: `fixture-work-${records.work.length + 1}`, title: input.title, status: 'ready',
        accountable_owner: { user_id: fixtureScope.userId }, responsible_executor: { kind: 'workspace_worker' },
        input: input.input, comments: [], references: [], history: [{ event: 'local_fixture.created' }]
      }
      records.work.push(item)
      return structuredClone(item)
    },
    createScheduledWork: async (_origin, _scope, input) => {
      const item: FixtureSchedule = {
        id: `fixture-schedule-${records.schedules.length + 1}`, title: input.title, status: 'scheduled',
        accountable_owner: { user_id: fixtureScope.userId }, responsible_executor: { kind: 'workspace_worker' },
        input: input.input, comments: [], references: [], history: [{ event: 'local_fixture.scheduled' }],
        schedule: {
          kind: input.recurrence ? 'interval' : 'once', version: 1, revision: 1, scheduled_at: input.scheduled_at, paused: false,
          ...(input.recurrence ? { repeat: { times: input.recurrence.times, completed: 0 }, interval_seconds: input.recurrence.interval_seconds } : {})
        },
        occurrences: []
      }
      records.schedules.push(item)
      return structuredClone(item)
    },
    scheduledWorkAction: async (_origin, _scope, id, _requestId, action, expectedVersion, scheduledAt) => {
      const item = records.schedules.find(schedule => schedule.id === id)
      if (!item || item.schedule.version !== expectedVersion) {throw new Error('Local fixture version conflict.')}
      item.schedule.version += 1
      if (action === 'pause') {item.schedule.paused = true}
      if (action === 'resume') {item.schedule.paused = false}
      if (action === 'cancel') {item.status = 'cancelled'}
      if (action === 'reschedule' && scheduledAt) {item.schedule.scheduled_at = scheduledAt}
      if (action === 'run_now') {item.history.push({ event: 'local_fixture.run_now' })}
      return structuredClone(item)
    },
    meetingDecision: async (_origin, _scope, id, action, expectedVersion) => {
      const item = records.meetings.find(meeting => meeting.id === id)
      if (!item || item.checkpoint_version !== expectedVersion) {throw new Error('Local fixture version conflict.')}
      item.checkpoint_version += 1
      item.status = action === 'requester_cancel' ? 'cancelled' : 'accepted'
      item.lifecycle_state = 'TERMINAL'
      item.history.push({ event: `local_fixture.${action}` })
      return structuredClone(item)
    },
    executeCoreWork: async (_origin, _scope, id) => {
      const item = records.work.find(work => work.id === id)
      if (!item) {throw new Error('Local fixture work was not found.')}
      item.status = 'running'
      item.history.push({ event: 'local_fixture.started' })
      return structuredClone(item)
    },
    cancelCoreWork: async (_origin, _scope, id) => {
      const item = records.work.find(work => work.id === id)
      if (!item) {throw new Error('Local fixture work was not found.')}
      item.status = 'cancelled'
      item.history.push({ event: 'local_fixture.cancelled' })
      return structuredClone(item)
    }
  }
}

export function SemantierWorkPageFixture() {
  const api = useMemo(() => createSemantierWorkPageFixtureApi(), [])
  return <SemantierWorkPage fixtureMode workspaceApi={api} />
}

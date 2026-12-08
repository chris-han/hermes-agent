import type FullCalendar from '@fullcalendar/react'
import { Button, Dialog, DialogContent, DialogTitle, Input, SearchField, useI18n } from '@hermes/plugin-sdk'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useSearchParams } from 'react-router'
import { type FormEvent, lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { $wingmanReviewInspector, $wingmanWorkRail } from './wingman-review-slots'

type WorkspaceApi = NonNullable<NonNullable<Window['hermesDesktop']>['workspace']>
export type WorkPageApi = Pick<
  WorkspaceApi,
  | 'defaultOrigin'
  | 'identity'
  | 'login'
  | 'onIdentityChanged'
  | 'listCoreWork'
  | 'listCoreMeetings'
  | 'listScheduledWork'
  | 'createCoreWork'
  | 'createScheduledWork'
  | 'scheduledWorkAction'
  | 'meetingDecision'
  | 'executeCoreWork'
  | 'cancelCoreWork'
>
type WorkspaceIdentity = Awaited<ReturnType<WorkspaceApi['identity']>>
type WorkspaceScope = Parameters<WorkspaceApi['listCoreWork']>[1]
type WorkspaceCoreWorkItem = Awaited<ReturnType<WorkspaceApi['coreWork']>>
type WorkspaceCoreMeeting = Awaited<ReturnType<WorkspaceApi['listCoreMeetings']>>[number]
type WorkspaceScheduledWork = Awaited<ReturnType<WorkspaceApi['scheduledWork']>>
type WorkspaceBoardItem = WorkspaceCoreWorkItem | WorkspaceCoreMeeting

const WingmanCalendar = lazy(() => import('./wingman-calendar').then(module => ({ default: module.WingmanCalendar })))
type View = 'kanban' | 'calendar' | 'list' | 'schedules' | 'history'
type ScheduleCreate = { date?: string }
type WorkFilter = 'all' | 'needsYou' | 'delegated' | 'closed'
type WorkSort = { key: 'title' | 'status' | 'owner' | 'next'; descending: boolean }
type CalendarView = 'dayGridMonth' | 'timeGridWeek' | 'timeGridDay' | 'listWeek'
type WorkPageState = {
  accountKey: string
  view: View
  filter: WorkFilter
  search: string
  selectedId: string
  sort: WorkSort
  scrollTop: number
  workTitle: string
  workDescription: string
  scheduleTitle: string
  scheduleInstruction: string
  scheduleDate: string
  scheduleCount: number
  scheduleInterval: number
  calendarDate: string
  calendarView: CalendarView
}

const initialWorkPageState: WorkPageState = {
  accountKey: '',
  view: 'kanban',
  filter: 'all',
  search: '',
  selectedId: '',
  sort: { key: 'title', descending: false },
  scrollTop: 0,
  workTitle: '',
  workDescription: '',
  scheduleTitle: '',
  scheduleInstruction: '',
  scheduleDate: '',
  scheduleCount: 1,
  scheduleInterval: 3600,
  calendarDate: new Date().toISOString().slice(0, 10),
  calendarView: 'dayGridMonth'
}
const $workPageState = atom<WorkPageState>(initialWorkPageState)
let pendingWorkCreate: { request_id: string; title: string; input: Record<string, unknown> } | null = null
let pendingScheduleCreate: {
  request_id: string
  title: string
  input: Record<string, unknown>
  scheduled_at: string
  recurrence?: { interval_seconds: number; times: number; timezone: 'UTC' }
} | null = null
const pendingScheduleActions = new Map<string, string>()

function updateWorkPageState(patch: Partial<WorkPageState>) {
  $workPageState.set({ ...$workPageState.get(), ...patch })
}

const text = {
  en: {
    all: 'All work',
    needsYou: 'Needs you',
    delegated: 'Delegated',
    closed: 'Closed',
    kanban: 'Kanban',
    calendar: 'Calendar',
    list: 'List',
    schedules: 'Schedules',
    history: 'Execution history',
    title: 'Title',
    description: 'Description',
    owner: 'Accountable owner',
    executor: 'Executor',
    status: 'Status',
    next: 'Next run',
    refresh: 'Refresh',
    createWork: 'New work',
    createSchedule: 'Schedule work',
    signIn: 'Connect Semantier Workspace',
    noWork: 'No work in this view.',
    noSchedules: 'No schedules in this workspace.',
    noHistory: 'No execution history is recorded.',
    execute: 'Start work',
    cancel: 'Cancel work',
    pause: 'Pause',
    resume: 'Resume',
    runNow: 'Run now',
    reschedule: 'Reschedule',
    create: 'Create',
    retry: 'Retry same request',
    close: 'Close',
    runAt: 'Run at (ISO date and time with UTC offset)',
    runs: 'Number of runs',
    interval: 'Interval (seconds, UTC)',
    unavailable: 'Semantier Workspace is unavailable.',
    unauthenticated: 'Connect your Semantier account to open durable work.',
    loading: 'Loading durable work…',
    uncertain: 'The result is unconfirmed. Refresh to inspect the current record before retrying.'
  },
  zh: {
    all: '全部工作',
    needsYou: '需要你处理',
    delegated: '已委派',
    closed: '已关闭',
    kanban: '看板',
    calendar: '日历',
    list: '列表',
    schedules: '计划任务',
    history: '执行历史',
    title: '标题',
    description: '说明',
    owner: '责任人',
    executor: '执行方',
    status: '状态',
    next: '下次运行',
    refresh: '刷新',
    createWork: '新建工作',
    createSchedule: '安排工作',
    signIn: '连接 Semantier 工作区',
    noWork: '此视图暂无工作。',
    noSchedules: '此工作区暂无计划任务。',
    noHistory: '暂无执行历史。',
    execute: '开始工作',
    cancel: '取消工作',
    pause: '暂停',
    resume: '恢复',
    runNow: '立即运行',
    reschedule: '重新安排',
    create: '创建',
    retry: '使用同一请求重试',
    close: '关闭',
    runAt: '运行时间（含时区的 ISO 日期时间）',
    runs: '运行次数',
    interval: '间隔（秒，UTC）',
    unavailable: 'Semantier 工作区不可用。',
    unauthenticated: '连接 Semantier 账户以打开持久工作。',
    loading: '正在加载持久工作…',
    uncertain: '结果尚未确认。请先刷新并检查当前记录，再决定是否重试。'
  }
} as const

function isoDate(value: string): string {
  if (!/T.*(?:Z|[+-]\d\d:\d\d)$/.test(value) || !Number.isFinite(Date.parse(value))) {
    throw new Error('Enter an ISO date and time with Z or an explicit UTC offset.')
  }

  return new Date(value).toISOString()
}

function calendarDateTime(value: string): string {
  if (/^\d{4}-\d{2}-\d{2}$/.test(value)) {
    return `${value}T09:00:00+08:00`
  }
  return value
}

function workLane(item: WorkspaceBoardItem): 'needsYou' | 'delegated' | 'closed' {
  if ('negotiation_id' in item) {
    if (item.revoked || ['completed', 'cancelled', 'closed'].includes(item.status)) {
      return 'closed'
    }
    if (item.status === 'awaiting_requester_decision') {
      return 'needsYou'
    }
    return 'delegated'
  }
  if (['completed', 'cancelled'].includes(item.status)) {
    return 'closed'
  }
  if (item.status === 'waiting_for_owner' || ('schedule' in item && item.schedule?.dispatch_error)) {
    return 'needsYou'
  }
  return 'delegated'
}

function commitment(item: WorkspaceBoardItem | WorkspaceScheduledWork): string {
  const value = 'schedule' in item ? item.schedule?.scheduled_at : undefined

  if (!value) {
    return ''
  }
  const date = new Date(value)

  return Number.isFinite(date.valueOf()) ? date.toLocaleString(undefined, { timeZoneName: 'short' }) : value
}

function workspaceAccountScope(identity: WorkspaceIdentity | null): WorkspaceScope | null {
  const user = identity?.user

  return identity?.authenticated && user?.user_id && identity.workspace?.id && identity.organization_id
    ? { userId: user.user_id, workspaceId: identity.workspace.id, organizationId: identity.organization_id }
    : null
}

export function SemantierWorkPage({ workspaceApi, fixtureMode = false }: { workspaceApi?: WorkPageApi; fixtureMode?: boolean } = {}) {
  const { locale: appLocale } = useI18n()
  const [routeParams, setRouteParams] = useSearchParams()
  const retained = useStore($workPageState)
  const zh = appLocale === 'zh'
  const t = text[zh ? 'zh' : 'en']
  const api = workspaceApi ?? window.hermesDesktop.workspace
  const origin = api?.defaultOrigin ?? ''
  const [scope, setScope] = useState<WorkspaceScope | null>(null)
  const [authenticated, setAuthenticated] = useState(false)
  const [items, setItems] = useState<WorkspaceCoreWorkItem[]>([])
  const [meetings, setMeetings] = useState<WorkspaceCoreMeeting[]>([])
  const [schedules, setSchedules] = useState<WorkspaceScheduledWork[]>([])
  const validView = (value: string | null): value is View =>
    value !== null && ['kanban', 'calendar', 'list', 'schedules', 'history'].includes(value)
  const validFilter = (value: string | null): value is WorkFilter =>
    value !== null && ['all', 'needsYou', 'delegated', 'closed'].includes(value)
  const view = validView(routeParams.get('view')) ? routeParams.get('view')! as View : retained.view
  const filter = validFilter(routeParams.get('filter')) ? routeParams.get('filter')! as WorkFilter : retained.filter
  const search = routeParams.has('q') ? routeParams.get('q')! : retained.search
  const selectedId = routeParams.has('work') ? routeParams.get('work')! : retained.selectedId
  const calendarDate = routeParams.get('date') ?? retained.calendarDate
  const activeCalendarView = (['dayGridMonth', 'timeGridWeek', 'timeGridDay', 'listWeek'].includes(routeParams.get('calendar') ?? '')
    ? routeParams.get('calendar')
    : retained.calendarView) as CalendarView
  const { sort } = retained
  const updateRoute = useCallback((patch: Record<string, string | null>, replace = true) => {
    setRouteParams(current => {
      const next = new URLSearchParams(current)
      for (const [key, value] of Object.entries(patch)) {
        if (value === null || value === '') next.delete(key)
        else next.set(key, value)
      }
      return next
    }, { replace })
  }, [setRouteParams])
  const setSelectedId = useCallback((selectedId: string) => {
    updateWorkPageState({ selectedId })
    updateRoute({ work: selectedId || null }, false)
  }, [updateRoute])
  const setView = useCallback((view: View) => {
    updateWorkPageState({ view })
    updateRoute({ view }, false)
  }, [updateRoute])
  const setFilter = useCallback((filter: WorkFilter) => {
    updateWorkPageState({ filter })
    updateRoute({ filter: filter === 'all' ? null : filter })
  }, [updateRoute])
  const setSearch = useCallback((search: string) => {
    updateWorkPageState({ search })
    updateRoute({ q: search || null })
  }, [updateRoute])
  const setSort = (sort: WorkSort | ((current: WorkSort) => WorkSort)) =>
    updateWorkPageState({ sort: typeof sort === 'function' ? sort($workPageState.get().sort) : sort })
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [workDialog, setWorkDialog] = useState(false)
  const [scheduleDialog, setScheduleDialog] = useState<ScheduleCreate | null>(null)
  const scheduleCount = retained.scheduleCount
  const setScheduleCount = (scheduleCount: number) => updateWorkPageState({ scheduleCount })
  const [workCreatePending, setWorkCreatePending] = useState(false)
  const [scheduleCreatePending, setScheduleCreatePending] = useState(false)
  const [calendarRange, setCalendarRange] = useState<{ title: string; view: string }>()
  const calendar = useRef<FullCalendar>(null)
  const contentScroller = useRef<HTMLDivElement>(null)
  const titleRef = useRef(retained.workTitle)
  const descriptionRef = useRef(retained.workDescription)
  const scheduleTitleRef = useRef(retained.scheduleTitle)
  const instructionRef = useRef(retained.scheduleInstruction)
  const dueRef = useRef(retained.scheduleDate)
  const intervalRef = useRef(retained.scheduleInterval)
  const mutationLock = useRef(false)

  const resetPendingRequests = useCallback(() => {
    pendingWorkCreate = null
    pendingScheduleCreate = null
    pendingScheduleActions.clear()
  }, [])

  const refresh = useCallback(
    async (isCurrent: () => boolean = () => true) => {
      if (!api || !origin) {
        throw new Error(t.unavailable)
      }
      const identity = await api.identity(origin)

      if (!isCurrent()) {
        return
      }
      const nextScope = workspaceAccountScope(identity)

      if (!nextScope) {
        setAuthenticated(false)
        setScope(null)
        setItems([])
        setMeetings([])
        setSchedules([])
        if ($workPageState.get().accountKey) {
          $workPageState.set(initialWorkPageState)
          resetPendingRequests()
          titleRef.current = ''
          descriptionRef.current = ''
          scheduleTitleRef.current = ''
          instructionRef.current = ''
          dueRef.current = ''
          intervalRef.current = 3600
        }

        return
      }

      const accountKey = `${nextScope.organizationId}:${nextScope.workspaceId}:${nextScope.userId}`
      if ($workPageState.get().accountKey !== accountKey) {
        $workPageState.set({ ...initialWorkPageState, accountKey })
        resetPendingRequests()
        titleRef.current = ''
        descriptionRef.current = ''
        scheduleTitleRef.current = ''
        instructionRef.current = ''
        dueRef.current = ''
        intervalRef.current = 3600
      }

      setAuthenticated(true)
      setScope(nextScope)

      const [nextItems, nextSchedules, nextMeetings] = await Promise.all([
        api.listCoreWork(origin, nextScope),
        api.listScheduledWork(origin, nextScope),
        api.listCoreMeetings(origin, nextScope)
      ])

      if (!isCurrent()) {
        return
      }
      setItems(nextItems)
      setMeetings(nextMeetings)
      setSchedules(nextSchedules.items)
      if (!$workPageState.get().selectedId) {
        setSelectedId(nextItems[0]?.id || nextMeetings[0]?.id || nextSchedules.items[0]?.id || '')
      }
    },
    [api, origin, resetPendingRequests, t.unavailable]
  )

  useEffect(() => {
    let active = true
    let generation = 0
    setLoading(true)
    setError('')
    setScope(null)
    setAuthenticated(false)
    setItems([])
    setMeetings([])
    setSchedules([])
    setWorkDialog(false)
    setScheduleDialog(null)
    setWorkCreatePending(false)
    setScheduleCreatePending(false)
    const initialGeneration = ++generation
    void refresh(() => active && generation === initialGeneration)
      .catch(cause => {
        if (active) {
          setError(cause instanceof Error ? cause.message : t.unavailable)
        }
      })
      .finally(() => {
        if (active) {
          setLoading(false)
        }
      })

    const stopIdentity = api?.onIdentityChanged(changed => {
      if (changed === origin && active) {
        const identityGeneration = ++generation
        setLoading(true)
        setAuthenticated(false)
        setScope(null)
        setItems([])
        setMeetings([])
        setSchedules([])
        setSelectedId('')
        setWorkDialog(false)
        setScheduleDialog(null)
        setWorkCreatePending(false)
        setScheduleCreatePending(false)
        resetPendingRequests()
        void refresh(() => active && generation === identityGeneration)
          .catch(cause => setError(String(cause)))
          .finally(() => setLoading(false))
      }
    })

    return () => {
      active = false
      generation += 1
      stopIdentity?.()
      $wingmanWorkRail.set(null)
      $wingmanReviewInspector.set(null)
    }
  }, [api, origin, refresh, resetPendingRequests, t.unavailable])

  const boardItems: WorkspaceBoardItem[] = useMemo(
    () => [...new Map([...items, ...meetings, ...schedules].map(item => [item.id, item])).values()],
    [items, meetings, schedules]
  )
  const selected =
    boardItems.find(item => item.id === selectedId) ?? schedules.find(item => item.id === selectedId) ?? null

  const visible = useMemo(
    () =>
      boardItems.filter(
        item =>
          (filter === 'all' || workLane(item) === filter) &&
          [item.id, item.title, item.status, item.accountable_owner?.user_id, item.responsible_executor?.kind].some(
            value =>
              String(value ?? '')
                .toLocaleLowerCase()
                .includes(search.trim().toLocaleLowerCase())
          )
      ),
    [boardItems, filter, search]
  )

  const scheduledById = useMemo(() => new Map(schedules.map(item => [item.id, item])), [schedules])
  const sortedVisible = useMemo(() => {
    const direction = sort.descending ? -1 : 1
    return [...visible].sort((a, b) => {
      const value = (item: WorkspaceBoardItem) => {
        if (sort.key === 'owner') {
          return item.accountable_owner.user_id
        }
        if (sort.key === 'status') {
          return item.status
        }
        if (sort.key === 'next') {
          return commitment(item)
        }
        return item.title
      }
      if (sort.key === 'next') {
        const left = Date.parse(value(a)) || 0
        const right = Date.parse(value(b)) || 0
        return (left - right) * direction
      }
      return value(a).localeCompare(value(b), undefined, { numeric: true }) * direction
    })
  }, [sort, visible])

  const write = useCallback(
    async (action: () => Promise<unknown>): Promise<boolean> => {
      if (mutationLock.current) {
        return false
      }
      mutationLock.current = true
      setBusy(true)
      setError('')

      try {
        await action()
        await refresh()

        return true
      } catch (cause) {
        setError(`${cause instanceof Error ? cause.message : String(cause)}. ${t.uncertain}`)

        return false
      } finally {
        mutationLock.current = false
        setBusy(false)
      }
    },
    [refresh, t.uncertain]
  )

  const scheduleAction = useCallback(
    (
      item: WorkspaceScheduledWork,
      action: 'pause' | 'resume' | 'run_now' | 'cancel' | 'reschedule',
      scheduledAt?: string
    ) => {
      if (!scope) {
        return Promise.resolve(false)
      }
      const key = `${origin}:${scope.organizationId}:${scope.workspaceId}:${scope.userId}:${item.id}:${item.schedule.version}:${action}:${scheduledAt ?? ''}`
      const requestId = pendingScheduleActions.get(key) ?? crypto.randomUUID()
      pendingScheduleActions.set(key, requestId)
      return write(() =>
        api!.scheduledWorkAction(
          origin,
          scope,
          item.id,
          requestId,
          action,
          item.schedule.version,
          scheduledAt ? isoDate(scheduledAt) : undefined
        )
      ).then(ok => {
        if (ok) {
          pendingScheduleActions.delete(key)
        }
        return ok
      })
    },
    [api, origin, scope, write]
  )

  const calendarItems = useMemo(
    () =>
      schedules.map(item => ({
        id: item.id,
        goal: item.title,
        owner: item.accountable_owner?.user_id ?? '',
        outcome: ['completed', 'cancelled'].includes(item.status)
          ? item.status === 'completed'
            ? 'fulfilled'
            : 'cancelled'
          : 'open',
        timing: [
          {
            id: item.id,
            date: item.schedule.scheduled_at,
            kind: 'commitment' as const,
            reschedulable: item.schedule.kind !== 'interval' && !item.schedule.repeat
          }
        ]
      })),
    [schedules]
  )

  const openInspector = useCallback(
    (item: WorkspaceBoardItem | WorkspaceScheduledWork | null) => {
      if (!item) {
        $wingmanReviewInspector.set(null)

        return
      }

      const schedule = scheduledById.get(item.id)
      $wingmanReviewInspector.set(
        <section
          aria-label={zh ? '工作详情' : 'Work details'}
          className="h-full min-h-0 overflow-auto bg-(--ui-bg-elevated) p-4"
        >
          <p className="text-[10px] font-medium uppercase tracking-wide text-(--ui-text-tertiary)">{item.id}</p>
          <h2 className="mt-1 text-sm font-semibold">{item.title}</h2>
          <dl className="mt-4 space-y-3 text-xs">
            <div>
              <dt className="text-(--ui-text-tertiary)">{t.status}</dt>
              <dd>{item.status}</dd>
            </div>
            <div>
              <dt className="text-(--ui-text-tertiary)">{t.owner}</dt>
              <dd>{item.accountable_owner.user_id}</dd>
            </div>
            <div>
              <dt className="text-(--ui-text-tertiary)">{t.executor}</dt>
              <dd>{item.responsible_executor.kind}</dd>
            </div>
            <div>
              <dt className="text-(--ui-text-tertiary)">{t.next}</dt>
              <dd>{commitment(item) || '—'}</dd>
            </div>
          </dl>
          <p className="mt-4 whitespace-pre-wrap text-xs">
            {'input' in item ? String(item.input.description ?? '') : ''}
          </p>
          {'result' in item && item.result && (
            <div className="mt-4">
              <h3 className="text-xs font-semibold">{zh ? '结果' : 'Outcome'}</h3>
              <pre className="mt-1 overflow-auto whitespace-pre-wrap break-words text-[0.6875rem]">
                {JSON.stringify(item.result, null, 2)}
              </pre>
            </div>
          )}
          {'execution' in item && item.execution && (
            <div className="mt-3">
              <h3 className="text-xs font-semibold">{zh ? '执行状态' : 'Execution state'}</h3>
              <pre className="mt-1 overflow-auto whitespace-pre-wrap break-words text-[0.6875rem]">
                {JSON.stringify(item.execution, null, 2)}
              </pre>
            </div>
          )}
          {item.references.length > 0 && (
            <div className="mt-3">
              <h3 className="text-xs font-semibold">{zh ? '证据与引用' : 'Evidence and references'}</h3>
              <ol className="mt-1 space-y-1 text-[0.6875rem]">
                {item.references.map((reference, index) => (
                  <li className="break-words" key={index}>
                    {JSON.stringify(reference)}
                  </li>
                ))}
              </ol>
            </div>
          )}
          {'negotiation_id' in item && item.status === 'awaiting_requester_decision' && item.decision_options && (
            <div className="mt-4 flex flex-col gap-2">
              <Button
                disabled={busy}
                onClick={() =>
                  scope &&
                  void write(() =>
                    api!.meetingDecision(
                      origin,
                      scope,
                      item.negotiation_id,
                      'requester_keep_original',
                      item.checkpoint_version
                    )
                  )
                }
              >
                {zh ? '保留原时间' : 'Keep original time'}
              </Button>
              {item.decision_options.candidates.map(candidate => (
                <Button
                  disabled={busy}
                  key={candidate.slot_id}
                  onClick={() =>
                    scope &&
                    void write(() =>
                      api!.meetingDecision(
                        origin,
                        scope,
                        item.negotiation_id,
                        'requester_select_slot',
                        item.checkpoint_version,
                        candidate.slot_id
                      )
                    )
                  }
                  variant="outline"
                >
                  {new Date(candidate.start_time).toLocaleString(undefined, { timeZone: candidate.timezone })}
                </Button>
              ))}
            </div>
          )}
          <div className="mt-4 flex flex-wrap gap-2">
            {!schedule && item.status === 'ready' && (
              <Button
                disabled={busy}
                onClick={() =>
                  scope && void write(() => api!.executeCoreWork(origin, scope, item.id))
                }
              >
                {t.execute}
              </Button>
            )}
            {!schedule && ['ready', 'running'].includes(item.status) && (
              <Button
                disabled={busy}
                onClick={() =>
                  scope && void write(() => api!.cancelCoreWork(origin, scope, item.id))
                }
                variant="outline"
              >
                {t.cancel}
              </Button>
            )}
            {schedule && item.status !== 'completed' && item.status !== 'cancelled' && (
              <>
                <Button
                  disabled={busy}
                  onClick={() => scheduleAction(schedule, schedule.schedule.paused ? 'resume' : 'pause')}
                >
                  {schedule.schedule.paused ? t.resume : t.pause}
                </Button>
                <Button disabled={busy} onClick={() => scheduleAction(schedule, 'run_now')} variant="outline">
                  {t.runNow}
                </Button>
                <Button disabled={busy} onClick={() => scheduleAction(schedule, 'cancel')} variant="outline">
                  {t.cancel}
                </Button>
              </>
            )}
          </div>
          <h3 className="mt-5 text-xs font-semibold">{t.history}</h3>
          <ol className="mt-2 space-y-2 text-[0.6875rem]">
            {item.history.map((entry, index) => (
              <li className="break-words rounded border border-(--ui-stroke-quaternary) p-2" key={index}>
                {JSON.stringify(entry)}
              </li>
            ))}
          </ol>
        </section>
      )
    },
    [api, busy, origin, scheduleAction, scheduledById, scope, t, write, zh]
  )

  useEffect(() => {
    openInspector(selected)
  }, [openInspector, selected])

  useEffect(() => {
    if (contentScroller.current) {
      contentScroller.current.scrollTop = retained.scrollTop
    }
  }, [retained.scrollTop, view])

  useEffect(() => {
    $wingmanWorkRail.set(
      <div className="h-full min-h-0 overflow-y-auto px-3 py-2">
        <div className="flex gap-1">
          <SearchField
            aria-label={zh ? '搜索工作' : 'Search work'}
            containerClassName="h-7 flex-1"
            inputClassName="h-full text-xs"
            onChange={setSearch}
            placeholder={zh ? '搜索工作' : 'Search work'}
            value={search}
          />
          <button
            aria-label={t.createWork}
            className="grid size-7 place-items-center rounded border border-(--ui-stroke-quaternary)"
            onClick={() => setWorkDialog(true)}
            type="button"
          >
            +
          </button>
        </div>
        <div className="mt-3 flex flex-col gap-1">
          {(['all', 'needsYou', 'delegated', 'closed'] as const).map(key => (
            <button
              aria-pressed={filter === key}
              className={`rounded border px-2 py-1.5 text-xs ${filter === key ? 'bg-(--ui-bg-elevated)' : 'border-(--ui-stroke-quaternary)'}`}
              key={key}
              onClick={() => setFilter(key)}
              type="button"
            >
              {key === 'all' ? t.all : t[key]}
            </button>
          ))}
        </div>
      </div>
    )

    return () => $wingmanWorkRail.set(null)
  }, [filter, search, t, zh])

  async function createWork(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    if (!scope) {
      return
    }

    if (!pendingWorkCreate) {
      const title = titleRef.current.trim()

      if (!title) {
        return
      }
      pendingWorkCreate = {
        request_id: crypto.randomUUID(),
        title,
        input: { description: descriptionRef.current.trim() }
      }
    }

    setWorkCreatePending(true)

    const ok = await write(async () => {
      const item = await api!.createCoreWork(origin, scope, pendingWorkCreate!)
      setSelectedId(item.id)
    })

    if (ok) {
      pendingWorkCreate = null
      setWorkCreatePending(false)
      setWorkDialog(false)
      titleRef.current = ''
      descriptionRef.current = ''
      updateWorkPageState({ workTitle: '', workDescription: '' })
    }
  }

  async function createSchedule(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    if (!scope) {
      return
    }

    try {
      if (!pendingScheduleCreate) {
        const title = scheduleTitleRef.current.trim()

        if (!title || !instructionRef.current.trim()) {
          return
        }
        pendingScheduleCreate = {
          request_id: crypto.randomUUID(),
          title,
          input: { instruction: instructionRef.current.trim() },
          scheduled_at: isoDate(dueRef.current.trim()),
          ...(scheduleCount > 1
            ? { recurrence: { interval_seconds: intervalRef.current, times: scheduleCount, timezone: 'UTC' as const } }
            : {})
        }
      }

      setScheduleCreatePending(true)

      const ok = await write(async () => {
        const item = await api!.createScheduledWork(origin, scope, pendingScheduleCreate!)

        setSelectedId(item.id)
      })

      if (ok) {
        pendingScheduleCreate = null
        setScheduleCreatePending(false)
        setScheduleDialog(null)
        scheduleTitleRef.current = ''
        instructionRef.current = ''
        dueRef.current = ''
        intervalRef.current = 3600
        updateWorkPageState({
          scheduleTitle: '',
          scheduleInstruction: '',
          scheduleDate: '',
          scheduleCount: 1,
          scheduleInterval: 3600
        })
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause))
    }
  }

  if (loading) {
    return (
      <p className="p-4 text-sm" role="status">
        {t.loading}
      </p>
    )
  }

  if (!authenticated) {
    return (
      <section className="p-6">
        <p className="mb-3 text-sm">{t.unauthenticated}</p>
        <Button
          onClick={() => {
            void (async () => {
              try {
                await api?.login(origin)
                await refresh()
              } catch (cause) {
                setError(String(cause))
              }
            })()
          }}
        >
          {t.signIn}
        </Button>
        {error && (
          <p className="mt-3 text-sm text-red-500" role="alert">
            {error}
          </p>
        )}
      </section>
    )
  }

  const columns = [
    ['needsYou', t.needsYou],
    ['delegated', t.delegated],
    ['closed', t.closed]
  ] as const

  const historyRows = [
    ...boardItems.flatMap(item => item.history.map((entry, index) => ({ id: `${item.id}:${index}`, item, entry }))),
    ...schedules.flatMap(item =>
      (item.occurrences ?? []).flatMap((occurrence, index) =>
        occurrence.history.map((entry, eventIndex) => ({
          id: `${item.id}:${index}:${eventIndex}`,
          item: occurrence,
          entry
        }))
      )
    )
  ].reverse()

  return (
    <main className="flex h-full min-h-0 flex-col overflow-hidden text-(--ui-text-primary)" data-slot="work-view">
      <header className="flex h-10 shrink-0 items-center justify-between gap-2 border-b border-(--ui-stroke-quaternary) px-3">
        <span className="text-xs text-(--ui-text-secondary)">{origin}</span>
        {fixtureMode && (
          <span className="rounded border border-amber-500/50 px-2 py-1 text-[0.625rem] font-semibold text-amber-700">
            {zh ? '本地模拟 · 不会写入真实服务' : 'LOCAL FIXTURE · NO LIVE WRITES'}
          </span>
        )}
        <div className="flex gap-2">
          <Button
            disabled={busy || scheduleCreatePending}
            onClick={() => setScheduleDialog({})}
            size="xs"
            variant="outline"
          >
            {t.createSchedule}
          </Button>
          <Button disabled={busy || workCreatePending} onClick={() => setWorkDialog(true)} size="xs">
            {t.createWork}
          </Button>
          <Button
            disabled={busy}
            onClick={() => void refresh().catch(cause => setError(String(cause)))}
            size="xs"
            variant="ghost"
          >
            {t.refresh}
          </Button>
        </div>
      </header>
      {error && (
        <p className="px-4 py-2 text-xs text-red-500" role="alert">
          {error}
        </p>
      )}
      {view === 'schedules' ? (
        <div
          className="min-h-0 flex-1 overflow-auto p-3"
          onScroll={event => updateWorkPageState({ scrollTop: event.currentTarget.scrollTop })}
          ref={contentScroller}
        >
          <h2 className="mb-3 text-sm font-semibold">{t.schedules}</h2>
          {schedules.length === 0 ? (
            <p className="p-4 text-sm text-(--ui-text-secondary)">{t.noSchedules}</p>
          ) : (
            <div className="overflow-x-auto rounded-lg border border-(--ui-stroke-quaternary)">
              <table className="w-full min-w-[40rem] text-left text-xs">
                <thead className="sticky top-0 z-10 bg-(--ui-bg-quinary)">
                  <tr className="bg-(--ui-bg-quinary)">
                    <th className="p-3">{t.title}</th>
                    <th className="p-3">{t.next}</th>
                    <th className="p-3">{t.status}</th>
                    <th className="p-3">{t.runs}</th>
                  </tr>
                </thead>
                <tbody>
                  {schedules.map(item => (
                    <tr className="border-t border-(--ui-stroke-quaternary)" key={item.id}>
                      <td className="p-3">
                        <button
                          className="text-left underline-offset-2 hover:underline"
                          onClick={() => setSelectedId(item.id)}
                          type="button"
                        >
                          {item.title}
                        </button>
                        <p className="mt-1 text-(--ui-text-tertiary)">{item.id}</p>
                      </td>
                      <td className="p-3">{commitment(item)}</td>
                      <td className="p-3">
                        {item.status}
                        {item.schedule.paused ? ` · ${t.pause}` : ''}
                      </td>
                      <td className="p-3">
                        {item.schedule.repeat
                          ? `${item.schedule.repeat.completed} / ${item.schedule.repeat.times}`
                          : '1'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : view === 'history' ? (
        <div
          className="min-h-0 flex-1 overflow-auto p-3"
          onScroll={event => updateWorkPageState({ scrollTop: event.currentTarget.scrollTop })}
          ref={contentScroller}
        >
          <h2 className="mb-3 text-sm font-semibold">{t.history}</h2>
          {historyRows.length === 0 ? (
            <p className="p-4 text-sm text-(--ui-text-secondary)">{t.noHistory}</p>
          ) : (
            <ol className="space-y-2">
              {historyRows.map(({ id, item, entry }) => (
                <li key={id}>
                  <button
                    className="flex w-full items-start gap-3 rounded-lg border border-(--ui-stroke-quaternary) p-3 text-left hover:bg-(--chrome-action-hover)"
                    onClick={() => setSelectedId(item.id)}
                    type="button"
                  >
                    <span className="min-w-0 flex-1">
                      <strong className="block text-xs">{item.title}</strong>
                      <span className="mt-1 block break-words text-[0.6875rem] text-(--ui-text-secondary)">
                        {JSON.stringify(entry)}
                      </span>
                    </span>
                    <span className="shrink-0 text-[0.625rem] text-(--ui-text-tertiary)">{item.id}</span>
                  </button>
                </li>
              ))}
            </ol>
          )}
        </div>
      ) : (
        <div
          className="@container min-h-0 flex-1 overflow-auto p-3"
          onScroll={event => updateWorkPageState({ scrollTop: event.currentTarget.scrollTop })}
          ref={contentScroller}
        >
          <section aria-label={t.all} className="min-w-0">
            {view === 'kanban' ? (
              <div className="flex min-h-[25rem] items-stretch gap-2 overflow-x-auto pb-3">
                {columns.map(([key, label]) => (
                  <div className="flex min-w-64 flex-1 flex-col rounded-lg bg-(--ui-bg-quinary) p-2" key={key}>
                    <h2 className="mb-2 px-1 text-xs font-semibold">
                      {label} · {visible.filter(item => workLane(item) === key).length}
                    </h2>
                    {visible
                      .filter(item => workLane(item) === key)
                      .map(item => (
                        <button
                          aria-pressed={item.id === selectedId}
                          className="mb-2 rounded-lg border border-(--ui-stroke-quaternary) bg-(--ui-bg-primary) p-3 text-left"
                          key={item.id}
                          onClick={() => setSelectedId(item.id)}
                          type="button"
                        >
                          <strong className="block text-xs">{item.title}</strong>
                          <span className="mt-1 block text-[0.6875rem] text-(--ui-text-secondary)">
                            {item.status} · {item.responsible_executor.kind}
                          </span>
                          <span className="mt-1 block text-[0.625rem] text-(--ui-text-tertiary)">{item.id}</span>
                        </button>
                      ))}
                  </div>
                ))}
              </div>
            ) : view === 'calendar' ? (
              <Suspense fallback={<p role="status">{t.loading}</p>}>
                <WingmanCalendar
                  calendar={calendar}
                  initialDate={calendarDate}
                  initialView={activeCalendarView}
                  items={calendarItems}
                  onCreate={timing => {
                    const date = calendarDateTime(timing.date)
                    dueRef.current = date
                    updateWorkPageState({ scheduleDate: date })
                    setScheduleDialog({ date })
                  }}
                  onRangeChange={range => {
                    setCalendarRange(range)
                    updateWorkPageState({ calendarDate: range.date, calendarView: range.view as CalendarView })
                    updateRoute({ date: range.date, calendar: range.view })
                  }}
                  onReschedule={(workId, _occurrenceId, date) => {
                    const schedule = scheduledById.get(workId)

                    if (!schedule || schedule.schedule.kind === 'interval' || schedule.schedule.repeat) {
                      return false
                    }
                    return scheduleAction(schedule, 'reschedule', isoDate(new Date(date).toISOString()))
                  }}
                  onSelect={setSelectedId}
                  selectedId={selectedId}
                  zh={zh}
                />
              </Suspense>
            ) : (
              <div className="overflow-x-auto rounded-lg border border-(--ui-stroke-quaternary)">
                <table className="w-full min-w-[40rem] text-left text-xs">
                  <thead className="sticky top-0 z-10 bg-(--ui-bg-quinary)">
                    <tr className="bg-(--ui-bg-quinary)">
                      {(
                        [
                          ['title', t.title],
                          ['status', t.status],
                          ['owner', t.owner],
                          ['next', t.next]
                        ] as const
                      ).map(([key, label]) => (
                        <th
                          aria-sort={sort.key === key ? (sort.descending ? 'descending' : 'ascending') : 'none'}
                          className="p-3"
                          key={key}
                        >
                          <button
                            className="text-left"
                            onClick={() =>
                              setSort(current => ({
                                key,
                                descending: current.key === key ? !current.descending : false
                              }))
                            }
                            type="button"
                          >
                            {label}
                          </button>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {sortedVisible.map(item => (
                      <tr
                        aria-selected={selectedId === item.id}
                        className="border-t border-(--ui-stroke-quaternary)"
                        key={item.id}
                      >
                        <td className="p-3">
                          <button className="text-left" onClick={() => setSelectedId(item.id)} type="button">
                            {item.title}
                          </button>
                        </td>
                        <td className="p-3">{item.status}</td>
                        <td className="p-3">{item.accountable_owner.user_id}</td>
                        <td className="p-3">{commitment(item) || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {view !== 'calendar' && visible.length === 0 && view !== 'kanban' && (
              <p className="p-4 text-sm text-(--ui-text-secondary)">{t.noWork}</p>
            )}
          </section>
        </div>
      )}
      <footer
        aria-label={zh ? '工作视图' : 'Work view'}
        className="flex h-9 shrink-0 items-center gap-2 border-t border-(--ui-stroke-quaternary) px-2"
        data-slot="work-semantic-footer"
      >
        <select
          aria-label={zh ? '工作视图' : 'Work view'}
          className="h-6 rounded border border-(--ui-stroke-quaternary) bg-transparent px-2 text-xs"
          onChange={event => setView(event.target.value as View)}
          value={view}
        >
          {(['kanban', 'calendar', 'list', 'schedules', 'history'] as const).map(value => (
            <option key={value} value={value}>
              {t[value]}
            </option>
          ))}
        </select>
        {view === 'calendar' && (
          <div className="flex min-w-0 items-center gap-1 overflow-hidden text-xs">
            <Button
              disabled={!calendarRange}
              onClick={() => calendar.current?.getApi().prev()}
              size="xs"
              variant="ghost"
            >
              ‹
            </Button>
            <span aria-live="polite" className="truncate">
              {calendarRange?.title}
            </span>
            <Button
              disabled={!calendarRange}
              onClick={() => calendar.current?.getApi().next()}
              size="xs"
              variant="ghost"
            >
              ›
            </Button>
            <Button
              disabled={!calendarRange}
              onClick={() => calendar.current?.getApi().today()}
              size="xs"
              variant="ghost"
            >
              Today
            </Button>
            {(
              [
                ['dayGridMonth', zh ? '月' : 'Month'],
                ['timeGridWeek', zh ? '周' : 'Week'],
                ['timeGridDay', zh ? '日' : 'Day'],
                ['listWeek', zh ? '议程' : 'Agenda']
              ] as const
            ).map(([calendarView, label]) => (
              <Button
                aria-pressed={activeCalendarView === calendarView}
                key={calendarView}
                onClick={() => calendar.current?.getApi().changeView(calendarView)}
                size="xs"
                variant={activeCalendarView === calendarView ? 'secondary' : 'ghost'}
              >
                {label}
              </Button>
            ))}
            <span className="text-(--ui-text-tertiary)">Asia/Shanghai</span>
          </div>
        )}
      </footer>
      <Dialog
        onOpenChange={open => {
          if (!open && !workCreatePending) {
            setWorkDialog(false)
          }
        }}
        open={workDialog}
      >
        <DialogContent>
          <form className="space-y-3 p-4" onSubmit={event => void createWork(event)}>
            <DialogTitle>{t.createWork}</DialogTitle>
            <label className="block text-sm">
              {t.title}
              <Input
                defaultValue={retained.workTitle}
                disabled={workCreatePending}
                maxLength={200}
                onChange={event => {
                  titleRef.current = event.target.value
                  updateWorkPageState({ workTitle: event.target.value })
                }}
                required
              />
            </label>
            <label className="block text-sm">
              {t.description}
              <Input
                defaultValue={retained.workDescription}
                disabled={workCreatePending}
                onChange={event => {
                  descriptionRef.current = event.target.value
                  updateWorkPageState({ workDescription: event.target.value })
                }}
              />
            </label>
            <div className="flex justify-end gap-2">
              <Button disabled={workCreatePending} onClick={() => setWorkDialog(false)} type="button" variant="outline">
                {t.close}
              </Button>
              <Button disabled={busy} type="submit">
                {workCreatePending || pendingWorkCreate ? t.retry : t.create}
              </Button>
            </div>
          </form>
        </DialogContent>
      </Dialog>
      <Dialog
        onOpenChange={open => {
          if (!open && !scheduleCreatePending) {
            setScheduleDialog(null)
          }
        }}
        open={scheduleDialog !== null}
      >
        <DialogContent>
          <form className="space-y-3 p-4" onSubmit={event => void createSchedule(event)}>
            <DialogTitle>{t.createSchedule}</DialogTitle>
            <label className="block text-sm">
              {t.title}
              <Input
                defaultValue={retained.scheduleTitle}
                disabled={scheduleCreatePending}
                maxLength={200}
                onChange={event => {
                  scheduleTitleRef.current = event.target.value
                  updateWorkPageState({ scheduleTitle: event.target.value })
                }}
                required
              />
            </label>
            <label className="block text-sm">
              {t.description}
              <Input
                defaultValue={retained.scheduleInstruction}
                disabled={scheduleCreatePending}
                onChange={event => {
                  instructionRef.current = event.target.value
                  updateWorkPageState({ scheduleInstruction: event.target.value })
                }}
                required
              />
            </label>
            <label className="block text-sm">
              {t.runAt}
              <Input
                defaultValue={scheduleDialog?.date ?? retained.scheduleDate}
                disabled={scheduleCreatePending}
                onChange={event => {
                  dueRef.current = event.target.value
                  updateWorkPageState({ scheduleDate: event.target.value })
                }}
                placeholder="2026-12-09T09:00:00+08:00"
                required
              />
            </label>
            <label className="block text-sm">
              {t.runs}
              <Input
                defaultValue={String(retained.scheduleCount)}
                disabled={scheduleCreatePending}
                max="100"
                min="1"
                onChange={event => setScheduleCount(Number(event.target.value))}
                type="number"
              />
            </label>
            {scheduleCount > 1 && (
              <label className="block text-sm">
                {t.interval}
                <Input
                  defaultValue={String(retained.scheduleInterval)}
                  disabled={scheduleCreatePending}
                  max="31536000"
                  min="60"
                  onChange={event => {
                    intervalRef.current = Number(event.target.value)
                    updateWorkPageState({ scheduleInterval: Number(event.target.value) })
                  }}
                  type="number"
                />
              </label>
            )}
            <div className="flex justify-end gap-2">
              <Button
                disabled={scheduleCreatePending}
                onClick={() => setScheduleDialog(null)}
                type="button"
                variant="outline"
              >
                {t.close}
              </Button>
              <Button disabled={busy} type="submit">
                {scheduleCreatePending || pendingScheduleCreate ? t.retry : t.create}
              </Button>
            </div>
          </form>
        </DialogContent>
      </Dialog>
    </main>
  )
}

import type FullCalendar from '@fullcalendar/react'
import { Button, cn, Codicon, Dialog, DialogContent, DialogTitle, DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger, host, Input, SearchField, Select, SelectContent, SelectItem, SelectTrigger, SelectValue, useGrabScroll, useI18n } from '@hermes/plugin-sdk'
import { lazy, type ReactNode, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router'

import { kanbanCardClass, KanbanCardContent, KanbanCollapsedLane, KanbanColumnSurface, startKanbanCardDrag } from './board-presentation'
import { formatWorkCommitment } from './calendar-event-time'
import type { WorkListGrouping } from './wingman-list'
import { $wingmanReviewAssignments, $wingmanReviewInspector, $wingmanWorkRail } from './wingman-review-slots'

const WingmanCalendar = lazy(() => import('./wingman-calendar').then(module => ({ default: module.WingmanCalendar })))
const WingmanList = lazy(() => import('./wingman-list').then(module => ({ default: module.WingmanList })))

type TimingDraft = { date: string; end?: string; allDay: boolean }
type AssignmentAction = 'request' | 'accept' | 'reject'

type Outcome = 'open' | 'fulfilled' | 'cancelled' | 'unsuccessful'
type Case = {
  id: string
  goal: string
  criteria?: string
  assignment?: 'pending' | 'rejected'
  owner: string
  outcome: Outcome
  needsHuman: boolean
  commitment: string
  timing?: Array<{
    id: string
    date: string
    kind: 'recurrence' | 'tentative' | 'deadline' | 'commitment'
    allDay?: boolean
    end?: string
    reschedulable?: boolean
  }>
  result: string
  attempt?: string
  evidence: string
  events: string[]
}
type View = 'kanban' | 'calendar' | 'list'
type Filter = 'all' | 'needs-you' | 'delegated' | 'closed' | 'unassigned'
type Lane = Exclude<Filter, 'all'>

const cases: Case[] =
  import.meta.env.DEV && import.meta.env.VITE_WINGMAN_IA_SCENARIOS
    ? JSON.parse(import.meta.env.VITE_WINGMAN_IA_SCENARIOS)
    : []

const labels = {
  en: {
    preview: 'Interaction review · synthetic data',
    work: 'Work',
    chat: 'Chat',
    kanban: 'Kanban',
    calendar: 'Calendar',
    list: 'List',
    all: 'All',
    needs: 'Needs you',
    delegated: 'Delegated',
    closed: 'Closed',
    unassigned: 'Unassigned',
    fulfilled: 'Fulfilled',
    cancelled: 'Cancelled',
    unsuccessfulOutcome: 'Unsuccessful',
    owner: 'Accountable owner',
    timing: 'Commitment / deadline',
    outcome: 'Outcome',
    audit: 'Audit history',
    evidence: 'Supporting evidence',
    modify: 'Move next review to 10 Dec (preview only)',
    choose: 'Record my choice (preview only)',
    cancel: 'Cancel responsibility (preview only)',
    unsuccessful: 'Close as unsuccessful (preview only)',
    empty: 'No responsibilities in this view.'
  },
  zh: {
    preview: '交互评审 · 合成数据',
    work: '工作',
    chat: '对话',
    kanban: '看板',
    calendar: '日历',
    list: '列表',
    all: '全部',
    needs: '需要你',
    delegated: '已委派',
    closed: '已结束',
    unassigned: '未分配',
    fulfilled: '已达成',
    cancelled: '已取消',
    unsuccessfulOutcome: '未成功',
    owner: '责任人',
    timing: '承诺 / 截止时间',
    outcome: '结果',
    audit: '审计记录',
    evidence: '支持材料',
    modify: '将下次检查改为 12 月 10 日（仅预览）',
    choose: '记录我的选择（仅预览）',
    cancel: '取消责任（仅预览）',
    unsuccessful: '关闭为未成功（仅预览）',
    empty: '此视图下暂无责任。'
  }
} as const

function attention(item: Case): Lane {
  if (item.outcome !== 'open') {return 'closed'}

  if (item.needsHuman) {return 'needs-you'}

  return item.owner ? 'delegated' : 'unassigned'
}

function reviewCommitment(item: Case, locale: string) {
  const occurrence = item.timing?.find(entry => entry.date === item.commitment)

  return occurrence
    ? formatWorkCommitment(occurrence.date, Boolean(occurrence.allDay), locale, occurrence.end)
    : item.commitment
}

function localClose(item: Case, outcome: 'cancelled' | 'unsuccessful'): Case {
  return {
    ...item,
    outcome,
    needsHuman: false,
    result: outcome === 'cancelled' ? 'Cancelled in this fixture.' : 'Closed as unsuccessful in this fixture.',
    events: [...item.events, outcome === 'cancelled' ? 'Synthetic cancellation' : 'Synthetic unsuccessful closure']
  }
}

function QuietButton({ active, children, onClick }: { active: boolean; children: ReactNode; onClick: () => void }) {
  return (
    <button
      aria-pressed={active}
      className={`rounded border px-2.5 py-1.5 text-xs transition-colors ${active ? 'border-(--ui-stroke-primary) bg-(--ui-bg-elevated) text-(--ui-text-primary)' : 'border-(--ui-stroke-quaternary) text-(--ui-text-secondary) hover:bg-(--chrome-action-hover)'}`}
      onClick={onClick}
      type="button"
    >
      {children}
    </button>
  )
}

export function WingmanReviewPage() {
  const [params] = useSearchParams()
  const linkedWork = params.get('work')

  const [items, setItems] = useState<Case[]>(() => [
    ...cases,
    ...$wingmanReviewAssignments.get().map(item => ({
      ...item,
      owner: 'Wingman',
      outcome: 'open' as const,
      needsHuman: false,
      commitment: '',
      result: 'No confirmed effect.',
      evidence: '',
      events: ['Work created', 'Wingman accepted', 'Synthetic Chat delegation']
    }))
  ])

  const [selectedId, setSelectedId] = useState(() =>
    items.find(item => linkedWork === `task:${item.id}`)?.id ?? 'WIA-003'
  )

  useEffect(() => {
    if (linkedWork) {host.revealPane('inspector')}
  }, [linkedWork])
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(new Set())
  const draggedLane = useRef<Lane | null>(null)
  const [laneOrder, setLaneOrder] = useState<Partial<Record<Lane, string[]>>>({})
  const lanesRef = useRef<HTMLDivElement>(null)
  const { grabbing, onMouseDown } = useGrabScroll(lanesRef)
  const [view, setView] = useState<View>('kanban')
  const [listGrouping, setListGrouping] = useState<WorkListGrouping>('none')
  const calendar = useRef<FullCalendar>(null)
  const [calendarRange, setCalendarRange] = useState<{ title: string; view: string }>()
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState<Filter>('all')
  const [assignee, setAssignee] = useState('all')
  const { locale: appLocale } = useI18n()
  const locale = appLocale === 'zh' ? 'zh' : 'en'
  const [audit, setAudit] = useState(false)
  const [creation, setCreation] = useState<{ timing?: TimingDraft } | null>(null)
  const [requestAssignment, setRequestAssignment] = useState(false)
  const [timingKind, setTimingKind] = useState<'deadline' | 'commitment'>('deadline')

  const openCreation = useCallback((timing?: TimingDraft) => {
    setRequestAssignment(false)
    setTimingKind('deadline')
    setCreation({ timing })
  }, [])

  const t = labels[locale]
  const selected = items.find(item => item.id === selectedId) ?? items[0]

  const visible = useMemo(
    () =>
      items.filter(
        item =>
          (filter === 'all' || attention(item) === filter) &&
          (assignee === 'all' || (item.owner || 'unassigned') === assignee) &&
          [item.id, item.goal, item.owner, item.result, item.commitment].some(value =>
            value.toLocaleLowerCase().includes(search.trim().toLocaleLowerCase())
          )
      ),
    [items, filter, assignee, search]
  )

  const owners = useMemo(() => [...new Set(items.map(item => item.owner).filter(Boolean))], [items])

  const listItems = useMemo(() => visible.map(item => ({
    ...item,
    attention: attention(item),
    commitment: reviewCommitment(item, locale)
  })), [visible, locale])

  const attentionLabels = {
    unassigned: t.unassigned,
    'needs-you': t.needs,
    delegated: t.delegated,
    closed: t.closed
  }

  const hasUnassigned = items.some(item => attention(item) === 'unassigned')
  const groups = useMemo(() => {
    const lanes: [Lane, string][] = [
      ['needs-you', t.needs],
      ['delegated', t.delegated],
      ['closed', t.closed]
    ]

    if (hasUnassigned) {
      lanes.unshift(['unassigned', t.unassigned])
    }

    return lanes
  }, [hasUnassigned, t])

  const act = useCallback(
    (action: 'choose' | 'modify' | 'cancel' | 'unsuccessful', id = selected.id) => {
      setItems(current =>
        current.map(item =>
          item.id !== id
            ? item
            : action === 'choose'
              ? {
                  ...item,
                  needsHuman: false,
                  result: 'Synthetic decision recorded; no external action was performed.',
                  events: [...item.events, 'Synthetic user decision recorded']
                }
              : action === 'modify'
                ? {
                    ...item,
                    commitment: 'Next review · 10 Dec 2026, 09:00 (UTC+08:00)',
                    timing: item.timing?.map(event =>
                      event.id === 'WIA-001:review-1' ? { ...event, date: '2026-12-10T09:00:00+08:00' } : event
                    ),
                    events: [...item.events, 'Synthetic commitment moved to 10 Dec']
                  }
                : localClose(item, action === 'cancel' ? 'cancelled' : 'unsuccessful')
        )
      )
    },
    [selected.id]
  )

  function reschedule(workId: string, occurrenceId: string, date: string, allDay: boolean) {
    const item = items.find(entry => entry.id === workId)
    const occurrence = item?.timing?.find(entry => entry.id === occurrenceId)

    if (item?.outcome !== 'open' || !item.owner || !occurrence?.reschedulable
      || occurrence.allDay || occurrence.end || allDay || !Number.isFinite(Date.parse(date))) {return false}

    setItems(current => current.map(entry => entry.id === workId ? {
      ...entry,
      commitment: date,
      timing: entry.timing?.map(timing => timing.id === occurrenceId ? { ...timing, date } : timing),
      events: [...entry.events, `Occurrence rescheduled to ${date}`]
    } : entry))

    return true
  }

  const assign = useCallback((action: AssignmentAction) => {
    setItems(current => current.map(item => {
      if (item.id !== selected.id || item.outcome !== 'open' || item.owner) {return item}

      if (action === 'request' && item.assignment !== 'pending') {
        return { ...item, assignment: 'pending', events: [...item.events, 'Assignment requested'] }
      }

      if (action === 'accept' && item.assignment === 'pending') {
        return { ...item, owner: 'Wingman', assignment: undefined, events: [...item.events, 'Wingman accepted'] }
      }

      if (action === 'reject' && item.assignment === 'pending') {
        return { ...item, assignment: 'rejected', events: [...item.events, 'Assignment rejected'] }
      }

      return item
    }))
  }, [selected.id])

  useEffect(() => {
    $wingmanReviewInspector.set(
      <section aria-label={locale === 'zh' ? '责任详情' : 'Responsibility details'} className="h-full min-h-0 overflow-auto bg-(--ui-bg-elevated) p-4">
        <p className="text-[10px] font-medium uppercase tracking-wide text-(--ui-text-tertiary)">{selected.id}</p>
        <h2 className="mt-1 text-sm font-semibold">{selected.goal}</h2>
        <dl className="mt-4 space-y-3 text-xs">
          <div>
            <dt className="text-(--ui-text-tertiary)">{t.owner}</dt>
            <dd>{selected.owner || t.unassigned}</dd>
            {selected.assignment && (
              <dd role="status">
                {selected.assignment === 'pending'
                  ? (locale === 'zh' ? '等待接受委派' : 'Assignment pending')
                  : (locale === 'zh' ? '委派已拒绝' : 'Assignment rejected')}
              </dd>
            )}
          </div>
          {selected.criteria && (
            <div>
              <dt className="text-(--ui-text-tertiary)">{locale === 'zh' ? '完成标准' : 'Completion criteria'}</dt>
              <dd>{selected.criteria}</dd>
            </div>
          )}
          <div>
            <dt className="text-(--ui-text-tertiary)">{t.timing}</dt>
            <dd>{reviewCommitment(selected, locale) || (locale === 'zh' ? '未设置' : 'Not set')}</dd>
          </div>
          <div>
            <dt className="text-(--ui-text-tertiary)">{t.outcome}</dt>
            <dd>{selected.result}</dd>
          </div>
        </dl>
        <div className="mt-4 flex flex-wrap gap-2">
          {!selected.owner && selected.outcome === 'open' && (
            selected.assignment === 'pending' ? (
              <>
                <QuietButton active={false} onClick={() => assign('accept')}>
                  {locale === 'zh' ? '接受委派（仅预览）' : 'Accept assignment (preview only)'}
                </QuietButton>
                <QuietButton active={false} onClick={() => assign('reject')}>
                  {locale === 'zh' ? '拒绝委派（仅预览）' : 'Reject assignment (preview only)'}
                </QuietButton>
              </>
            ) : (
              <QuietButton active={false} onClick={() => assign('request')}>
                {locale === 'zh' ? '委派给 Wingman' : 'Assign to Wingman'}
              </QuietButton>
            )
          )}
          {selected.id === 'WIA-001' && selected.outcome === 'open' && (
            <QuietButton active={false} onClick={() => act('modify')}>
              {t.modify}
            </QuietButton>
          )}
          {selected.needsHuman && (
            <QuietButton active={false} onClick={() => act('choose')}>
              {t.choose}
            </QuietButton>
          )}
          {selected.outcome === 'open' && (
            <QuietButton active={false} onClick={() => act('cancel')}>
              {t.cancel}
            </QuietButton>
          )}
          {selected.outcome === 'open' && (
            <QuietButton active={false} onClick={() => act('unsuccessful')}>
              {t.unsuccessful}
            </QuietButton>
          )}
        </div>
        <div className="mt-5 border-t border-(--ui-stroke-quaternary) pt-3">
          <button
            aria-expanded={audit}
            className="text-xs font-medium underline"
            onClick={() => setAudit(value => !value)}
            type="button"
          >
            {t.audit}
          </button>
          {audit && (
            <div className="mt-3 space-y-3 text-xs">
              {selected.attempt && <p>{selected.attempt}</p>}
              <p>
                <strong>{t.evidence}:</strong> {selected.evidence}
              </p>
              <ol className="list-inside list-decimal space-y-1">
                {selected.events.map(event => (
                  <li key={event}>{event}</li>
                ))}
              </ol>
              <p className="text-(--ui-text-tertiary)">
                {locale === 'zh' ? '仅供合成数据预览。' : 'Synthetic fixture data.'}
              </p>
            </div>
          )}
        </div>
      </section>
    )

    return () => $wingmanReviewInspector.set(null)
  }, [selected, audit, t, act, assign, locale])

  function toggleLane(group: string) {
    setCollapsed(current => {
      const next = new Set(current)

      if (next.has(group)) {next.delete(group)}
      else {next.add(group)}

      return next
    })
  }

  function select(id: string) {
    setSelectedId(id)
    setAudit(false)
    host.revealPane('inspector')
  }

  function renderItemActions(item: Case, className?: string) {
    return (
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={locale === 'zh' ? `${item.goal}的操作` : `Actions for ${item.goal}`}
            className={className}
            size="icon-xs"
            variant="ghost"
          >
            <Codicon name="ellipsis" size="0.85rem" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <DropdownMenuItem onSelect={() => select(item.id)}>
            {locale === 'zh' ? '打开责任详情' : 'Open responsibility'}
          </DropdownMenuItem>
          {item.needsHuman && (
            <DropdownMenuItem onSelect={() => {
              select(item.id)
              act('choose', item.id)
            }}>{t.choose}</DropdownMenuItem>
          )}
          {item.id === 'WIA-001' && item.outcome === 'open' && (
            <DropdownMenuItem onSelect={() => {
              select(item.id)
              act('modify', item.id)
            }}>{t.modify}</DropdownMenuItem>
          )}
          {item.outcome === 'open' && (
            <DropdownMenuItem onSelect={() => {
              select(item.id)
              act('cancel', item.id)
            }}>{t.cancel}</DropdownMenuItem>
          )}
        </DropdownMenuContent>
      </DropdownMenu>
    )
  }

  useEffect(() => {
    $wingmanWorkRail.set(
      <div className="h-full min-h-0 overflow-y-auto px-3 py-2">
        <div data-asimov-sessions-rail="true">
          <div className="semantier-session-search-row">
            <SearchField
              aria-label={locale === 'zh' ? '搜索工作' : 'Search work'}
              containerClassName="h-7 flex-1"
              inputClassName="h-full text-xs"
              onChange={setSearch}
              placeholder={locale === 'zh' ? '搜索工作' : 'Search work'}
              value={search}
            />
            <button
              aria-label={locale === 'zh' ? '新建工作' : 'New work'}
              className="semantier-session-create"
              onClick={() => openCreation()}
              type="button"
            >
              <Codicon name="add" size="0.75rem" />
            </button>
          </div>
        </div>
        <section aria-label={locale === 'zh' ? '责任' : 'Responsibilities'} className="mt-3 flex flex-col gap-1">
          <QuietButton active={filter === 'all'} onClick={() => setFilter('all')}>
            {t.all}
          </QuietButton>
          {groups.map(([item, label]) => (
            <QuietButton active={filter === item} key={item} onClick={() => setFilter(item)}>
              {label}
            </QuietButton>
          ))}
        </section>
        <div className="mt-3 border-t border-(--ui-shell-divider) pt-2">
          <Select onValueChange={setAssignee} value={assignee}>
            <SelectTrigger aria-label={locale === 'zh' ? '按责任人筛选' : 'Filter by assignee'}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">{locale === 'zh' ? '全部责任人' : 'All assignees'}</SelectItem>
              <SelectItem value="unassigned">{t.unassigned}</SelectItem>
              {owners.map(owner => <SelectItem key={owner} value={owner}>{owner}</SelectItem>)}
            </SelectContent>
          </Select>
        </div>
        <p className="mt-3 text-xs text-(--ui-text-tertiary)">
          {locale === 'zh' ? '开发 · 合成数据' : 'DEV · synthetic data'}
        </p>

      </div>
    )

    return () => $wingmanWorkRail.set(null)
  }, [filter, groups, locale, search, t, openCreation, assignee, owners])

  return (
    <main className="flex h-full min-h-0 flex-col overflow-hidden text-(--ui-text-primary)" data-slot="work-view">
      {!visible.some(item => item.id === selectedId) && (
        <p className="px-4 py-2 text-xs">
          {locale === 'zh'
            ? '所选责任不符合当前筛选条件。'
            : 'The selected responsibility is outside the current filters.'}{' '}
          <button
            className="underline"
            onClick={() => {
              setSearch('')
              setFilter('all')
              setAssignee('all')
            }}
            type="button"
          >
            {locale === 'zh' ? '显示所选责任' : 'Show selected responsibility'}
          </button>
        </p>
      )}

      <div className="@container min-h-0 flex-1 overflow-auto p-3">
        <section aria-label={t.work} className="min-w-0">
          {view === 'kanban' ? (
            <div
              className={cn(
                'flex min-h-[25rem] items-stretch gap-2 overflow-x-auto pb-3',
                grabbing && 'cursor-grabbing'
              )}
              onMouseDown={onMouseDown}
              ref={lanesRef}
            >
              {groups.map(([group, title]) => {
                const order = laneOrder[group] ?? []

                const laneItems = items
                  .filter(item => attention(item) === group)
                  .sort((a, b) => {
                    const index = (id: string) => {
                      const rank = order.indexOf(id)

                      return rank < 0 ? order.length : rank
                    }

                    return index(a.id) - index(b.id)
                  })

                const cards = laneItems.filter(item => visible.includes(item))
                const wash = 'h-auto bg-[color-mix(in_srgb,var(--ui-bg-quinary)_50%,transparent)]'

                if (collapsed.has(group)) {
                  return (
                    <KanbanCollapsedLane
                      aria-label={locale === 'zh' ? `展开${title}` : `Expand ${title}`}
                      className={wash}
                      count={cards.length}
                      key={group}
                      label={title}
                      onClick={() => toggleLane(group)}
                    />
                  )
                }

                return (
                  <KanbanColumnSurface
                    action={
                      <>
                      {group === 'unassigned' && (
                        <Button
                          aria-label={locale === 'zh' ? '新建未分配工作' : 'New unassigned work'}
                          onClick={() => openCreation()}
                          size="icon-xs"
                          variant="ghost"
                        >
                          <Codicon name="add" size="0.75rem" />
                        </Button>
                      )}
                      <button
                        aria-label={locale === 'zh' ? `收起${title}` : `Collapse ${title}`}
                        className="ml-auto grid size-5 place-items-center rounded hover:bg-(--chrome-action-hover)"
                        onClick={() => toggleLane(group)}
                        type="button"
                      >
                        <Codicon name="chevron-left" size="0.75rem" />
                      </button>
                      </>
                    }
                    className={wash}
                    count={cards.length}
                    key={group}
                    label={title}
                  >
                    {cards.map(item => (
                      <div
                        className="relative"
                        key={item.id}
                        onDragOver={event => {
                          if (draggedLane.current !== group) {
                            event.dataTransfer.dropEffect = 'none'

                            return
                          }

                          event.preventDefault()
                          event.dataTransfer.dropEffect = 'move'
                        }}
                        onDrop={event => {
                          if (draggedLane.current !== group) {return}
                          event.preventDefault()
                          const id = event.dataTransfer.getData('text/plain')
                          const ids = laneItems.map(card => card.id)
                          const from = ids.indexOf(id)
                          const to = ids.indexOf(item.id)

                          if (from < 0 || from === to) {return}
                          ids.splice(from, 1)
                          ids.splice(to, 0, id)
                          setLaneOrder(current => ({ ...current, [group]: ids }))
                        }}
                      >
                        <button
                          aria-label={`${item.goal} (${item.id})`}
                          aria-pressed={item.id === selectedId}
                          className={kanbanCardClass(item.id === selectedId, 'w-full cursor-grab pr-9 text-left focus-visible:outline')}
                          draggable
                          onClick={() => select(item.id)}
                          onDragEnd={() => { draggedLane.current = null }}
                          onDragStart={event => {
                            startKanbanCardDrag(event, item.id)
                            draggedLane.current = group
                          }}
                          type="button"
                        >
                          <KanbanCardContent summary={item.result} title={item.goal} />
                          {item.outcome !== 'open' && (
                            <span className="text-xs font-medium">
                              {item.outcome === 'unsuccessful' ? t.unsuccessfulOutcome : t[item.outcome]}
                            </span>
                          )}
                          <span className="text-[0.625rem] text-(--ui-text-tertiary)">
                            {item.owner || t.unassigned}{item.commitment ? ` · ${reviewCommitment(item, locale)}` : ''}
                          </span>
                        </button>
                        {renderItemActions(item, "absolute top-1 right-1")}
                      </div>
                    ))}
                  </KanbanColumnSurface>
                )
              })}
            </div>
          ) : (
            <Suspense fallback={<p role="status">{locale === 'zh' ? '正在打开…' : 'Opening view…'}</p>}>
              {view === 'calendar' ? (
                <WingmanCalendar
                  calendar={calendar}
                  items={visible}
                  onCreate={openCreation}
                  onRangeChange={setCalendarRange}
                  onReschedule={reschedule}
                  onSelect={select}
                  selectedId={selectedId}
                  zh={locale === 'zh'}
                />
              ) : (
                <WingmanList
                  attentionLabels={attentionLabels}
                  grouping={listGrouping}
                  items={listItems}
                  onSelect={select}
                  renderActions={id => {
                    const item = items.find(entry => entry.id === id)

                    return item && renderItemActions(item)
                  }}
                  selectedId={selectedId}
                  zh={locale === 'zh'}
                />
              )}
            </Suspense>
          )}
          {visible.length === 0 && <p className="p-4 text-sm text-(--ui-text-secondary)">{t.empty}</p>}
        </section>
      </div>
      <footer
        aria-label={locale === 'zh' ? '工作视图' : 'Work view'}
        className="flex h-9 shrink-0 items-center gap-1 border-t border-(--ui-stroke-quaternary) px-2"
        data-slot="work-semantic-footer"
      >
        <Select onValueChange={value => {
          if (value === view || (value !== 'kanban' && value !== 'calendar' && value !== 'list')) {return}
          setCalendarRange(undefined)
          setView(value)
        }} value={view}>
          <SelectTrigger aria-label={locale === 'zh' ? '工作视图' : 'Work view'} className="h-6! w-26 shrink-0">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {(['kanban', 'calendar', 'list'] as const).map(item => (
              <SelectItem key={item} value={item}>{t[item]}</SelectItem>
            ))}
          </SelectContent>
        </Select>
        {view === 'list' ? (
          <>
            <span aria-hidden="true" className="h-3 w-px shrink-0 bg-(--ui-shell-divider)" />
            <Select onValueChange={value => {
              if (value === 'none' || value === 'attention' || value === 'owner') {setListGrouping(value)}
            }} value={listGrouping}>
              <SelectTrigger aria-label={locale === 'zh' ? '列表分组' : 'List grouping'} className="h-6!"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="none">{locale === 'zh' ? '不分组' : 'No grouping'}</SelectItem>
                <SelectItem value="attention">{locale === 'zh' ? '按关注分组' : 'Group by attention'}</SelectItem>
                <SelectItem value="owner">{locale === 'zh' ? '按责任人分组' : 'Group by owner'}</SelectItem>
              </SelectContent>
            </Select>
          </>
        ) : (
          <div className="flex min-w-0 items-center gap-2 overflow-x-auto whitespace-nowrap text-xs [scrollbar-width:none]">
            <span aria-hidden="true" className="h-3 w-px shrink-0 bg-(--ui-shell-divider)" />
            {view === 'kanban' ? (
              <span>{locale === 'zh' ? '按关注分组' : 'Grouped by attention'}</span>
            ) : (
              <>
                <Select disabled={!calendarRange} onValueChange={value => calendar.current?.getApi().changeView(value)} value={calendarRange?.view ?? 'dayGridMonth'}>
                  <SelectTrigger aria-label={locale === 'zh' ? '日历范围' : 'Calendar interval'} className="h-6! w-24 shrink-0">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="dayGridMonth">{locale === 'zh' ? '月' : 'Month'}</SelectItem>
                    <SelectItem value="timeGridWeek">{locale === 'zh' ? '周' : 'Week'}</SelectItem>
                    <SelectItem value="timeGridDay">{locale === 'zh' ? '日' : 'Day'}</SelectItem>
                    <SelectItem value="listWeek">{locale === 'zh' ? '日程' : 'Agenda'}</SelectItem>
                  </SelectContent>
                </Select>
                <span aria-hidden="true" className="h-3 w-px shrink-0 bg-(--ui-shell-divider)" />
                <div className="flex shrink-0 items-center gap-1">
                  <Button aria-label={locale === 'zh' ? '上一段' : 'Previous range'} disabled={!calendarRange} onClick={() => calendar.current?.getApi().prev()} size="icon-xs" variant="ghost">‹</Button>
                  <span aria-live="polite">{calendarRange?.title}</span>
                  <Button aria-label={locale === 'zh' ? '下一段' : 'Next range'} disabled={!calendarRange} onClick={() => calendar.current?.getApi().next()} size="icon-xs" variant="ghost">›</Button>
                  <Button disabled={!calendarRange} onClick={() => calendar.current?.getApi().today()} size="xs" variant="ghost">{locale === 'zh' ? '今天' : 'Today'}</Button>
                </div>
                <span aria-hidden="true" className="h-3 w-px shrink-0 bg-(--ui-shell-divider)" />
                <span lang="en">Asia/Shanghai</span>
              </>
            )}
          </div>
        )}
      </footer>
      <Dialog onOpenChange={open => { if (!open) {setCreation(null)} }} open={creation !== null}>
        <DialogContent>
          <form className="space-y-3 p-4" onSubmit={event => {
            event.preventDefault()
            const fields = new FormData(event.currentTarget)
            const goal = String(fields.get('goal') ?? '').trim()

            if (!goal) {return}
            const id = `WIA-${crypto.randomUUID()}`
            const timing = creation?.timing

            const item: Case = {
              id,
              goal,
              criteria: String(fields.get('criteria') ?? '').trim(),
              owner: '',
              assignment: requestAssignment ? 'pending' : undefined,
              outcome: 'open',
              needsHuman: false,
              commitment: timing ? timing.date : '',
              timing: timing ? [{ ...timing, id: `${id}:timing`, kind: timingKind, end: timingKind === 'commitment' ? timing.end : undefined }] : undefined,
              result: 'No confirmed effect.',
              evidence: '',
              events: requestAssignment ? ['Work created', 'Assignment requested'] : ['Work created']
            }

            setItems(current => [item, ...current])
            setCreation(null)
            setFilter('all')
            setAssignee('all')
            setSearch('')
            select(id)
          }}>
            <DialogTitle>{locale === 'zh' ? '新建工作' : 'New work'}</DialogTitle>
            <label className="block text-sm">{locale === 'zh' ? '目标' : 'Goal'}<Input name="goal" required /></label>
            <label className="block text-sm">{locale === 'zh' ? '完成标准' : 'Completion criteria'}<Input name="criteria" /></label>
            <Select onValueChange={value => setRequestAssignment(value === 'wingman')} value={requestAssignment ? 'wingman' : 'unassigned'}>
              <SelectTrigger aria-label={locale === 'zh' ? '委派' : 'Assignment'}><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="unassigned">{t.unassigned}</SelectItem>
                <SelectItem value="wingman">Wingman</SelectItem>
              </SelectContent>
            </Select>
            {creation?.timing && (
              <fieldset className="space-y-1 text-sm">
                <legend>{locale === 'zh' ? '拟定时间' : 'Proposed timing'}</legend>
                <p>{creation.timing.date}{timingKind === 'commitment' && creation.timing.end ? ` – ${creation.timing.end}` : ''}</p>
                <Select onValueChange={value => setTimingKind(value === 'commitment' ? 'commitment' : 'deadline')} value={timingKind}>
                  <SelectTrigger aria-label={locale === 'zh' ? '时间用途' : 'Timing purpose'}><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="deadline">{locale === 'zh' ? '截止日期' : 'Deadline'}</SelectItem>
                    <SelectItem value="commitment">{locale === 'zh' ? '计划承诺' : 'Intended commitment'}</SelectItem>
                  </SelectContent>
                </Select>
              </fieldset>
            )}
            <div className="flex justify-end gap-2">
              <Button onClick={() => setCreation(null)} type="button" variant="outline">{locale === 'zh' ? '取消' : 'Cancel'}</Button>
              <Button type="submit">{locale === 'zh' ? '创建' : 'Create'}</Button>
            </div>
          </form>
        </DialogContent>
      </Dialog>
    </main>
  )
}

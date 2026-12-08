import './wingman-calendar.css'

import type { EventInput } from '@fullcalendar/core'
import zhCn from '@fullcalendar/core/locales/zh-cn'
import dayGrid from '@fullcalendar/daygrid'
import interaction from '@fullcalendar/interaction'
import list from '@fullcalendar/list'
import luxon from '@fullcalendar/luxon3'
import FullCalendar from '@fullcalendar/react'
import timeGrid from '@fullcalendar/timegrid'
import { type RefObject, useMemo, useState } from 'react'

import { formatCalendarEventTime } from './calendar-event-time'

const displayTimeZone = 'Asia/Shanghai'
const plugins = [dayGrid, timeGrid, list, luxon, interaction]

const kinds = {
  en: { recurrence: 'Recurring review', tentative: 'Tentative reply', deadline: 'Deadline', commitment: 'Commitment' },
  zh: { recurrence: '定期检查', tentative: '预计回复', deadline: '截止时间', commitment: '承诺' }
}

type CalendarItem = {
  id: string
  goal: string
  owner: string
  outcome: string
  timing?: Array<{
    id: string
    date: string
    kind: keyof typeof kinds.en
    allDay?: boolean
    end?: string
    reschedulable?: boolean
  }>
}

export function WingmanCalendar({
  items,
  selectedId,
  zh,
  calendar,
  initialDate,
  initialView,
  onRangeChange,
  onCreate,
  onReschedule,
  onSelect
}: {
  items: CalendarItem[]
  selectedId: string
  zh: boolean
  calendar: RefObject<FullCalendar | null>
  initialDate?: string
  initialView?: 'dayGridMonth' | 'timeGridWeek' | 'timeGridDay' | 'listWeek'
  onRangeChange: (range: { title: string; view: string; date: string }) => void
  onCreate: (timing: { date: string; end?: string; allDay: boolean }) => void
  onReschedule: (workId: string, occurrenceId: string, date: string, allDay: boolean) => boolean | Promise<boolean>
  onSelect: (id: string) => void
}) {
  const labels = kinds[zh ? 'zh' : 'en']

  const events = useMemo(
    () =>
      items.flatMap<EventInput>(item => {
        if (item.outcome === 'cancelled' || item.outcome === 'unsuccessful') {
          return []
        }

        return (item.timing ?? []).map(timing => ({
          id: timing.id,
          start: timing.date,
          end: timing.end,
          startEditable:
            item.outcome === 'open' && Boolean(item.owner && timing.reschedulable) && !timing.allDay && !timing.end,
          durationEditable: false,
          allDay: timing.allDay ?? false,
          title: `${labels[timing.kind]} · ${item.goal}`,
          classNames: [`work-calendar-${timing.kind}`, ...(selectedId === item.id ? ['work-calendar-selected'] : [])],
          extendedProps: {
            workId: item.id,
            timeLabel: formatCalendarEventTime(
              timing.date,
              timing.allDay ?? false,
              zh ? 'zh-CN' : 'en',
              displayTimeZone,
              timing.end
            )
          }
        }))
      }),
    [items, labels, selectedId, zh]
  )

  const [range, setRange] = useState<{ start: string; end: string }>()
  const selected = events.filter(event => event.extendedProps?.workId === selectedId)

  const selectedOutsideRange =
    range &&
    selected.length > 0 &&
    selected.every(
      event =>
        typeof event.start === 'string' &&
        (event.start.slice(0, 10) < range.start || event.start.slice(0, 10) >= range.end)
    )

  return (
    <section aria-label={zh ? '责任日历' : 'Responsibility calendar'} className="work-review-calendar">
      {selectedOutsideRange && (
        <p className="mb-2 text-xs">
          {zh ? '所选责任在当前日期范围之外。' : 'The selected responsibility is outside this date range.'}{' '}
          <button
            className="underline focus-visible:outline"
            onClick={() => calendar.current?.getApi().gotoDate(String(selected[0].start))}
            type="button"
          >
            {zh ? '显示所选责任' : 'Show selected responsibility'}
          </button>
        </p>
      )}
      <FullCalendar
        dateClick={({ dateStr, allDay }) => onCreate({ date: dateStr, allDay })}
        datesSet={({ startStr, endStr, view }) => {
          setRange({ start: startStr.slice(0, 10), end: endStr.slice(0, 10) })
          const date = view.calendar.getDate()
          const dateKey = `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`
          onRangeChange({ title: view.title, view: view.type, date: dateKey })
        }}
        dayMaxEvents
        displayEventTime={false}
        eventClick={({ event }) => onSelect(event.extendedProps.workId)}
        eventContent={({ event }) => (
          <span className="inline-block max-w-full truncate align-bottom" title={event.title}>
            {event.extendedProps.timeLabel && <strong>{event.extendedProps.timeLabel} </strong>}
            {event.title}
          </span>
        )}
        eventDidMount={({ event, el }) =>
          el.setAttribute(
            'aria-label',
            `${event.title} (${event.extendedProps.workId})${event.extendedProps.timeLabel ? ` · ${event.extendedProps.timeLabel}` : ''}`
          )
        }
        eventDisplay="block"
        eventDrop={async ({ event, revert }) => {
          if (!(await onReschedule(event.extendedProps.workId, event.id, event.startStr, event.allDay))) {
            revert()
          }
        }}
        eventInteractive
        events={events}
        headerToolbar={false}
        height="auto"
        initialDate={initialDate ?? new Date().toISOString().slice(0, 10)}
        initialView={initialView ?? 'dayGridMonth'}
        locale={zh ? zhCn : 'en'}
        plugins={plugins}
        ref={calendar}
        select={({ startStr, endStr, allDay, view }) => {
          view.calendar.unselect()
          onCreate({ date: startStr, end: endStr, allDay })
        }}
        selectable
        timeZone={displayTimeZone}
      />
    </section>
  )
}

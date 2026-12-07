/** Format the original instant. Calendar wall-clock slots may share a time at a DST fold. */
export function formatCalendarEventTime(date: string, allDay: boolean, locale: string, timeZone: string, end?: string) {
  if (allDay) {return ''}

  const time = new Intl.DateTimeFormat(locale, {
    timeZone,
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
    timeZoneName: 'shortOffset'
  })

  const start = time.format(new Date(date))

  return end ? `${start} – ${time.format(new Date(end))}` : start
}

export function formatWorkCommitment(date: string, allDay: boolean, locale: string, end?: string): string {
  const day = new Intl.DateTimeFormat(locale, {
    timeZone: allDay ? 'UTC' : 'Asia/Shanghai',
    dateStyle: 'medium',
  }).format(new Date(date))

  const time = formatCalendarEventTime(date, allDay, locale, 'Asia/Shanghai')

  if (allDay) {return day}
  const start = `${day} · ${time}`

  return end ? `${start} – ${formatWorkCommitment(end, false, locale)}` : start
}

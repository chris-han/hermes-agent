export const OPERATIONS_DESTINATIONS = ['tasks', 'schedules', 'execution-history'] as const
export type OperationsDestination = typeof OPERATIONS_DESTINATIONS[number]

export function operationsDestination(search: string): OperationsDestination {
  const value = new URLSearchParams(search).get('destination')

  return value === 'schedules' || value === 'execution-history' ? value : 'tasks'
}

export function operationsLabel(destination: OperationsDestination, locale: string): string {
  const labels = {
    tasks: ['Tasks', '任务'],
    schedules: ['Schedules', '排程'],
    'execution-history': ['Execution History', '执行历史'],
  } as const

  return labels[destination][locale.startsWith('zh') ? 1 : 0]
}

export function operationsSearch(search: string, destination: OperationsDestination, jobId?: string): string {
  const query = new URLSearchParams(search)

  if (destination === 'tasks') {query.delete('destination')}
  else {query.set('destination', destination)}

  if (jobId) {query.set('job', jobId)}

  return query.size ? '?' + query.toString() : ''
}

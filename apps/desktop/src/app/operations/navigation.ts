import type { HermesConnection } from '@/global'

export const NATIVE_OPERATIONS_ROUTE = '/operations'

export function isNativeOperationsHash(hash: string) {
  return hash.startsWith('#') && hash.slice(1).split('?', 1)[0] === NATIVE_OPERATIONS_ROUTE
}

export function desktopOperationsOwner(connection: HermesConnection | null, signedView: boolean) {
  if (!connection) {return null}

  if (connection.transport === 'semantier-workspace-http') {
    const scope = connection.workspaceScope

    return signedView && connection.connectionId && scope?.userId && scope.workspaceId && scope.organizationId
      ? 'workspace' : 'unsupported'
  }

  return connection.mode === 'local' ? 'native' : 'unsupported'
}

export function desktopOperationsScope(connection: HermesConnection | null, localProfile?: string) {
  if (!connection) {return ''}

  const scope = connection.workspaceScope

  return JSON.stringify([connection.connectionId, connection.baseUrl, connection.mode, connection.transport,
    scope ? [scope.userId, scope.workspaceId, scope.organizationId] : localProfile])
}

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

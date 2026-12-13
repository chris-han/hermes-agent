import {
  assertWorkspaceScope,
  workspaceDesktopSessions,
  type WorkspaceHistory,
  type WorkspaceIdentity,
  type WorkspaceMessage,
  type WorkspaceScope,
  workspaceSidebarSessions
} from '../../shared/src/workspace-session'

import type { HermesApiRequest, HermesConnection } from './global'
import type { RendererHost, RendererWorkspacePort } from './renderer-host'

const NOOP = () => () => {}

function apiError(response: Response, body: unknown): Error & { statusCode?: number } {
  const detail =
    body && typeof body === 'object' && 'detail' in body ? String((body as { detail: unknown }).detail) : ''

  const error = new Error(detail || `Semantier Workspace request failed (${response.status}).`) as Error & {
    statusCode?: number
  }

  error.statusCode = response.status

  return error
}

function signedRequest(path: string, init: RequestInit = {}): Promise<Response> {
  const url = new URL(path, window.location.origin)

  if (url.origin !== window.location.origin) {throw new Error('Browser host requests must remain same-origin.')}

  const method = (init.method || 'GET').toUpperCase()
  const headers = new Headers(init.headers)

  if (!['GET', 'HEAD', 'OPTIONS'].includes(method)) {
    headers.set('x-semantier-csrf', '1')
    headers.set('content-type', headers.get('content-type') || 'application/json')
  }

  return fetch(url.href, {
    ...init,
    headers,
    credentials: 'same-origin',
    cache: 'no-store',
    redirect: 'error'
  })
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await signedRequest(path, init)
  const body = await response.json().catch(() => null)

  if (!response.ok) {throw apiError(response, body)}

  return body as T
}

async function readIdentity(): Promise<WorkspaceIdentity> {
  return json<WorkspaceIdentity>('/auth/context')
}

function workspaceApiPath(path: string): string {
  if (!path.startsWith('/api/') || path.startsWith('/api/semantier-proxy/')) {
    throw new Error('Browser host only accepts relative Runtime API paths.')
  }

  const url = new URL(path, window.location.origin)

  if (url.origin !== window.location.origin || url.pathname.split('/').includes('..')) {
    throw new Error('Invalid Runtime API path.')
  }

  return `/api/semantier-proxy${url.pathname}${url.search}`
}

function toWorkspaceHistory(
  sessionId: string,
  value: {
    session_id?: string
    messages?: Array<Record<string, unknown>>
    pagination?: { has_more?: boolean; next_cursor?: string }
  }
): WorkspaceHistory {
  if (value.session_id !== sessionId || !Array.isArray(value.messages)) {
    throw Object.assign(new Error('This conversation is unavailable in the current workspace.'), { statusCode: 404 })
  }

  const messages: WorkspaceMessage[] = value.messages.map(row => ({
    messageId: String(row.id ?? row.row_id ?? ''),
    role: typeof row.role === 'string' ? row.role : 'unknown',
    content: row.content,
    ...(typeof row.content === 'string' ? { text: row.content } : {}),
    ...(row.metadata && typeof row.metadata === 'object' ? { metadata: row.metadata as Record<string, unknown> } : {}),
    ...(typeof row.timestamp === 'number' ? { timestamp: row.timestamp * 1000 } : {})
  }))

  return {
    sessionId,
    messages,
    ...(typeof value.pagination?.has_more === 'boolean' ? { hasMore: value.pagination.has_more } : {}),
    ...(typeof value.pagination?.next_cursor === 'string' ? { nextCursor: value.pagination.next_cursor } : {})
  }
}

function createWorkspacePort(): RendererWorkspacePort {
  return {
    async identity(origin) {
      if (new URL(origin).origin !== window.location.origin)
        {throw new Error('Workspace identity must use the current origin.')}

      return readIdentity()
    },
    async history(origin, scope, sessionId, afterId) {
      if (new URL(origin).origin !== window.location.origin)
        {throw new Error('Session history must use the current origin.')}

      assertWorkspaceScope(await readIdentity(), scope)
      const suffix = afterId ? `?after_id=${encodeURIComponent(afterId)}` : ''

      const value = await json<Parameters<typeof toWorkspaceHistory>[1]>(
        `/api/semantier-proxy/api/sessions/${encodeURIComponent(sessionId)}/messages${suffix}`
      )

      assertWorkspaceScope(await readIdentity(), scope)

      return toWorkspaceHistory(sessionId, value)
    }
  }
}

export function createBrowserWorkspaceHost(): RendererHost {
  const workspace = createWorkspacePort()
  let connection: HermesConnection | null = null

  const getConnection = async (): Promise<HermesConnection> => {
    const identity = await workspace.identity(window.location.origin)
    const scope = scopeFromIdentity(identity)

    const next: HermesConnection = {
      transport: 'semantier-workspace-http',
      workspaceScope: scope,
      baseUrl: window.location.origin,
      connectionId: `workspace:${scope.workspaceId}`,
      mode: 'remote',
      remoteKind: 'cloud',
      profile: 'default',
      isFullscreen: false,
      nativeOverlayWidth: 0,
      token: '',
      wsUrl: '',
      logs: [],
      windowButtonPosition: null
    }

    connection = next

    return next
  }

  return {
    semantierUi: true,
    nativeRuntimeControl: false,
    workspace,
    getConnection,
    getConnectionFor: getConnection,
    getBootProgress: async () => ({
      error: null,
      fakeMode: false,
      message: '',
      phase: 'init',
      progress: 0,
      running: false,
      timestamp: Date.now()
    }),
    onBootProgress: NOOP,
    onBackendExit: NOOP,
    api: async <T>(request: HermesApiRequest): Promise<T> => {
      const scope = request.workspaceScope ?? connection?.workspaceScope

      if (scope) {assertWorkspaceScope(await readIdentity(), scope)}
      const path = workspaceApiPath(request.path)
      const method = request.method || (request.body || request.upload ? 'POST' : 'GET')
      const requested = new URL(request.path, window.location.origin)

      if (requested.pathname === '/api/profiles/sessions/sidebar') {
        const profile = requested.searchParams.get('profile') ?? requested.searchParams.get('recents_profile')

        if (method !== 'GET' || request.body !== undefined || request.upload) {
          throw Object.assign(new Error('Workspace Main session inventory is read-only.'), { statusCode: 405 })
        }

        if (profile && profile !== 'default') {
          throw Object.assign(new Error('This Workspace session list is outside the active Workspace profile.'), { statusCode: 404 })
        }

        const inventory = await json<{ sessions?: unknown[] }>(workspaceApiPath('/api/sessions'))

        if (!Array.isArray(inventory.sessions)) {throw new Error('Workspace Main returned an invalid session inventory.')}

        const sidebar = workspaceSidebarSessions(workspaceDesktopSessions(inventory.sessions))

        if (scope) {assertWorkspaceScope(await readIdentity(), scope)}

        return sidebar as T
      }

      const headers = new Headers()
      let body: BodyInit | undefined

      if (request.upload) {
        const form = new FormData()
        form.append(
          'file',
          new Blob([request.upload.bytes], { type: request.upload.contentType || 'application/octet-stream' }),
          request.upload.filename
        )
        body = form
      } else if (request.body !== undefined) {
        headers.set('content-type', 'application/json')
        body = JSON.stringify(request.body)
      }

      const response = await signedRequest(path, {
        method,
        headers,
        body,
        ...(request.timeoutMs ? { signal: AbortSignal.timeout(request.timeoutMs) } : {})
      })

      const contentType = response.headers.get('content-type') || ''

      const value =
        response.status === 204
          ? undefined
          : contentType.includes('json')
            ? await response.json().catch(() => null)
            : await response.text()

      if (!response.ok) {throw apiError(response, value)}

      if (scope) {assertWorkspaceScope(await readIdentity(), scope)}

      return value as T
    }
  }
}

function scopeFromIdentity(identity: WorkspaceIdentity): WorkspaceScope {
  const scope = {
    userId: identity.user?.user_id || '',
    workspaceId: identity.workspace?.id || identity.user?.workspace_id || '',
    organizationId: identity.organization_id || ''
  }

  assertWorkspaceScope(identity, scope)

  return scope
}

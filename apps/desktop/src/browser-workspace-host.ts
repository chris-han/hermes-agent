import { decodeHostedProjectFileResponse, hostedProjectOwnerPath, isHostedProjectEndpoint } from '../../shared/src/hosted-project-transport'
import {
  agentSitrepAction,
  assertAgentSitrepHistory,
  assertWorkspaceScope,
  createWorkspaceSessionReads,
  requireAgentSitrepCompletion,
  requireWorkspaceCompletion,
  WORKSPACE_USER_STOP_ERROR,
  workspaceDesktopSessions,
  type WorkspaceIdentity,
  type WorkspaceScope,
  workspaceSidebarSessions
} from '../../shared/src/workspace-session'
import { createWorkspaceWeixinTasks } from '../../shared/src/workspace-weixin'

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

async function successfulWorkspaceRequest(path: string, init?: RequestInit): Promise<Response> {
  const response = await signedRequest(path, init)

  if (!response.ok) {throw apiError(response, await response.json().catch(() => null))}

  return response
}

function createWorkspacePort(wingmanEnabled: boolean): RendererWorkspacePort {
  const reads = createWorkspaceSessionReads(
    path => successfulWorkspaceRequest(path.startsWith('/api/sessions/') ? workspaceApiPath(path) : path),
    { sessionDb: true }
  )

  const streams = new Map<string, { requestId: string; controller: AbortController }>()

  const streamKey = (scope: WorkspaceScope, sessionId: string) =>
    JSON.stringify([scope.userId, scope.workspaceId, scope.organizationId, sessionId])

  async function assertSignedScope(origin: string, scope: WorkspaceScope) {
    if (new URL(origin).origin !== window.location.origin) {
      throw new Error('Workspace requests must use the current origin.')
    }

    assertWorkspaceScope(await reads.identity(), scope)
  }

  async function history(origin: string, scope: WorkspaceScope, sessionId: string, afterId?: string) {
    await assertSignedScope(origin, scope)
    const result = await reads.history(sessionId, afterId)
    await assertSignedScope(origin, scope)

    return result
  }

  function wingmanPort(): Pick<RendererWorkspacePort, 'ensureWingmanChat' | 'nativeContext' |
    'bindNativeContext' | 'createWeixinWork' | 'weixinWork' | 'weixinWorkQr' | 'updateWeixinWork' | 'approveWeixin'> {
    function scopedRequest(origin: string) {
      return async (path: string, body: Record<string, unknown> | undefined, scope: WorkspaceScope) => {
        await assertSignedScope(origin, scope)

        const response = await successfulWorkspaceRequest(path, body === undefined
          ? undefined : { method: 'POST', body: JSON.stringify(body) })

        try {
          await assertSignedScope(origin, scope)
        } catch (error) {
          await response.body?.cancel()
          throw error
        }

        return response
      }
    }

    return {
      async ensureWingmanChat(origin, scope) {
        const result: Awaited<ReturnType<NonNullable<RendererWorkspacePort['ensureWingmanChat']>>> =
          await (await scopedRequest(origin)('/api/winman', {}, scope)).json()

        if (!result?.bot_id || !result.native_profile_id || !result.profile?.name ||
            result.profile.path !== result.native_profile_id || !result.profile.canonical_session?.id) {
          throw new Error('The server-owned canonical Bot Chat is unavailable.')
        }

        return result
      },
      async nativeContext(origin, scope, sessionId) {
        return (await scopedRequest(origin)(`/api/winman/context/${encodeURIComponent(sessionId)}`, undefined, scope)).json()
      },
      async bindNativeContext(origin, scope, sessionId, originalSessionKey) {
        return (await scopedRequest(origin)(`/api/winman/context/${encodeURIComponent(sessionId)}`,
          { original_session_key: originalSessionKey }, scope)).json()
      },
      createWeixinWork: (origin, ...args) => createWorkspaceWeixinTasks(scopedRequest(origin)).createWeixinWork(...args),
      weixinWork: (origin, ...args) => createWorkspaceWeixinTasks(scopedRequest(origin)).weixinWork(...args),
      weixinWorkQr: (origin, ...args) => createWorkspaceWeixinTasks(scopedRequest(origin)).weixinWorkQr(...args),
      updateWeixinWork: (origin, ...args) => createWorkspaceWeixinTasks(scopedRequest(origin)).updateWeixinWork(...args),
      approveWeixin: (origin, ...args) => createWorkspaceWeixinTasks(scopedRequest(origin)).approveWeixin(...args)
    }
  }

  return {
    ...(wingmanEnabled ? wingmanPort() : {}),
    async identity(origin) {
      if (new URL(origin).origin !== window.location.origin)
        {throw new Error('Workspace identity must use the current origin.')}

      return reads.identity()
    },
    history,
    async createSession(origin, scope, label, requestIdentity) {
      if (!/^[A-Za-z0-9_-]{1,96}$/.test(requestIdentity)) {throw new Error('Invalid Main creation request identity.')}
      await assertSignedScope(origin, scope)

      const result = await json<{ ok?: boolean; sessionKey?: string; entry?: { key?: string } }>('/api/sessions?owner=sessiondb', {
        method: 'POST', body: JSON.stringify({ label, requestIdentity })
      })

      if (result?.ok !== true || typeof result.sessionKey !== 'string' || !result.sessionKey ||
          result.sessionKey !== result.entry?.key) {
        throw new Error('Main creation did not return its server-owned conversation.')
      }

      return history(origin, scope, result.sessionKey)
    },
    async send(origin, scope, sessionId, message, requestIdentity) {
      if (!requestIdentity.trim()) {throw new Error('A message request identity is required.')}
      const sitrepAction = agentSitrepAction(message)
      const key = streamKey(scope, sessionId)

      if (streams.has(key)) {throw new Error('A Main stream is already pending in this renderer.')}
      const stream = { requestId: requestIdentity, controller: new AbortController() }
      streams.set(key, stream)

      try {
        await assertSignedScope(origin, scope)

        if (sitrepAction) {
          const response = await successfulWorkspaceRequest(workspaceApiPath('/api/sessions/' + encodeURIComponent(sessionId) + '/chat'), {
            method: 'POST',
            body: JSON.stringify({message, requestIdentity, tool_action: sitrepAction}),
            signal: stream.controller.signal
          })

          await requireAgentSitrepCompletion(response, sessionId, requestIdentity)

          const retained = await history(origin, scope, sessionId)
          assertAgentSitrepHistory(retained, requestIdentity)

          return retained
        }

        const response = await successfulWorkspaceRequest('/api/send-stream?owner=sessiondb', {
          method: 'POST',
          body: JSON.stringify({
            sessionKey: sessionId, friendlyId: sessionId, message, history: [],
            requestIdentity, idempotencyKey: requestIdentity, locale: 'en'
          }),
          signal: stream.controller.signal
        })

        await requireWorkspaceCompletion(response)

        return await history(origin, scope, sessionId)
      } catch (error) {
        if (stream.controller.signal.aborted) {throw new Error(`${WORKSPACE_USER_STOP_ERROR}:${requestIdentity}`)}
        throw error
      } finally {
        streams.delete(key)
      }
    },
    async interrupt(origin, scope, sessionId, requestId) {
      await assertSignedScope(origin, scope)
      const stream = streams.get(streamKey(scope, sessionId))

      if (!stream || stream.requestId !== requestId) {return { cancel_requested: false }}
      stream.controller.abort()

      return { cancel_requested: true, request_id: requestId }
    }
  }
}

export function createBrowserWorkspaceHost(): RendererHost {
  const taskRuntime = import.meta.env.VITE_TASK_RUNTIME === '1'
  const workspace = createWorkspacePort(!taskRuntime || import.meta.env.VITE_WINMAN === '1')
  let connection: HermesConnection | null = null

  const getConnection = async (): Promise<HermesConnection> => {
    const identity = await workspace.identity(window.location.origin)
    const scope = scopeFromIdentity(identity)

    const next: HermesConnection = {
      transport: 'semantier-workspace-http',
      workspaceScope: scope,
      baseUrl: window.location.origin,
      connectionId: `workspace:${JSON.stringify([scope.userId, scope.workspaceId, scope.organizationId])}`,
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
      const method = request.method || (request.body || request.upload ? 'POST' : 'GET')
      const projectRequest = isHostedProjectEndpoint(request.path)
      const projectPath = projectRequest && hostedProjectOwnerPath(request.path, method, request.body)

      if (projectRequest && (!projectPath || !request.workspaceScope || request.upload ||
          (request.profile && request.profile !== 'default'))) {throw new Error('Unsupported hosted project operation.')}

      const path = projectPath || (request.path === '/api/system/plugins' && method === 'GET' && !request.body && !request.upload
        ? '/api/semantier-proxy/system/plugins' : workspaceApiPath(request.path))

      const requested = new URL(request.path, window.location.origin)

      if (requested.pathname === '/api/profiles/sessions/sidebar') {
        const profile = requested.searchParams.get('profile') ?? requested.searchParams.get('recents_profile')

        if (method !== 'GET' || request.body !== undefined || request.upload) {
          throw Object.assign(new Error('Workspace Main session inventory is read-only.'), { statusCode: 405 })
        }

        if (profile && profile !== 'default') {
          throw Object.assign(new Error('This Workspace session list is outside the active Workspace profile.'), { statusCode: 404 })
        }

        const inventory = await json<{ sessions?: unknown[] }>(workspaceApiPath('/api/sessions?owner=sessiondb'))

        if (!Array.isArray(inventory.sessions)) {throw new Error('Workspace Main returned an invalid session inventory.')}

        const sidebar = workspaceSidebarSessions(workspaceDesktopSessions(inventory.sessions))

        if (scope) {assertWorkspaceScope(await readIdentity(), scope)}

        return sidebar as T
      }

      const headers = new Headers()

      if (projectRequest && scope) {
        headers.set('X-Semantier-User-Id', scope.userId)
        headers.set('X-Semantier-Organization-Id', scope.organizationId)
        headers.set('X-Semantier-Workspace-Id', scope.workspaceId)
      }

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

      if(projectRequest) {
        if(!response.ok) {throw apiError(response,await response.json().catch(()=>null))}
        const value=await decodeHostedProjectFileResponse(path,method,response)

        if(scope){assertWorkspaceScope(await readIdentity(),scope)}

        return value as T
      }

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

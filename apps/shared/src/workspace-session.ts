export const WORKSPACE_USER_STOP_ERROR = 'semantier.workspace.user_stop.v1'

/** The server-reported identity and workspace for this signed session. */
export interface WorkspaceIdentity {
  authenticated: boolean
  password_login_enabled?: boolean
  protected_weixin_account_linking?: boolean
  protected_weixin_pc_qr?: boolean
  account_provisioning?: { inference_ready?: boolean; reason?: string | null }
  organization_id?: null | string
  dataset_type?: null | string
  user?: null | { user_id: string; workspace_id: string; name?: string; avatar_url?: null | string; password_login_name?: string | null; weixin_linked?: boolean; weixin_pc_linked?: boolean; weixin_pc_connection?: string }
  workspace?: null | { id: string; slug?: string }
}

export interface WorkspaceScope {
  userId: string
  workspaceId: string
  organizationId: string
}

export function assertWorkspaceScope(identity: WorkspaceIdentity, expected: WorkspaceScope): void {
  if (!identity.authenticated || !expected?.userId || !expected.workspaceId || !expected.organizationId ||
    identity.user?.user_id !== expected.userId || identity.workspace?.id !== expected.workspaceId ||
    identity.organization_id !== expected.organizationId) {
    throw new Error('The Semantier account or workspace changed. Reconnect before continuing.')
  }
}

export const NEXT_PROMPT_TASK = 'context_aware_next_prompt'

/** Only the signed profile inventory can publish this chat contribution.
 * It owns no routes and grants no installed-application operations. */
export function hasWorkspaceNextPrompt(inventory: unknown): boolean {
  if (!inventory || typeof inventory !== 'object' || !('plugins' in inventory) || !Array.isArray(inventory.plugins)) {
    return false
  }

  const matches = inventory.plugins.filter(item => item?.id === NEXT_PROMPT_TASK)
  const [item] = matches

  if (matches.length !== 1 || item.sourceTier !== 'workspace' || item.enabled !== true) {return false}

  const renderer = item.rendererModule

  return renderer?.firstPartyPinned === true && renderer.sdkContract === 'hermes.plugin-sdk.v1' &&
    renderer.path === 'desktop/plugin.js' && typeof renderer.sha256 === 'string' && /^[a-f0-9]{64}$/.test(renderer.sha256) &&
    Array.isArray(renderer.routes) && renderer.routes.length === 0 &&
    Array.isArray(renderer.contributionRoutes) && renderer.contributionRoutes.length === 1 &&
    renderer.contributionRoutes[0] === '/chat' &&
    !('release' in renderer) && !('generation' in renderer) && !('operations' in renderer)
}

export interface WorkspaceMessage {
  messageId: string
  role: string
  linkedAttemptId?: string
  text?: string
  content?: unknown
  metadata?: Record<string, unknown>
}

export interface WorkspaceHistory {
  nextCursor?: string
  hasMore?: boolean
  sessionId: string
  messages: WorkspaceMessage[]
}

/** Project the signed Workspace Main session inventory into the existing Desktop sidebar shape. */
export function workspaceDesktopSessions(sessions: unknown[]) {
  return sessions.map(item => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      throw new Error('Workspace Main returned an invalid session row.')
    }

    const row = item as {
      key?: string; id?: string; session_key?: string; title?: string
      createdAt?: number; updatedAt?: number; status?: string; model?: string; platform?: string
      started_at?: number; last_active?: number; is_active?: boolean; source?: string
    }

    const id = row.key || row.session_key || row.id

    if (typeof id !== 'string' || !id) { throw new Error('Workspace Main session row has no stable identity.') }

    return {
      ...row,
      id,
      profile: 'default',
      started_at: row.createdAt === undefined ? row.started_at : row.createdAt / 1000,
      last_active: row.updatedAt === undefined ? row.last_active : row.updatedAt / 1000,
      is_active: row.status === undefined ? row.is_active : row.status === 'running',
      source: row.source || row.platform
    }
  })
}

/** Cron and messaging slices are owned by their native services, not Workspace Main. */
export function workspaceSidebarSessions(sessions: unknown[]) {
  return {
    recents: { sessions },
    cron: { sessions: [], unavailable: true },
    messaging: { sessions: [], unavailable: true }
  }
}

/** Present existing server IDs in Desktop's transcript shape; never mint replacements. */
export function workspaceTranscript(history: WorkspaceHistory) {
  return history.messages.map(message => {
    const numericId = /^\d+$/.test(message.messageId) ? Number(message.messageId) : NaN

    return {
      ...message,
      content: message.text ?? message.content,
      ...(Number.isSafeInteger(numericId) ? { id: numericId, row_id: numericId } : {}),
      display_metadata: message.metadata,
      // Workspace timestamps are milliseconds; Native transcript timestamps are seconds.
      timestamp: typeof (message as WorkspaceMessage & { timestamp?: number }).timestamp === 'number'
        ? (message as WorkspaceMessage & { timestamp: number }).timestamp / 1000
        : undefined
    }
  })
}

/** Signed Main reads shared by hosts that provide their own HTTP requester. */
export function createWorkspaceSessionReads(
  request: (path: string) => Promise<Response>,
  { sessionDb = false } = {}
) {
  return {
    async identity(): Promise<WorkspaceIdentity> {
      try {
        return await (await request('/auth/context')).json()
      } catch (error) {
        if ((error as { statusCode?: number }).statusCode === 401) {
          return { authenticated: false }
        }

        throw error
      }
    },
    async sessions(): Promise<{ sessions: Array<{ id?: string; key?: string; title?: string }> }> {
      return (await request('/api/sessions')).json()
    },
    async history(sessionKey: string, afterId?: string): Promise<WorkspaceHistory> {
      if (afterId !== undefined && !/^\d+$/.test(afterId)) { throw new Error('Invalid message cursor.') }
      const nativeHistory = async (): Promise<WorkspaceHistory> => {
        const nativeQuery = afterId === undefined ? '' : '?after_id=' + encodeURIComponent(afterId)
        const snapshot = await (await request(
          '/api/sessions/' + encodeURIComponent(sessionKey) + '/messages' + nativeQuery
        )).json()

        return {
          sessionId: snapshot.session_id, hasMore: snapshot.pagination?.has_more,
          nextCursor: snapshot.pagination?.next_cursor,
          messages: snapshot.messages.map((row: { id: number; role: string; content: unknown; metadata?: Record<string, unknown> }) =>
            ({ messageId: String(row.id), role: row.role, content: row.content, metadata: row.metadata }))
        }
      }

      let result: WorkspaceHistory

      if (sessionDb) {
        result = await nativeHistory()
      } else {
        const query = new URLSearchParams({ sessionKey })

        if (afterId !== undefined) { query.set('afterId', afterId) }

        try {
          result = await (await request(`/api/history?${query}`)).json()
        } catch (error) {
          if ((error as { statusCode?: number }).statusCode !== 404) { throw error }
          result = await nativeHistory()
        }
      }

      // A foreign/missing Workspace history may deliberately be an empty 200.
      // Never adopt its "new" placeholder as the requested durable session.
      if (result.sessionId !== sessionKey) {
        throw Object.assign(new Error('This conversation is unavailable in the current workspace.'), { statusCode: 404 })
      }

      return result
    }
  }
}

/** A reserved status command must not fall through to a model/worker. */
export function agentSitrepAction(message: string) {
  if (message.startsWith('Fidelis SITREP — user requested a read-only status report.')) {
    throw new Error('Invalid SITREP request: the explicit read-only action is required.')
  }
  if (!/^\/sitrep(?:\s|$)/.test(message.trimStart())) { return undefined }
  const match = /^\/sitrep (all|agent_(?:scope|profile_scope)_[a-f0-9]{32}) ([a-f0-9]{64})$/.exec(message)
  if (!match) { throw new Error('Invalid SITREP request.') }
  return { name: 'agent_sitrep', arguments: { target: match[1], membership_sha256: match[2] } }
}

/** Still the signed Main owner, but an explicit deterministic action rather
 * than streaming a model turn. Older owners reject the unknown action. */
export async function requireAgentSitrepCompletion(response: Response, sessionId: string, requestId: string) {
  const body = await response.json()
  if (!body || body.ok !== true || body.session_id !== sessionId ||
    body.receipt_kind !== 'agent-sitrep-v1' || body.request_id !== requestId || body.model_ran !== false) {
    throw new Error('The original Main SITREP receipt is unavailable.')
  }
}

export function assertAgentSitrepHistory(history: WorkspaceHistory, requestId: string) {
  const users = history.messages.flatMap((row, i) =>
    row.role === 'user' && row.metadata?.durable_request_id === requestId ? [i] : [])
  const reports = history.messages.flatMap((row, i) =>
    row.role === 'assistant' && row.metadata?.sitrep_request_id === requestId ? [i] : [])
  const report = history.messages[reports[0]]
  const data = report?.metadata?.sitrep_report
  if (users.length !== 1 || reports.length !== 1 || reports[0] !== users[0] + 1 ||
      report.metadata?.model_ran !== false || !data || typeof data !== 'object' ||
      (data as { request_ref?: unknown }).request_ref !== requestId) {
    throw new Error('The original Main SITREP report is not durably confirmed.')
  }
}

/** A lost or error terminal event is not a successful send, and never authorizes retry. */
export async function requireWorkspaceCompletion(response: Response): Promise<void> {
  const stream = (await response.text()).replace(/\r\n/g, '\n')
  let completed = false

  for (const frame of stream.split('\n\n')) {
    const lines = frame.split('\n')

    if (!lines.some(line => line.trim() === 'event: done')) { continue }
    const data = lines.filter(line => line.startsWith('data:')).map(line => line.slice(5).trimStart()).join('\n')
    const terminal = JSON.parse(data)

    if (terminal.state === 'error') { throw new Error('The Cloud turn failed. Recover its history before trying again.') }

    if (terminal.state === 'complete') { completed = true }
  }

  if (!completed) { throw new Error('The Cloud send outcome is uncertain. Recover its history before trying again.') }
}

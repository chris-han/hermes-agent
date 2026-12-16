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

type WorkspaceDecisionContextSelection = {
  context_graph: {
    artifact_kind: 'context_graph'
    artifact_ref: string
    artifact_hash: string
  }
  assertion_ids: readonly string[]
  bounds: {
    max_candidates: number
    max_items: number
    max_payload_bytes: number
    max_context_tokens: number
    max_event_steps: number
    max_closure_bytes: number
    max_retrieval_latency_ms: number
  }
}

export type WorkspaceDecisionContext = WorkspaceDecisionContextSelection & (
  | { mode?: never }
  | {
      mode: 'TENDER_SAME_SESSION_CONTINUATION'
      continuation_basis_pin: {
        artifact_kind: 'semantic_continuation_basis'
        artifact_ref: string
        artifact_hash: string
      }
      cursor_ref: string
      expected_material_context_revision: number
    }
)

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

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

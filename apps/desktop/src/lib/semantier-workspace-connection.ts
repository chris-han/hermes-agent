import type { DesktopRegistryConnection } from '@/global'
import { refreshConnectionsRegistry } from '@/store/connections'

import { signedWorkspaceScope } from '../../electron/semantier-workspace-auth'
import type { WorkspaceIdentity, WorkspaceScope } from '../../electron/semantier-workspace-client'

export function workspaceAccountScope(identity: WorkspaceIdentity | null): WorkspaceScope | null {
  const user = identity?.user

  return identity?.authenticated && user?.user_id && identity.workspace?.id && identity.organization_id
    ? { userId: user.user_id, workspaceId: identity.workspace.id, organizationId: identity.organization_id }
    : null
}

export async function authenticateWorkspace(
  origin: string,
  isCurrent: () => boolean,
  prompt: (origin: string) => Promise<WorkspaceIdentity | null>
) {
  const api = window.hermesDesktop.workspace

  if (!api) {throw new Error('Semantier Cloud is unavailable.')}

  const current = await api.identity(origin)

  if (!isCurrent()) {return null}

  const identity = current.authenticated === false ? await prompt(origin) : current

  if (!isCurrent() || !identity) {return null}
  signedWorkspaceScope(identity)

  return identity
}

export async function ensureWorkspaceConnection(
  origin: string,
  connections: readonly DesktopRegistryConnection[],
  label: string
) {
  const normalized = new URL(origin).origin

  const saved = connections.find(
    connection => connection.transport === 'semantier-workspace-http' && connection.url &&
      new URL(connection.url).origin === normalized
  )

  if (saved) {return saved}

  const { connection } = await window.hermesDesktop.connections.save({
    kind: 'cloud',
    label: connections.some(existing => existing.label === label) ? `${label} (${new URL(normalized).host})` : label,
    url: normalized,
    transport: 'semantier-workspace-http'
  })

  await refreshConnectionsRegistry()

  return connection
}

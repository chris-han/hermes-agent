import { vi } from 'vitest'

export const primaryConn = {
  authMode: 'token' as 'oauth' | 'token',
  baseUrl: 'https://vps.example.com',
  connectionId: 'primary-vps',
  profile: 'default',
  token: 't',
  wsUrl: 'wss://vps.example.com/api/ws?token=t'
}

export const remotePrimaryConn = { ...primaryConn, mode: 'remote' as const }

export const coderConn = {
  authMode: 'token' as const,
  baseUrl: 'https://coder.example.com',
  connectionId: 'coder-remote',
  profile: 'coder',
  token: 'c',
  wsUrl: 'wss://coder.example.com/api/ws?token=c'
}

export function startupWorkspace<T extends { profile: object }>(base: T, state: string) {
  const route = { connectionId: 'office', profile: 'research' }
  const scope = { userId: 'actor-a', workspaceId: 'workspace-a', organizationId: 'org-a' }

  const desktop = {
    ...base,
    getConnectionFor: vi.fn(async () => {
      if (state === 'signed-out') { throw new Error('Sign in to the Semantier Cloud workspace before connecting.') }

      return { ...remotePrimaryConn, ...route, registryScoped: true, transport: 'semantier-workspace-http',
        connectionId: state === 'wrong-source' ? 'foreign' : route.connectionId, workspaceScope: scope,
        baseUrl: 'https://localhost:19443' }
    }),
    profile: { ...base.profile, getStartup: vi.fn(async () => route),
      getDefault: vi.fn(async () => ({ connectionId: 'local', profile: 'default' })) },
    workspace: { identity: vi.fn(async () => ({ authenticated: true, user: { user_id: scope.userId },
      workspace: { id: scope.workspaceId }, organization_id: scope.organizationId })) }
  }

  return { desktop, route, scope }
}

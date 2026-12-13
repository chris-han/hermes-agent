import { afterEach, expect, it, vi } from 'vitest'

import { createBrowserWorkspaceHost } from './browser-workspace-host'

const identity = {
  authenticated: true,
  user: { user_id: 'user-a', workspace_id: 'workspace-a' },
  workspace: { id: 'workspace-a' },
  organization_id: 'org-a'
}

afterEach(() => vi.unstubAllGlobals())

it('resolves the Browser Cloud connection from signed Workspace identity and keeps API calls on the BFF', async () => {
  const fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input))

    if (url.pathname === '/auth/context') {return Response.json(identity)}

    if (url.pathname === '/api/semantier-proxy/api/sessions') {return Response.json({ sessions: [] })}
    throw new Error(`Unexpected request ${url.pathname}`)
  })

  vi.stubGlobal('fetch', fetch)

  const host = createBrowserWorkspaceHost()
  const connection = await host.getConnection()
  expect(connection).toMatchObject({
    transport: 'semantier-workspace-http',
    mode: 'remote',
    workspaceScope: { userId: 'user-a', workspaceId: 'workspace-a', organizationId: 'org-a' }
  })

  await expect(host.api({ path: '/api/sessions', workspaceScope: connection.workspaceScope })).resolves.toEqual({
    sessions: []
  })
  expect(fetch).toHaveBeenCalledWith(
    expect.stringMatching(/\/auth\/context$/),
    expect.objectContaining({
      credentials: 'same-origin',
      cache: 'no-store',
      redirect: 'error'
    })
  )
  expect(fetch.mock.calls[2]?.[0]).toMatch(/\/api\/semantier-proxy\/api\/sessions$/)
  expect(fetch.mock.calls[2]?.[1]).toMatchObject({ credentials: 'same-origin', cache: 'no-store' })
})

it('discards a BFF response when the signed Workspace identity changes in flight', async () => {
  let identityReads = 0

  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input))

    if (url.pathname === '/auth/context') {
      identityReads += 1

      return Response.json(identityReads >= 3 ? { ...identity, organization_id: 'org-b' } : identity)
    }

    if (url.pathname === '/api/semantier-proxy/api/sessions') {return Response.json({ sessions: [{ id: 'private-a' }] })}
    throw new Error(`Unexpected request ${url.pathname}`)
  })

  vi.stubGlobal('fetch', fetch)

  const host = createBrowserWorkspaceHost()
  const connection = await host.getConnection()
  await expect(host.api({ path: '/api/sessions', workspaceScope: connection.workspaceScope })).rejects.toThrow(
    'account or workspace changed'
  )
})

it('projects signed Workspace Main sessions into the shared sidebar contract', async () => {
  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input))

    if (url.pathname === '/auth/context') {return Response.json(identity)}

    if (url.pathname === '/api/semantier-proxy/api/sessions') {
      return Response.json({ sessions: [{ key: 'session-a', title: 'Current work', status: 'idle' }] })
    }

    throw new Error(`Unexpected request ${url.pathname}`)
  })

  vi.stubGlobal('fetch', fetch)

  const host = createBrowserWorkspaceHost()
  const connection = await host.getConnection()

  const sidebar = await host.api<{
    recents: { sessions: Array<{ id: string; profile: string; title: string }> }
    cron: { sessions: unknown[]; unavailable: boolean }
    messaging: { sessions: unknown[]; unavailable: boolean }
  }>({ path: '/api/profiles/sessions/sidebar?recents_profile=default', workspaceScope: connection.workspaceScope })

  expect(sidebar).toMatchObject({
    recents: { sessions: [{ id: 'session-a', profile: 'default', title: 'Current work' }] },
    cron: { sessions: [], unavailable: true },
    messaging: { sessions: [], unavailable: true }
  })
  expect(fetch.mock.calls.some(([input]) => new URL(String(input)).pathname === '/api/semantier-proxy/api/profiles/sessions/sidebar')).toBe(false)
})

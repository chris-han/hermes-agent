import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/hermes'
import { installRendererHost } from '@/renderer-host'

import { activeConnection, pluginRest } from './plugins'

const workspaceScope = { userId: 'signed-user', workspaceId: 'signed-workspace', organizationId: 'signed-org' }

// desktop.getConnection/getConnectionFor are IPC round-trips into the main
// process with no timeout of their own (#93454). A wedged main-process
// round-trip must reject instead of hanging pluginSocket's connect() forever.
describe('activeConnection connection timeout (#93454)', () => {
  afterEach(() => {
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.useRealTimers()
  })

  it('rejects instead of hanging forever when getConnection() wedges', async () => {
    vi.useFakeTimers()
    setApiRequestProfile('coder')
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { getConnection: vi.fn(() => new Promise(() => undefined)) }
    })

    const pending = expect(activeConnection()).rejects.toThrow('Timed out connecting to profile "coder"')

    await vi.advanceTimersByTimeAsync(20_000)
    await pending
  })

  it('rejects instead of hanging forever when getConnectionFor() wedges', async () => {
    vi.useFakeTimers()
    setApiRequestConnection('gw-tailscale')
    setApiRequestProfile('research')
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        getConnection: vi.fn(() => new Promise(() => undefined)),
        getConnectionFor: vi.fn(() => new Promise(() => undefined))
      }
    })

    const pending = expect(activeConnection()).rejects.toThrow('Timed out connecting to profile "research"')

    await vi.advanceTimersByTimeAsync(20_000)
    await pending
  })
})

describe('browser Tender plugin REST', () => {
  afterEach(() => {
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.unstubAllGlobals()
  })

  it('dispatches managed-session through the signed Workspace host', async () => {
    const identity = vi.fn().mockResolvedValue({
      authenticated: true,
      user: { user_id: workspaceScope.userId },
      workspace: { id: workspaceScope.workspaceId },
      organization_id: workspaceScope.organizationId
    })

    const uninstall = installRendererHost({
      workspace: { identity } as never
    } as never)

    const upstream = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toBe('/api/semantier-proxy/api/sessions?limit=500')
      expect(init?.credentials).toBe('same-origin')

      return Response.json({ sessions: [{ id: 'session-1', title: 'Tender QA' }] })
    })

    vi.stubGlobal('fetch', upstream)

    try {
      await expect(pluginRest(
        'tender_journey', '/managed-session', {}, workspaceScope
      )).resolves.toEqual({
        scope: {
          user_id: workspaceScope.userId,
          organization_id: workspaceScope.organizationId,
          workspace_id: workspaceScope.workspaceId
        },
        sessions: [{ key: 'session-1', title: 'Tender QA' }]
      })
      expect(identity).toHaveBeenCalledWith(window.location.origin)
      expect(upstream).toHaveBeenCalledOnce()
    } finally {
      uninstall()
    }
  })
})

it('scopes the signed diligence request to its version and refuses late owner changes', async () => {
  const identity = vi.fn().mockResolvedValue({
    authenticated: true, user: { user_id: workspaceScope.userId },
    workspace: { id: workspaceScope.workspaceId }, organization_id: workspaceScope.organizationId
  })

  const uninstall = installRendererHost({ workspace: { identity } as never } as never)
  const upstream = vi.fn(async () => Response.json({ targets: [] }))
  const opts = { method: 'POST', body: { action: 'open' } }

  vi.stubGlobal('fetch', upstream)

  try {
    await expect(pluginRest('ma_due_diligence', '/v1', opts, workspaceScope)).resolves.toEqual({ targets: [] })
    expect(upstream).toHaveBeenCalledWith('/api/semantier-proxy/api/plugins/ma_due_diligence/v1', expect.objectContaining({
      method: 'POST', credentials: 'same-origin', redirect: 'error',
      headers: expect.objectContaining({
        'X-Semantier-User-Id': workspaceScope.userId, 'X-Semantier-Workspace-Id': workspaceScope.workspaceId,
        'X-Semantier-Organization-Id': workspaceScope.organizationId, 'X-Semantier-CSRF': '1'
      })
    }))
    await expect(pluginRest('ma_due_diligence', '/elsewhere', opts, workspaceScope)).rejects.toThrow()
    await expect(pluginRest('ma_due_diligence', '/v1', opts)).rejects.toThrow()
    expect(upstream).toHaveBeenCalledOnce()
    identity.mockResolvedValueOnce(await identity()).mockResolvedValueOnce({ authenticated: false })
    await expect(pluginRest('ma_due_diligence', '/v1', opts, workspaceScope)).rejects.toThrow('workspace changed')
  } finally {
    uninstall()
    vi.unstubAllGlobals()
  }
})

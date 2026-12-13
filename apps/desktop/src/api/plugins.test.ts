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

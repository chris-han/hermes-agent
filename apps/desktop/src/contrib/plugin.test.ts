import { describe, expect, it, vi } from 'vitest'

import { ROUTES_AREA, SIDEBAR_NAV_AREA } from '@/app/routes'
import { dispatchPluginNativeNotification } from '@/store/native-notifications'

import { emitGatewayEvent } from './events'
import { createPluginContext } from './plugin'
import { registry } from './registry'

vi.mock('@/store/native-notifications', () => ({ dispatchPluginNativeNotification: vi.fn() }))

describe('createPluginContext.onDispose', () => {
  it('collects arbitrary cleanups so the host runs them on deactivate', () => {
    const disposers: Array<() => void> = []
    const ctx = createPluginContext('demo', dispose => disposers.push(dispose))

    let cleaned = false
    ctx.onDispose(() => {
      cleaned = true
    })

    // The cleanup is tracked alongside contribution/socket disposers, so the
    // loader's deactivate (which runs every collected disposer) tears it down.
    expect(disposers).toHaveLength(1)
    disposers.forEach(dispose => dispose())
    expect(cleaned).toBe(true)
  })
})

describe('createPluginContext.onEvent', () => {
  it('retires the gateway listener with the plugin, even when subscribed after register()', () => {
    // Runtime plugins are re-imported as a fresh module on every hot reload; a
    // gateway subscription the loader cannot see outlives its incarnation and
    // one event then fires once per reload (#112366). The ctx door is tracked.
    const disposers: Array<() => void> = []
    const ctx = createPluginContext('demo', dispose => disposers.push(dispose))
    const seen: string[] = []

    // Deliberately outside any loader register() scope — the late-subscription case.
    ctx.onEvent('gateway.reconnecting', event => seen.push(event.type))
    emitGatewayEvent({ type: 'gateway.reconnecting', payload: { attempt: 1 } } as never)
    expect(seen).toEqual(['gateway.reconnecting'])

    disposers.forEach(dispose => dispose())
    emitGatewayEvent({ type: 'gateway.reconnecting', payload: { attempt: 2 } } as never)
    expect(seen).toEqual(['gateway.reconnecting'])
  })
})

describe('createPluginContext.os', () => {
  it('dispatches a native notification attributed to the plugin', () => {
    const ctx = createPluginContext('demo')
    ctx.os.notify({ body: 'b', title: 't' })
    expect(dispatchPluginNativeNotification).toHaveBeenCalledWith('demo', { body: 'b', title: 't' })
  })

  it('resolves false (never throws) when the desktop bridge is missing', async () => {
    const ctx = createPluginContext('demo')

    // jsdom has no window.hermesDesktop — the exact older-shell/browser case.
    await expect(ctx.os.openExternal('https://example.com')).resolves.toBe(false)
    await expect(ctx.os.revealPath('/tmp')).resolves.toBe(false)
    await expect(ctx.os.writeClipboard('hi')).resolves.toBe(false)
    // The pickers answer with a path, so their "unavailable" is null.
    await expect(ctx.os.pickSavePath()).resolves.toBeNull()
    await expect(ctx.os.pickOpenPath()).resolves.toBeNull()
  })

  it('file pickers return the chosen path, and null on cancel', async () => {
    const bridge = {
      selectPaths: vi.fn().mockResolvedValue(['/tmp/board.tar.gz']),
      selectSavePath: vi.fn().mockResolvedValue('/tmp/out.tar.gz')
    }

    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = bridge

    try {
      const ctx = createPluginContext('demo')

      await expect(ctx.os.pickSavePath({ title: 'Save' })).resolves.toBe('/tmp/out.tar.gz')
      expect(bridge.selectSavePath).toHaveBeenCalledWith({ title: 'Save' })

      await expect(ctx.os.pickOpenPath({ title: 'Open' })).resolves.toBe('/tmp/board.tar.gz')
      expect(bridge.selectPaths).toHaveBeenCalledWith({ multiple: false, title: 'Open' })

      // Cancel: the save dialog resolves null, the open dialog an empty list.
      bridge.selectSavePath.mockResolvedValue(null)
      bridge.selectPaths.mockResolvedValue([])
      await expect(ctx.os.pickSavePath()).resolves.toBeNull()
      await expect(ctx.os.pickOpenPath()).resolves.toBeNull()
    } finally {
      delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    }
  })

  it('file pickers degrade to null on an older shell that lacks them', async () => {
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {}

    try {
      const ctx = createPluginContext('demo')
      await expect(ctx.os.pickSavePath()).resolves.toBeNull()
      await expect(ctx.os.pickOpenPath()).resolves.toBeNull()
    } finally {
      delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    }
  })

  it('routes through the bridge and turns a bridge throw into false', async () => {
    const bridge = {
      openExternal: vi.fn().mockResolvedValue(undefined),
      revealPath: vi.fn().mockResolvedValue(true),
      writeClipboard: vi.fn().mockRejectedValue(new Error('nope'))
    }

    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = bridge

    try {
      const ctx = createPluginContext('demo')
      await expect(ctx.os.openExternal('https://example.com')).resolves.toBe(true)
      expect(bridge.openExternal).toHaveBeenCalledWith('https://example.com')
      await expect(ctx.os.revealPath('/tmp')).resolves.toBe(true)
      await expect(ctx.os.writeClipboard('hi')).resolves.toBe(false)
    } finally {
      delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    }
  })
})


it('reserves trusted Workspace routes and navigation when a published plugin registers', () => {
  const pluginId = 'test-workspace-route'

  const context = createPluginContext(pluginId, undefined, {
    scope: { userId: 'user', organizationId: 'org', workspaceId: 'workspace' },
    authorize: async () => true,
    workspaceRoutePaths: new Set(['/knowledge-assets'])
  })

  const removeReserved = context.register({
    area: ROUTES_AREA, id: 'reserved', data: { path: '/knowledge-assets' }, render: () => null
  })

  const removeRemaining = context.registerMany([
    { area: SIDEBAR_NAV_AREA, id: 'reserved-nav', data: { path: '/knowledge-assets?section=overview' } },
    { area: ROUTES_AREA, id: 'tender', data: { path: '/tender-law-review' }, render: () => null }
  ])

  try {
    expect(registry.getArea(ROUTES_AREA).filter(c => c.source === `plugin:${pluginId}`).map(c => c.id))
      .toEqual([`${pluginId}:tender`])
    expect(registry.getArea(SIDEBAR_NAV_AREA).some(c => c.source === `plugin:${pluginId}`)).toBe(false)
  } finally {
    removeRemaining()
    removeReserved()
  }
})

it('projects application generation only from the authorized host transport and disposes it', () => {
  const scope = { userId: 'u', workspaceId: 'w', organizationId: 'o' }
  const plain = createPluginContext('plain-example')
  const exact = createPluginContext('exact-example', undefined, {
    scope, authorize: async () => true,
    application: { routes: ['/exact-example'], revision: 'actual-generation', operations: [] }
  })
  const spoofed = { id: 'nav', area: SIDEBAR_NAV_AREA, applicationRevision: 'forged', data: { path: '/plain-example', label: 'Plain' } }
  const removePlain = plain.register(spoofed)
  const removeExact = exact.register({ id: 'nav', area: SIDEBAR_NAV_AREA, data: { path: '/exact-example', label: 'Exact' } })
  try {
    expect(registry.getArea(SIDEBAR_NAV_AREA).find(c => c.id === 'plain-example:nav')?.applicationRevision).toBeUndefined()
    expect(registry.getArea(SIDEBAR_NAV_AREA).find(c => c.id === 'exact-example:nav')?.applicationRevision).toBe('actual-generation')
    removeExact()
    expect(registry.getArea(SIDEBAR_NAV_AREA).some(c => c.id === 'exact-example:nav')).toBe(false)
  } finally {
    removeExact()
    removePlain()
  }
})

it('fences project calls, undeclared routes, stale results and denied operations', async () => {
  const scope = { userId: 'u', workspaceId: 'w', organizationId: 'o' }
  const authorize = vi.fn().mockResolvedValue(true)
  const ctx = createPluginContext('example', undefined, {
    scope, authorize, application: { routes: ['/example'], revision: 'two', operations: ['example.read'] }
  })
  expect(() => ctx.register({ id: 'foreign', area: ROUTES_AREA, data: { path: '/foreign' }, render: () => null })).toThrow(/Undeclared/)
  const read = ctx.project!.request
  const path = '/api/semantier-proxy/api/plugins/example/v1/example.read/cases?project=p_12345678&revision=1'
  const request = vi.fn().mockResolvedValue(Response.json({}))
  vi.stubGlobal('fetch', request)
  try {
    await expect(read(path.replace('example.read', 'example.write'))).rejects.toThrow(/denied/)
    await expect(read('https://example.invalid')).rejects.toThrow(/denied/)
    await expect(read(path, { method: 'POST' })).rejects.toThrow(/denied/)
    expect(request).not.toHaveBeenCalled()
    await read(path)
    expect(request.mock.calls[0][1].headers).toMatchObject({
      'X-Semantier-Workspace-Id': 'w', 'X-Semantier-Application': 'example', 'X-Semantier-Installation': 'two'
    })
    authorize.mockResolvedValueOnce(true).mockResolvedValue(false)
    await expect(read(path)).rejects.toThrow(/retired/)
    await expect(read(path)).rejects.toThrow(/denied/)
    expect(request).toHaveBeenCalledTimes(2)
  } finally {
    vi.unstubAllGlobals()
  }
})

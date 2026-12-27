import type { BrowserWindow, IpcMain, IpcMainInvokeEvent } from 'electron'
import { expect, it, vi } from 'vitest'

import type { RegistryConnection } from './connection-registry'
import { createSemantierWorkspaceClient } from './semantier-workspace-client'
import type { DesktopWorkspaceApi } from './semantier-workspace-ipc'
import { assertApplicationMainFrame } from './updater/delivery-source-ipc'
import { registerWechatSetupCheck } from './wechat-setup-check'
import { WindowConnectionRouteRegistry } from './window-connection-route'

const origin = 'https://cloud.example'
const scope = { userId: 'actor', organizationId: 'org', workspaceId: 'workspace' }
const project = 'p_12345678'
const name = 'wechat_article_generation'
const adapter = 'chris-han/semantier-skills/plugins/' + name
const generation = '2026-12-12T00:00:00+00:00'
const tree = '1'.repeat(64)

const item = {
  id: name,
  sourceTier: 'workspace',
  enabled: true,
  hubIdentifier: adapter,
  installedVersion: '0.6.1',
  hubUpdatedAt: generation,
  contentHash: 'sha256:' + tree
}

const signed = {
  authenticated: true,
  user: { user_id: 'actor' },
  organization_id: 'org',
  workspace: { id: 'workspace' }
}

const path = '/api/settings/wechat/snapshot'

function fixture() {
  const session = new AbortController()

  const options = {
    fresh: true,
    rows: [item],
    scope: signed,
    denied: false,
    tamper: {} as Record<string, unknown>,
    after: () => {}
  }

  const transport = vi.fn(async (url: string, request?: RequestInit) => {
    expect(new URL(url).origin).toBe(origin)
    const endpoint = url.slice(origin.length)

    if (endpoint === '/auth/context') {
      return Response.json(options.scope)
    }

    if (endpoint === '/api/plugins?owner=renderer') {
      return Response.json({ plugins: options.rows })
    }

    if (endpoint !== path) {
      throw Error('unexpected request')
    }

    if (options.denied) {
      return Response.json({ detail: 'never return upstream details' }, { status: 403 })
    }

    const body = JSON.parse(String(request?.body))

    options.after()

    return Response.json(
      {
        ...body,
        actor: 'actor',
        organization: 'org',
        workspace: 'workspace',
        adapter,
        version: '0.6.1',
        entry: '2'.repeat(64),
        tree,
        generation,
        package_ref: '3'.repeat(40),
        continuity: '4'.repeat(64),
        purpose: 'publishing.wechat_official.setup',
        platform: 'wechat-official',
        ...options.tamper
      },
      { headers: { 'Cache-Control': 'no-store' } }
    )
  })

  const client = createSemantierWorkspaceClient(origin, transport, session.signal)
  const run = () => client.checkWechatSetup(scope, project, 3, () => options.fresh)

  return { client, session, options, transport, run }
}

it('checks the current registered connector through a single fixed read, with no credential or authority payload', async () => {
  const { run, transport } = fixture()

  expect(await run()).toBe(true)
  const reads = transport.mock.calls.filter(([url]) => url === origin + path)

  expect(reads).toHaveLength(1)
  const request = reads[0]![1]!

  expect(request).toMatchObject({ method: 'POST', credentials: 'include', cache: 'no-store', redirect: 'error' })
  expect(request.headers).toMatchObject({
    Origin: origin,
    'X-Semantier-CSRF': '1',
    'X-Semantier-Application': name,
    'X-Semantier-Installation': generation,
    'X-Semantier-User-Id': scope.userId,
    'X-Semantier-Workspace-Id': scope.workspaceId,
    'X-Semantier-Organization-Id': scope.organizationId
  })
  expect(JSON.parse(String(request.body))).toEqual({
    project,
    revision: 3,
    nonce: expect.stringMatching(/^[0-9a-f]{64}$/)
  })
})

it.each(['missing', 'ambiguous', 'disabled', 'version', 'unwatched', 'foreign'] as const)(
  'fails before a scoped POST for %s',
  async change => {
    const { session, options, transport, run } = fixture()

    if (change === 'missing') {
      options.rows = []
    }

    if (change === 'ambiguous') {
      options.rows = [item, item]
    }

    if (change === 'disabled') {
      options.rows = [{ ...item, enabled: false }]
    }

    if (change === 'version') {
      options.rows = [{ ...item, installedVersion: '0.6.0' }]
    }

    if (change === 'unwatched') {
      session.abort()
    }

    if (change === 'foreign') {
      options.scope = { ...signed, organization_id: 'other' }
    }

    expect(await run()).toBe(false)
    expect(transport.mock.calls.some(([url]) => url === origin + path)).toBe(false)
  }
)

it.each([
  'nonce',
  'project',
  'revision',
  'actor',
  'workspace',
  'organization',
  'generation',
  'tree',
  'entry',
  'platform',
  'purpose',
  'package_ref',
  'adapter',
  'version',
  'continuity',
  'unexpected'
])('rejects an unexpected or invalid snapshot field %s', async field => {
  const { options, run } = fixture()

  options.tamper = { [field]: 'wrong' }
  expect(await run()).toBe(false)
})

it.each(['login', 'switch', 'denied', 'route'])('returns no live result on %s and never retries', async change => {
  const { session, options, transport, run } = fixture()

  options.denied = change === 'denied'

  options.after = () => {
    if (change === 'login') {
      session.abort()
    }

    if (change === 'switch') {
      options.scope = { ...signed, user: { user_id: 'other' } }
    }

    if (change === 'route') {
      options.fresh = false
    }
  }

  expect(await run()).toBe(false)
  expect(transport.mock.calls.filter(([url]) => url === origin + path)).toHaveLength(1)
})

const bridge = vi.hoisted(() => ({
  expose: vi.fn(),
  invoke: vi.fn(),
  handle: vi.fn<IpcMain['handle']>(),
  fromPartition: vi.fn()
}))

vi.mock('electron', () => ({
  contextBridge: { exposeInMainWorld: bridge.expose },
  ipcRenderer: { invoke: bridge.invoke, sendSync: () => ({ semantierUi: true }) },
  ipcMain: { handle: bridge.handle },
  BrowserWindow: { getAllWindows: () => [] },
  session: { fromPartition: bridge.fromPartition },
  webFrame: {},
  webUtils: {}
}))

const route = { connectionId: 'cloud', profile: 'default', registryScoped: true }
const channel = 'hermes:workspace:check-wechat-setup'
const args = ['cloud', 'actor', 'org', 'workspace', project, 3]

function ipcFixture() {
  const { client, transport, options } = fixture()
  const routes = new WindowConnectionRouteRegistry()

  const rows: RegistryConnection[] = [
    { id: 'cloud', kind: 'cloud', label: 'Source', transport: 'semantier-workspace-http', url: origin }
  ]

  const focus = { live: true, destroyed: false }
  const sender = { id: 3, mainFrame: {}, isFocused: () => focus.live, isDestroyed: () => focus.destroyed }
  const viewer = { webContents: sender } as unknown as BrowserWindow
  const event = { sender, senderFrame: sender.mainFrame } as unknown as IpcMainInvokeEvent
  const handle = vi.fn<IpcMain['handle']>()
  const workspace = vi.fn(() => ({ client }))

  routes.set(sender.id, route)

  const owner = {
    assertViewer: (e: IpcMainInvokeEvent) => assertApplicationMainFrame(e, viewer, viewer, new Set()),
    routes,
    registry: () => ({ connections: rows })
  }

  registerWechatSetupCheck({ handle }, workspace, owner)
  expect(handle).toHaveBeenCalledExactlyOnceWith(channel, expect.any(Function))
  const invoke = (...params: unknown[]) => handle.mock.calls[0]![1](event, ...params)

  return { routes, rows, focus, event, invoke, transport, options, workspace, owner }
}

it('runs the actual isolated preload through the viewer, registry and scoped client with no credential input', async () => {
  const { invoke, workspace } = ipcFixture()

  bridge.invoke.mockImplementation((name, ...params) => name === channel && invoke(...params))
  await import('./preload')
  const api = bridge.expose.mock.calls[0]![1].workspace as DesktopWorkspaceApi
  const read = api.checkWechatSetup!

  expect(await read('cloud', scope, project, 3)).toBe(true)
  expect(workspace).toHaveBeenCalledExactlyOnceWith(origin)
  expect(await read('cloud', { ...scope, extra: 'unexpected' } as typeof scope, project, 3)).toBe(false)
  expect(await read('cloud', scope, 'other', 3)).toBe(false)
  expect(bridge.invoke).toHaveBeenCalledExactlyOnceWith(channel, ...args)
})

it.each([
  'subframe',
  'background',
  'destroyed',
  'route',
  'profile',
  'source',
  'duplicate',
  'transport',
  'extra',
  'missing'
])('refuses a non-owner or malformed request before reading a partition (%s)', async change => {
  const { routes, rows, focus, event, invoke, workspace } = ipcFixture()

  if (change === 'subframe') {
    Object.assign(event, { senderFrame: {} })
  }

  if (change === 'background') {
    focus.live = false
  }

  if (change === 'destroyed') {
    focus.destroyed = true
  }

  if (change === 'route') {
    routes.set(3, { ...route, connectionId: 'other' })
  }

  if (change === 'profile') {
    routes.set(3, { ...route, profile: 'other' })
  }

  if (change === 'source') {
    rows[0]!.kind = 'remote'
  }

  if (change === 'duplicate') {
    rows.push(rows[0]!)
  }

  if (change === 'transport') {
    delete rows[0]!.transport
  }

  const params = change === 'extra' ? [...args, 'unexpected'] : change === 'missing' ? args.slice(1) : args

  expect(await invoke(...params)).toBe(false)
  expect(workspace).not.toHaveBeenCalled()
})

it.each(['focus', 'source', 'reopened'])('drops results across a change to %s', async change => {
  const { routes, rows, focus, invoke, options, transport } = ipcFixture()

  options.after = () => {
    if (change === 'focus') {
      focus.live = false
    }

    if (change === 'source') {
      rows[0]!.url = 'https://other.invalid'
    }

    if (change === 'reopened') {
      routes.set(3, route)
    }
  }

  expect(await invoke(...args)).toBe(false)
  expect(transport.mock.calls.filter(([url]) => url === origin + path)).toHaveLength(1)
})

it.each(['before', 'after'])('requires boolean authentication %s the signed read', async when => {
  const { options, run, transport } = fixture()

  const change = () => {
    options.scope = { ...signed }
    Object.assign(options.scope, { authenticated: 'false' })
  }

  if (when === 'before') {
    change()
  } else {
    options.after = change
  }

  expect(await run()).toBe(false)
  expect(transport.mock.calls.filter(([url]) => url === origin + path)).toHaveLength(when === 'before' ? 0 : 1)
})

it('registers only with an owner and drops a reply when the partition signals an identity change', async () => {
  const { registerSemantierWorkspaceIpc } = await import('./semantier-workspace-ipc')
  const { owner, event, transport, options } = ipcFixture()
  const on = vi.fn()
  const handlers = () => bridge.handle.mock.calls.filter(([name]) => name === channel)

  bridge.fromPartition.mockReturnValue({ fetch: transport, cookies: { on } })
  registerSemantierWorkspaceIpc()
  expect(handlers()).toHaveLength(0)
  registerSemantierWorkspaceIpc(undefined, undefined, undefined, undefined, undefined, owner)
  expect(handlers()).toHaveLength(1)
  const invoke = handlers()[0]![1]

  expect(await invoke(event, ...args)).toBe(true)
  expect(bridge.fromPartition).toHaveBeenCalledWith(expect.stringMatching(/^persist:semantier-workspace-[a-f0-9]{64}$/))
  expect(on).toHaveBeenCalledExactlyOnceWith('changed', expect.any(Function))
  options.after = () => on.mock.calls[0]![1]({}, { name: 'vt_session' })
  expect(await invoke(event, ...args)).toBe(false)
  expect(transport.mock.calls.filter(([url]) => url === origin + path)).toHaveLength(2)
})

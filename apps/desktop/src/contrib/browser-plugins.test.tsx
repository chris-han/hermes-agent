import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { routeSessionId, SIDEBAR_NAV_AREA } from '@/app/routes'
import type { HermesConnection } from '@/global'

import { useBrowserPublishedPlugins } from './browser-plugins'
import { registry } from './registry'

const { identity, load, unload, workspaceRoutePaths } = vi.hoisted(() => ({
  identity: vi.fn(),
  load: vi.fn(),
  unload: vi.fn(),
  workspaceRoutePaths: new Set<string>()
}))

vi.mock('@/renderer-host', () => {
  const host = { workspace: { identity }, workspaceRoutePaths }

  return { getRendererHost: () => host }
})
vi.mock('./runtime-loader', () => ({ loadRuntimePlugin: load, unloadRuntimePlugin: unload }))

const digest = 'a'.repeat(64)

const tender = {
  id: 'tender_journey',
  label: 'Tender Law Review',
  sourceTier: 'application',
  enabled: true,
  rendererModule: { sdkContract: 'hermes.plugin-sdk.v1', sha256: digest, routes: ['/tender-law-review'] }
}

const signed = {
  authenticated: true,
  user: { user_id: 'signed-user' },
  workspace: { id: 'signed-workspace' },
  organization_id: 'signed-org'
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetAllMocks()
  workspaceRoutePaths.clear()
})

it('discovers metadata before navigation and retires a disabled publication', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  identity.mockResolvedValue(signed)
  load.mockResolvedValue(tender.id)
  let plugins = [tender]
  const fetchInventory = vi.fn(async () => Response.json({ plugins }))
  vi.stubGlobal('fetch', fetchInventory)

  const { rerender } = renderHook(({ pathname }) => useBrowserPublishedPlugins(pathname), {
    initialProps: { pathname: '/chat' }
  })

  const navigation = () => registry.getArea(SIDEBAR_NAV_AREA).find(item => item.id === `browser-inventory:${tender.id}`)
  await vi.waitFor(() => expect(navigation()?.data).toEqual({
    label: tender.label, path: '/tender-law-review'
  }))
  expect(load).not.toHaveBeenCalled()
  expect(routeSessionId('/tender-law-review')).toBeNull()

  rerender({ pathname: '/tender-law-review' })
  await vi.waitFor(() => expect(load).toHaveBeenCalledOnce())
  expect(load).toHaveBeenCalledWith(
    '',
    tender.id,
    expect.objectContaining({
      expectedPluginId: tender.id,
      workspaceScope: { userId: 'signed-user', workspaceId: 'signed-workspace', organizationId: 'signed-org' },
      moduleUrl: `/api/semantier-proxy/system/plugins/${tender.id}/ui-module/${digest}`,
      moduleSha256: digest
    })
  )

  plugins = [{ ...tender, enabled: false }]
  act(() => window.dispatchEvent(new Event('focus')))
  await vi.waitFor(() => expect(unload).toHaveBeenCalledWith(tender.id))
  expect(navigation()).toBeUndefined()
})

it('loads a signed contribution only when its host route opens', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  identity.mockResolvedValue(signed)
  load.mockResolvedValue(tender.id)
  const plugin = {
    ...tender,
    rendererModule: { ...tender.rendererModule, contributionRoutes: ['/interaction-workbench'] }
  }
  const fetchInventory = vi.fn(async () => Response.json({ plugins: [plugin] }))
  vi.stubGlobal('fetch', fetchInventory)

  const { rerender } = renderHook(({ pathname }) => useBrowserPublishedPlugins(pathname), {
    initialProps: { pathname: '/chat' }
  })
  await vi.waitFor(() => expect(fetchInventory).toHaveBeenCalledWith(
    '/api/plugins?owner=renderer', expect.objectContaining({ credentials: 'same-origin' })
  ))
  expect(load).not.toHaveBeenCalled()

  rerender({ pathname: '/interaction-workbench' })
  await vi.waitFor(() => expect(load).toHaveBeenCalledOnce())
  expect(load).toHaveBeenCalledWith('', tender.id, expect.objectContaining({ moduleSha256: digest }))
})

it('holds deep-link routing until the signed inventory can reserve the plugin path', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  identity.mockResolvedValue(signed)

  let publish = () => {}

  const inventory = new Promise<Response>(resolve => {
    publish = () => resolve(Response.json({ plugins: [tender] }))
  })

  vi.stubGlobal('fetch', vi.fn(() => inventory))
  load.mockResolvedValue(tender.id)

  const { result } = renderHook(() => useBrowserPublishedPlugins('/tender-law-review'))
  expect(result.current).toBe(true)
  expect(load).not.toHaveBeenCalled()

  act(publish)
  await vi.waitFor(() => expect(result.current).toBe(false))
  expect(routeSessionId('/tender-law-review')).toBeNull()
  expect(load).toHaveBeenCalledOnce()
})

it('invalidates an in-flight import as soon as account change starts', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  identity.mockResolvedValue(signed)
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => Response.json({ plugins: [tender] }))
  )
  load.mockImplementation(() => new Promise(() => {}))
  renderHook(() => useBrowserPublishedPlugins('/tender-law-review'))

  await vi.waitFor(() => expect(load).toHaveBeenCalledOnce())
  const { isCurrentGeneration, authorizeRegistration } = load.mock.calls[0][2]
  expect(isCurrentGeneration()).toBe(true)
  act(() => window.dispatchEvent(new Event('semantier-auth-changing')))
  expect(isCurrentGeneration()).toBe(false)
  await expect(authorizeRegistration()).resolves.toBe(false)
  expect(unload).toHaveBeenCalledWith(tender.id)
})

it('reuses the active publication and fences it when the signed inventory changes digest', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  identity.mockResolvedValue(signed)
  let publication = tender
  const inventory = vi.fn(async () => Response.json({ plugins: [publication] }))
  vi.stubGlobal('fetch', inventory)
  load.mockResolvedValue(tender.id)

  const { rerender } = renderHook(({ pathname }) => useBrowserPublishedPlugins(pathname), {
    initialProps: { pathname: '/tender-law-review' }
  })

  await vi.waitFor(() => expect(load).toHaveBeenCalledOnce())
  const old = load.mock.calls[0][2]

  rerender({ pathname: '/chat' })
  await vi.waitFor(() => expect(inventory).toHaveBeenCalledTimes(2))
  rerender({ pathname: '/tender-law-review' })
  await vi.waitFor(() => expect(inventory).toHaveBeenCalledTimes(3))
  await expect(old.authorizeRegistration()).resolves.toBe(true)
  expect(load).toHaveBeenCalledOnce()

  const replacement = 'b'.repeat(64)
  publication = { ...tender, rendererModule: { ...tender.rendererModule, sha256: replacement } }
  act(() => window.dispatchEvent(new Event('focus')))

  await vi.waitFor(() => expect(load).toHaveBeenCalledTimes(2))
  const next = load.mock.calls[1][2]

  expect(unload).toHaveBeenCalledWith(tender.id)
  expect(next.moduleUrl).toBe(`/api/semantier-proxy/system/plugins/${tender.id}/ui-module/${replacement}`)
  await expect(old.authorizeRegistration()).resolves.toBe(false)
  await expect(next.authorizeRegistration()).resolves.toBe(true)
})


it('leaves host-owned destinations available without loading a colliding plugin', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  identity.mockResolvedValue(signed)
  workspaceRoutePaths.add('/knowledge-assets')
  vi.stubGlobal('fetch', vi.fn(async () => Response.json({
    plugins: [{ ...tender, rendererModule: {
      ...tender.rendererModule, routes: ['/knowledge-assets', '/tender-law-review']
    } }]
  })))
  load.mockResolvedValue(tender.id)

  const { result, rerender } = renderHook(({ pathname }) => useBrowserPublishedPlugins(pathname), {
    initialProps: { pathname: '/knowledge-assets' }
  })

  expect(result.current).toBe(false)
  await vi.waitFor(() => expect(registry.getArea(SIDEBAR_NAV_AREA)
    .find(item => item.id === `browser-inventory:${tender.id}`)?.data).toMatchObject({ path: '/tender-law-review' }))
  expect(load).not.toHaveBeenCalled()

  rerender({ pathname: '/tender-law-review' })
  await vi.waitFor(() => expect(load).toHaveBeenCalledWith('', tender.id, expect.objectContaining({
    workspaceRoutePaths: new Set(['/knowledge-assets'])
  })))
})

it('reserves the localized application name before opening its first signed route', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  identity.mockResolvedValue(signed)

  const plugin = {
    ...tender,
    label: 'Raw id',
    rendererModule: { ...tender.rendererModule, labels: { en: 'Review contracts' } }
  }

  vi.stubGlobal('fetch', vi.fn(async () => Response.json({ plugins: [plugin] })))
  renderHook(() => useBrowserPublishedPlugins('/chat'))
  await vi.waitFor(() => {
    const link = registry.getArea(SIDEBAR_NAV_AREA).find(item => item.id === 'browser-inventory:tender_journey')
    expect(link?.data).toEqual({ label: 'Review contracts', path: '/tender-law-review' })
  })
  expect(load).not.toHaveBeenCalled()
})

it('loads only an exact first-party-installed Next-Prompt on the real dynamic session route', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  identity.mockResolvedValue(signed)
  const next = {
    ...tender, id:'context_aware_next_prompt',sourceTier:'workspace',
    rendererModule:{...tender.rendererModule,routes:[],contributionRoutes:['/chat'],firstPartyPinned:true}
  }
  vi.stubGlobal('fetch',vi.fn(async()=>Response.json({plugins:[next]})))
  const {rerender}=renderHook(({path,chat})=>useBrowserPublishedPlugins(path,chat),{initialProps:{path:'/operations',chat:false}})
  await vi.waitFor(()=>expect(fetch).toHaveBeenCalled())
  expect(load).not.toHaveBeenCalled()
  rerender({path:'/session_123',chat:true})
  await vi.waitFor(()=>expect(load).toHaveBeenCalledWith('',next.id,expect.objectContaining({expectedPluginId:next.id})))
})

it('requires a bound first-party Workspace installation, rechecks registration and retires same-byte reinstalls', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  identity.mockResolvedValue(signed)
  const id = 'review_example'
  const path = '/review-example'
  const release = {
    id: 'chris-han/semantier-skills/plugins/' + id, path: 'plugins/' + id,
    source: 'custom-marketplace', package_ref: '1'.repeat(40), content_hash: 'sha256:' + '2'.repeat(64), version: '0.1.0'
  }
  const module = {
    ...tender.rendererModule, firstPartyPinned: true, routes: [path], operations: [], generation: 'one', release
  }
  const item = { id, sourceTier: 'workspace', enabled: true, rendererModule: module }
  let plugins = [item]
  vi.stubGlobal('fetch', async () => Response.json({ plugins }))
  load.mockResolvedValue(id)
  const { rerender } = renderHook(({ pathname }) => useBrowserPublishedPlugins(pathname), { initialProps: { pathname: '/chat' } })
  await vi.waitFor(() => expect(registry.getArea(SIDEBAR_NAV_AREA).some(c => c.id === 'browser-inventory:' + id)).toBe(true))
  expect(load).not.toHaveBeenCalled()
  rerender({ pathname: path })
  await vi.waitFor(() => expect(load).toHaveBeenCalledOnce())
  const opts = load.mock.calls[0][2]
  expect(opts.application.routes).toEqual([path])
  expect(await opts.authorizeRegistration()).toBe(true)
  module.generation = 'two'
  expect(await opts.authorizeRegistration()).toBe(false)
  act(() => window.dispatchEvent(new Event('focus')))
  await vi.waitFor(() => expect(load).toHaveBeenCalledTimes(2))
  expect(load.mock.calls[1][2].moduleGeneration).not.toBe(opts.moduleGeneration)
  plugins = [{ ...item, rendererModule: { ...module, release: { ...release, path: 'plugins/foreign' } } }]
  act(() => window.dispatchEvent(new Event('focus')))
  await vi.waitFor(() => expect(registry.getArea(SIDEBAR_NAV_AREA).some(c => c.id === 'browser-inventory:' + id)).toBe(false))
})

it('discovers only verified signed applications on the native connection and fences a switch', async () => {
  const id = 'review_example'
  const path = '/review-example'
  const release = {
    id: 'chris-han/semantier-skills/plugins/' + id, path: 'plugins/' + id,
    source: 'custom-marketplace', package_ref: '1'.repeat(40), content_hash: 'sha256:' + '2'.repeat(64), version: '0.1.0'
  }
  const app = { id, sourceTier: 'workspace', enabled: true, rendererModule: {
    ...tender.rendererModule, firstPartyPinned: true, routes: [path], operations: ['review.read'], generation: 'rev1', release
  } }
  const applicationInventory = vi.fn().mockResolvedValue({ plugins: [app, tender] })
  const applicationModule = vi.fn().mockResolvedValue('signed source')
  vi.stubGlobal('hermesDesktop', { workspace: { applicationInventory, applicationModule, applicationProject: vi.fn() } })
  const origin = 'https://cloud.example'
  const workspaceScope = { userId: 'signed-user', workspaceId: 'signed-workspace', organizationId: 'signed-org' }
  const connection = { transport: 'semantier-workspace-http', connectionId: 'cloud', baseUrl: origin, workspaceScope } as HermesConnection
  identity.mockResolvedValue(signed)
  load.mockResolvedValue(id)
  const { rerender } = renderHook(({ pathname }) => useBrowserPublishedPlugins(pathname, false, connection), {
    initialProps: { pathname: '/tender-law-review' }
  })
  await vi.waitFor(() => expect(applicationInventory).toHaveBeenCalledWith(origin, workspaceScope))
  expect(applicationModule).not.toHaveBeenCalled()
  rerender({ pathname: path })
  await vi.waitFor(() => expect(load).toHaveBeenCalledOnce())
  expect(applicationModule).toHaveBeenCalledWith(origin, workspaceScope, id, digest)
  const [bytes, plugin, opts] = load.mock.calls[0]
  expect([bytes, plugin, opts.application.nativeOrigin]).toEqual(['signed source', id, origin])
  identity.mockResolvedValue({ ...signed, organization_id: 'other' })
  expect(await opts.authorizeRegistration()).toBe(false)
  expect(opts.isCurrentGeneration()).toBe(false)
})

const nextPrompt = {
  id: 'context_aware_next_prompt', sourceTier: 'workspace', enabled: true,
  rendererModule: {
    path: 'desktop/plugin.js', sha256: 'c81f2b51dbe017608c58ca16df2df3b9114fbc07ff0bd25ea48a75f6c4e9f44f',
    firstPartyPinned: true, sdkContract: 'hermes.plugin-sdk.v1', routes: [], contributionRoutes: ['/chat']
  }
}

function mountNativeChat(plugins: unknown[], chat = true) {
  const origin = 'https://cloud.example'
  const workspaceScope = { userId: 'signed-user', workspaceId: 'signed-workspace', organizationId: 'signed-org' }
  const connection = { transport: 'semantier-workspace-http', connectionId: 'cloud', baseUrl: origin, workspaceScope } as HermesConnection
  const applicationInventory = vi.fn().mockResolvedValue({ plugins })
  const applicationModule = vi.fn().mockResolvedValue('verified module')
  const applicationProject = vi.fn()
  const onIdentityChanged = vi.fn()
  vi.stubGlobal('hermesDesktop', { workspace: { applicationInventory, applicationModule, applicationProject, onIdentityChanged } })
  vi.stubGlobal('fetch', vi.fn())
  identity.mockResolvedValue(signed)
  load.mockResolvedValue(nextPrompt.id)

  const hook = renderHook(({ current }) =>
    useBrowserPublishedPlugins(current ? '/session_123' : '/operations', current, connection),
  { initialProps: { current: chat } })

  return { ...hook, origin, workspaceScope, applicationInventory, applicationModule, applicationProject, onIdentityChanged }
}

it('loads native Next-Prompt only as a pinned chat contribution and retires it on revocation', async () => {
  const host = mountNativeChat([nextPrompt, tender], false)
  await waitFor(() => expect(host.result.current).toBe(false))
  expect(host.applicationModule).not.toHaveBeenCalled()
  host.rerender({ current: true })
  await waitFor(() => expect(load).toHaveBeenCalledOnce())
  expect(host.applicationModule).toHaveBeenCalledExactlyOnceWith(
    host.origin, host.workspaceScope, nextPrompt.id, nextPrompt.rendererModule.sha256
  )
  const [bytes, id, options] = load.mock.calls[0]
  expect([bytes, id]).toEqual(['verified module', nextPrompt.id])
  expect(options).toMatchObject({
    expectedPluginId: id, moduleSha256: nextPrompt.rendererModule.sha256, workspaceScope: host.workspaceScope
  })
  expect(options.application).toBeUndefined()
  expect(options.moduleUrl).toBeUndefined()
  expect(await options.authorizeRegistration()).toBe(true)
  host.applicationInventory.mockResolvedValue({ plugins: [{ ...nextPrompt, enabled: false }] })
  expect(await options.authorizeRegistration()).toBe(false)
  expect(options.isCurrentGeneration()).toBe(false)
  expect(unload).toHaveBeenCalledWith(id)
  expect(host.applicationProject).not.toHaveBeenCalled()
  expect(fetch).not.toHaveBeenCalled()
})

it('retires native Next-Prompt if its signed inventory becomes inaccessible', async () => {
  const host = mountNativeChat([nextPrompt])
  await waitFor(() => expect(load).toHaveBeenCalledOnce())
  const options = load.mock.calls[0][2]
  host.applicationInventory.mockRejectedValue(new Error('Signed inventory refused'))
  await expect(options.authorizeRegistration()).rejects.toThrow('Signed inventory refused')
  expect(options.isCurrentGeneration()).toBe(false)
  expect(unload).toHaveBeenCalledWith(nextPrompt.id)
})

it('retires native Next-Prompt on logout and rejects late registration across a scope switch', async () => {
  const host = mountNativeChat([nextPrompt])
  await waitFor(() => expect(load).toHaveBeenCalledOnce())
  const options = load.mock.calls[0][2]
  identity.mockResolvedValue({ authenticated: false })
  act(() => host.onIdentityChanged.mock.calls[0][0]())
  expect(options.isCurrentGeneration()).toBe(false)
  expect(await options.authorizeRegistration()).toBe(false)
  expect(unload).toHaveBeenCalledWith(nextPrompt.id)
  identity.mockResolvedValue(signed)
  act(() => host.onIdentityChanged.mock.calls[0][0]())
  await waitFor(() => expect(load).toHaveBeenCalledTimes(2))
  identity.mockResolvedValue({ ...signed, workspace: { id: 'foreign' } })
  const current = load.mock.calls[1][2]
  expect(await current.authorizeRegistration()).toBe(false)
  expect(current.isCurrentGeneration()).toBe(false)
})

it('refuses native Next-Prompt when the signed digest changes during the module read', async () => {
  const host = mountNativeChat([nextPrompt])
  host.applicationModule.mockImplementation(async () => {
    host.applicationInventory.mockResolvedValue({ plugins: [{
      ...nextPrompt, rendererModule: { ...nextPrompt.rendererModule, sha256: 'b'.repeat(64) }
    }] })

    return 'previous module'
  })
  await waitFor(() => expect(unload).toHaveBeenCalledWith(nextPrompt.id))
  expect(load).not.toHaveBeenCalled()
})

it.each([
  ['disabled', [{ ...nextPrompt, enabled: false }]],
  ['duplicate', [nextPrompt, nextPrompt]],
  ['foreign plugin', [{ ...nextPrompt, id: 'other' }]],
  ['application tier', [{ ...nextPrompt, sourceTier: 'application' }]],
  ['unbound application', [{ ...tender, rendererModule: { ...tender.rendererModule, contributionRoutes: ['/chat'] } }]],
  ...[{ firstPartyPinned: false }, { sdkContract: 'unknown' }, { sha256: 'invalid' },
    { routes: ['/chat'] }, { contributionRoutes: ['/chat', '/operations'] }, { operations: ['review.read'] }]
    .map(change => [JSON.stringify(change), [{ ...nextPrompt, rendererModule: { ...nextPrompt.rendererModule, ...change } }]])
] as [string, unknown[]][])('denies native Next-Prompt chat admission for %s', async (_label, rows) => {
  const host = mountNativeChat(rows)
  await waitFor(() => expect(host.result.current).toBe(false))
  expect(host.applicationInventory).toHaveBeenCalledWith(host.origin, host.workspaceScope)
  expect(host.applicationModule).not.toHaveBeenCalled()
  expect(load).not.toHaveBeenCalled()
})

import { act, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { routeSessionId, SIDEBAR_NAV_AREA } from '@/app/routes'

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

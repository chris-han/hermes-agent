import { afterEach, expect, it, vi } from 'vitest'

import { contributedRoutes, ROUTES_AREA } from '@/app/routes'

vi.mock('./runtime-loader', () => ({ watchRuntimePlugins: vi.fn() }))

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

it('reserves browser Tender discovery for signed Runtime publication', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const { $pluginDecisions, $pluginRecords } = await import('./plugins-store')
  $pluginDecisions.set({ kanban: false, 'hermes-bots': false })
  const { discoverBundledPlugins } = await import('./plugins')
  discoverBundledPlugins()
  await vi.dynamicImportSettled()
  expect($pluginRecords.get().tender_journey).toBeUndefined()
})

it('loads Tender Review from the embedded product through the bundled plugin lifecycle', async () => {
  vi.stubGlobal('hermesDesktop', { api: vi.fn() })
  const { $pluginDecisions, $pluginRecords, setPluginEnabled } = await import('./plugins-store')
  const { registry } = await import('./registry')
  const { discoverBundledPlugins } = await import('./plugins')
  $pluginDecisions.set({ kanban: false, 'hermes-bots': false })
  discoverBundledPlugins()
  await vi.dynamicImportSettled()

  const tenderRoutes = () => registry.getArea(ROUTES_AREA).filter(entry => entry.source === 'plugin:tender_journey')
  expect($pluginRecords.get().tender_journey).toMatchObject({ kind: 'bundled', status: 'loaded' })
  expect(contributedRoutes(tenderRoutes()).map(route => route.path).sort()).toEqual([
    '/knowledge-assets',
    '/knowledge-documents',
    '/knowledge-law-packs',
    '/tender-law-review'
  ])

  await setPluginEnabled('tender_journey', false)
  expect(tenderRoutes()).toHaveLength(0)
})

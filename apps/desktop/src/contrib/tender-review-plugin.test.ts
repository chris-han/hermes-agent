import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

import { contributedRoutes, ROUTES_AREA, SIDEBAR_NAV_AREA } from '@/app/routes'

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

it('binds the embedded Tender renderer bytes to the approved package and composition', () => {
  const runtime = resolve(process.cwd(), '../../semantier-runtime')
  const modulePath = 'src/plugins/tender_journey/desktop/plugin.js'
  const manifestPath = 'src/plugins/tender_journey/plugin.yaml'
  const manifest = readFileSync(resolve(runtime, manifestPath))
  const sha256 = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex')
  const moduleDigest = sha256(readFileSync(resolve(runtime, modulePath)))
  const composition: { files: Array<{path: string; sha256: string}> } =
    JSON.parse(readFileSync(resolve(runtime, 'composition.json'), 'utf8'))

  expect(manifest.toString()).toMatch(new RegExp('^  sha256: ' + moduleDigest + '$', 'm'))
  expect(composition.files.filter(({ path }) => path === modulePath))
    .toEqual([{ path: modulePath, sha256: moduleDigest }])
  expect(composition.files.filter(({ path }) => path === manifestPath))
    .toEqual([{ path: manifestPath, sha256: sha256(manifest) }])
})

it('discovers Tender routes without loading the native bundle until first open', async () => {
  vi.stubGlobal('hermesDesktop', { api: vi.fn() })
  const { $pluginDecisions, $pluginRecords, setPluginEnabled } = await import('./plugins-store')
  const { registry } = await import('./registry')
  const { discoverBundledPlugins, loadNativeTenderForRoute } = await import('./plugins')
  $pluginDecisions.set({ kanban: false, 'hermes-bots': false })
  discoverBundledPlugins()
  await vi.dynamicImportSettled()

  expect($pluginRecords.get().tender_journey).toMatchObject({ kind: 'bundled', status: 'available' })
  expect(registry.getArea(SIDEBAR_NAV_AREA)).toEqual(expect.arrayContaining([
    expect.objectContaining({ data: expect.objectContaining({ path: '/tender-law-review' }) })
  ]))
  await loadNativeTenderForRoute('/new')
  expect($pluginRecords.get().tender_journey.status).toBe('available')

  const obsoleteOpen = loadNativeTenderForRoute('/tender-law-review')
  await setPluginEnabled('tender_journey', false)
  await obsoleteOpen
  expect($pluginRecords.get().tender_journey.status).toBe('disabled')
  expect(registry.getArea(ROUTES_AREA).some(entry =>
    (entry.data as { path?: string })?.path === '/tender-law-review')).toBe(false)

  await setPluginEnabled('tender_journey', true)
  expect($pluginRecords.get().tender_journey.status).toBe('available')
  await Promise.all([loadNativeTenderForRoute('/tender-law-review'), loadNativeTenderForRoute('/interaction-workbench')])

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

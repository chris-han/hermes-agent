import { expect, it, vi } from 'vitest'

import { contributedRoutes, ROUTES_AREA } from '@/app/routes'

import { discoverBundledPlugins } from './plugins'
import { $pluginDecisions, $pluginRecords, setPluginEnabled } from './plugins-store'
import { registry } from './registry'

vi.mock('./runtime-loader', () => ({ watchRuntimePlugins: vi.fn() }))

it('loads Tender Review from the embedded product through the bundled plugin lifecycle', async () => {
  $pluginDecisions.set({ kanban: false, 'hermes-bots': false })
  discoverBundledPlugins()

  const tenderRoutes = () => registry.getArea(ROUTES_AREA).filter(entry => entry.source === 'plugin:tender_journey')
  expect($pluginRecords.get().tender_journey).toMatchObject({ kind: 'bundled', status: 'loaded' })
  expect(
    contributedRoutes(tenderRoutes())
      .map(route => route.path)
      .sort()
  ).toEqual(['/knowledge-assets', '/knowledge-documents', '/knowledge-law-packs', '/tender-law-review'])

  await setPluginEnabled('tender_journey', false)
  expect(tenderRoutes()).toHaveLength(0)
})

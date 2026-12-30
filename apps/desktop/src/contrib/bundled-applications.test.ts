import { afterEach, expect, it, vi } from 'vitest'

import { ROUTES_AREA } from '@/app/routes'

import { discoverBundledPlugins } from './plugins'
import { $pluginDecisions, $pluginRecords } from './plugins-store'
import { registry } from './registry'

vi.mock('./runtime-loader', () => ({ watchRuntimePlugins: vi.fn() }))

afterEach(() => {
  vi.unstubAllGlobals()
})

it('keeps legacy apps out of the shared bundled discovery pass even on desktop', () => {
  vi.stubGlobal('hermesDesktop', { api: vi.fn() })
  $pluginDecisions.set({ kanban: false, 'hermes-bots': false })
  discoverBundledPlugins()
  expect($pluginRecords.get().tender_journey).toBeUndefined()
  expect(registry.getArea(ROUTES_AREA).filter(entry => entry.source === 'plugin:tender_journey')).toEqual([])
})

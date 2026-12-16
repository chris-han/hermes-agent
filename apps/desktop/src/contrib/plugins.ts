/**
 * Plugin discovery — both delivery modes:
 *
 *  - BUNDLED: every `src/plugins/<name>/plugin.{js,ts,tsx}` default-exporting
 *    a `HermesPlugin` registers automatically (vite glob — drop a folder in).
 *    `hermes-bots` (Bot Mode) ships in-tree and is ON by default; other
 *    reference/demo plugins live in the companion `hermes-example-plugins`
 *    repo. `.js` entries are SDK-consumer plugins adopted from standalone
 *    repos — they keep the plain-ESM plugin.js form so the file stays
 *    loadable by older desktops' runtime door too.
 *  - RUNTIME: the on-disk doors (`<hermes home>/desktop-plugins/<name>/plugin.js`
 *    and the unified-package half `<hermes home>/plugins/<name>/desktop/plugin.js`)
 *    — the agent's/user's doors, watched + hot-reloaded by the runtime loader.
 */

import { useStore } from '@nanostores/react'
import { createElement, useEffect } from 'react'
import { parse } from 'yaml'

import { ROUTES_AREA, SIDEBAR_NAV_AREA } from '@/app/routes'
import { getRuntimeI18nLocale, subscribeRuntimeI18nLocale } from '@/i18n/runtime'

import tenderManifest from '../../../../semantier-runtime/src/plugins/tender_journey/plugin.yaml?raw'

import { trackGatewayEventDisposers } from './events'
import { createPluginContext, type HermesPlugin } from './plugin'
import { $pluginRecords, patchPlugin, pluginActive, publishPlugin } from './plugins-store'
import { registry } from './registry'
import { watchRuntimePlugins } from './runtime-loader'

const modules = import.meta.glob<{ default: HermesPlugin }>('../plugins/*/plugin.{js,ts,tsx}', { eager: true })
const nativeTenderModules = import.meta.glob<{ default: HermesPlugin }>(
  '../../../../semantier-runtime/src/plugins/tender_journey/desktop/plugin.js'
)

const tenderLabels = {
  '/tender-law-review': ['Tender Law Review', '招标法律审阅'],
  '/knowledge-assets': ['My Assets', '我的资产'],
  '/knowledge-documents': ['Documents', '文档'],
  '/knowledge-law-packs': ['Law Packs', '法律知识包']
} satisfies Record<string, [string, string]>

let openNativeTender: ((pathname: string) => Promise<void> | undefined) | undefined

export function loadNativeTenderForRoute(pathname: string): Promise<void> | undefined {
  return openNativeTender?.(pathname)
}

function TenderRoutePending({ path, id }: { path: string; id: string }) {
  const record = useStore($pluginRecords)[id]

  useEffect(() => {
    void loadNativeTenderForRoute(path)
  }, [path])

  return record?.error ? createElement('p', { role: 'alert' }, record.error) : null
}

function registerDeferredNativeTender(): void {
  const [loadTenderBundle] = Object.values(nativeTenderModules)
  if (!loadTenderBundle) {return}
  const manifest = parse(tenderManifest) as {
    name: string
    renderer_module: { routes: Array<keyof typeof tenderLabels>; contribution_routes: string[] }
  }
  const id = manifest.name
  const { routes, contribution_routes: contributionRoutes } = manifest.renderer_module
  const record = { id, name: tenderLabels['/tender-law-review'][0], kind: 'bundled' as const }

  let generation = 0
  let pending: Promise<void> | undefined
  let disposers: Array<() => void> = []
  let disposePlaceholders: (() => void) | undefined
  let stopLocale: (() => void) | undefined

  const reserveRoutes = () => {
    disposePlaceholders?.()
    const locale = getRuntimeI18nLocale().startsWith('zh') ? 1 : 0
    disposePlaceholders = registry.registerMany(routes.flatMap(path => {
      const label = tenderLabels[path][locale]
      const entry = `native-inventory:${id}:${path}`
      return [{
        id: entry, area: SIDEBAR_NAV_AREA, data: { label, path }
      }, {
        id: entry, area: ROUTES_AREA, order: Number.MAX_SAFE_INTEGER, title: label,
        data: { path }, render: () => createElement(TenderRoutePending, { path, id })
      }]
    }))
  }

  const clearPlaceholders = () => {
    stopLocale?.()
    stopLocale = undefined
    disposePlaceholders?.()
    disposePlaceholders = undefined
  }

  const activate = () => {
    if (disposePlaceholders || disposers.length) {return}
    patchPlugin(id, { status: 'available', error: undefined })
    reserveRoutes()
    stopLocale = subscribeRuntimeI18nLocale(reserveRoutes)
  }

  const deactivate = () => {
    generation += 1
    pending = undefined
    clearPlaceholders()
    disposers.forEach(dispose => dispose())
    disposers = []
  }

  openNativeTender = pathname => {
    if (!disposePlaceholders || (!routes.some(route => route === pathname) && !contributionRoutes.includes(pathname))) {return}
    if (pending || $pluginRecords.get()[id]?.status === 'error') {return pending}
    const requestedGeneration = generation
    pending = loadTenderBundle().then(({ default: plugin }) => {
      if (requestedGeneration !== generation) {return}
      if (plugin.id !== id || typeof plugin.register !== 'function') {
        throw new Error('Invalid embedded Tender renderer')
      }
      mountBundledPlugin(plugin, disposers)
      clearPlaceholders()
      patchPlugin(id, { status: 'loaded', description: plugin.description })
    }).catch(error => {
      if (requestedGeneration !== generation) {return}
      disposers.forEach(dispose => dispose())
      disposers = []
      patchPlugin(id, { status: 'error', error: error instanceof Error ? error.message : String(error) })
    }).finally(() => {
      if (requestedGeneration === generation) {pending = undefined}
    })
    return pending
  }

  publishPlugin({ ...record, status: 'disabled' }, { activate, deactivate })
  if (pluginActive(id)) {activate()}
}

// One-shot init guard. Contributions themselves register by id (re-registering
// is idempotent), but the disk-door watcher setup below (watchRuntimePlugins)
// must NOT run twice — so discovery is guarded to a single pass, not re-run on
// HMR.
let loaded = false

export function discoverBundledPlugins(): void {
  if (loaded) {
    return
  }

  loaded = true

  for (const [path, mod] of Object.entries(modules)) {
    registerBundledPlugin(path, mod)
  }

  // Register native route metadata before the disk watcher checks bundled ownership.
  if (typeof window.hermesDesktop !== 'undefined') {registerDeferredNativeTender()}
  watchRuntimePlugins()
}

function mountBundledPlugin(plugin: HermesPlugin, disposers: Array<() => void>): void {
  trackGatewayEventDisposers(
    dispose => disposers.push(dispose),
    () => plugin.register(createPluginContext(plugin.id, dispose => disposers.push(dispose)))
  )
}

function registerBundledPlugin(path: string, mod: { default: HermesPlugin }): void {
  const plugin = mod.default

  if (!plugin?.id || typeof plugin.register !== 'function') {
    console.warn(`[plugins] ${path} has no valid default HermesPlugin export — skipped`)

    return
  }

  // Same inventory + live-toggle contract as runtime plugins: each bundled
  // plugin publishes a record with activate/deactivate handles, and a
  // persisted disable survives boots by skipping registration here.
  const record = {
    id: plugin.id,
    name: plugin.name ?? plugin.id,
    description: plugin.description,
    kind: 'bundled' as const
  }

  let disposers: (() => void)[] = []

  const activate = () => {
    disposers.forEach(dispose => dispose())
    disposers = []

    try {
      mountBundledPlugin(plugin, disposers)
      publishPlugin({ ...record, status: 'loaded' })
    } catch (error) {
      console.error(`[plugins] ${plugin.id} failed to register`, error)
      publishPlugin({ ...record, status: 'error', error: error instanceof Error ? error.message : String(error) })
    }
  }

  const deactivate = () => {
    disposers.forEach(dispose => dispose())
    disposers = []
  }

  publishPlugin({ ...record, status: 'disabled' }, { activate, deactivate })

  if (pluginActive(plugin.id, plugin.defaultEnabled ?? true)) {
    activate()
  }
}

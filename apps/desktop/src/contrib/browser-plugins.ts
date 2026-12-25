import { useEffect, useEffectEvent, useMemo, useState } from 'react'

import { ROUTES_AREA, SIDEBAR_NAV_AREA } from '@/app/routes'
import { useI18n } from '@/i18n'
import { getRendererHost } from '@/renderer-host'

import { dropPlugin } from './plugins-store'
import { registry } from './registry'
import { loadRuntimePlugin, unloadRuntimePlugin } from './runtime-loader'

interface PublishedPlugin {
  id: string
  label: string
  digest: string
  routes: string[]
  contributionRoutes: string[]
}

function isRouteList(routes: unknown): routes is string[] {
  return Array.isArray(routes) &&
    routes.every((route: unknown) => typeof route === 'string' && /^(?:\/[a-z0-9][a-z0-9_-]*)+$/.test(route))
}

function publishedPlugins(value: unknown, locale: string): PublishedPlugin[] {
  if (!value || typeof value !== 'object' || !('plugins' in value) || !Array.isArray(value.plugins)) {
    throw new Error('Invalid Workspace plugin inventory')
  }

  return value.plugins.flatMap(item => {
    const module = item?.rendererModule
    const contributionRoutes = module?.contributionRoutes ?? []

    if (
      (item?.sourceTier !== 'application' && !(item?.sourceTier === 'workspace' &&
        item.id === 'context_aware_next_prompt' && module?.firstPartyPinned === true)) ||
      item.enabled !== true ||
      typeof item.id !== 'string' ||
      !/^[a-z0-9][a-z0-9_-]*$/.test(item.id) ||
      module?.sdkContract !== 'hermes.plugin-sdk.v1' ||
      typeof module.sha256 !== 'string' ||
      !/^[a-f0-9]{64}$/.test(module.sha256) ||
      !isRouteList(module.routes) ||
      !isRouteList(contributionRoutes)
    )
      {return []}

    const fallback = typeof item.label === 'string' && item.label.trim() ? item.label : item.id
    const localized = module.labels?.[locale] ?? module.labels?.[locale.split('-')[0]]
    const label = typeof localized === 'string' && localized.trim() ? localized : fallback

    return [{ id: item.id, label, digest: module.sha256, routes: module.routes, contributionRoutes }]
  })
}

function createBrowserPluginDiscovery(
  identity: NonNullable<ReturnType<typeof getRendererHost>>['workspace'],
  workspaceRoutePaths?: ReadonlySet<string>
) {
  let scope: string | null = null
  let generation = ''
  let sequence = 0
  let locked = false
  const active = new Map<string, PublishedPlugin>()
  const navigation = new Map<string, { label: string; routes: string; dispose: () => void }>()

  const removeNavigation = (id: string) => {
    navigation.get(id)?.dispose()
    navigation.delete(id)
  }

  const hasPluginNavigation = (id: string) =>
    registry.getArea(SIDEBAR_NAV_AREA).some(item => item.source === `plugin:${id}`)

  const retire = (id: string) => {
    active.delete(id)
    unloadRuntimePlugin(id)
    dropPlugin(id)
  }

  const invalidate = () => {
    sequence += 1
    scope = null
    generation = ''

    for (const id of active.keys()) {retire(id)}

    for (const id of navigation.keys()) {removeNavigation(id)}
  }

  const readScope = async () => {
    const status = await identity?.identity(window.location.origin)
    const userId = status?.user?.user_id
    const workspaceId = status?.workspace?.id
    const organizationId = status?.organization_id

    return status?.authenticated && userId && workspaceId && organizationId ? { userId, workspaceId, organizationId } : null
  }

  const refresh = async (pathname: string, locale: string, chatRoute = false) => {
    if (locked) {return false}

    const request = ++sequence

    try {
      const workspaceScope = await readScope()
      const signedScope = workspaceScope && JSON.stringify(workspaceScope)

      if (request !== sequence) {return false}

      if (signedScope !== scope) {
        for (const id of active.keys()) {retire(id)}

        for (const id of navigation.keys()) {removeNavigation(id)}
        scope = signedScope
        generation = crypto.randomUUID()
      }

      if (!workspaceScope) {return true}

      const response = await fetch('/api/plugins?owner=renderer', {
        credentials: 'same-origin', cache: 'no-store', redirect: 'error', signal: AbortSignal.timeout(10_000)
      })

      if (!response.ok) {throw new Error('Workspace plugin inventory unavailable')}

      const inventory = publishedPlugins(await response.json(), locale).map(plugin => ({
        ...plugin,
        routes: plugin.routes.filter(route => !workspaceRoutePaths?.has(route))
      }))

      const currentScope = JSON.stringify(await readScope())

      if (request !== sequence) {return false}

      if (currentScope !== signedScope) {
        invalidate()

        return false
      }

      const eligible = new Map(inventory.map(plugin => [plugin.id, plugin]))

      for (const [id, plugin] of active) {
        if (eligible.get(id)?.digest !== plugin.digest) {retire(id)}
      }

      for (const id of navigation.keys()) {
        if (!eligible.has(id)) {removeNavigation(id)}
      }

      for (const { id, label, routes } of eligible.values()) {
        const [path] = routes
        const routeKey = JSON.stringify(routes)
        const previous = navigation.get(id)

        if (!path || hasPluginNavigation(id)) {
          removeNavigation(id)
        } else if (previous?.label !== label || previous.routes !== routeKey) {
          removeNavigation(id)

          // Reserve signed deep links while their code is loading so they
          // cannot fall through to the generic chat session route.
          const dispose = registry.registerMany([{
            id: `browser-inventory:${id}`,
            area: SIDEBAR_NAV_AREA,
            data: { label, path }
          }, ...routes.map(route => ({
            id: `browser-inventory:${id}:${route}`,
            area: ROUTES_AREA,
            order: Number.MAX_SAFE_INTEGER,
            data: { path: route },
            render: () => null
          }))])

          navigation.set(id, { label, routes: routeKey, dispose })
        }
      }

      const routeOwners = inventory.filter(plugin => plugin.routes.includes(pathname))
      const contributors = inventory.filter(plugin => plugin.contributionRoutes.includes(pathname) || (chatRoute && plugin.contributionRoutes.includes("/chat")))
      const candidates = new Set(routeOwners.length === 1 ? [...routeOwners, ...contributors] : contributors)

      for (const plugin of candidates) {
        if (request !== sequence) {return false}

        if (active.has(plugin.id)) {continue}
        active.set(plugin.id, plugin)
        const isCurrentGeneration = () => scope === signedScope && active.get(plugin.id) === plugin

        const registered = await loadRuntimePlugin('', plugin.id, {
          kind: 'runtime',
          packageName: plugin.id,
          expectedPluginId: plugin.id,
          moduleUrl: `/api/semantier-proxy/system/plugins/${plugin.id}/ui-module/${plugin.digest}`,
          moduleSha256: plugin.digest,
          moduleGeneration: generation,
          workspaceScope,
          workspaceRoutePaths,
          isCurrentGeneration,
          authorizeRegistration: async () => {
            if (!isCurrentGeneration()) {return false}

            if (JSON.stringify(await readScope()) === signedScope) {return true}

            if (isCurrentGeneration()) {invalidate()}

            return false
          }
        })

        if (!registered && isCurrentGeneration()) {retire(plugin.id)}

        if (registered && isCurrentGeneration() && hasPluginNavigation(plugin.id)) {
          removeNavigation(plugin.id)
        }

      }

      return request === sequence
    } catch {
      if (request !== sequence) {return false}
      invalidate()

      return true
    }
  }

  return {
    refresh,
    reset() {
      locked = false
      invalidate()
    },
    close() {
      locked = true
      invalidate()
    }
  }
}

/** Native discovery uses the Electron preload. A Workspace renderer only
 * evaluates a published module on a declared navigation target. */
export function useBrowserPublishedPlugins(pathname: string, chatRoute = false): boolean {
  const { locale } = useI18n()
  const host = typeof window.hermesDesktop === 'undefined' ? getRendererHost() : undefined
  const workspace = host?.workspace
  const workspaceRoutePaths = host?.workspaceRoutePaths

  const discovery = useMemo(
    () => workspace && createBrowserPluginDiscovery(workspace, workspaceRoutePaths),
    [workspace, workspaceRoutePaths]
  )

  const [ready, setReady] = useState<typeof discovery>(undefined)

  const refreshCurrentRoute = useEffectEvent(async () => {
    if (discovery && await discovery.refresh(pathname, locale, chatRoute)) {setReady(discovery)}
  })

  useEffect(() => {
    if (!discovery) {return}
    discovery.reset()
    const changing = () => discovery.close()
    const refresh = () => void refreshCurrentRoute()

    const scopeChanged = (event: StorageEvent) => {
      if (event.key !== 'semantier-auth-change') {return}
      discovery.reset()
      refresh()
    }

    window.addEventListener('semantier-auth-changing', changing)
    window.addEventListener('storage', scopeChanged)
    window.addEventListener('focus', refresh)

    return () => {
      discovery.close()
      window.removeEventListener('semantier-auth-changing', changing)
      window.removeEventListener('storage', scopeChanged)
      window.removeEventListener('focus', refresh)
    }
  }, [discovery])

  useEffect(() => {
    if (!discovery) {return}
    let current = true
    void discovery.refresh(pathname, locale, chatRoute).then(resolved => {
      if (current && resolved) {setReady(discovery)}
    })

    return () => { current = false }
  }, [discovery, pathname, locale, chatRoute])

  return Boolean(discovery && ready !== discovery && !workspaceRoutePaths?.has(pathname))
}

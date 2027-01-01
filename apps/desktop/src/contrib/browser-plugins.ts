import { useEffect, useEffectEvent, useMemo, useState } from 'react'

import { ROUTES_AREA, SIDEBAR_NAV_AREA } from '@/app/routes'
import type { HermesConnection } from '@/global'
import { useI18n } from '@/i18n'
import { getRendererHost } from '@/renderer-host'

import { hasWorkspaceNextPrompt, NEXT_PROMPT_TASK } from '../../../shared/src/workspace-session'

import { dropPlugin } from './plugins-store'
import { registry } from './registry'
import { loadRuntimePlugin, unloadRuntimePlugin } from './runtime-loader'

interface PublishedPlugin {
  id: string
  label: string
  digest: string
  installation?: string
  revision?: string
  operations?: string[]
  routes: string[]
  contributionRoutes: string[]
}

function isRouteList(routes: unknown): routes is string[] {
  return Array.isArray(routes) &&
    routes.every((route: unknown) => typeof route === 'string' && /^(?:\/[a-z0-9][a-z0-9_-]*)+$/.test(route))
}

function pluginLabel(id: string, label: unknown, labels: Record<string, unknown> | undefined, locale: string) {
  const fallback = typeof label === 'string' && label.trim() ? label : id
  const localized = labels?.[locale] ?? labels?.[locale.split('-')[0]]
  return typeof localized === 'string' && localized.trim() ? localized : fallback
}

function publishedPlugins(value: unknown, locale: string): PublishedPlugin[] {
  if (!value || typeof value !== 'object' || !('plugins' in value) || !Array.isArray(value.plugins)) {
    throw new Error('Invalid Workspace plugin inventory')
  }

  return value.plugins.flatMap(item => {
    const module = item?.rendererModule
    const contributionRoutes = module?.contributionRoutes ?? []

    const release = module?.release
    const isPinnedInstallation = () =>
      item?.sourceTier === 'workspace' && module?.firstPartyPinned === true &&
      release?.source === 'custom-marketplace' && release.path === 'plugins/' + item.id &&
      release.id === 'chris-han/semantier-skills/' + release.path &&
      typeof release.version === 'string' && release.version.length > 0 &&
      /^[a-f0-9]{40}$/.test(release.package_ref) && /^sha256:[a-f0-9]{64}$/.test(release.content_hash) &&
      typeof module.generation === 'string' && module.generation.length > 0 &&
      Array.isArray(module.operations) && module.operations.every((op: unknown) => typeof op === 'string') &&
      !contributionRoutes.length
    const installed = isPinnedInstallation()

    if (
      (!installed && (item?.sourceTier !== 'application' && !(item?.sourceTier === 'workspace' &&
        item.id === NEXT_PROMPT_TASK && module?.firstPartyPinned === true))) ||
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

    const label = pluginLabel(item.id, item.label, module.labels, locale)

    const installation = installed ? JSON.stringify([release.package_ref, release.content_hash, module.generation, module.routes, module.operations]) : undefined

    return [{ id: item.id, label, installation, revision: installed ? module.generation : undefined, operations: installed ? module.operations : undefined, digest: module.sha256, routes: module.routes, contributionRoutes }]
  })
}

function routeCandidates(inventory: PublishedPlugin[], pathname: string, chatRoute: boolean) {
  const routeOwners = inventory.filter(plugin => plugin.routes.includes(pathname))
  const contributors = inventory.filter(plugin => plugin.contributionRoutes.includes(pathname) || (chatRoute && plugin.contributionRoutes.includes("/chat")))
  return new Set(routeOwners.length === 1 ? [...routeOwners, ...contributors] : contributors)
}

function createBrowserPluginDiscovery(
  identity: NonNullable<ReturnType<typeof getRendererHost>>['workspace'],
  workspaceRoutePaths?: ReadonlySet<string>,
  native?: HermesConnection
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
    const status = await identity?.identity(native?.baseUrl ?? window.location.origin)
    const userId = status?.user?.user_id
    const workspaceId = status?.workspace?.id
    const organizationId = status?.organization_id

    if (native && (native.workspaceScope?.userId !== userId || native.workspaceScope?.workspaceId !== workspaceId ||
        native.workspaceScope?.organizationId !== organizationId)) {return null}
    return status?.authenticated && userId && workspaceId && organizationId ? { userId, workspaceId, organizationId } : null
  }

  const reconcileInventory = (inventory: PublishedPlugin[]) => {
    const eligible = new Map(inventory.map(plugin => [plugin.id, plugin]))

    for (const [id, plugin] of active) {
      if (eligible.get(id)?.digest !== plugin.digest || eligible.get(id)?.installation !== plugin.installation) {retire(id)}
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
  }

  const selectScope = (signedScope: string | null) => {
    if (signedScope !== scope) {
      for (const id of active.keys()) {retire(id)}

      for (const id of navigation.keys()) {removeNavigation(id)}
      scope = signedScope
      generation = crypto.randomUUID()
    }
  }

  const moduleOptions = (plugin: PublishedPlugin) => ({
    moduleUrl: native ? undefined : `/api/semantier-proxy/system/plugins/${plugin.id}/ui-module/${plugin.digest}`,
    moduleSha256: plugin.digest,
    moduleGeneration: plugin.installation ? crypto.randomUUID() : generation,
    application: plugin.revision ? { nativeOrigin: native?.baseUrl, revision: plugin.revision, routes: plugin.routes, operations: plugin.operations ?? [] } : undefined
  })

  const refresh = async (pathname: string, locale: string, chatRoute = false) => {
    if (locked) {return false}

    const request = ++sequence

    try {
      const workspaceScope = await readScope()
      const signedScope = workspaceScope && JSON.stringify(workspaceScope)

      if (request !== sequence) {return false}

      selectScope(signedScope)
      if (!workspaceScope) {return true}

      const device = native && window.hermesDesktop?.workspace
      const readInventory = async () => {
        if (native) {
          if (!device?.applicationInventory) {throw Error('Desktop application inventory unavailable')}
          const signed = await device.applicationInventory(native.baseUrl, workspaceScope)
          const nextPrompt = hasWorkspaceNextPrompt(signed)

          return publishedPlugins(signed, locale)
            .filter(row => row.id === NEXT_PROMPT_TASK ? nextPrompt : row.installation)
        }
        const response = await fetch('/api/plugins?owner=renderer', {
          credentials: 'same-origin', cache: 'no-store', redirect: 'error', signal: AbortSignal.timeout(10_000)
        })
        if (!response.ok) {throw new Error('Workspace plugin inventory unavailable')}
        return publishedPlugins(await response.json(), locale)
      }

      const stillPublished = async (plugin: PublishedPlugin) => (await readInventory()).some(row =>
        row.id === plugin.id && row.digest === plugin.digest && row.installation === plugin.installation
      )
      const inventory = (await readInventory()).map(plugin => ({
        ...plugin,
        routes: plugin.routes.filter(route => !workspaceRoutePaths?.has(route))
      }))

      const currentScope = JSON.stringify(await readScope())

      if (request !== sequence) {return false}

      if (currentScope !== signedScope) {
        invalidate()

        return false
      }

      reconcileInventory(inventory)
      const candidates = routeCandidates(inventory, pathname, chatRoute)
      for (const plugin of candidates) {
        if (request !== sequence) {return false}
        if (active.has(plugin.id)) {continue}
        active.set(plugin.id, plugin)
        const isCurrentGeneration = () => scope === signedScope && active.get(plugin.id) === plugin

        let source = ''
        if (native) {
          if (!device?.applicationModule || !device.applicationProject) {throw Error('Desktop application unavailable')}
          source = await device.applicationModule(native.baseUrl, workspaceScope, plugin.id, plugin.digest)
          if (!source || !isCurrentGeneration() || JSON.stringify(await readScope()) !== signedScope ||
              !(await stillPublished(plugin)) || !isCurrentGeneration()) {
            if (isCurrentGeneration()) {retire(plugin.id)}
            return false
          }
        }
        const registered = await loadRuntimePlugin(source, plugin.id, {
          kind: 'runtime',
          packageName: plugin.id,
          expectedPluginId: plugin.id,
          ...moduleOptions(plugin),
          workspaceScope,
          workspaceRoutePaths,
          isCurrentGeneration,
          authorizeRegistration: async () => {
            if (!isCurrentGeneration()) {return false}

            let authorized = false

            try {
              if ((native || plugin.installation) && !(await stillPublished(plugin))) {return false}

              if (JSON.stringify(await readScope()) !== signedScope) {
                if (isCurrentGeneration()) {invalidate()}

                return false
              }

              authorized = isCurrentGeneration()

              return authorized
            } finally {
              // A revoked or unavailable contributor must not outlive its signed publication.
              if (!authorized && native && !plugin.installation && isCurrentGeneration()) {retire(plugin.id)}
            }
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
export function useBrowserPublishedPlugins(pathname: string, chatRoute = false, connection?: HermesConnection | null): boolean {
  const { locale } = useI18n()
  const native = window.hermesDesktop && connection?.transport === 'semantier-workspace-http' &&
    connection.connectionId && connection.workspaceScope && (!connection.profile || connection.profile === 'default') &&
    window.hermesDesktop.workspace?.applicationInventory ? connection : undefined
  const host = typeof window.hermesDesktop === 'undefined' || native ? getRendererHost() : undefined
  const workspace = host?.workspace
  const workspaceRoutePaths = host?.workspaceRoutePaths

  const discovery = useMemo(
    () => workspace && createBrowserPluginDiscovery(workspace, workspaceRoutePaths, native),
    [workspace, workspaceRoutePaths, native]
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

    const unsubscribe = native && window.hermesDesktop.workspace?.onIdentityChanged?.(() => {
      discovery.reset()
      refresh()
    })
    window.addEventListener('semantier-auth-changing', changing)
    window.addEventListener('storage', scopeChanged)
    window.addEventListener('focus', refresh)
    window.addEventListener('semantier-plugins-changed', refresh)

    return () => {
      unsubscribe?.()
      discovery.close()
      window.removeEventListener('semantier-auth-changing', changing)
      window.removeEventListener('storage', scopeChanged)
      window.removeEventListener('focus', refresh)
      window.removeEventListener('semantier-plugins-changed', refresh)
    }
  }, [discovery, native])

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

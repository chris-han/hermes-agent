import { execFile } from 'node:child_process'
import { promisify } from 'node:util'

import type { ConnectionRegistry } from './connection-registry'
import { DESKTOP_PROFILE_NAME_RE, type DesktopProfileRoute } from './desktop-profile'
import { ticketRuntimeFor } from './local-gateway-python'
import type { WindowConnectionRoute } from './window-connection-route'
import { hiddenWindowsChildOptions } from './windows-child-options'

/** A private, bounded call to the selected runtime's profile lifecycle owner. */
export async function resolveDesktopStartupProfile(
  backend: Parameters<typeof ticketRuntimeFor>[0],
  ownerRoot: string,
  profile: string | null,
  explicit: boolean
): Promise<{ profile: string; recovered: boolean }> {
  const runtime = await ticketRuntimeFor(backend)
  const args = ['-P', '-m', 'hermes_cli.profiles_desktop', '--owner-root', ownerRoot]

  if (profile) { args.push('--profile', profile) }

  if (explicit) { args.push('--explicit') }

  const { stdout } = await promisify(execFile)(runtime.command, args, hiddenWindowsChildOptions({
    cwd: backend.root,
    env: { ...process.env, ...runtime.env, HERMES_HOME: ownerRoot, PYTHONIOENCODING: 'utf-8' },
    timeout: 90_000,
    maxBuffer: 1024 * 1024
  }))

  const result = JSON.parse(stdout)

  if (result.error) { throw new Error(result.error) }

  if (typeof result.profile !== 'string' || !DESKTOP_PROFILE_NAME_RE.test(result.profile) || typeof result.recovered !== 'boolean') {
    throw new Error('Invalid local startup profile result')
  }

  return result
}

type StartupPreference = {
  profile: string | null
  defaultRoute: DesktopProfileRoute | null
  explicitDefault?: boolean
}

/** Pick once, before any local profile preparation or remote connection.
 * A null result leaves CLI, per-profile and v1 routing to the existing owner. */
export function desktopStartupRoute(
  preference: StartupPreference,
  registry: ConnectionRegistry,
  launchOverride: boolean,
  legacyRemote = false
): (DesktopProfileRoute & { useSourceProfile?: boolean }) | null {
  if (launchOverride) { return null }

  const route = preference.defaultRoute

  // Old automatic local initialization wrote exactly (null, default).
  // Keep those bytes, but don't let them mask a successful source switch.
  if (route && (preference.explicitDefault || route.connectionId !== null || route.profile !== 'default')) {
    return route
  }

  if (registry.launchModeExplicit && registry.launchMode === 'primary') {
    return { connectionId: registry.primary, profile: registry.primary === 'local' ? preference.profile || 'default' : 'default' }
  }

  if (registry.lastSession) { return registry.lastSession }

  if (registry.unavailableLastUsed) {
    throw new Error('The saved connection is unavailable. Restore it or choose another connection.')
  }

  // A synthesized v1 primary is not evidence of a successful selection.
  // A distinct legacy lastUsed came from the switcher. Its profile remains
  // in the renderer's confirmed per-source map.
  if (registry.lastUsed !== registry.primary || (registry.launchMode === 'last-used' && !legacyRemote)) {
    if (registry.lastUsed === 'local') { return { connectionId: 'local', profile: preference.profile || 'default' } }

    return { connectionId: registry.lastUsed, profile: 'default', useSourceProfile: true }
  }

  // v1 configured remote and per-profile overrides retain their original
  // transport. An unmarked v2 primary alone must not force a remote dial.
  if (!legacyRemote && registry.primary !== 'local') {
    return { connectionId: 'local', profile: preference.profile || 'default' }
  }

  return null
}

/** Resolve ordinary local intent before a window/device flow can capture it. */
export async function prepareDesktopStartupProfile(deps: {
  preference: StartupPreference
  explicitProfile: string | null
  isLocalConnection: (id: string) => boolean
  isRemote: (profile: string | null) => boolean
  resolve: (profile: string | null, explicit: boolean) => Promise<{ profile: string; recovered: boolean } | null>
  remember: (profile: string) => void
  log: (message: string) => void
}): Promise<'deferred' | 'prepared' | 'remote'> {
  const route = deps.preference.defaultRoute
  const selected = deps.explicitProfile || route?.profile || deps.preference.profile

  if (route?.connectionId && !deps.isLocalConnection(route.connectionId)) { return 'remote' }

  if (!route?.connectionId && deps.isRemote(selected)) { return 'remote' }

  const resolved = await deps.resolve(selected, Boolean(selected)).catch((error: unknown) => {
    const detail = error instanceof Error ? error.message : 'Local runtime unavailable'
    throw new Error(`This device (${selected || 'default'}): ${detail}`, { cause: error })
  })

  if (!resolved) { return 'deferred' }

  if (selected && selected !== 'semantier-local' && selected !== resolved.profile) {
    throw new Error(`This device: saved profile "${selected}" is unavailable.`)
  }

  if (resolved.profile !== deps.preference.profile) { deps.remember(resolved.profile) }

  if (resolved.recovered) {
    deps.log(`[startup-profile] resolved ordinary local startup to ${resolved.profile}`)
  }

  return 'prepared'
}

export function windowStartupRoute(
  startupRoute: ReturnType<typeof desktopStartupRoute>,
  current: WindowConnectionRoute | null | undefined
) {
  if (current?.profile && current.registryScoped) {
    if (startupRoute?.useSourceProfile && current.connectionId === startupRoute.connectionId &&
        current.profile === startupRoute.profile) { return startupRoute }

    return { connectionId: current.connectionId, profile: current.profile }
  }

  return startupRoute
}

export function shouldPrewarmStartup(route: DesktopProfileRoute | null, failure: Error | null): boolean {
  return !failure && !route?.connectionId
}

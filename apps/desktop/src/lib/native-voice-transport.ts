import type { HermesConnection } from '@/global'
import { isWindowsPlatform } from '@/lib/platform'
import { nativeEndpoint } from '@/lib/sibling-ws-url'

// Electron republishes the entire connection descriptor for window/chrome
// events and refreshes the log snapshot. Those fields do not replace the
// authenticated backend. Keep all other fields (including unknown future
// authority fields and the native gatewayEndpoint instance/authority epoch).
// Window visibility/minimize changes deliberately remain significant.
const presentationOnlyConnectionFields = new Set([
  'customWindowControls', 'darwinMajor', 'isFullscreen', 'isMaximized',
  'logs', 'nativeOverlayWidth', 'windowButtonPosition'
])

function nativeConnectionIdentity(connection: HermesConnection): string {
  const authority = Object.fromEntries(Object.entries(connection)
    .filter(([field]) => !presentationOnlyConnectionFields.has(field)))

  // IPC republishes new objects; key order is not a transport change either.
  // This identity is local to the renderer and must never be logged or sent.
  return JSON.stringify(authority, (_field, value: unknown) =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(Object.keys(value).sort().map(key => [key, (value as Record<string, unknown>)[key]]))
      : value)
}

export function nativeTransport(connection: HermesConnection | null) {
  const address = window.hermesDesktop && isWindowsPlatform() ? nativeEndpoint(connection) : null
  const transportIdentity = address && connection ? nativeConnectionIdentity(connection) : null

  return { address, transportIdentity }
}

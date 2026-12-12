// product-identity.ts — the typed build-time product identity.
//
// product-identity.cjs is the single derivation of every name-shaped
// value a variant owns (product name, appId, channel). Dev bundles and
// test runs import the .cjs itself so the derivation exists in exactly
// one place.

import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync } from 'node:fs'
// without this rename it breaks due to some bundler injection of the same name
import { createRequire as nodeCreateRequire } from 'node:module'
import path from 'node:path'

import type devIdentity from '../product-identity.cjs'

import { resolveDesktopUserData } from './data-paths'

/** Mirrors product-identity.cjs (see product-identity.d.cts). */
export type ProductIdentity = typeof devIdentity

declare const __HERMES_PRODUCT_IDENTITY__: ProductIdentity

/** The baked identity of this artifact (dev bundles derive it live). */
export const PRODUCT_IDENTITY: Readonly<ProductIdentity> =
  typeof __HERMES_PRODUCT_IDENTITY__ === 'undefined'
    ? Object.freeze(nodeCreateRequire(import.meta.url)('../product-identity.cjs') as ProductIdentity)
    : Object.freeze(__HERMES_PRODUCT_IDENTITY__)

/** Create missing, packaged Windows application roots before their first write. */
export function ensureDesktopOwnedDirectory(directory: string, resources?: string): void {
  if (process.platform !== 'win32' || !resources) {
    mkdirSync(directory, { recursive: true })

    return
  }

  if (existsSync(directory)) {
    return
  }

  const command = String.raw`
$ErrorActionPreference='Stop'
[Console]::InputEncoding=[Text.UTF8Encoding]::new($false)
$p=[Console]::In.ReadToEnd()|ConvertFrom-Json
. (Join-Path $p.resources 'native-package-update.ps1')
$sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
if(!(Test-Path -LiteralPath $p.directory)){New-NativeOwnedDirectory $p.directory $sid}
`

  execFileSync(
    path.win32.join(process.env.SystemRoot || 'C:\\Windows', 'System32/WindowsPowerShell/v1.0/powershell.exe'),
    ['-NoProfile', '-NonInteractive', '-EncodedCommand', Buffer.from(command, 'utf16le').toString('base64')],
    {
      input: JSON.stringify({ directory, resources }),
      windowsHide: true,
      timeout: 15_000,
      stdio: ['pipe', 'pipe', 'pipe']
    }
  )
}

/** Pin before the first userData lookup and single-instance lock. Electron's
 * later display-name changes must not redirect an installed build's state.
 * Stable keeps its historical userData and runtime naming behavior.
 */
export function applyDesktopIdentity(
  app: {
    getPath(name: 'appData'): string
    setPath(name: 'userData', value: string): void
    setName(name: string): void
  },
  identity: Readonly<ProductIdentity> = PRODUCT_IDENTITY,
  env: NodeJS.ProcessEnv = process.env,
  resources?: string
): string | null {
  if (!identity.token && identity.appNamePascal === identity.artifactNamePascal) {
    return null
  }

  const userData: string = env.HERMES_DESKTOP_USER_DATA_DIR
    ? resolveDesktopUserData('', env)
    : path.join(app.getPath('appData'), identity.appNamePascal)

  ensureDesktopOwnedDirectory(userData, env.HERMES_DESKTOP_USER_DATA_DIR ? undefined : resources)
  app.setPath('userData', userData)
  app.setName(identity.displayName)

  return identity.displayName
}

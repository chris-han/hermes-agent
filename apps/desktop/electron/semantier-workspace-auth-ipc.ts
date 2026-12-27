import { ipcMain } from 'electron'

import {
  type PasswordSubject, recommendedPreference, signedWorkspaceScope, type WeixinChoice, type WeixinProvider, type WeixinPurpose
} from './semantier-workspace-auth'
import { assertWorkspaceScope, type WorkspaceScope } from './semantier-workspace-client'
import type { workspace } from './semantier-workspace-ipc'

type Target = ReturnType<typeof workspace>
type Attempt = {
  sender: Electron.WebContents
  origin: string
  controller: AbortController
  busy: boolean
  state?: string
  link?: WorkspaceScope
  choice?: WeixinChoice
}

function requireCurrent(attempt: Attempt) {
  if (attempt.controller.signal.aborted || attempt.sender.isDestroyed()) {
    throw new Error('Semantier Cloud sign-in was cancelled.')
  }
}

function expectedChoice(status: string): WeixinChoice | undefined {
  if (status === 'existing_account_choice_required') {return 'switch_existing'}

  if (status === 'orphan_recovery_choice_required') {return 'create_new_and_rebind'}
}

function checkCredentials(login: string, password: string) {
  if (typeof login !== 'string' || !login.trim() || typeof password !== 'string' || !password) {
    throw new Error('A login and password are required.')
  }
}

async function readLinkScope(target: Target, provider: WeixinProvider, purpose: WeixinPurpose) {
  if (provider === 'weixin' && purpose === 'login') {return undefined}

  const identity = await target.client.identity()

  if (purpose === 'link' && identity.authenticated === false) {return null}

  if (provider === 'weixin_pc' && identity.protected_weixin_pc_qr !== true) {
    throw new Error('Personal Weixin PC is unavailable.')
  }

  if (purpose === 'link') {
    if (provider === 'weixin' && identity.protected_weixin_account_linking !== true) {
      throw new Error('Weixin account linking is unavailable.')
    }

    return signedWorkspaceScope(identity)
  }
}

// Only an in-flight native prompt is correlated here. Identity owns the nonce,
// expiry, session and resolution; never forward cookies or accept a renderer identity.
export function registerWorkspaceAuthentication(
  getWorkspace: typeof workspace,
  changeAccount: (origin: string) => Promise<void>,
  onAccountChanged?: (origin: string, authenticated: boolean) => void
) {
  const active = new WeakMap<Electron.Session, Attempt | 'signing-out'>()

  function currentAttempt(target: Target) {
    const current = active.get(target.owned)

    if (current === 'signing-out') {throw new Error('Semantier Cloud sign-out is still in progress.')}

    return current
  }

  function discard(target: Target, attempt: Attempt) {
    attempt.controller.abort()

    if (active.get(target.owned) === attempt) {active.delete(target.owned)}
  }

  function begin(target: Target, sender: Electron.WebContents) {
    const previous = currentAttempt(target)

    if (previous) {
      if (!previous.sender.isDestroyed() && (previous.busy || previous.sender.id !== sender.id)) {
        throw new Error('A Semantier Cloud sign-in is already in progress.')
      }

      discard(target, previous)
    }

    const attempt: Attempt = { sender, origin: target.origin, controller: new AbortController(), busy: true }
    requireCurrent(attempt)
    active.set(target.owned, attempt)

    return attempt
  }

  function challenge(target: Target, sender: Electron.WebContents, state: string) {
    const attempt = currentAttempt(target)

    if (!attempt?.state || attempt.state !== state || attempt.origin !== target.origin || attempt.sender.id !== sender.id) {
      throw new Error('The Weixin code is no longer current.')
    }

    requireCurrent(attempt)

    return attempt
  }

  async function signedIdentity(target: Target, attempt: Attempt, subject?: PasswordSubject) {
    requireCurrent(attempt)
    const identity = await target.client.identity()
    const scope = signedWorkspaceScope(identity)

    if (subject && (scope.userId !== subject.userId ||
        (subject.workspaceSlug && identity.workspace?.slug !== subject.workspaceSlug))) {
      throw new Error('The Semantier account or workspace changed.')
    }

    if (attempt.link && !attempt.choice) {assertWorkspaceScope(identity, attempt.link)}

    requireCurrent(attempt)
    await target.owned.cookies.flushStore()
    requireCurrent(attempt)
    onAccountChanged?.(target.origin, true)

    return identity
  }

  async function password(event: Electron.IpcMainInvokeEvent, origin: string, login: string, password: string,
    registration?: { confirmation: string; preference: string }) {
    checkCredentials(login, password)

    if (registration && password !== registration.confirmation) {throw new Error('Passwords do not match.')}

    const target = getWorkspace(origin)
    const attempt = begin(target, event.sender)

    try {
      await changeAccount(target.origin)
      requireCurrent(attempt)

      const { signal } = attempt.controller

      const subject = registration
        ? await target.client.passwordRegister(login, password, registration.confirmation, registration.preference, signal)
        : await target.client.passwordLogin(login, password, signal)

      return await signedIdentity(target, attempt, subject)
    } finally {
      discard(target, attempt)
    }
  }

  ipcMain.handle('hermes:workspace:password-login', (event, origin, login, secret) =>
    password(event, origin, login, secret))
  ipcMain.handle('hermes:workspace:password-register', (event, origin, login, secret, confirmation, preference = recommendedPreference) =>
    password(event, origin, login, secret, { confirmation, preference }))
  ipcMain.handle('hermes:workspace:model-preferences', (_event, origin) => getWorkspace(origin).client.modelPreferences())

  ipcMain.handle('hermes:workspace:logout', async (_event, origin: string) => {
    const target = getWorkspace(origin)
    const current = currentAttempt(target)

    if (current) {discard(target, current)}
    // Other windows share this origin's jar. Keep it closed to new sign-ins
    // until the existing account owner has finished clearing local state.
    active.set(target.owned, 'signing-out')

    try {
      await changeAccount(target.origin)

      try {
        await target.client.logout()
      } finally {
        await target.owned.clearStorageData()
        await target.owned.clearCache()
        onAccountChanged?.(target.origin, false)
      }
    } finally {
      active.delete(target.owned)
    }
  })

  ipcMain.handle('hermes:workspace:start-weixin', async (event, origin: string,
    provider: WeixinProvider = 'weixin', purpose: WeixinPurpose = 'login', preference = recommendedPreference) => {
    if ((provider !== 'weixin' && provider !== 'weixin_pc') || (purpose !== 'login' && purpose !== 'link')) {
      throw new Error('Unsupported Weixin QR action')
    }

    const target = getWorkspace(origin)
    const attempt = begin(target, event.sender)

    try {
      const link = await readLinkScope(target, provider, purpose)
      requireCurrent(attempt)

      if (link === null) {return { status: 'sign_in_required', state: '', scanData: '' }}
      attempt.link = link

      if (purpose === 'login') {await changeAccount(target.origin)}
      requireCurrent(attempt)
      const result = await target.client.startWeixin(provider, purpose, preference, attempt.controller.signal)
      requireCurrent(attempt)

      if (result.status === 'linked') {
        if (!attempt.link || !result.authenticated) {throw new Error('Weixin link was not confirmed.')}

        return { status: 'linked', state: '', scanData: '', identity: await signedIdentity(target, attempt) }
      }

      if (result.status === 'wait' && /^[\w-]{32}$/.test(result.state) && (provider === 'weixin_pc' || result.scanData.trim())) {
        attempt.state = result.state
        attempt.busy = false

        return { status: result.status, state: result.state, scanData: result.scanData }
      }

      if (result.status === 'link_required' || result.status === 'sign_in_required') {
        return { status: result.status, state: '', scanData: '' }
      }

      throw new Error('Weixin challenge unavailable.')
    } finally {
      if (attempt.busy) {discard(target, attempt)}
    }
  })

  ipcMain.handle('hermes:workspace:cancel-weixin', (event, origin: string, state: string) => {
    const target = getWorkspace(origin)
    discard(target, challenge(target, event.sender, state))
  })

  ipcMain.handle('hermes:workspace:weixin-status', async (event, origin: string, state: string) => {
    const target = getWorkspace(origin)
    const attempt = challenge(target, event.sender, state)

    if (attempt.busy || attempt.choice) {throw new Error('Weixin status is already being handled.')}
    attempt.busy = true

    try {
      const status = await target.client.weixinStatus(state, attempt.controller.signal)
      requireCurrent(attempt)

      if (status.status === 'confirmed' || status.status === 'linked') {
        if (!status.authenticated || (!attempt.link && status.status === 'linked')) {
          throw new Error('Weixin did not confirm this action.')
        }

        return { status: status.status, identity: await signedIdentity(target, attempt) }
      }

      const choice = expectedChoice(status.status)

      if (choice) {
        if (status.resolution !== state) {throw new Error('Weixin returned a different choice.')}
        attempt.choice = choice
        attempt.busy = false

        return { status: status.status, resolution: state }
      }

      if (['wait', 'scanned', 'scaned', 'scaned_but_redirect', 'retry_later'].includes(status.status)) {
        attempt.busy = false

        return { status: status.status, qrImage: status.qrImage }
      }

      return { status: status.status }
    } finally {
      if (attempt.busy) {discard(target, attempt)}
    }
  })

  ipcMain.handle('hermes:workspace:resolve-weixin', async (event, origin: string, resolution: string, action: WeixinChoice) => {
    const target = getWorkspace(origin)
    const attempt = challenge(target, event.sender, resolution)

    if (attempt.busy || !attempt.choice || action !== attempt.choice) {throw new Error('Unexpected Weixin account choice.')}
    attempt.busy = true

    try {
      if (attempt.link) {
        // An explicit switch can change accounts, but only the original
        // signed owner may confirm that choice.
        const current = await target.client.identity()
        signedWorkspaceScope(current)
        assertWorkspaceScope(current, attempt.link)
        requireCurrent(attempt)
        await changeAccount(target.origin)
      }

      requireCurrent(attempt)
      const result = await target.client.resolveWeixin(resolution, action, attempt.controller.signal)

      if (result.status !== 'confirmed' || !result.authenticated) {throw new Error('Weixin account choice was not confirmed.')}

      return await signedIdentity(target, attempt)
    } finally {
      discard(target, attempt)
    }
  })
}

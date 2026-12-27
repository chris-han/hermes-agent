// @vitest-environment jsdom
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { createSemantierWorkspaceClient } from '../../../../electron/semantier-workspace-client'
import type { DesktopWorkspaceApi } from '../../../../electron/semantier-workspace-ipc'

import { CloudAccountDialog } from './cloud-account-dialog'

Element.prototype.scrollIntoView ??= () => undefined
Element.prototype.hasPointerCapture ??= () => false

const language = vi.hoisted(() => ({ locale: 'en' }))
afterEach(() => {language.locale = 'en'})

vi.mock('@/i18n', () => ({ useI18n: () => ({ locale: language.locale, t: { common: { close: 'Close' } } }) }))

it('uses the PC provider on Desktop and displays the native QR before Cloud confirmation', async () => {
  const image = 'data:image/png;base64,iVBORw0KGgo='
  const start = vi.fn(async () => ({ state: 'pc-state', scanData: '', status: 'wait' }))

  const status = vi.fn()
    .mockResolvedValueOnce({ status: 'wait', qrImage: image })
    .mockResolvedValueOnce({ status: 'confirmed', identity: signed })

  const api = {
    identity: async () => ({ authenticated: false, protected_weixin_pc_qr: true }),
    startWeixin: start,
    weixinStatus: status,
  } as unknown as DesktopWorkspaceApi

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api} onClose={onClose} />)

  expect(await screen.findByRole('button', { name: 'Weixin iLink' })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Personal Weixin PC' }))
  expect(start).toHaveBeenCalledWith(expect.any(String), 'weixin_pc', 'login')
  const qr = await screen.findByRole('img', { name: 'Weixin QR code' }, { timeout: 3500 })
  expect(qr.getAttribute('src')).toBe(image)
  await waitFor(() => expect(onClose).toHaveBeenCalledOnce(), { timeout: 3500 })
})

it('asks the owner to sign in again when Identity rejects the current link session', async () => {
  const transport = vi.fn(async () => new Response(null, { status: 401 }))
  const client = createSemantierWorkspaceClient('https://cloud.semantier.cn', transport)

  const api = {
    startWeixin: (_origin, provider, purpose) => client.startWeixin(provider, purpose),
  } satisfies Pick<DesktopWorkspaceApi, 'startWeixin'>

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} linkProvider="weixin_pc" onClose={onClose} />)

  fireEvent.click(screen.getByRole('button', { name: 'Personal Weixin PC' }))

  expect(await screen.findByText('Sign in to Semantier Cloud again, then retry this connection.')).toBeTruthy()
  expect(screen.queryByRole('img', { name: 'Weixin QR code' })).toBeNull()
  expect(transport).toHaveBeenCalledOnce()
  expect(onClose).not.toHaveBeenCalled()
})

it('keeps the same PC QR challenge through a transient status failure', async () => {
  const image = 'data:image/png;base64,iVBORw0KGgo='

  const transport = vi.fn()
    .mockResolvedValueOnce(Response.json({ state: 'pc-state', status: 'wait' }))
    .mockResolvedValueOnce(Response.json({ status: 'wait', qr_image: image }))
    .mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockResolvedValueOnce(Response.json({ status: 'confirmed', authenticated: true }))
    .mockResolvedValueOnce(Response.json(signed))

  const client = createSemantierWorkspaceClient('https://cloud.semantier.cn', transport)

  const api = {
    startWeixin: (_origin, provider, purpose) => client.startWeixin(provider, purpose),
    weixinStatus: async (_origin, state) => {
      const result = await client.weixinStatus(state)

      return result.authenticated ? { ...result, identity: await client.identity() } : result
    },
  } satisfies Pick<DesktopWorkspaceApi, 'startWeixin' | 'weixinStatus'>

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} linkProvider="weixin_pc" onClose={onClose} />)
  fireEvent.click(screen.getByRole('button', { name: 'Personal Weixin PC' }))

  await screen.findByRole('img', { name: 'Weixin QR code' }, { timeout: 3000 })
  await waitFor(() => expect(transport).toHaveBeenCalledTimes(3), { timeout: 2000 })
  expect(screen.getByRole('img', { name: 'Weixin QR code' }).getAttribute('src')).toBe(image)
  await waitFor(() => expect(onClose).toHaveBeenCalledOnce(), { timeout: 4500 })
  const urls = transport.mock.calls.map(([url]) => new URL(url))
  expect(urls.map(url => url.pathname)).toEqual([
    '/auth/weixin/login/start',
    '/auth/weixin/login/status',
    '/auth/weixin/login/status',
    '/auth/weixin/login/status',
    '/auth/context'
  ])
  expect(urls.slice(1, 4).map(url => url.searchParams.get('state'))).toEqual(['pc-state', 'pc-state', 'pc-state'])
})

const signed = {
  authenticated: true, user: { user_id: 'user', workspace_id: 'ws' }, workspace: { id: 'ws' }, organization_id: 'org'
}

it('offers native signup and ordinary QR without PC, sends the confirmation and selected preference to the selected origin', async () => {
  const origin = 'https://regional.example.invalid'

  const api = {
    identity: vi.fn().mockResolvedValue({ authenticated: false, password_login_enabled: true }),
    modelPreferences: vi.fn().mockResolvedValue([{ id: 'preference-a', label: 'Synthetic model' }]),
    passwordRegister: vi.fn().mockResolvedValue(signed),
    startWeixin: vi.fn()
  }

  const onClose = vi.fn()
  const onSignedIn = vi.fn()
  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={onClose} onSignedIn={onSignedIn} origin={origin} />)
  fireEvent.click(screen.getByRole('button', { name: 'Create an account' }))
  const dialog = screen.getByRole('dialog', { name: 'Create a Semantier Cloud account' })
  const confirmation = await screen.findByLabelText('Confirm password')
  expect(confirmation.closest('.overflow-y-auto')).toBeTruthy()
  expect(dialog.classList.contains('max-h-[85vh]')).toBe(true)
  expect(screen.queryByRole('button', { name: 'Personal Weixin PC' })).toBeNull()
  expect(screen.getByRole('button', { name: 'Sign up with Weixin' })).toBeTruthy()
  expect(api.startWeixin).not.toHaveBeenCalled()
  fireEvent.change(await screen.findByLabelText('Login'), { target: { value: 'user' } })
  fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'example' } })
  fireEvent.change(confirmation, { target: { value: 'wrong' } })
  fireEvent.click(screen.getByRole('button', { name: 'Create account with password' }))
  expect(screen.getByRole('alert').textContent).toContain('Passwords do not match')
  expect(api.passwordRegister).not.toHaveBeenCalled()
  fireEvent.change(confirmation, { target: { value: 'example' } })
  fireEvent.keyDown(screen.getByRole('combobox', { name: 'Preferred model' }), { key: 'Enter' })
  fireEvent.click(await screen.findByRole('option', { name: 'Synthetic model' }))
  fireEvent.click(screen.getByRole('button', { name: 'Create account with password' }))
  await waitFor(() => expect(onSignedIn).toHaveBeenCalledWith(signed))
  expect(api.passwordRegister).toHaveBeenCalledWith(origin, 'user', 'example', 'example', 'preference-a')
  expect(api.passwordRegister).toHaveBeenCalledOnce()
})

it('does not dismiss on a raw confirmed status without signed scope', async () => {
  const api = {
    identity: vi.fn().mockResolvedValue({ authenticated: false, protected_weixin_pc_qr: true }),
    startWeixin: vi.fn().mockResolvedValue({ state: 'challenge', status: 'wait', scanData: '' }),
    weixinStatus: vi.fn().mockResolvedValue({ status: 'confirmed', authenticated: true }),
    cancelWeixin: vi.fn().mockResolvedValue(undefined)
  }

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={onClose} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Personal Weixin PC' }))
  await screen.findByRole('alert', {}, { timeout: 2600 })
  expect(api.weixinStatus).toHaveBeenCalledOnce()
  expect(onClose).not.toHaveBeenCalled()
})

it('offers explicit refresh after a failed ordinary QR and never starts PC implicitly', async () => {
  const api = {
    identity: vi.fn().mockResolvedValue({ authenticated: false }),
    startWeixin: vi.fn().mockRejectedValue(new Error('synthetic-private-error'))
  }

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={onClose} />)
  fireEvent.click(screen.getByRole('button', { name: 'Sign in with Weixin' }))
  const alert = await screen.findByRole('alert')
  expect(alert.textContent).not.toContain('synthetic-private-error')
  expect(api.startWeixin).toHaveBeenCalledOnce()
  await act(async () => {fireEvent.click(screen.getByRole('button', { name: 'Refresh Weixin code' }))})
  expect(api.startWeixin.mock.calls.map(([, provider]) => provider)).toEqual(['weixin', 'weixin'])
  expect(onClose).not.toHaveBeenCalled()
})

it('renders the actual ordinary signup QR payload with no optional PC or linking capability and stops at expiry', async () => {
  const api = {
    identity: vi.fn().mockResolvedValue({ authenticated: false, protected_weixin_account_linking: false, protected_weixin_pc_qr: false }),
    modelPreferences: vi.fn().mockResolvedValue([]),
    startWeixin: vi.fn().mockResolvedValue({ status: 'wait', state: 'signup-state', scanData: 'https://qr.example.invalid/synthetic' }),
    weixinStatus: vi.fn().mockResolvedValue({ status: 'expired' }),
    cancelWeixin: vi.fn().mockResolvedValue(undefined)
  }

  const onClose = vi.fn()
  const origin = 'https://selected.example.invalid'
  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={onClose} origin={origin} />)
  fireEvent.click(screen.getByRole('button', { name: 'Create an account' }))
  fireEvent.click(screen.getByRole('button', { name: 'Sign up with Weixin' }))
  const image = await screen.findByRole('img', { name: 'Weixin QR code' })
  expect(decodeURIComponent(image.getAttribute('src')!)).toMatch(/^data:image\/svg\+xml;charset=utf-8,<svg .*<path /)
  expect(api.startWeixin).toHaveBeenCalledWith(origin, 'weixin', 'login', 'platform_recommended')
  const alert = await screen.findByRole('alert', {}, { timeout: 2500 })
  expect(alert.textContent).toContain('expired')
  expect(api.weixinStatus).toHaveBeenCalledWith(origin, 'signup-state')
  expect(api.weixinStatus).toHaveBeenCalledOnce()
  expect(screen.queryByRole('img')).toBeNull()
  expect(screen.getByRole('button', { name: 'Refresh Weixin code' })).toBeTruthy()
  expect(onClose).not.toHaveBeenCalled()
})

it('ignores a late status after switching methods and keeps the last password error out of the new form', async () => {
  let complete!: (result: unknown) => void
  const pending = new Promise<unknown>(resolve => { complete = resolve })

  const api = {
    identity: vi.fn().mockResolvedValue({ authenticated: false, password_login_enabled: true }),
    passwordLogin: vi.fn().mockResolvedValue({ authenticated: false }),
    startWeixin: vi.fn().mockResolvedValue({ status: 'wait', state: 'test-state', scanData: 'synthetic' }),
    weixinStatus: vi.fn().mockReturnValue(pending),
    cancelWeixin: vi.fn().mockResolvedValue(undefined)
  }

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={onClose} />)
  fireEvent.change(await screen.findByLabelText('Login'), { target: { value: 'test-user' } })
  fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'example' } })
  fireEvent.click(screen.getByRole('button', { name: 'Sign in with password' }))
  expect((await screen.findByRole('alert')).textContent).toContain('not confirmed')
  fireEvent.click(screen.getByRole('button', { name: 'Sign in with Weixin' }))
  await waitFor(() => expect(api.weixinStatus).toHaveBeenCalledOnce(), { timeout: 2600 })
  fireEvent.click(screen.getByRole('button', { name: 'Choose another method' }))
  await act(async () => { complete({ status: 'confirmed', identity: signed }) })
  expect(api.cancelWeixin).toHaveBeenCalledWith('https://cloud.semantier.cn', 'test-state')
  expect(onClose).not.toHaveBeenCalled()
  expect(screen.queryByRole('alert')).toBeNull()
  expect(globalThis.document.activeElement).toBe(screen.getByLabelText('Login'))
})

it('keeps Tab and Shift+Tab inside the account dialog, including after changing mode', async () => {
  const api = { identity: vi.fn().mockResolvedValue({ authenticated: false, password_login_enabled: true }), modelPreferences: vi.fn().mockResolvedValue([]) }
  const close = vi.fn()
  render(<><button>Background</button><CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={close} /></>)
  await waitFor(() => expect(globalThis.document.activeElement).toBe(screen.getByLabelText('Login')))
  fireEvent.keyDown(screen.getByLabelText('Login'), { key: 'Tab', shiftKey: true })
  const dismiss = screen.getByRole('button', { name: 'Close' })
  expect(globalThis.document.activeElement).toBe(dismiss)
  fireEvent.keyDown(dismiss, { key: 'Tab' })
  expect(globalThis.document.activeElement).toBe(screen.getByLabelText('Login'))
  const register = screen.getByRole('button', { name: 'Create an account' })
  register.focus()
  fireEvent.click(register)
  await waitFor(() => expect(globalThis.document.activeElement).toBe(screen.getByLabelText('Login')))
  fireEvent.keyDown(screen.getByLabelText('Login'), { key: 'Escape' })
  expect(close).toHaveBeenCalledOnce()
})

it.each([
  ['zh', '注册新账号', '确认密码', '微信扫码注册', '平台推荐'],
  ['zh-hant', '註冊新帳戶', '確認密碼', '微信掃碼註冊', '平台推薦']
])('offers a native keyboard-accessible signup with the public fallback preference in %s', async (locale, action, confirm, qr, preference) => {
  language.locale = locale

  const api = {
    identity: vi.fn().mockResolvedValue({ authenticated: false, password_login_enabled: true }),
    modelPreferences: vi.fn().mockRejectedValue(new Error('synthetic-private-detail')),
    startWeixin: vi.fn()
  }

  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={vi.fn()} />)
  await act(async () => {fireEvent.click(screen.getByRole('button', { name: action }))})
  expect(screen.getByLabelText(confirm).getAttribute('type')).toBe('password')
  expect(screen.getByRole('button', { name: qr })).toBeTruthy()
  expect(screen.getByRole('combobox').textContent).toContain(preference)
  expect(screen.getByRole('dialog').textContent).not.toContain('synthetic-private-detail')
  expect(api.startWeixin).not.toHaveBeenCalled()
})

it('removes an unreadable QR, cancels its poll and offers deliberate refresh', async () => {
  const api = {
    identity: vi.fn().mockResolvedValue({ authenticated: false, protected_weixin_pc_qr: true }),
    startWeixin: vi.fn().mockResolvedValue({ state: 'pc-state', status: 'wait' }),
    weixinStatus: vi.fn().mockResolvedValue({ status: 'wait', qrImage: 'data:image/png;base64,broken' }),
    cancelWeixin: vi.fn().mockResolvedValue(undefined)
  }

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={onClose} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Personal Weixin PC' }))
  fireEvent.error(await screen.findByRole('img', { name: 'Weixin QR code' }, { timeout: 2700 }))
  expect(screen.queryByRole('img')).toBeNull()
  expect(screen.getByRole('alert')).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Refresh Weixin code' })).toBeTruthy()
  expect(api.cancelWeixin).toHaveBeenCalledWith('https://cloud.semantier.cn', 'pc-state')
  expect(api.startWeixin).toHaveBeenCalledOnce()
  expect(onClose).not.toHaveBeenCalled()
})

it('hides password entry when disabled while keeping ordinary QR login and signup separate', async () => {
  const api = {
    identity: vi.fn().mockResolvedValue({ authenticated: false, password_login_enabled: false, protected_weixin_pc_qr: false }),
    modelPreferences: vi.fn().mockResolvedValue([]),
    passwordLogin: vi.fn(),
    passwordRegister: vi.fn(),
    startWeixin: vi.fn()
  }

  await act(async () => { render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={vi.fn()} />) })
  expect(screen.queryByLabelText('Password')).toBeNull()
  expect(screen.getByRole('button', { name: 'Sign in with Weixin' })).toBeTruthy()
  await act(async () => {fireEvent.click(screen.getByRole('button', { name: 'Create an account' }))})
  expect(screen.queryByLabelText('Confirm password')).toBeNull()
  expect(screen.getByRole('button', { name: 'Sign up with Weixin' })).toBeTruthy()
  expect(screen.getByRole('combobox', { name: 'Preferred model' })).toBeTruthy()
  expect(api.passwordLogin).not.toHaveBeenCalled()
  expect(api.passwordRegister).not.toHaveBeenCalled()
  expect(api.startWeixin).not.toHaveBeenCalled()
})

it('associates the current Identity signup rules with the fields before submission', async () => {
  const api = {
    identity: vi.fn().mockResolvedValue({ authenticated: false, password_login_enabled: true }),
    modelPreferences: vi.fn().mockResolvedValue([])
  }

  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={vi.fn()} />)
  await act(async () => {fireEvent.click(screen.getByRole('button', { name: 'Create an account' }))})
  const login = screen.getByRole('textbox', { name: 'Login', description: /3–32/ })
  const password = await screen.findByLabelText('Password')
  expect(login.getAttribute('autocomplete')).toBe('username')
  expect(password.getAttribute('autocomplete')).toBe('new-password')
  const hint = password.ownerDocument.getElementById(password.getAttribute('aria-describedby') ?? '')
  expect(hint?.textContent).toContain('8–256')
  expect(screen.getByLabelText('Confirm password').getAttribute('autocomplete')).toBe('new-password')
})

it('waits for the Cloud password capability while keeping ordinary Weixin available', async () => {
  let enable!: () => void
  const pending = new Promise<void>(resolve => { enable = resolve })

  const api = {
    identity: async () => {
      await pending

      return { authenticated: false, password_login_enabled: true }
    },
    startWeixin: vi.fn()
  }

  render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={vi.fn()} />)
  expect(screen.queryByLabelText('Password')).toBeNull()
  expect(screen.getByRole('button', { name: 'Sign in with Weixin' })).toBeTruthy()
  await act(async () => { enable() })
  expect(screen.getByLabelText('Password')).toBeTruthy()
  expect(api.startWeixin).not.toHaveBeenCalled()
})

it.each(['absent', 'denied'])('withholds the password form when method discovery is %s', async reason => {
  const api = {
    identity: reason === 'absent' ? vi.fn().mockResolvedValue({ authenticated: false }) : vi.fn().mockRejectedValue(new Error('denied')),
    modelPreferences: vi.fn().mockResolvedValue([]),
    startWeixin: vi.fn()
  }

  await act(async () => {render(<CloudAccountDialog api={api as unknown as DesktopWorkspaceApi} onClose={vi.fn()} />)})
  expect(screen.queryByLabelText('Password')).toBeNull()
  expect(screen.getByRole('status').textContent).toContain('Could not check password availability')
  await act(async () => {fireEvent.click(screen.getByRole('button', { name: 'Create an account' }))})
  expect(screen.queryByLabelText('Confirm password')).toBeNull()
  expect(screen.getByRole('button', { name: 'Sign up with Weixin' })).toBeTruthy()
  expect(api.startWeixin).not.toHaveBeenCalled()
})

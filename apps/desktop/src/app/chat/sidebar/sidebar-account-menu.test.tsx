import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type { HermesConfigRecord } from '@/hermes'
import { I18nProvider, localeMeta } from '@/i18n'
import { withConfigDisplayLanguage } from '@/i18n/context'
import { AsimovIconContext } from '@/lib/icons'

import { SidebarAccountMenu } from './sidebar-account-menu'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

function RouteReadout() {
  const { pathname, search } = useLocation()

  return <output>{pathname}{search}</output>
}

it.each([false, true])('shows primary Billing only for a signed Cloud account (%s)', async authenticated => {
  vi.stubGlobal('hermesDesktop', {
    workspace: {
      identity: async () => authenticated
        ? { authenticated, user: { name: 'Test account' } }
        : { authenticated }
    }
  })
  render(
    <MemoryRouter>
      <SidebarAccountMenu collapsed settingsItems={[{ id: 'billing', label: 'Billing', to: '/settings?tab=billing' }]} statusbar />
      <RouteReadout />
    </MemoryRouter>
  )

  const trigger = await screen.findByRole('button', { name: authenticated ? 'User account: Test account' : 'Account menu' })
  expect(trigger.getAttribute('data-authenticated')).toBe(authenticated ? 'true' : null)
  fireEvent.pointerMove(trigger, { pointerType: 'mouse' })
  expect((await screen.findByRole('tooltip')).textContent).toBe(authenticated ? 'Test account' : 'Sign in')
  fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
  const menu = await screen.findByRole('menu')
  const billing = within(menu).queryByRole('menuitem', { name: 'Billing' })

  if (authenticated) {
    expect(billing).toBeTruthy()
    fireEvent.click(billing!)
    expect(await screen.findByText('/settings?tab=billing')).toBeTruthy()
  } else {
    expect(billing).toBeNull()
  }
})

it('renders the signed-out footer account control with the canonical Phosphor Thin icon', async () => {
  vi.stubGlobal('hermesDesktop', { workspace: { identity: async () => ({ authenticated: false }) } })
  render(
    <AsimovIconContext.Provider value>
      <MemoryRouter>
        <SidebarAccountMenu collapsed statusbar />
      </MemoryRouter>
    </AsimovIconContext.Provider>
  )

  const trigger = await screen.findByRole('button', { name: 'Account menu' })
  const icon = trigger.querySelector('svg')
  const path = icon?.querySelector('path')
  expect(trigger.getAttribute('data-footer-action')).toBe('true')
  expect(trigger.querySelector('[data-slot="footer-account-face"]')).toBeTruthy()
  expect(trigger.textContent).toBe('Account')
  expect(icon?.getAttribute('viewBox')).toBe('0 0 256 256')
  expect(icon?.getAttribute('class')).toContain('size-3.5')
  expect(icon?.getAttribute('fill')).toBe('currentColor')
  expect(path?.getAttribute('d')).toMatch(/^M128,28A100,100/)
  trigger.focus()
  expect(globalThis.document.activeElement).toBe(trigger)
  fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
  expect(await screen.findByRole('menu')).toBeTruthy()
})

it('offers language directly from Account and updates the existing application locale', async () => {
  vi.stubGlobal('hermesDesktop', { workspace: { identity: async () => ({ authenticated: false }) } })
  const initial: HermesConfigRecord = { display: { language: 'en' }, unrelated: 'preserved' }
  let persisted = initial

  const client = {
    getConfig: vi.fn(async () => persisted),
    saveConfig: vi.fn(async (config: HermesConfigRecord) => { persisted = config;

 return { ok: true } }),
  }

  const app = () => <I18nProvider configClient={client} initialLocale="en">
    <MemoryRouter><SidebarAccountMenu collapsed statusbar /><RouteReadout /></MemoryRouter>
  </I18nProvider>

  const mounted = render(app())
  await waitFor(() => expect(client.getConfig).toHaveBeenCalled())
  const trigger = await screen.findByRole('button', { name: 'Account menu' })
  fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
  const direct = await screen.findByRole('menuitem', { name: /Language.*English/ })
  act(() => direct.focus())
  fireEvent.keyDown(direct, { key: 'ArrowRight' })
  const english = await screen.findByRole('menuitemradio', { name: 'English' })
  expect(english.getAttribute('aria-checked')).toBe('true')
  fireEvent.click(await screen.findByRole('menuitemradio', { name: localeMeta('zh').endonym }))
  expect(await screen.findByRole('button', { name: '账号菜单' })).toBeTruthy()
  await waitFor(() => expect(client.saveConfig).toHaveBeenCalledTimes(1))
  expect(persisted).toEqual(withConfigDisplayLanguage(initial, 'zh', 'en'))
  expect(screen.getByText('/')).toBeTruthy()
  mounted.unmount()
  render(app())
  expect(await screen.findByRole('button', { name: '账号菜单' })).toBeTruthy()
  expect(client.saveConfig).toHaveBeenCalledTimes(1)
})

it.each([true, false])('opens the same native Cloud dialog and restores focus on cancel, status bar %s', async statusbar => {
  const workspace = { identity: vi.fn().mockResolvedValue({ authenticated: false, password_login_enabled: true }), openWorkspace: vi.fn(), startWeixin: vi.fn() }
  vi.stubGlobal('hermesDesktop', { workspace })
  render(<MemoryRouter><SidebarAccountMenu collapsed statusbar={statusbar} /><RouteReadout /></MemoryRouter>)
  const trigger = await screen.findByRole('button', { name: statusbar ? 'Account menu' : 'Login' })
  fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })

  if (statusbar) {
    const account = await screen.findByRole('menuitem', { name: 'User account' })
    act(() => account.focus())
    fireEvent.keyDown(account, { key: 'ArrowRight' })
  }

  fireEvent.click(await screen.findByRole('menuitem', { name: 'Sign in' }))
  const dialog = await screen.findByRole('dialog', { name: 'Sign in to Semantier Cloud' })
  const login = await within(dialog).findByLabelText('Login')
  await waitFor(() => expect(globalThis.document.activeElement === login).toBe(true))
  expect(within(dialog).getByRole('button', { name: 'Create an account' })).toBeTruthy()
  fireEvent.keyDown(login, { key: 'Escape' })
  await waitFor(() => expect(globalThis.document.activeElement === trigger).toBe(true))
  expect(screen.queryByRole('dialog')).toBeNull()
  expect(workspace.startWeixin).not.toHaveBeenCalled()
  expect(workspace.openWorkspace).not.toHaveBeenCalled()
  expect(screen.getByText('/')).toBeTruthy()
})

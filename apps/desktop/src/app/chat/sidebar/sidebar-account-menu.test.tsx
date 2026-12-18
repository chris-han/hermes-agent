import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { AsimovIconContext } from '@/lib/icons'

import { SidebarAccountMenu } from './sidebar-account-menu'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

function RouteReadout() {
  const { pathname, search } = useLocation()

  return (
    <output>
      {pathname}
      {search}
    </output>
  )
}

it.each([false, true])('shows primary Billing only for a signed Cloud account (%s)', async authenticated => {
  vi.stubGlobal('hermesDesktop', {
    workspace: {
      identity: async () => (authenticated ? { authenticated, user: { name: 'Test account' } } : { authenticated })
    }
  })
  render(
    <MemoryRouter>
      <SidebarAccountMenu
        collapsed
        settingsItems={[{ id: 'billing', label: 'Billing', to: '/settings?tab=billing' }]}
        statusbar
      />
      <RouteReadout />
    </MemoryRouter>
  )

  const trigger = await screen.findByRole('button', {
    name: authenticated ? 'User account: Test account' : 'Account menu'
  })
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

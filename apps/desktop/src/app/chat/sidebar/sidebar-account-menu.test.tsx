import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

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
      <SidebarAccountMenu collapsed statusbar settingsItems={[{ id: 'billing', label: 'Billing', to: '/settings?tab=billing' }]} />
      <RouteReadout />
    </MemoryRouter>
  )

  const trigger = await screen.findByRole('button', { name: authenticated ? 'User account: Test account' : 'Account menu' })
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

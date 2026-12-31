import { fireEvent, render, screen } from '@testing-library/react'
import { useEffect } from 'react'
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router'
import { expect, it, vi } from 'vitest'

import { PaneLayout } from '@/app/contrib/pane-layout'

import { LiveSettingsContext } from './live-settings-context'
import { LiveSettingsEnd } from './live-settings-end'
import { liveSettingsPath, useLiveSettingsNavigation } from './live-settings-navigation'

vi.mock('@/components/pane-shell/tree/renderer', () => ({
  LayoutTreeRoot: ({ globalHeader }: { globalHeader: boolean }) => <span data-testid="tree">{String(globalHeader)}</span>
}))

it('uses the stable Live subpage without a consumed focus parameter replacing the active call route', () => {
  const destination = new URL(liveSettingsPath, 'https://localhost')
  expect([...destination.searchParams]).toEqual([['tab', 'config:voice'], ['page', 'live']])
})

function fixture(session = 'demo', asimov = true) {
  const owner = new AbortController()
  const offer = { id: crypto.randomUUID(), scope: { epoch: crypto.randomUUID(), profile: 'home', session }, signal: owner.signal }
  const end = vi.fn()
  const closed = vi.fn()

  function Chat() {
    const location = useLocation()
    useEffect(() => () => { closed() }, [])

    return <span>{location.pathname}</span>
  }

  function Shell() {
    const location = useLocation()
    const navigate = useNavigate()
    const live = useLiveSettingsNavigation()

    return <>
      <button onClick={() => live.open(offer, end)}>Show</button>
      <button onClick={() => void navigate(liveSettingsPath)}>Manual</button>
      <button onClick={() => void navigate(-1)}>Back</button>
      <button onClick={() => void navigate(1)}>Forward</button>
      <button onClick={() => live.release(end)}>Release</button>
      <LiveSettingsContext.Provider value={live}>
        <PaneLayout asimov={asimov} globalHeader={asimov && location.pathname !== '/settings'}>
          <Routes location={live.active?.chat ?? location}>
            <Route element={<Chat />} path=":sessionId" />
            <Route element={null} path="settings" />
          </Routes>
        </PaneLayout>
        {location.pathname === '/settings' && <LiveSettingsEnd loading />}
        {live.surface && <output>{live.surface.id === offer.id && live.surface.key === location.key &&
          live.surface.slot.isConnected ? 'Current call status' : 'Stale status'}</output>}
      </LiveSettingsContext.Provider>
      {location.pathname === '/settings' && <div>Live settings</div>}
    </>
  }

  const ui = render(<MemoryRouter initialEntries={['/demo']}><Shell /></MemoryRouter>)

  return { ui, owner, end, closed, click: (label: string) => fireEvent.click(screen.getByRole('button', { name: label })) }
}

it.each([true, false])('retains the covered layout without exposing controls during Live (Asimov %s)', asimov => {
  const { ui, owner, click } = fixture('demo', asimov)
  const tree = screen.getByTestId('tree')
  const pane = tree.closest<HTMLElement>('[data-contrib-shell]')!
  expect(pane.hasAttribute('inert')).toBe(false)
  click('Show')
  expect(screen.getByTestId('tree')).toBe(tree)
  expect(tree.textContent).toBe(String(asimov))
  expect(pane.hasAttribute('inert')).toBe(true)
  expect(pane.hasAttribute('data-asimov-header')).toBe(asimov)
  expect(screen.getByRole('status')).toBeTruthy()
  expect(ui.container.querySelector('[data-live-call-controls]')).toBeTruthy()
  click('Release')
  expect(tree.textContent).toBe('false')
  expect(pane.hasAttribute('inert')).toBe(false)
  expect(pane.hasAttribute('data-asimov-header')).toBe(false)
  expect(screen.queryByRole('status')).toBeNull()
  owner.abort()
  ui.unmount()
})

it('keeps the current owner mounted during only its own guided overlay, exposing the original End', () => {
  const { ui, owner, end, closed, click } = fixture()
  click('Show')
  expect(screen.getByText('Live settings')).toBeTruthy()
  expect(screen.getByText('/demo')).toBeTruthy()
  expect(closed).not.toHaveBeenCalled()
  owner.abort()
  fireEvent.click(ui.container.querySelector('[data-live-call-controls]')!)
  expect(end).toHaveBeenCalledOnce()
  click('Release')
  expect(ui.container.querySelector('[data-live-call-controls]')).toBeNull()
  expect(closed).toHaveBeenCalledOnce()
  ui.unmount()
})

it('offers a visible recovery slot only on the covered route of the originating request', () => {
  const { click } = fixture()
  click('Show')
  expect(screen.getByText('Current call status')).toBeTruthy()
  click('Back')
  expect(screen.queryByText('Current call status')).toBeNull()
  click('Forward')
  expect(screen.queryByText('Current call status')).toBeNull()
  expect(screen.queryByText('Stale status')).toBeNull()
})

it('does not reactivate a demonstration when navigating forward through history', () => {
  const { ui, owner, closed, click } = fixture()
  click('Show')
  click('Back')
  expect(screen.queryByText('Live settings')).toBeNull()
  expect(closed).not.toHaveBeenCalled()
  click('Forward')
  expect(screen.getByText('Live settings')).toBeTruthy()
  expect(ui.container.querySelector('[data-live-call-controls]')).toBeNull()
  expect(closed).toHaveBeenCalledOnce()
  owner.abort()
  ui.unmount()
})

it('leaves ordinary Settings navigation unchanged without a presentation', () => {
  const { ui, owner, closed, click } = fixture()
  click('Manual')
  expect(ui.container.querySelector('[data-live-call-controls]')).toBeNull()
  expect(closed).toHaveBeenCalledOnce()
  owner.abort()
  ui.unmount()
})

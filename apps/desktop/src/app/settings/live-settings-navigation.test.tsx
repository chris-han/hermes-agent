import { fireEvent, render, screen } from '@testing-library/react'
import { useEffect } from 'react'
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router'
import { expect, it, vi } from 'vitest'

import { liveGuideCandidate } from '@/lib/native-live-guide'

import { liveSettingsPath, useLiveSettingsNavigation } from './live-settings-navigation'

function fixture(session = 'demo') {
  const owner = liveGuideCandidate({ target: 'voice.live', speechEpoch: 'b'.repeat(32) },
    { epoch: crypto.randomUUID(), profile: 'home', session }, 81, 2)!

  const offer = owner.heard(330, owner.revoke)!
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
      <Routes location={live.active?.chat ?? location}>
        <Route element={<Chat />} path=":sessionId" />
        <Route element={null} path="settings" />
      </Routes>
      {location.pathname === '/settings' && <div>Live settings</div>}
      {live.active && <button onClick={live.active.end}>End</button>}
    </>
  }

  const ui = render(<MemoryRouter initialEntries={['/demo']}><Shell /></MemoryRouter>)

  return { ui, owner, end, closed, click: (label: string) => fireEvent.click(screen.getByRole('button', { name: label })) }
}

it('keeps the current owner mounted during only its own guided overlay, exposing the original End', () => {
  const { ui, owner, end, closed, click } = fixture()
  click('Show')
  expect(screen.getByText('Live settings')).toBeTruthy()
  expect(screen.getByText('/demo')).toBeTruthy()
  expect(closed).not.toHaveBeenCalled()
  owner.revoke()
  click('End')
  expect(end).toHaveBeenCalledOnce()
  click('Release')
  expect(screen.queryByText('End')).toBeNull()
  expect(closed).toHaveBeenCalledOnce()
  ui.unmount()
})

it('does not reactivate a demonstration when navigating forward through history', () => {
  const { ui, owner, closed, click } = fixture()
  click('Show')
  click('Back')
  expect(screen.queryByText('Live settings')).toBeNull()
  expect(closed).not.toHaveBeenCalled()
  click('Forward')
  expect(screen.getByText('Live settings')).toBeTruthy()
  expect(screen.queryByText('End')).toBeNull()
  expect(closed).toHaveBeenCalledOnce()
  owner.revoke()
  ui.unmount()
})

it('leaves ordinary Settings navigation unchanged without a presentation', () => {
  const { ui, owner, closed, click } = fixture()
  click('Manual')
  expect(closed).toHaveBeenCalledOnce()
  expect(screen.queryByText('End')).toBeNull()
  owner.revoke()
  ui.unmount()
})

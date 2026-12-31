// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { observeControl } from '@/contrib/semantic-controls'
import type { HeardReply } from '@/lib/local-voice-live'
import type { StepHost } from '@/lib/presentation-step'

import { ControlHelp } from './control-help'

vi.mock('@/i18n', () => ({ useI18n: () => ({ locale: 'en' }) }))
vi.mock('@/api/client', () => ({ getApiRequestConnection: () => 'same' }))
vi.mock('@/app/routes', () => ({ routeSessionId: () => 'chat' }))
vi.mock('@/store/gateway', () => ({ activeGatewayProfileKey: () => 'profile' }))
vi.mock('@/store/session', () => ({ $activeSessionId: { get: () => 'chat' }, $messages: {} }))
vi.mock('@nanostores/react', () => ({ useStore: () => [] }))
vi.mock('@/lib/tour/tour-active', () => ({ $tourActive: { get: () => false } }))
vi.mock('@/lib/chat-messages', () => ({ partsText: () => '' }))
vi.mock('@/contrib/semantic-controls', () => ({ observeControl: vi.fn() }))

// Emit the real presenter dispositions without simulating a trusted gesture.
vi.mock('./control-guidance', () => ({
  ControlGuidance: ({ host }: { host?: StepHost }) => host
    ? <>{(['CANCELLED_BEFORE_DISPATCH', 'EFFECT_UNKNOWN'] as const).map(event => (
        <button key={event} onClick={() => host.report({
          event, id: host.id, seq: 2, actor: 'tutor', mode: 'show', revision: 'r1',
          ref: 'observed', target: 'current', now: performance.now(), at: new Date().toISOString()
        })} type="button">{event}</button>
      ))}</>
    : <span>Inspection only</span>
}))

function reply(): HeardReply {
  return {
    id: crypto.randomUUID(), scope: { profile: 'profile', session: 'chat', epoch: crypto.randomUUID() },
    origin: 1, generation: 1, assistantRowId: 6, playedSamples: 7, audibleAt: 100,
    signal: new AbortController().signal, claim: vi.fn(), interrupt: vi.fn(), expiresAt: 30_100
  }
}

afterEach(() => {
  cleanup()
  vi.resetAllMocks()
})

it('keeps the pause visible on speech onset after the released row disappears and never revives that turn', () => {
  const offer = reply()
  const ui = render(<ControlHelp active offer={offer} />)
  fireEvent.click(screen.getByText('CANCELLED_BEFORE_DISPATCH'))
  ui.rerender(<ControlHelp active />)
  expect(screen.getByRole('status').textContent).toMatch(/paused/i)
  expect(screen.getByText('Inspection only')).toBeTruthy()
  ui.rerender(<ControlHelp active offer={offer} />)
  expect(screen.queryByText('EFFECT_UNKNOWN')).toBeNull()
  ui.rerender(<ControlHelp active offer={reply()} />)
  expect(screen.queryByText(/paused/i)).toBeNull()
  expect(screen.getByText('EFFECT_UNKNOWN')).toBeTruthy()
  expect(offer.claim).not.toHaveBeenCalled()
})

it('preserves an unknown effect across reconnect and requires a fresh visible read followed by a new turn', () => {
  const ui = render(<ControlHelp active offer={reply()} />)
  fireEvent.click(screen.getByText('EFFECT_UNKNOWN'))
  ui.rerender(<ControlHelp active={false} />)
  expect(screen.queryByRole('button')).toBeNull()
  const second = reply()
  ui.rerender(<ControlHelp active offer={second} />)
  fireEvent.click(screen.getByText('Check current state'))
  expect(observeControl).toHaveBeenCalledWith('current')
  expect(screen.getByText(/Return to the original/)).toBeTruthy()
  vi.mocked(observeControl).mockReturnValue({
    name: 'Show details', id: 'current', ref: 'latest', revision: '3', role: 'button', value: 'closed', terms: [], help: 'Read'
  })
  fireEvent.click(screen.getByText('Check current state'))
  expect(screen.getByText(/Show details/)).toBeTruthy()
  expect(screen.getByText('Inspection only')).toBeTruthy()
  expect(second.claim).not.toHaveBeenCalled()
  ui.rerender(<ControlHelp active offer={reply()} />)
  expect(screen.queryByText(/Show details/)).toBeNull()
  expect(screen.getByText('EFFECT_UNKNOWN')).toBeTruthy()
})

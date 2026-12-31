// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { type Observation, observeControl } from '@/contrib/semantic-controls'
import type { HeardReply } from '@/lib/local-voice-live'
import type { StepHost } from '@/lib/presentation-step'

import { ControlHelp } from './control-help'

const live = vi.hoisted(() => ({ profile: 'profile', session: 'chat', connection: 'same' }))

vi.mock('@/i18n', () => ({ useI18n: () => ({ locale: 'en' }) }))
vi.mock('@/api/client', () => ({ getApiRequestConnection: () => live.connection }))
vi.mock('@/app/routes', () => ({ routeSessionId: () => 'chat' }))
vi.mock('@/store/gateway', () => ({ activeGatewayProfileKey: () => live.profile }))
vi.mock('@/store/session', () => ({ $activeSessionId: { get: () => live.session }, $messages: {} }))
vi.mock('@nanostores/react', () => ({ useStore: () => [] }))
vi.mock('@/lib/tour/tour-active', () => ({ $tourActive: { get: () => false } }))
vi.mock('@/lib/chat-messages', () => ({ partsText: () => '' }))
vi.mock('@/contrib/semantic-controls', () => ({ observeControl: vi.fn() }))

const source: Observation = {
  name: 'Show details', id: 'current', ref: 'observed', revision: 'r1', role: 'button', value: 'closed',
  terms: [], help: 'Read', operation: 'open', effect: { id: 'current', value: 'open' }
}

const result = { ...source, name: 'Hide details', revision: 'r2', value: 'open' }
let expected = source
let seen: string | undefined

// Emit the real presenter dispositions without simulating a trusted gesture.
vi.mock('./control-guidance', () => ({
  ControlGuidance: ({ host }: { host?: StepHost }) => host
    ? <>{(['CANCELLED_BEFORE_DISPATCH', 'EFFECT_UNKNOWN'] as const).map(event => (
        <button key={event} onClick={() => host.report({
          event, id: host.id, seq: 2, actor: 'tutor', mode: 'show', revision: 'r1',
          ref: 'observed', target: 'current', now: performance.now(), at: new Date().toISOString()
        }, { target: expected, seen })} type="button">{event}</button>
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

beforeEach(() => {
  vi.spyOn(globalThis.document, 'hasFocus').mockReturnValue(true)
  window.history.replaceState({ key: 'chat-entry' }, '', '#/chat')
  Object.assign(live, { profile: 'profile', session: 'chat', connection: 'same' })
  expected = source
  seen = undefined
})

afterEach(() => {
  vi.restoreAllMocks()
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

it('keeps the fence through reconnect until the expected value and changed revision are visible on the same owner', () => {
  const ui = render(<ControlHelp active offer={reply()} />)
  fireEvent.click(screen.getByText('EFFECT_UNKNOWN'))
  ui.rerender(<ControlHelp active={false} />)
  expect(screen.queryByRole('button')).toBeNull()
  const second = reply()
  ui.rerender(<ControlHelp active offer={second} />)

  for (const read of [undefined, source, { ...result, value: 'closed' }, { ...result, revision: 'r1' },
    { ...result, ref: 'replacement' }, { ...result, id: 'other' }]) {
    vi.mocked(observeControl).mockReturnValue(read)
    fireEvent.click(screen.getByText('Check current state'))
    expect(observeControl).toHaveBeenCalledWith('current')
    expect(screen.getByText(/Outcome unknown/)).toBeTruthy()
    expect(screen.queryByText(/Hide details/)).toBeNull()
  }

  vi.mocked(observeControl).mockReturnValue(result)
  fireEvent.click(screen.getByText('Check current state'))
  expect(screen.getByText(/open.*Hide details/)).toBeTruthy()
  expect(screen.getByText('Inspection only')).toBeTruthy()
  expect(second.claim).not.toHaveBeenCalled()
  ui.rerender(<ControlHelp active offer={reply()} />)
  expect(screen.queryByText(/Hide details/)).toBeNull()
  expect(screen.getByText('EFFECT_UNKNOWN')).toBeTruthy()
})

it.each(['profile', 'session', 'connection', 'entry', 'route', 'focus', 'answer'])(
  'does not clear an unresolved effect under a foreign %s', fault => {
    const ui = render(<ControlHelp active offer={reply()} />)
    fireEvent.click(screen.getByText('EFFECT_UNKNOWN'))
    vi.mocked(observeControl).mockReturnValue(result)

    if (fault === 'entry') { window.history.replaceState({ key: 'another' }, '', '#/chat') }
    else if (fault === 'route') { window.history.replaceState({ key: 'chat-entry' }, '', '#/other') }
    else if (fault === 'focus') { vi.mocked(globalThis.document.hasFocus).mockReturnValue(false) }
    else if (fault === 'answer') {
      const other = reply()
      other.scope = { ...other.scope, session: 'another' }
      ui.rerender(<ControlHelp active offer={other} />)
    } else { live[fault as keyof typeof live] = 'other' }

    fireEvent.click(screen.getByText('Check current state'))
    expect(observeControl).not.toHaveBeenCalled()
    expect(screen.getByText(/Outcome unknown/)).toBeTruthy()
    expect(screen.queryByText('Inspection only')).toBeNull()
  }
)

it('rechecks the intended destination in the covered view, with the same step, route instance and witnessed mount', () => {
  const offer = reply()
  expected = { ...source, effect: { id: 'receipt', value: 'displayed', destination: '/review' } }
  seen = 'result-mount'
  const ui = render(<ControlHelp active offer={offer} />)
  window.history.replaceState({ key: 'result-entry' }, '', '#/review')
  fireEvent.click(screen.getByText('EFFECT_UNKNOWN'))
  const slot = globalThis.document.createElement('span')
  ui.container.append(slot)
  const current = { id: offer.id, key: 'result-entry', slot }

  vi.mocked(observeControl).mockReturnValue(result)

  for (const surface of [{ ...current, id: 'other' }, { ...current, key: 'unrelated' }]) {
    ui.rerender(<ControlHelp active surface={surface} />)
    fireEvent.click(screen.getByText('Check current state'))
    expect(screen.getByText(/Outcome unknown/)).toBeTruthy()
    expect(observeControl).not.toHaveBeenCalled()
  }

  ui.rerender(<ControlHelp active surface={current} />)
  const actual = { ...result, name: 'Review', id: 'receipt', ref: 'result-mount', value: 'displayed' }

  for (const wrong of [undefined, { ...actual, value: 'pending' }, { ...actual, ref: 'different' }]) {
    vi.mocked(observeControl).mockReturnValue(wrong)
    fireEvent.click(within(slot).getByText('Check current state'))
    expect(observeControl).toHaveBeenLastCalledWith('receipt')
    expect(within(slot).getByText(/Outcome unknown/)).toBeTruthy()
  }

  vi.mocked(observeControl).mockReturnValue(actual)
  fireEvent.click(within(slot).getByText('Check current state'))
  expect(within(slot).getByText(/displayed.*Review/)).toBeTruthy()
  expect(screen.queryByText(/Outcome unknown/)).toBeNull()
  expect(offer.claim).not.toHaveBeenCalled()
})

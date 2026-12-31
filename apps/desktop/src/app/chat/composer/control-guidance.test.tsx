// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { useSemanticControl } from '@/contrib/semantic-controls'
import type { StepHost } from '@/lib/presentation-step'

import { ControlGuidance } from './control-guidance'

vi.mock('@/i18n', () => ({ useI18n: () => ({ locale: 'en' }) }))

const run = vi.fn()
const id = crypto.randomUUID()
const close = vi.fn()

const host: StepHost = {
  id, signal: new AbortController().signal, current: () => true, claim: vi.fn(() => true),
  report: vi.fn(), expiresAt: performance.now() + 30000, route: () => ({ key: 'first', path: '/mounted' })
}

function Example({ ready = true, allowed = true, offer = true }) {
  const ref = useSemanticControl({
    id, allowed, help: 'Inspect the supporting evidence.', revision: ready ? 'r1' : 'r2', value: 'closed',
    action: { id: 'open', effect: { id, value: 'open' }, run }
  })

  return <>
    <button ref={ref} type="button">View source</button>
    <ControlGuidance host={offer ? host : undefined} interrupt={close} suggest={choices => choices[0]} />
  </>
}

beforeEach(() => {
  vi.spyOn(globalThis.document, 'hasFocus').mockReturnValue(true)
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(20, 20, 150, 24))
  Object.defineProperty(globalThis.document, 'elementFromPoint', { configurable: true, value: () => screen.queryAllByText('View source')[0] })
})

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(globalThis.document, 'elementFromPoint')
  vi.restoreAllMocks()
  vi.clearAllMocks()
})

it('permits on-demand inspection without a released answer and never borrows action authority', () => {
  render(<Example offer={false} />)
  expect(screen.queryByText(/supporting evidence/)).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Learn this screen' }))
  fireEvent.click(screen.getByRole('button', { name: 'Learn about View source' }))
  expect(screen.getByText(/supporting evidence/)).toBeTruthy()
  expect(screen.queryByRole('button', { name: /show me|do it with me/i })).toBeNull()
  expect(host.claim).not.toHaveBeenCalled()
  expect(run).not.toHaveBeenCalled()
})

it('revokes an obsolete explanation when its owner loses permission before consent', async () => {
  const ui = render(<Example />)
  await screen.findByText(/supporting evidence/)
  ui.rerender(<Example allowed={false} />)
  await waitFor(() => expect(screen.queryByText(/supporting evidence/)).toBeNull())
  expect(screen.queryByText('Show me')).toBeNull()
  expect(run).not.toHaveBeenCalled()
})

it('does not turn a synthetic gesture or opening the actor picker into a step', async () => {
  render(<Example />)
  fireEvent.click(await screen.findByText('Do it with me'))
  expect(screen.getByText('Who takes this step?')).toBeTruthy()
  fireEvent.click(screen.getByText('Let the assistant show me'))
  expect(host.claim).not.toHaveBeenCalled()
  expect(run).not.toHaveBeenCalled()
})

it('explains the absence of permitted controls without exposing a forbidden name', () => {
  render(<Example allowed={false} />)
  fireEvent.click(screen.getByText('Learn this screen'))
  expect(screen.getByText('No controls are available for guidance here.')).toBeTruthy()
  expect(screen.queryByText(/supporting evidence/)).toBeNull()
  expect(run).not.toHaveBeenCalled()
})

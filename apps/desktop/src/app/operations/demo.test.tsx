import { fireEvent, render, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { OperationsDemoControl, readDemoOffer } from './demo'

const origin = 'http://127.0.0.1:3299'

const offer = { schema_version: 'operations_demo.v1', success_id: 'demo-' + 'a'.repeat(32),
  unknown_id: 'demo-' + 'b'.repeat(32), ready: true }

const page = { operations_demo: offer, items: [offer.success_id, offer.unknown_id].map(id =>
  ({ kind: 'managed', id, checkpoint_version: 0, status: 'ready',
    input: { kind: 'operations_chat_delegation.v1', origin_session_ref: 'session_test' } })) }

it('requires the signed pair and explicit offer, never a demo query, label or single record', () => {
  expect(readDemoOffer(page, origin)).toEqual({ id: offer.success_id, ready: true })
  expect(readDemoOffer({ items: page.items, dataset_type: 'DEMO' }, origin)).toBeNull()
  expect(readDemoOffer(page, 'https://example.invalid/?demo=1')).toBeNull()
  expect(readDemoOffer(page, 'http://127.0.0.1.example.invalid')).toBeNull()
  expect(readDemoOffer({ ...page, operations_demo: { ...offer, unknown_id: offer.success_id } }, origin)).toBeNull()
  expect(readDemoOffer({ ...page, items: page.items.slice(1) }, origin)?.ready).toBe(false)
  expect(readDemoOffer({ ...page, items: page.items.map(item => ({ ...item, execution: {} })) }, origin)?.ready).toBe(false)
})

it('acknowledges once, refreshes the native owner and never promotes the acknowledgment to a result', async () => {
  const run = vi.fn(async () => {})
  const refresh = vi.fn()
  const view = render(<OperationsDemoControl offer={{ id: offer.success_id, ready: true }} refresh={refresh} run={run} zh={false} />)
  const button = view.getByRole('button', { name: 'Run demo' })

  expect(run).not.toHaveBeenCalled()
  button.focus()
  fireEvent.click(button)
  fireEvent.click(button)
  await waitFor(() => expect(refresh).toHaveBeenCalledTimes(1))
  expect(run).toHaveBeenCalledExactlyOnceWith(offer.success_id)
  expect(button.getAttribute('aria-disabled')).toBe('true')
  expect(button.ownerDocument.activeElement).toBe(button)
  expect(view.getByRole('status').textContent).toContain('Simulated execution')
  expect(view.queryByText(/success|completed|receipt verified/i)).toBeNull()
})

it('keeps a lost acknowledgment unconfirmed and never resubmits on refresh', async () => {
  const run = vi.fn(async () => { throw new Error('private') })
  const refresh = vi.fn()
  const view = render(<OperationsDemoControl offer={{ id: offer.success_id, ready: true }} refresh={refresh} run={run} zh />)
  const button = view.getByRole('button', { name: '运行演示' })

  fireEvent.click(button)
  await waitFor(() => expect(view.getByRole('status').textContent).toContain('结果未确认'))
  fireEvent.click(button)
  expect(run).toHaveBeenCalledTimes(1)
  expect(refresh).toHaveBeenCalledTimes(1)
  expect(view.queryByText(/private/)).toBeNull()
})

it('keeps retained or incomplete attempts read only on a cold mount', () => {
  const run = vi.fn()
  const view = render(<OperationsDemoControl offer={{ id: offer.success_id, ready: false }} refresh={vi.fn()} run={run} zh={false} />)
  const button = view.getByRole('button', { name: 'Run demo' })

  expect(button.getAttribute('aria-disabled')).toBe('true')
  fireEvent.click(button)
  expect(run).not.toHaveBeenCalled()
})

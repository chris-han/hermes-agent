import { expect, it } from 'vitest'

import { createRightPaneDeliveryIntent } from './outbox-intent'

it('allows an untouched foreground delivery, but not explicit Browser, Inspector or closure', () => {
  const intent = createRightPaneDeliveryIntent()
  expect(intent.capture()()).toBe(true)
  intent.record('other')
  expect(intent.capture()()).toBe(false)
  intent.record('closed')
  expect(intent.capture()()).toBe(false)
  intent.record('files')
  expect(intent.capture()()).toBe(true)
})

it('rejects changes during a request, including clicking the same Files tab and close/reopen ABA', () => {
  const intent = createRightPaneDeliveryIntent()
  intent.record('files')
  const pending = intent.capture()
  intent.record('files')
  expect(pending()).toBe(false)
  const next = intent.capture()
  intent.record('closed')
  intent.record('files')
  expect(next()).toBe(false)
  expect(intent.capture()()).toBe(true)
})

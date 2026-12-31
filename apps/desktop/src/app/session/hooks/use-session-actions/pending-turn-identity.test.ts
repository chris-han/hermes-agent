import { expect, it } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'

import { chatMessagesEquivalent } from './utils'

it('repaints a direct reply when its Live session or playback outcome changes', () => {
  const [base] = toChatMessages([{ role: 'assistant', id: 1, content: 'Hello' }])
  const reply = { epoch: 'e'.repeat(32), state: 'drained' as const }
  const before = { ...base, directPlayback: reply }
  expect(chatMessagesEquivalent(before, base)).toBe(false)
  expect(chatMessagesEquivalent(before, { ...base, directPlayback: { ...reply } })).toBe(true)
  expect(chatMessagesEquivalent(before, { ...base, directPlayback: { ...reply, state: 'interrupted' } })).toBe(false)
  expect(chatMessagesEquivalent(before, { ...base, directPlayback: { ...reply, epoch: 'a'.repeat(32) } })).toBe(false)
})

import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { renderMessageStream } from './test-harness'

afterEach(cleanup)

it('hydrates committed native dialogue on the same fresh routed chat without waiting for an LLM turn', () => {
  const hydrate = vi.fn(async () => undefined)
  const stream = renderMessageStream('voice-chat', { hydrateFromStoredSession: hydrate })

  const send = (sessionId: string, payload: Record<string, unknown>) =>
    act(() => stream.handleEvent({ type: 'session.updated', session_id: sessionId, payload } as unknown as GatewayEvent))

  send('other-chat', { session_id: 'voice-chat', history_changed: true, revision: 4 })
  send('voice-chat', { session_id: 'other-chat', history_changed: true, revision: 4 })
  send('voice-chat', { session_id: 'voice-chat', revision: 4 })
  expect(hydrate).not.toHaveBeenCalled()

  send('voice-chat', { session_id: 'voice-chat', history_changed: true, revision: 5 })
  expect(hydrate).toHaveBeenCalledExactlyOnceWith(3, 'voice-chat', 'voice-chat')
})

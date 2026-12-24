import { describe, expect, it, vi } from 'vitest'

import type { RendererWorkspacePort } from '@/renderer-host'

import { signedOperationsTaskChat } from './operations-task-chat'

const scope = { userId: 'user', organizationId: 'org', workspaceId: 'ws' }
const owner = { origin: 'https://workspace.invalid', scope }
const session = 'original-chat'
const request = 'request-1'

describe('same signed Fidelis Chat owner', () => {
  it('retains the original session and confirms the one durable user request', async () => {
    const result = { sessionId: session, messages: [{ messageId: 'm', role: 'user',
      metadata: { durable_request_id: request } }] }

    const send = vi.fn(async () => result)
    const history = vi.fn(async () => result)
    const resolve = vi.fn(async () => owner)
    const chat = signedOperationsTaskChat({ send, history } as unknown as RendererWorkspacePort, resolve)!
    const signal = new AbortController().signal
    expect(await chat.history(session, signal)).toEqual(result)
    expect(await chat.send(session, 'explicit scope message', request, signal)).toEqual(result)
    expect(send).toHaveBeenCalledExactlyOnceWith(owner.origin, scope, session, 'explicit scope message', request)
    expect(resolve).toHaveBeenCalledTimes(4)
  })

  it('does not redirect a result after the Workspace owner changes', async () => {
    const result = { sessionId: session, messages: [{ messageId: 'm', role: 'user',
      metadata: { durable_request_id: request } }] }

    const send = vi.fn(async () => result)
    const resolve = vi.fn().mockResolvedValueOnce(owner).mockRejectedValueOnce(new Error('owner changed'))
    const chat = signedOperationsTaskChat({ send } as unknown as RendererWorkspacePort, resolve)!
    await expect(chat.send(session, 'scope', request, new AbortController().signal)).rejects.toThrow('owner changed')
    expect(send).toHaveBeenCalledTimes(1)
  })
})

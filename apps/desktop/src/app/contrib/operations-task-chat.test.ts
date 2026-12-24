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
    expect(await chat.history(session, signal)).toEqual({...result, routeSessionId:session})
    expect(await chat.send(session, 'explicit scope message', request, signal)).toEqual({...result, routeSessionId:session})
    expect(send).toHaveBeenCalledExactlyOnceWith(owner.origin, scope, session, 'explicit scope message', request)
    expect(resolve).toHaveBeenCalledTimes(4)
  })

  it('translates a canonical signed Main reference only within the current Workspace', async () => {
    const internal = 'ws:' + session

    const result = { sessionId: session, messages: [{ messageId: 'm', role: 'user',
      metadata: { durable_request_id: request } }] }

    const send = vi.fn(async () => result)
    const history = vi.fn(async () => result)
    const chat = signedOperationsTaskChat({ send, history } as unknown as RendererWorkspacePort, () => owner)!
    const signal = new AbortController().signal
    expect(await chat.history(internal, signal)).toEqual({...result, sessionId: internal, routeSessionId: session})
    expect(await chat.send(internal, 'status', request, signal)).toEqual({...result, sessionId: internal, routeSessionId: session})
    expect(history).toHaveBeenCalledExactlyOnceWith(owner.origin, scope, session)
    expect(send).toHaveBeenCalledExactlyOnceWith(owner.origin, scope, session, 'status', request)
    await expect(chat.history('foreign:' + session, signal)).rejects.toThrow('outside')
    await expect(chat.send('foreign:' + session, 'status', request, signal)).rejects.toThrow('outside')
    expect(history).toHaveBeenCalledTimes(1)
    expect(send).toHaveBeenCalledTimes(1)
  })

  it('does not adopt a different Main or changed signed Workspace after an owner read', async () => {
    const internal = 'ws:' + session
    const history = vi.fn(async () => ({sessionId: 'other', messages: []}))

    const send = vi.fn(async () => ({sessionId: session, messages: [{ messageId: 'm', role: 'user',
      metadata: { durable_request_id: request } }]}))

    const signal = new AbortController().signal
    const chat = signedOperationsTaskChat({ send, history } as unknown as RendererWorkspacePort, () => owner)!
    await expect(chat.history(internal, signal)).rejects.toThrow('changed')
    const resolve = vi.fn().mockResolvedValueOnce(owner).mockResolvedValueOnce({...owner,scope:{...scope,userId:'different'}})
    const changed = signedOperationsTaskChat({ send, history } as unknown as RendererWorkspacePort, resolve)!
    await expect(changed.send(internal, 'status', request, signal)).rejects.toThrow('changed')
    expect(send).toHaveBeenCalledTimes(1)
  })

  it('exposes an explicit SITREP capability that cannot send arbitrary Chat text', async () => {
    const result = {sessionId:session,messages:[{messageId:'m',role:'user',metadata:{durable_request_id:request}}]}
    const send = vi.fn(async()=>result)
    const chat = signedOperationsTaskChat({send} as unknown as RendererWorkspacePort,()=>owner)!
    const signal = new AbortController().signal
    await expect(chat.sitrep!('ws:'+session,'ordinary text',request,signal)).rejects.toThrow('Invalid SITREP')
    await expect(chat.sitrep!('ws:'+session,'/sitrep all '+'a'.repeat(64),request,signal)).resolves.toMatchObject({sessionId:'ws:'+session})
    expect(send).toHaveBeenCalledExactlyOnceWith(owner.origin,scope,session,'/sitrep all '+'a'.repeat(64),request)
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

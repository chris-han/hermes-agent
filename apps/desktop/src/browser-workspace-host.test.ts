import { afterEach, expect, it, vi } from 'vitest'

import { createBrowserWorkspaceHost } from './browser-workspace-host'

const identity = {
  authenticated: true,
  user: { user_id: 'user-a', workspace_id: 'workspace-a' },
  workspace: { id: 'workspace-a' },
  organization_id: 'org-a'
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
})

it('resolves the Browser Cloud connection from signed Workspace identity and keeps API calls on the BFF', async () => {
  const fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input))

    if (url.pathname === '/auth/context') {return Response.json(identity)}

    if (url.pathname === '/api/semantier-proxy/api/sessions') {return Response.json({ sessions: [] })}
    throw new Error(`Unexpected request ${url.pathname}`)
  })

  vi.stubGlobal('fetch', fetch)

  const host = createBrowserWorkspaceHost()
  const connection = await host.getConnection()
  expect(connection).toMatchObject({
    transport: 'semantier-workspace-http',
    mode: 'remote',
    workspaceScope: { userId: 'user-a', workspaceId: 'workspace-a', organizationId: 'org-a' }
  })

  await expect(host.api({ path: '/api/sessions', workspaceScope: connection.workspaceScope })).resolves.toEqual({
    sessions: []
  })
  expect(fetch).toHaveBeenCalledWith(
    expect.stringMatching(/\/auth\/context$/),
    expect.objectContaining({
      credentials: 'same-origin',
      cache: 'no-store',
      redirect: 'error'
    })
  )
  expect(fetch.mock.calls[2]?.[0]).toMatch(/\/api\/semantier-proxy\/api\/sessions$/)
  expect(fetch.mock.calls[2]?.[1]).toMatchObject({ credentials: 'same-origin', cache: 'no-store' })
})

it('discards a BFF response when the signed Workspace identity changes in flight', async () => {
  let identityReads = 0

  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input))

    if (url.pathname === '/auth/context') {
      identityReads += 1

      return Response.json(identityReads >= 3 ? { ...identity, organization_id: 'org-b' } : identity)
    }

    if (url.pathname === '/api/semantier-proxy/api/sessions') {return Response.json({ sessions: [{ id: 'private-a' }] })}
    throw new Error(`Unexpected request ${url.pathname}`)
  })

  vi.stubGlobal('fetch', fetch)

  const host = createBrowserWorkspaceHost()
  const connection = await host.getConnection()
  await expect(host.api({ path: '/api/sessions', workspaceScope: connection.workspaceScope })).rejects.toThrow(
    'account or workspace changed'
  )
})

it('reads the SessionDB owner inventory instead of Core conversations when Task Runtime is enabled', async () => {
  vi.stubEnv('VITE_TASK_RUNTIME', '1')
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input))
    const { pathname } = url

    if (pathname === '/auth/context') {return Response.json(identity)}

    if (pathname === '/api/semantier-proxy/api/sessions') {
      expect(url.searchParams.get('owner')).toBe('sessiondb')

      return Response.json({ sessions: [{ key: 'work-a', title: 'SessionDB conversation' }] })
    }

    throw new Error(`Unexpected request ${pathname}`)
  }))

  const host = createBrowserWorkspaceHost()
  const connection = await host.getConnection()
  await expect(host.api({
    path: '/api/profiles/sessions/sidebar?recents_profile=default',
    workspaceScope: connection.workspaceScope
  })).resolves.toMatchObject({
    recents: { sessions: [{ id: 'work-a', title: 'SessionDB conversation' }] }
  })
})

it('projects signed Workspace Main sessions into the shared sidebar contract', async () => {
  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input))

    if (url.pathname === '/auth/context') {return Response.json(identity)}

    if (url.pathname === '/api/semantier-proxy/api/sessions') {
      return Response.json({ sessions: [{ key: 'session-a', title: 'Current work', status: 'idle' }] })
    }

    throw new Error(`Unexpected request ${url.pathname}`)
  })

  vi.stubGlobal('fetch', fetch)

  const host = createBrowserWorkspaceHost()
  const connection = await host.getConnection()

  const sidebar = await host.api<{
    recents: { sessions: Array<{ id: string; profile: string; title: string }> }
    cron: { sessions: unknown[]; unavailable: boolean }
    messaging: { sessions: unknown[]; unavailable: boolean }
  }>({ path: '/api/profiles/sessions/sidebar?recents_profile=default', workspaceScope: connection.workspaceScope })

  expect(sidebar).toMatchObject({
    recents: { sessions: [{ id: 'session-a', profile: 'default', title: 'Current work' }] },
    cron: { sessions: [], unavailable: true },
    messaging: { sessions: [], unavailable: true }
  })
  expect(fetch.mock.calls.some(([input]) => new URL(String(input)).pathname === '/api/semantier-proxy/api/profiles/sessions/sidebar')).toBe(false)
})

it('creates and sends through the signed Workspace owners, then reads the authoritative session', async () => {
  const sessionId = 'session-owned-by-workspace'
  const scope = { userId: 'user-a', organizationId: 'org-a', workspaceId: 'workspace-a' }

  const messages = [
    { role: 'user', messageId: '1', text: 'Hello', metadata: { durable_request_id: 'turn-a' } },
    { role: 'assistant', messageId: '2', text: 'Hi' }
  ]

  let sent = false

  const fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input))

    if (url.pathname === '/auth/context') {return Response.json(identity)}

    if (url.pathname === '/api/semantier-proxy/api/sessions/' + sessionId + '/messages') {
      return Response.json({
        session_id: sessionId,
        messages: sent ? messages.map(row => ({
          id: Number(row.messageId), role: row.role, content: row.text, metadata: row.metadata
        })) : []
      })
    }

    expect(init?.method).toBe('POST')
    expect(new Headers(init?.headers).get('x-semantier-csrf')).toBe('1')

    if (url.pathname === '/api/sessions') {
      expect(url.searchParams.get('owner')).toBe('sessiondb')
      expect(JSON.parse(String(init?.body))).toEqual({ label: 'New chat', requestIdentity: 'create-a' })

      return Response.json({ ok: true, sessionKey: sessionId, entry: { key: sessionId } })
    }

    expect(url.pathname).toBe('/api/send-stream')
    expect(url.searchParams.get('owner')).toBe('sessiondb')
    expect(JSON.parse(String(init?.body))).toMatchObject({
      sessionKey: sessionId, message: 'Hello', requestIdentity: 'turn-a', idempotencyKey: 'turn-a'
    })
    sent = true

    return new Response('event: done\ndata: {"state":"complete"}\n\n')
  })

  vi.stubGlobal('fetch', fetch)
  const port = createBrowserWorkspaceHost().workspace

  await expect(port?.createSession?.(window.location.origin, scope, 'New chat', 'create-a'))
    .resolves.toEqual({ sessionId, messages: [] })
  await expect(port?.send?.(window.location.origin, scope, sessionId, 'Hello', 'turn-a'))
    .resolves.toMatchObject({
      sessionId,
      messages: messages.map(({ text, ...message }) => ({ ...message, content: text }))
    })
  expect(fetch.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(2)
})

it('uses the signed Workspace owner for Wingman WeChat tasks when the composition enables it', async () => {
  vi.stubEnv('VITE_TASK_RUNTIME', '1')
  vi.stubEnv('VITE_WINMAN', '1')
  let signedIdentity = identity

  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const { pathname } = new URL(String(input))

    if (pathname === '/auth/context') {return Response.json(signedIdentity)}

    if (pathname === '/api/conversations') {return Response.json({ id: 'conversation' })}

    if (pathname === '/api/conversations/conversation/turns') {
      return Response.json({
        id: 'conversation',
        turns: [{ id: 'turn', connector: 'weixin_pc', work_id: 'work', state: 'running' }]
      })
    }

    throw new Error(`Unexpected request ${pathname}`)
  })

  vi.stubGlobal('fetch', fetch)

  const host = createBrowserWorkspaceHost()
  const connection = await host.getConnection()
  const scope = connection.workspaceScope!
  const workspace = host.workspace!

  const start = () => workspace.createWeixinWork!(
    window.location.origin, scope, 'conversation', 'turn', 'WeChat task', 'Prepare a draft',
    { sessionId: 'wingman', bindingId: 'binding' }
  )

  await expect(start()).resolves.toMatchObject({ workId: 'work', turnId: 'turn' })
  expect(fetch).toHaveBeenCalledWith(
    window.location.origin + '/api/conversations/conversation/turns',
    expect.objectContaining({
      method: 'POST', credentials: 'same-origin',
      headers: new Headers({ 'content-type': 'application/json', 'x-semantier-csrf': '1' }),
      body: JSON.stringify({
        request_id: 'turn', content: 'Prepare a draft', connector: 'weixin_pc',
        native_wingman: { session_id: 'wingman', binding_id: 'binding' }
      })
    })
  )

  fetch.mockClear()
  signedIdentity = { ...identity, organization_id: 'org-b' }
  await expect(start()).rejects.toThrow()
  expect(fetch.mock.calls.map(([input]) => new URL(String(input)).pathname)).toEqual(['/auth/context'])

  vi.stubEnv('VITE_WINMAN', '0')
  expect(createBrowserWorkspaceHost().workspace?.createWeixinWork).toBeUndefined()
})

it('keeps the renderer connection owner distinct for signed users in the same workspace', async () => {
  let signedIdentity = identity

  vi.stubGlobal('fetch', vi.fn(async () => Response.json(signedIdentity)))

  const host = createBrowserWorkspaceHost()
  const first = await host.getConnection()

  expect((await host.getConnection()).connectionId).toBe(first.connectionId)
  signedIdentity = { ...identity, user: { ...identity.user, user_id: 'user-b' } }

  const second = await host.getConnection()

  expect(second.workspaceScope?.workspaceId).toBe(first.workspaceScope?.workspaceId)
  expect(second.connectionId).not.toBe(first.connectionId)
})

it('reads the existing signed Runtime inventory and drops a response after a Workspace switch', async () => {
  let current = identity
  const inventory = { plugins: [{ id: 'tender_journey', version: '0.4.9' }] }

  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const { pathname } = new URL(String(input))

    if (pathname === '/auth/context') {return Response.json(current)}

    if (pathname === '/api/semantier-proxy/system/plugins') {return Response.json(inventory)}
    throw new Error(`Unexpected request ${pathname}`)
  })

  vi.stubGlobal('fetch', fetch)
  const host = createBrowserWorkspaceHost()
  const connection = await host.getConnection()
  const request = { path: '/api/system/plugins', workspaceScope: connection.workspaceScope }
  await expect(host.api(request)).resolves.toEqual(inventory)

  fetch.mockImplementationOnce(async () => Response.json(current)).mockImplementationOnce(async () => {
    current = { ...identity, organization_id: 'org-b' }

    return Response.json(inventory)
  })
  await expect(host.api(request)).rejects.toThrow('account or workspace changed')
})


it('routes SITREP only to the protected explicit signed Main action, and confirms its durable no-model receipt', async () => {
  const sessionId = 'original'
  const requestIdentity = 'report-one'
  const digest = 'a'.repeat(64)
  const message = '/sitrep all ' + digest
  const scope = { userId: 'user-a', workspaceId: 'workspace-a', organizationId: 'org-a' }
  const actionPath = '/api/semantier-proxy/api/sessions/original/chat'
  const report = { request_ref: requestIdentity, target: 'all', status: 'partial', scopes: [] }
  const posts: string[] = []
  let oldBackend = false

  const fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = new URL(String(input)).pathname

    if (path === '/auth/context') {return Response.json(identity)}

    if (init?.method === 'POST') {
      posts.push(path)
      expect(path).toBe(actionPath)
      expect(JSON.parse(String(init.body))).toEqual({
        message, requestIdentity, tool_action: { name: 'agent_sitrep', arguments: { target: 'all', membership_sha256: digest } }
      })

      if (oldBackend) {return Response.json({detail: 'Explicit chat tool unavailable'}, {status:400})}

      return Response.json({ok:true,session_id:sessionId,receipt_kind:'agent-sitrep-v1',request_id:requestIdentity,model_ran:false})
    }

    if (path.endsWith('/messages')) {return Response.json({session_id:sessionId,messages:[
      {id:1,role:'user',content:message,metadata:{durable_request_id:requestIdentity}},
      {id:2,role:'assistant',content:'Read-only report',metadata:{sitrep_request_id:requestIdentity,model_ran:false,sitrep_report:report}}
    ]})}

    throw new Error('Unexpected request '+path)
  })

  vi.stubGlobal('fetch',fetch)
  const send = createBrowserWorkspaceHost().workspace!.send!
  await expect(send(window.location.origin,scope,sessionId,message,requestIdentity)).resolves.toMatchObject({sessionId,messages:[{role:'user'},{role:'assistant',metadata:{sitrep_request_id:requestIdentity}}]})
  expect(posts).toEqual([actionPath])
  oldBackend = true
  await expect(send(window.location.origin,scope,sessionId,message,requestIdentity)).rejects.toThrow('Explicit chat tool unavailable')
  expect(posts).toEqual([actionPath,actionPath])
  await expect(send(window.location.origin,scope,sessionId,'/sitrep bad',requestIdentity)).rejects.toThrow('Invalid SITREP')
  await expect(send(window.location.origin,scope,sessionId,'  /sitrep all '+digest,requestIdentity)).rejects.toThrow('Invalid SITREP')
  await expect(send(window.location.origin,scope,sessionId,'Fidelis SITREP — user requested a read-only status report.',requestIdentity)).rejects.toThrow('Invalid SITREP')
  expect(posts).toHaveLength(2)
})

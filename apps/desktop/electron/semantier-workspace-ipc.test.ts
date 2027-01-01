import { createHash } from 'node:crypto'

import { expect, it, vi } from 'vitest'

vi.mock('./cloud-worker-turn', () => ({ launchCloudWorkerTurn: vi.fn() }))

vi.mock('electron', () => ({ BrowserWindow: vi.fn(), ipcMain: { handle: vi.fn() }, session: { fromPartition: vi.fn() } }))

import { ipcMain, session } from 'electron'

import { launchCloudWorkerTurn } from './cloud-worker-turn'
import { assertWorkspaceScope, registerSemantierWorkspaceIpc } from './semantier-workspace-ipc'

const scope = { userId: 'user-a', workspaceId: 'workspace-a', organizationId: 'org-a' }
const identity = { authenticated: true, user: { user_id: 'user-a', workspace_id: 'workspace-a' }, workspace: { id: 'workspace-a' }, organization_id: 'org-a' }

it('accepts only the current authenticated server scope', () => {
  expect(() => assertWorkspaceScope(identity, scope)).not.toThrow()

  for (const expected of [{ ...scope, userId: 'user-b' }, { ...scope, workspaceId: 'workspace-b' }, { ...scope, organizationId: 'org-b' }]) {
    expect(() => assertWorkspaceScope(identity, expected)).toThrow('changed')
  }

  expect(() => assertWorkspaceScope({ ...identity, authenticated: false }, scope)).toThrow('changed')
})

it('keeps other mutations closed and uses the selected Workspace partition only for the isolated Demo command', async () => {
  const { runScopedOperationsDemo } = await import('./semantier-workspace-ipc')
  const baseUrl = 'http://127.0.0.1:3198'
  const path = '/api/work-items/demo-' + 'a'.repeat(32) + '/operations-demo'
  const connection = { baseUrl, profile: 'default', workspaceScope: scope }
  const request = { path, workspaceScope: scope, method: 'POST' }

  const fetch = vi.fn(async (url: string) => url === baseUrl + path
    ? Response.json({ accepted: true }, { status: 202 }) : Response.json(identity))

  vi.mocked(session.fromPartition).mockClear().mockReturnValue({ fetch } as never)

  for (const bad of [{ method: 'PUT' }, { path: '/api/work-items/other/execute' },
    { path: '/api/plugins/unrelated/operations-demo' }, { path: path + '?owner=other' }, { path: path + '/..' }]) {
    await expect(runScopedOperationsDemo(connection, { ...request, ...bad })).rejects.toThrow('not implemented')
  }

  for (const workspaceScope of [undefined, { ...scope, userId: 'other' },
    { ...scope, workspaceId: 'other' }, { ...scope, organizationId: 'other' }]) {
    await expect(runScopedOperationsDemo(connection, { ...request, workspaceScope })).rejects.toThrow()
  }

  await expect(runScopedOperationsDemo({ ...connection, profile: 'other' }, request)).rejects.toThrow()
  await expect(runScopedOperationsDemo({ ...connection, baseUrl: 'https://cloud.example' }, request)).rejects.toThrow()
  expect(session.fromPartition).not.toHaveBeenCalled()
  await expect(runScopedOperationsDemo(connection, request)).resolves.toEqual({ accepted: true })
  expect(session.fromPartition).toHaveBeenCalledOnce()
  expect(fetch.mock.calls.map(([url]) => url)).toEqual([baseUrl + '/auth/context', baseUrl + path, baseUrl + '/auth/context'])
})

it('returns the authenticated origin-owned session partition only after checking account and workspace scope', async () => {
  const fetch = vi.fn().mockImplementation(async () => Response.json(identity))
  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler = vi.mocked(ipcMain.handle).mock.calls.find(([name]) => name === 'hermes:workspace:open-owned-workspace')![1]

  await expect(handler({} as never, 'https://cloud.example', scope)).resolves.toMatch(/^persist:semantier-workspace-/)
  await expect(handler({} as never, 'https://cloud.example', { ...scope, workspaceId: 'foreign' })).rejects.toThrow('changed')
  expect(fetch).toHaveBeenCalledTimes(2)
})


it('signals account invalidation only after clearing the origin-owned cookie jar', async () => {
  const order: string[] = []

  const owned = { fetch: vi.fn(async () => { order.push('revoked');

 return Response.json({}) }), clearStorageData: vi.fn(async () => { order.push('cookies') }),
    clearCache: vi.fn(async () => { order.push('cache') }) }

  vi.mocked(session.fromPartition).mockReturnValue(owned as never)
  vi.mocked(ipcMain.handle).mockClear()
  const changed = vi.fn(() => { order.push('changed') })
  registerSemantierWorkspaceIpc(changed)
  const handler = vi.mocked(ipcMain.handle).mock.calls.find(([name]) => name === 'hermes:workspace:logout')![1]
  await handler({} as never, 'https://cloud.example')
  expect(changed).toHaveBeenCalledWith('https://cloud.example', false)
  expect(order).toEqual(['revoked', 'cookies', 'cache', 'changed'])
})

it('forwards incremental reads through the same before-and-after account guard', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(Response.json(identity))
    .mockResolvedValueOnce(Response.json({ sessionId: 'original', messages: [], nextCursor: '218' }))
    .mockResolvedValueOnce(Response.json({ ...identity, user: { ...identity.user, user_id: 'user-b' } }))

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler = vi.mocked(ipcMain.handle).mock.calls.find(([name]) => name === 'hermes:workspace:history')![1]
  await expect(handler({} as never, 'https://cloud.example', scope, 'original', '218')).rejects.toThrow('changed')
  expect(fetch.mock.calls[1][0]).toBe('https://cloud.example/api/history?sessionKey=original&afterId=218')
  expect(fetch).toHaveBeenCalledTimes(3)
})

it('checks the authenticated scope before canonical Chat creation', async () => {
  const fetch=vi.fn().mockResolvedValue(Response.json({...identity,user:{...identity.user,user_id:'user-b'}}))
  vi.mocked(session.fromPartition).mockReturnValue({fetch} as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler=vi.mocked(ipcMain.handle).mock.calls.find(([name])=>name==='hermes:workspace:ensure-wingman-chat')![1]
  await expect(handler({sender:{id:99}} as never,'https://cloud.example',scope)).rejects.toThrow('changed')
  expect(fetch).toHaveBeenCalledTimes(1)
  expect(fetch.mock.calls[0][0]).toBe('https://cloud.example/auth/context')
})

it.each(['native-context','bind-native-context','send-native'])('rejects a changed account before %s can access its captured Native owner', async name => {
  const fetch=vi.fn().mockResolvedValue(Response.json({...identity,user:{...identity.user,user_id:'user-b'}}))
  vi.mocked(session.fromPartition).mockReturnValue({fetch} as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler=vi.mocked(ipcMain.handle).mock.calls.find(([channel])=>channel==='hermes:workspace:'+name)![1]
  await expect(handler({sender:{id:99}} as never,'https://cloud.example',scope,'canonical-a','main-a','request','binding')).rejects.toThrow('changed')
  expect(fetch).toHaveBeenCalledTimes(1)
})

it('creates only in the captured account and returns the real concurrent history snapshot', async () => {
  const fetcher=vi.fn(async (url:string,init?:RequestInit)=>{
    if(url.endsWith('/auth/context')) {return Response.json(identity)}

    if(url.endsWith('/api/sessions')&&init?.method==='POST') {return Response.json({ok:true,sessionKey:'session_desktop_create-001',entry:{key:'session_desktop_create-001'}})}

    return Response.json({sessionId:'session_desktop_create-001',messages:[{messageId:'91',role:'assistant',text:'Server-owned'}]})
  })

  vi.mocked(session.fromPartition).mockReturnValue({fetch:fetcher} as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler=vi.mocked(ipcMain.handle).mock.calls.find(([name])=>name==='hermes:workspace:create-session')![1]
  const result=await handler({sender:{id:99}} as never,'https://cloud.example',scope,'Main','create-001')
  expect(result).toMatchObject({sessionId:'session_desktop_create-001',messages:[{messageId:'91'}]})
  expect(fetcher.mock.calls.filter(([,init])=>init?.method==='POST')).toHaveLength(1)
  fetcher.mockClear()
  await expect(handler({} as never,'https://cloud.example',{...scope,userId:'foreign'},'Main','other')).rejects.toThrow('changed')
  expect(fetcher.mock.calls.some(([,init])=>init?.method==='POST')).toBe(false)
})


it('cancels only the caller-owned in-flight Main stream without retrying or submitting another turn', async () => {
  let streamSignal: AbortSignal | undefined
  let streamController: ReadableStreamDefaultController<Uint8Array> | undefined

  const fetch = vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith('/auth/context')) {return Response.json(identity)}

    if (url.endsWith('/api/send-stream')) {
      streamSignal = init?.signal as AbortSignal

      return new Response(new ReadableStream<Uint8Array>({ start(controller) {
        streamController = controller
        streamSignal.addEventListener('abort', () => controller.error(new DOMException('Stopped', 'AbortError')), { once: true })
      } }), { headers: { 'Content-Type': 'text/event-stream' } })
    }

    throw new Error('Unexpected request: ' + url)
  })

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler = (name: string) => vi.mocked(ipcMain.handle).mock.calls.find(([channel]) => channel === name)?.[1]
  const stop = handler('hermes:workspace:interrupt')
  expect(stop).toBeTypeOf('function')
  const event = { sender: { id: 99 } } as never
  const pending = handler('hermes:workspace:send')!(event, 'https://cloud.example', scope, 'original', 'hello', 'retained-request')
  const rejected = expect(pending).rejects.toThrow('semantier.workspace.user_stop.v1:retained-request')
  await vi.waitFor(() => expect(streamController).toBeDefined())
  await expect(stop!(event, 'https://cloud.example', { ...scope, userId: 'other' }, 'original', 'retained-request')).rejects.toThrow('changed')
  expect(streamSignal?.aborted).toBe(false)
  await expect(stop!({ sender: { id: 100 } } as never, 'https://cloud.example', scope, 'original', 'retained-request')).resolves.toMatchObject({ cancel_requested: false })
  expect(streamSignal?.aborted).toBe(false)
  await expect(stop!(event, 'https://cloud.example', scope, 'original', 'older-request')).resolves.toMatchObject({ cancel_requested: false })
  expect(streamSignal?.aborted).toBe(false)
  await expect(stop!(event, 'https://cloud.example', scope, 'original', 'retained-request')).resolves.toMatchObject({ cancel_requested: true, request_id: 'retained-request' })
  await rejected
  expect(streamSignal?.aborted).toBe(true)
  await expect(stop!(event, 'https://cloud.example', scope, 'original', 'retained-request')).resolves.toMatchObject({ cancel_requested: false })
  expect(fetch.mock.calls.filter(([url]) => url.endsWith('/api/send-stream'))).toHaveLength(1)
})


it('withdraws a Main send stopped while its initial identity check is still waiting', async () => {
  let release: (() => void) | undefined
  let reads = 0

  const fetch = vi.fn(async (url: string) => {
    if (!url.endsWith('/auth/context')) {throw new Error('Stopped request must not be sent')}

    if (++reads === 1) {await new Promise<void>(resolve => { release = resolve })}

    return Response.json(identity)
  })

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler = (name: string) => vi.mocked(ipcMain.handle).mock.calls.find(([channel]) => channel === name)![1]
  const event = { sender: { id: 101 } } as never
  const pending = handler('hermes:workspace:send')(event, 'https://cloud.example', scope, 'original', 'hello', 'withdrawn-request')
  const rejected = expect(pending).rejects.toThrow('semantier.workspace.user_stop.v1:withdrawn-request')
  await vi.waitFor(() => expect(release).toBeTypeOf('function'))
  await expect(handler('hermes:workspace:interrupt')(event, 'https://cloud.example', scope, 'original', 'withdrawn-request')).resolves.toMatchObject({ cancel_requested: true })
  release!()
  await rejected
  expect(fetch.mock.calls.every(([url]) => url.endsWith('/auth/context'))).toBe(true)
})


it('stops Native work by awaiting its original admission and cancelling that exact receipt once', async () => {
  let admit: ((value: Response) => void) | undefined
  let cancelled = false
  const admission = 'a'.repeat(32)

  const fetch = vi.fn(async (url: string) => {
    if (url.endsWith('/auth/context')) {return Response.json(identity)}

    if (url.endsWith('/api/winman/messages/canonical-a')) {return new Promise<Response>(resolve => { admit = resolve })}
    const receipt = { admission_id: admission, status: cancelled ? 'terminal' : 'queued', outcome: cancelled ? 'cancelled' : null }

    if (url.endsWith('/cancel')) { cancelled = true;

 return Response.json({ cancel_requested: true, receipt: { ...receipt, status:'terminal', outcome:'cancelled' } }) }

    if (url.includes('/api/winman/history/')) {return Response.json({ session_id:'canonical-a', bot_id:'bot-a',native_profile_id:'profile-a',canonical_session:{id:'canonical-a'},messages:[],admission_receipt:receipt })}
    throw new Error('Unexpected request '+url)
  })

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler = (name: string) => vi.mocked(ipcMain.handle).mock.calls.find(([channel]) => channel === name)![1]
  const event = { sender: { id: 102 } } as never
  const pending = handler('hermes:workspace:send-native')(event,'https://cloud.example',scope,'canonical-a','hello','native-request','binding')
  await vi.waitFor(() => expect(admit).toBeTypeOf('function'))
  const stopped = handler('hermes:workspace:interrupt')(event,'https://cloud.example',scope,'canonical-a','native-request')
  expect(cancelled).toBe(false)
  admit!(Response.json({ session_id:'canonical-a',bot_id:'bot-a',receipt:{admission_id:admission,status:'queued',outcome:null} }))
  await expect(stopped).resolves.toMatchObject({cancel_requested:true,request_id:'native-request'})
  await expect(pending).resolves.toMatchObject({admission_receipt:{admission_id:admission,status:'terminal',outcome:'cancelled'}})
  expect(fetch.mock.calls.filter(([url])=>url.endsWith('/api/winman/messages/canonical-a'))).toHaveLength(1)
  expect(fetch.mock.calls.filter(([url])=>url.endsWith('/cancel'))).toHaveLength(1)
  await expect(handler('hermes:workspace:interrupt')(event,'https://cloud.example',scope,'canonical-a','native-request')).resolves.toMatchObject({cancel_requested:false})
})

it('waits for File Sync to stop before logout can clear account cookies',async()=>{
 const order:string[]=[]

 const owned={fetch:vi.fn(async()=>{order.push('revoked');

return Response.json({})}),clearStorageData:vi.fn(async()=>{order.push('cookies')}),clearCache:vi.fn(async()=>{order.push('cache')})}

 vi.mocked(session.fromPartition).mockReturnValue(owned as never);vi.mocked(ipcMain.handle).mockClear()
 registerSemantierWorkspaceIpc(()=>{order.push('changed')},async()=>{order.push('sync-stopped')})
 const handler=vi.mocked(ipcMain.handle).mock.calls.find(([name])=>name==='hermes:workspace:logout')![1]
 await handler({} as never,'https://cloud.example')
 expect(order).toEqual(['sync-stopped','revoked','cookies','cache','changed'])
})
it('refuses logout before cookie mutation if the sync process cannot stop',async()=>{
 const owned={fetch:vi.fn(),clearStorageData:vi.fn(),clearCache:vi.fn()}
 vi.mocked(session.fromPartition).mockReturnValue(owned as never);vi.mocked(ipcMain.handle).mockClear()
 registerSemantierWorkspaceIpc(undefined,async()=>{throw new Error('child still alive')})
 const handler=vi.mocked(ipcMain.handle).mock.calls.find(([name])=>name==='hermes:workspace:logout')![1]
 await expect(handler({} as never,'https://cloud.example')).rejects.toThrow('child still alive')
 expect(owned.clearStorageData).not.toHaveBeenCalled()
})

it.each(['managed-devices','managed-device-consent','managed-device-revoke','managed-device-enroll'])('refuses a changed account before %s', async name => {
  const fetch=vi.fn().mockResolvedValue(Response.json({...identity,user:{...identity.user,user_id:'foreign'}}))
  vi.mocked(session.fromPartition).mockReturnValue({fetch} as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler=vi.mocked(ipcMain.handle).mock.calls.find(([channel])=>channel==='hermes:workspace:'+name)![1]
  await expect(handler({} as never,'https://cloud.example',scope,'device-a',['skills:sync'])).rejects.toThrow('changed')
  expect(fetch).toHaveBeenCalledTimes(1)
})

it('discards a device inventory received during an account switch', async () => {
  const fetch=vi.fn().mockResolvedValueOnce(Response.json(identity))
    .mockResolvedValueOnce(Response.json({included_windows_seats:2,devices:[{device_id:'private-device'}],additional_seat_checkout:'unavailable'}))
    .mockResolvedValueOnce(Response.json({...identity,user:{...identity.user,user_id:'foreign'}}))

  vi.mocked(session.fromPartition).mockReturnValue({fetch} as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler=vi.mocked(ipcMain.handle).mock.calls.find(([channel])=>channel==='hermes:workspace:managed-devices')![1]
  await expect(handler({} as never,'https://cloud.example',scope)).rejects.toThrow('changed')
  expect(fetch).toHaveBeenCalledTimes(3)
})

it('withholds a Project continuation response after the Workspace account changes', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(Response.json(identity))
    .mockResolvedValueOnce(Response.json({ project: { project_ref: 'private' } }))
    .mockResolvedValueOnce(Response.json({ ...identity, organization_id: 'org-b' }))

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler = vi.mocked(ipcMain.handle).mock.calls.find(([name]) => name === 'hermes:workspace:continue-project')![1]

  await expect(handler({} as never, 'https://cloud.example', scope, 'project:' + 'a'.repeat(32))).rejects.toThrow('changed')
  expect(fetch).toHaveBeenCalledTimes(3)
})

it('shares the signed default sidebar inventory with the actual native Main IPC', async () => {
  const { readScopedWorkspaceDesktop } = await import('./semantier-workspace-ipc')
  let release!: (value: Response) => void
  const first = new Promise<Response>(resolve => { release = resolve })

  const fetch = vi.fn().mockReturnValueOnce(first)
    .mockResolvedValueOnce(Response.json({ sessions: [{ key: 'main-a', title: 'Main' }] }))
    .mockResolvedValueOnce(Response.json(identity))

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  vi.mocked(ipcMain.handle).mockClear()
  registerSemantierWorkspaceIpc()
  const handler = vi.mocked(ipcMain.handle).mock.calls.find(([name]) => name === 'hermes:workspace:sessions')![1]

  const desktop = readScopedWorkspaceDesktop('https://cloud.example', scope,
    '/api/profiles/sessions/sidebar?recents_profile=default&recents_limit=40', 'default', scope)

  const registry = readScopedWorkspaceDesktop('https://cloud.example', scope, '/api/sessions', 'default', scope)
  const native = handler({} as never, 'https://cloud.example', scope)
  expect(fetch).toHaveBeenCalledTimes(1)
  release(Response.json(identity))
  const [a, b, c] = await Promise.all([native, desktop, registry])

  expect(c).toEqual(a)
  expect(a).toMatchObject({ sessions: [{ key: 'main-a', id: 'main-a', title: 'Main' }] })
  expect(b).toMatchObject({ recents: { sessions: a.sessions }, cron: { unavailable: true }, messaging: { unavailable: true } })
  expect(fetch).toHaveBeenCalledTimes(3)
})

it('binds the Operations read to the requested owner before and after the actual request', async () => {
  const { readScopedWorkspaceDesktop } = await import('./semantier-workspace-ipc')

  const fetch = vi.fn().mockResolvedValueOnce(Response.json(identity))
    .mockResolvedValueOnce(Response.json({ items: [], next_cursor: null }))
    .mockResolvedValueOnce(Response.json({ ...identity, organization_id: 'different' }))

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)

  await expect(readScopedWorkspaceDesktop('https://cloud.example', scope,
    '/api/work-items?limit=25', 'default', scope)).rejects.toThrow('changed')
  expect(fetch).toHaveBeenCalledTimes(3)
  expect(fetch.mock.calls[1][0]).toBe('https://cloud.example/api/work-items?limit=25')
  expect(fetch.mock.calls[1][1]).toMatchObject({ method: 'GET', redirect: 'error',
    headers: { 'X-Semantier-Workspace-Id': scope.workspaceId, 'X-Semantier-Organization-Id': scope.organizationId } })
})

it('checks the signed owner again before delivering Next-Prompt discovery', async () => {
  const { readScopedWorkspaceDesktop } = await import('./semantier-workspace-ipc')
  const task = 'context_aware_next_prompt'
  let current = identity

  const fetch = vi.fn(async (url: string) => {
    switch (new URL(url).pathname) {
      case '/auth/context': return Response.json(current)

      case '/api/hermes-config': return Response.json({ config: {} })

      case '/api/semantier-proxy/system/plugins':
        return Response.json({ plugins: [{
          id: task, sourceTier: 'workspace', enabled: true,
          rendererModule: {
            firstPartyPinned: true, sdkContract: 'hermes.plugin-sdk.v1', sha256: 'a'.repeat(64),
            path: 'desktop/plugin.js', routes: [], contributionRoutes: ['/chat']
          }
        }] })

      case '/api/hermes-proxy/api/cloud-provider/catalog':
        current = { ...identity, workspace: { id: 'changed' } }

        return Response.json({ object: 'list', organization_id: scope.organizationId, supported_purposes: [task] })

      default: throw new Error('Unexpected discovery route')
    }
  })

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)

  await expect(readScopedWorkspaceDesktop('https://cloud.example', scope, '/api/model/auxiliary', 'default'))
    .rejects.toThrow('changed')
  expect(fetch.mock.calls.filter(([url]) => url.endsWith('/auth/context'))).toHaveLength(2)
})

it('joins overlapping startup inventory reads and rejects a changed scope before delivery', async () => {
  const { readScopedWorkspaceDesktop } = await import('./semantier-workspace-ipc')
  let release!: (value: Response) => void
  const first = new Promise<Response>(resolve => { release = resolve })

  const fetch = vi.fn().mockReturnValueOnce(first)
    .mockResolvedValueOnce(Response.json({ sessions: [] }))
    .mockResolvedValueOnce(Response.json({ ...identity, organization_id: 'changed' }))
    .mockResolvedValueOnce(Response.json(identity))
    .mockResolvedValueOnce(Response.json({ sessions: [] }))
    .mockResolvedValueOnce(Response.json(identity))

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as unknown as ReturnType<typeof session.fromPartition>)
  const read = () => readScopedWorkspaceDesktop('https://cloud.example', scope, '/api/profiles/sessions/sidebar', 'default')
  const requests = [read(), read()]
  expect(fetch).toHaveBeenCalledTimes(1)
  release(Response.json(identity))
  const results = await Promise.allSettled(requests)
  expect(results.every(result => result.status === 'rejected' && /changed/.test(String(result.reason)))).toBe(true)
  expect(fetch).toHaveBeenCalledTimes(3)
  await expect(read()).resolves.toMatchObject({ recents: { sessions: [] } })
  expect(fetch).toHaveBeenCalledTimes(6)
})

it('starts distinct protected startup reads in sequence with fresh scope checks', async () => {
  const { readScopedWorkspaceDesktop } = await import('./semantier-workspace-ipc')
  let release!: (value: Response) => void
  const initial = new Promise<Response>(resolve => { release = resolve })
  let finishInventory!: (value: Response) => void
  const inventory = new Promise<Response>(resolve => { finishInventory = resolve })
  let inventoryReads = 0
  let identityReads = 0

  const fetch = vi.fn(async (input: string) => {
    if (new URL(input).pathname === '/auth/context') {
      identityReads += 1

      return identityReads === 1 ? initial : Response.json(identity)
    }

    inventoryReads += 1

    return inventoryReads === 1 ? inventory : Response.json({ sessions: [] })
  })

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)

  const origin = 'https://cloud.example'
  const sessions = () => readScopedWorkspaceDesktop(origin, scope, '/api/sessions', 'default')
  const profiles = () => readScopedWorkspaceDesktop(origin, scope, '/api/profiles/sessions', 'default')
  const first = sessions()
  const second = profiles()
  expect(identityReads).toBe(1)
  release(Response.json(identity))
  await vi.waitFor(() => expect(inventoryReads).toBe(1))
  expect(identityReads).toBe(1)
  finishInventory(Response.json({ sessions: [] }))
  await Promise.all([first, second])
  expect(identityReads).toBe(4)

  await sessions()
  expect(identityReads).toBe(6)
})

it('checks a freshly resolved registry scope and revalidates after the protected read', async () => {
  const { readScopedWorkspaceDesktop } = await import('./semantier-workspace-ipc')

  const fetch = vi.fn()
    .mockResolvedValueOnce(Response.json(identity))
    .mockResolvedValueOnce(Response.json({ sessions: [] }))
    .mockResolvedValueOnce(Response.json({ ...identity, organization_id: 'changed' }))

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  const origin = 'https://cloud.example'
  const read = (resolved: typeof scope) => readScopedWorkspaceDesktop(origin, scope, '/api/sessions', 'default', resolved)

  await expect(read({ ...scope, organizationId: 'other' })).rejects.toThrow('changed')
  expect(fetch).not.toHaveBeenCalled()
  await expect(read(scope)).rejects.toThrow('changed')
  expect(fetch.mock.calls.map(([url]) => new URL(url).pathname)).toEqual(['/auth/context', '/api/sessions', '/auth/context'])
})


it('identifies unsupported Gateway startup operations without excluding Cloud history', async () => {
  const { isUnsupportedWorkspaceStartupRequest } = await import('./semantier-workspace-ipc')

  expect(isUnsupportedWorkspaceStartupRequest('POST', '/api/sessions/owner-backfill')).toBe(true)
  expect(isUnsupportedWorkspaceStartupRequest('GET', '/api/status')).toBe(true)
  expect(isUnsupportedWorkspaceStartupRequest('GET', '/api/profiles/active')).toBe(true)
  expect(isUnsupportedWorkspaceStartupRequest('GET', '/api/cron/jobs')).toBe(true)
  expect(isUnsupportedWorkspaceStartupRequest('GET', '/api/sessions/main-a/timeline')).toBe(true)
  expect(isUnsupportedWorkspaceStartupRequest('GET', '/api/sessions/main-a/messages')).toBe(false)
  expect(isUnsupportedWorkspaceStartupRequest('GET', '/api/profiles/sessions/sidebar')).toBe(false)
})


it('shares overlapping registry Bot roster reads without retaining completed results', async () => {
  const { readScopedWorkspaceDesktop } = await import('./semantier-workspace-ipc')
  let release!: (response: Response) => void
  const gate = new Promise<Response>(resolve => { release = resolve })
  const profile = { name: 'bot-a', path: '/owned-profile' }
  const roster = () => Response.json({ bot_id: 'bot-a', native_profile_id: profile.path, profile })

  const fetch = vi.fn().mockReturnValueOnce(gate)
    .mockResolvedValueOnce(roster()).mockResolvedValueOnce(Response.json(identity))
    .mockResolvedValueOnce(Response.json(identity)).mockResolvedValueOnce(roster())
    .mockResolvedValueOnce(Response.json(identity))

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  const read = () => readScopedWorkspaceDesktop('https://cloud.example', scope, '/api/profiles', 'default', scope)
  const first = read()
  const second = read()

  expect(fetch).toHaveBeenCalledTimes(1)
  release(Response.json(identity))
  expect(await Promise.all([first, second])).toEqual([
    { profiles: [{ ...profile, runtime_bot_id: 'bot-a', native_profile_id: profile.path }] },
    { profiles: [{ ...profile, runtime_bot_id: 'bot-a', native_profile_id: profile.path }] }
  ])
  expect(fetch.mock.calls.map(([url]) => new URL(url).pathname)).toEqual(['/auth/context', '/api/winman', '/auth/context'])
  await read()
  expect(fetch).toHaveBeenCalledTimes(6)
})

it('launches a local Cloud turn through Chat and returns its committed Workspace history', async () => {
  const message = 'Continue locally'
  const requestIdentity = 'retained-local-request'

  const executionRef = createHash('sha256')
    .update(JSON.stringify([scope.userId, scope.workspaceId, scope.organizationId, 'original', requestIdentity]))
    .digest('hex').slice(0, 32)

  const history = { sessionId: 'original', messages: [
    { messageId: '1', role: 'user', text: message, metadata: {
      durable_request_id: requestIdentity, durable_request_hash: createHash('sha256').update(message).digest('hex')
    } },
    { messageId: '2', role: 'assistant', text: 'Local reply' }
  ] }

  const fetch = vi.fn(async (url: string) => {
    if (url.endsWith('/auth/context')) {return Response.json(identity)}

    if (url.includes('/worker-completion/')) {return new Response(null, { status: 404 })}

    if (url.endsWith('/worker-assignment')) {
      return Response.json({ session_id: 'workspace-a:original', execution_id: 'cloud:' + executionRef,
        owner_epoch: 1, generation: 0, launch: { model: 'model', account_id: 'payer', revision: 'pinned' } })
    }

    if (url.includes('/api/history?')) {return Response.json(history)}
    throw new Error('Unexpected request: ' + url)
  })

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  vi.mocked(ipcMain.handle).mockClear()
  vi.mocked(launchCloudWorkerTurn).mockResolvedValue({ final_response: 'Local reply' })

  const resolveLocal = vi.fn(async () => ({
    python: 'python', cwd: '/source', home: '/profile', workDir: '/workspace', env: {}
  }))

  registerSemantierWorkspaceIpc(undefined, undefined, undefined, undefined, resolveLocal)
  const handler = vi.mocked(ipcMain.handle).mock.calls.find(([name]) => name === 'hermes:workspace:send')![1]

  await expect(handler({ sender: { id: 99 } } as never, 'https://cloud.example', scope,
    'original', message, requestIdentity)).resolves.toEqual(history)
  const launch = vi.mocked(launchCloudWorkerTurn).mock.calls.at(-1)![0]

  expect(launch.turn).toMatchObject({ text: message, api_key: null, user_id: scope.userId })
  expect(launch.worker.bootstrap(71)).toMatchObject({
    request_identity: requestIdentity, scope: { execution_id: 'cloud:' + executionRef, pid: 71 }
  })
  expect(resolveLocal).toHaveBeenCalledWith('https://cloud.example', scope)
  expect(fetch.mock.calls.every(([url]) => !url.endsWith('/api/send-stream'))).toBe(true)
})


it('recovers a completed Cloud turn without launching another worker', async () => {
  const requestIdentity = 'recover-turn'
  const message = 'Continue'
  const requestHash = createHash('sha256').update(message).digest('hex')
  const answer = 'Already completed'

  const receipt = { request_id: requestIdentity, request_hash: requestHash,
    answer_hash: createHash('sha256').update(answer).digest('hex'), user_message_id: '1', assistant_message_id: '2' }

  const history = { sessionId: 'original', messages: [
    { messageId: '1', role: 'user', text: message, metadata: {
      durable_request_id: requestIdentity, durable_request_hash: requestHash
    } },
    { messageId: '2', role: 'assistant', text: answer }
  ] }

  const fetch = vi.fn(async (url: string) => {
    if (url.endsWith('/auth/context')) {return Response.json(identity)}

    if (url.includes('/worker-completion/')) {return Response.json(receipt)}

    if (url.includes('/api/history?')) {return Response.json(history)}
    throw new Error('Unexpected request: ' + url)
  })

  vi.mocked(session.fromPartition).mockReturnValue({ fetch } as never)
  vi.mocked(ipcMain.handle).mockClear()
  const resolveLocal = vi.fn()
  registerSemantierWorkspaceIpc(undefined, undefined, undefined, undefined, resolveLocal)
  const handler = vi.mocked(ipcMain.handle).mock.calls.find(([name]) => name === 'hermes:workspace:send')![1]
  const event = { sender: { id: 100 } } as never

  await expect(handler(event, 'https://cloud.example', scope, 'original', message, requestIdentity)).resolves.toEqual(history)
  await expect(handler(event, 'https://cloud.example', scope, 'original', 'Changed', requestIdentity))
    .rejects.toThrow('does not match')
  expect(resolveLocal).not.toHaveBeenCalled()
})

it('stops the local Cloud worker before changing the FileX account', async () => {
  const executionRef = createHash('sha256')
    .update(JSON.stringify([scope.userId, scope.workspaceId, scope.organizationId, 'original', 'request-stop']))
    .digest('hex').slice(0, 32)

  const order: string[] = []

  const fetch = vi.fn(async (url: string) => {
    if (url.endsWith('/auth/context')) {return Response.json(identity)}

    if (url.includes('/worker-completion/')) {return new Response(null, { status: 404 })}

    if (url.endsWith('/worker-assignment')) {
      return Response.json({ session_id: 'workspace-a:original', execution_id: 'cloud:' + executionRef,
        owner_epoch: 1, generation: 0, launch: { model: 'model', account_id: 'payer', revision: 'pinned' } })
    }

    if (url.endsWith('/auth/logout')) {
      order.push('logout')

      return Response.json({})
    }

    throw new Error('Unexpected request: ' + url)
  })

  vi.mocked(session.fromPartition).mockReturnValue({ fetch,
    clearStorageData: vi.fn().mockResolvedValue(undefined), clearCache: vi.fn().mockResolvedValue(undefined) } as never)
  vi.mocked(ipcMain.handle).mockClear()
  let ready!: () => void
  const started = new Promise<void>(resolve => {ready = resolve})
  vi.mocked(launchCloudWorkerTurn).mockImplementationOnce(({ signal }) => new Promise((_resolve, reject) => {
    signal?.addEventListener('abort', () => {
      order.push('worker stopped')
      reject(new Error('stopped'))
    }, { once: true })
    ready()
  }))
  registerSemantierWorkspaceIpc(undefined, async () => {order.push('FileX account change')}, undefined, undefined,
    async () => ({ python: 'python', cwd: '/source', home: '/profile', workDir: '/workspace', env: {} }))
  const handler = (name: string) => vi.mocked(ipcMain.handle).mock.calls.find(([key]) => key === 'hermes:workspace:' + name)![1]
  const event = { sender: { id: 101 } } as never

  const turn = expect(handler('send')(event, 'https://cloud.example', scope, 'original', 'hello', 'request-stop'))
    .rejects.toThrow('request-stop')

  await started
  await handler('logout')(event, 'https://cloud.example')
  await turn
  expect(order).toEqual(['worker stopped', 'FileX account change', 'logout'])
})

it('retires an admitted but unstarted Cloud worker before sign-out', async () => {
  const requestId = 'stop-in-admission'

  const executionRef = createHash('sha256')
    .update(JSON.stringify([scope.userId, scope.workspaceId, scope.organizationId, 'original', requestId]))
    .digest('hex').slice(0, 32)

  const order: string[] = []
  let reachedAdmission!: () => void
  let finishAdmission!: () => void
  const started = new Promise<void>(resolve => { reachedAdmission = resolve })
  const pending = new Promise<void>(resolve => { finishAdmission = resolve })

  const fetch = vi.fn(async (url: string, init: RequestInit) => {
    if (url.endsWith('/auth/context')) { return Response.json(identity) }

    if (url.includes('/worker-completion/')) { return new Response(null, { status: 404 }) }

    if (url.endsWith('/worker-assignment')) {
      reachedAdmission()
      await pending

      return Response.json({ session_id: 'workspace-a:original', execution_id: 'cloud:' + executionRef,
        owner_epoch: 1, generation: 0, launch: { model: 'model', account_id: 'payer', revision: 'pinned' } })
    }

    if (url.endsWith('/worker-receipts')) {
      expect(JSON.parse(String(init.body))).toMatchObject({ sequence: 1, operation: 'execution.finish', payload: {} })
      order.push('retired')

      return Response.json({ status: 'terminal' })
    }

    if (url.endsWith('/auth/logout')) {
      order.push('logout')

      return Response.json({})
    }

    throw new Error('Unexpected request: ' + url)
  })

  vi.mocked(session.fromPartition).mockReturnValue({
    fetch, clearStorageData: vi.fn().mockResolvedValue(undefined), clearCache: vi.fn().mockResolvedValue(undefined)
  } as never)
  vi.mocked(ipcMain.handle).mockClear()
  vi.mocked(launchCloudWorkerTurn).mockClear()
  registerSemantierWorkspaceIpc(undefined, async () => { order.push('FileX account change') }, undefined, undefined,
    async () => ({ python: 'python', cwd: '/source', home: '/profile', workDir: '/workspace', env: {} }))
  const handler = (name: string) => vi.mocked(ipcMain.handle).mock.calls.find(([key]) => key === 'hermes:workspace:' + name)![1]
  const event = { sender: { id: 102 } } as never

  const turn = expect(handler('send')(event, 'https://cloud.example', scope, 'original', 'hello', requestId))
    .rejects.toThrow(requestId)

  await started
  const logout = handler('logout')(event, 'https://cloud.example')

  finishAdmission()
  await Promise.all([turn, logout])
  expect(launchCloudWorkerTurn).not.toHaveBeenCalled()
  expect(order).toEqual(['retired', 'FileX account change', 'logout'])
})


it('does not launch a local Cloud worker or normal stream for a signed SITREP', async () => {
  const requestIdentity = 'report-one'
  const digest = 'a'.repeat(64)
  const message = '/sitrep all ' + digest
  const history = {sessionId:'original',messages:[
    {messageId:'1',role:'user',text:message,metadata:{durable_request_id:requestIdentity}},
    {messageId:'2',role:'assistant',text:'Verified report',metadata:{sitrep_request_id:requestIdentity,model_ran:false,sitrep_report:{request_ref:requestIdentity}}}
  ]}
  const posts: string[] = []
  const fetch = vi.fn(async (url:string, init?:RequestInit) => {
    if (url.endsWith('/auth/context')) {return Response.json(identity)}
    if (init?.method === 'POST') {
      posts.push(new URL(url).pathname)
      expect(new URL(url).pathname).toBe('/api/sessions/original/chat')
      expect(JSON.parse(String(init.body))).toEqual({message,requestIdentity,tool_action:{name:'agent_sitrep',arguments:{target:'all',membership_sha256:digest}}})
      return Response.json({ok:true,session_id:'original',receipt_kind:'agent-sitrep-v1',request_id:requestIdentity,model_ran:false})
    }
    if (url.includes('/api/history?')) {return Response.json(history)}
    throw new Error('Unexpected request '+url)
  })
  vi.mocked(session.fromPartition).mockReturnValue({fetch} as never)
  vi.mocked(ipcMain.handle).mockClear()
  vi.mocked(launchCloudWorkerTurn).mockClear()
  const resolveLocal=vi.fn(async()=>({python:'python',cwd:'/source',home:'/profile',workDir:'/workspace',env:{}}))
  registerSemantierWorkspaceIpc(undefined,undefined,undefined,undefined,resolveLocal)
  const handler=vi.mocked(ipcMain.handle).mock.calls.find(([name])=>name==='hermes:workspace:send')![1]
  await expect(handler({sender:{id:99}} as never,'https://cloud.example',scope,'original',message,requestIdentity)).resolves.toEqual(history)
  expect(posts).toEqual(['/api/sessions/original/chat'])
  expect(resolveLocal).not.toHaveBeenCalled()
  expect(launchCloudWorkerTurn).not.toHaveBeenCalled()
})

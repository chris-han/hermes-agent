import { expect, it, vi } from 'vitest'

import { createSemantierWorkspaceClient, requireWorkspaceCompletion, workspaceDesktopRead, workspaceTranscript } from './semantier-workspace-client'

it('refuses insecure remote origins and URL credentials', () => {
  for (const origin of ['http://cloud.example', 'https://user:secret@cloud.example', 'https://cloud.example/other']) {
    expect(() => createSemantierWorkspaceClient(origin, fetch)).toThrow()
  }
})

it('opens the exact signed SessionDB session and refuses a different owner projection', async () => {
  const transport = vi.fn<typeof fetch>().mockImplementation(async () => Response.json({
    ok: true,
    payload: {
      sessionKey: 'session_owned', status: 'idle',
      sessions: [{ key: 'session_owned', label: 'Tender review', updatedAt: 1700000000000 }],
    },
  }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)

  await expect(workspaceDesktopRead(client, '/api/sessions/session_owned')).resolves.toMatchObject({
    id: 'session_owned',
    title: 'Tender review',
    profile: 'default',
    last_active: 1700000000,
  })
  await expect(workspaceDesktopRead(client, '/api/sessions/session_foreign')).rejects.toMatchObject({ statusCode: 404 })
  expect(transport.mock.calls.map(([url]) => url)).toEqual([
    'https://cloud.example/api/session-status?sessionKey=session_owned&owner=sessiondb',
    'https://cloud.example/api/session-status?sessionKey=session_foreign&owner=sessiondb',
  ])
})

it('projects confirmed model identity only from exact signed retained-session detail', async () => {
  const scope = { userId: 'user-a', workspaceId: 'work-a', organizationId: 'org-a' }
  const detail = { id: 'session_owned', session_id: 'session_owned', modelConfirmed: true, model: 'm', modelProvider: 'p' }
  let current: Record<string, unknown> = detail
  let detailStatus = 200
  const transport = vi.fn<typeof fetch>().mockImplementation(async input =>
    String(input).includes('/api/session-status') ? Response.json({
      ok: true, payload: { sessionKey: 'session_owned', status: 'idle', sessions: [{ key: 'session_owned' }] }
    }) : Response.json(current, { status: detailStatus }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const read = () => workspaceDesktopRead(client, '/api/sessions/session_owned', 'default', scope)
  await expect(read()).resolves.toMatchObject(detail)
  expect(transport).toHaveBeenCalledWith('https://cloud.example/api/hermes-proxy/api/sessions/session_owned',
    expect.objectContaining({ method: 'GET', headers: expect.objectContaining({
      'X-Semantier-User-Id': scope.userId, 'X-Semantier-Workspace-Id': scope.workspaceId,
      'X-Semantier-Organization-Id': scope.organizationId
    }) }))
  for (const invalid of [{ ...detail, id: 'session_foreign' }, { ...detail, session_id: 'session_foreign' },
    { ...detail, modelConfirmed: false }, { ...detail, modelConfirmed: undefined }, { ...detail, modelProvider: '' }]) {
    current = invalid
    const result = await read()
    expect(result).toMatchObject({ id: 'session_owned' })
    expect(result).not.toHaveProperty('model')
    expect(result).not.toHaveProperty('modelProvider')
    expect(result).not.toHaveProperty('modelConfirmed')
  }
  detailStatus = 404
  expect(await read()).not.toHaveProperty('model')
  detailStatus = 403
  await expect(read()).rejects.toMatchObject({ statusCode: 403 })
})
it('does not adopt a foreign history placeholder as the requested session', async () => {
  const transport = vi.fn<typeof fetch>().mockResolvedValue(new Response(JSON.stringify({ sessionId: 'new', messages: [] })))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(client.history('session_original')).rejects.toMatchObject({ statusCode: 404 })
})

it('does not retry an uncertain send and retains its request identity', async () => {
  const transport = vi.fn<typeof fetch>().mockRejectedValue(new TypeError('Connection lost'))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(client.send('session_original', 'Hello', 'request-001')).rejects.toThrow('Connection lost')
  expect(transport).toHaveBeenCalledTimes(1)
  const [url, options] = transport.mock.calls[0]
  expect(url).toBe('https://cloud.example/api/send-stream')
  expect(options).toMatchObject({ credentials: 'include', redirect: 'error', method: 'POST' })
  expect(JSON.parse(String(options?.body))).toMatchObject({ sessionKey: 'session_original', requestIdentity: 'request-001', idempotencyKey: 'request-001' })
})

it('marks revoked authentication for recovery without retry', async () => {
  const transport = vi.fn<typeof fetch>().mockResolvedValue(new Response('', { status: 403 }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(client.identity()).rejects.toMatchObject({ statusCode: 403, needsWorkspaceLogin: true })
  expect(transport).toHaveBeenCalledTimes(1)
})

it('projects server conversation and message IDs without replacement or precision loss', async () => {
  const history = { sessionId: 'session_original', messages: [
    { messageId: '204', role: 'assistant', text: 'Reminder', timestamp: 1794102384000, metadata: { author_bot_id: 'bot_a' } },
    { messageId: '9007199254740993', role: 'user', text: 'Hello' }
  ] }

  const rows = workspaceTranscript(history)
  expect(rows[0]).toMatchObject({ messageId: '204', row_id: 204, content: 'Reminder', timestamp: 1794102384, display_metadata: { author_bot_id: 'bot_a' } })
  expect(rows[1].messageId).toBe('9007199254740993')
  expect(rows[1]).not.toHaveProperty('row_id')
  const transport = vi.fn<typeof fetch>().mockResolvedValue(new Response(JSON.stringify(history)))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const page = await workspaceDesktopRead(client, '/api/sessions/session_original/messages?order=latest')
  expect(page).toMatchObject({ session_id: 'session_original', total: 2 })
  transport.mockImplementationOnce(async () => Response.json(history))
  await expect(workspaceDesktopRead(client, '/api/sessions/session_original/messages?order=latest&limit=1')).resolves.toMatchObject({
    session_id: 'session_original', total: 2,
    messages: [{ messageId: '9007199254740993', session_id: 'session_original' }],
    pagination: { order: 'latest', limit: 1, offset: 0, returned: 1 },
  })
  await expect(workspaceDesktopRead(client, '/api/config/private')).rejects.toMatchObject({ statusCode: 404 })
})

it('requires the actual completed SSE terminal and rejects failed or uncertain outcomes', async () => {
  await expect(requireWorkspaceCompletion(new Response('event: done\r\ndata: {"state":"complete"}\r\n\r\n'))).resolves.toBeUndefined()
  await expect(requireWorkspaceCompletion(new Response('event: done\ndata: {"state":"error"}\n\n'))).rejects.toThrow('failed')
  await expect(requireWorkspaceCompletion(new Response('event: delta\ndata: {"text":"unfinished"}\n\n'))).rejects.toThrow('uncertain')
})

it.each([
  'conversation_' + 'a'.repeat(32), 'conversation_uiactivity24112c46681796830551226',
  'corechat_retained_job',
])('reads activity only for the exact signed Core history turn in %s', async (sessionId) => {
  const transport = vi.fn<typeof fetch>()
    .mockResolvedValueOnce(Response.json({ sessionId, messages: [{ messageId: 'run:user', linkedAttemptId: 'run', role: 'user' }] }))
    .mockResolvedValueOnce(Response.json({ conversation_id: sessionId, turn_id: 'run', state: 'uncertain', observations: { items: [{ duration_ms: 172 }] } }))

  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(workspaceDesktopRead(client, `/api/sessions/${sessionId}/messages?order=latest&inspect_activity=1`))
    .resolves.toMatchObject({ core_history: true, core_activity: { turnId: 'run', items: [{ duration_ms: 172 }] } })
  expect(transport.mock.calls[1][0]).toBe('https://cloud.example/api/conversation-history/' + sessionId + '/turns/run/inspection')
  transport.mockResolvedValueOnce(Response.json({ conversation_id: 'foreign', turn_id: 'run', observations: { items: [] } }))
  await expect(client.coreActivity(sessionId, 'run')).resolves.toBeUndefined()
})

it.each([
  { sessionId: 'session_native', messageId: 'run:user' },
  { sessionId: 'corechat_retained_job', messageId: 'another-turn:user' }
])('does not attach Core evidence to an unbound or native history row', async ({ sessionId, messageId }) => {
  const transport = vi.fn<typeof fetch>().mockResolvedValueOnce(Response.json({
    sessionId, messages: [{ messageId, linkedAttemptId: 'run', role: 'user' }]
  }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)

  const page = await workspaceDesktopRead(client, `/api/sessions/${sessionId}/messages?order=latest&inspect_activity=1`)
  expect(page).not.toHaveProperty('core_activity')
  expect(transport).toHaveBeenCalledTimes(1)
})

it.each(['Wingman', 'Custom Wing'])('projects the server-selected Bot label %s and canonical chat', async displayName => {
  const profile = { name: 'winman-server', path: 'profile-server', display_name: displayName, ui_meta: { 'hermes-bots': { title: displayName } },
    canonical_session: { id: 'canonical-server', resolved_id: 'canonical-server' } }

  const transport = vi.fn<typeof fetch>().mockResolvedValue(Response.json({
    bot_id: 'bot-server', native_profile_id: 'profile-server', profile, bot_mode_protocol: true
  }))

  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(workspaceDesktopRead(client, '/api/profiles')).resolves.toMatchObject({
    profiles: [{ ...profile, runtime_bot_id: 'bot-server', native_profile_id: 'profile-server' }],
    bot_mode_protocol: true
  })
  expect(transport).toHaveBeenCalledWith('https://cloud.example/api/winman', expect.objectContaining({ method: 'GET' }))
  expect(transport).toHaveBeenCalledTimes(1)
})

it('keeps canonical Native history IDs and refuses another conversation', async () => {
  const snapshot = { session_id: 'canonical-a', canonical_session: { id: 'canonical-a' },
    bot_id: 'bot-a', native_profile_id: 'native-a', messages: [{ row_id: 44, role: 'assistant', content: 'Native reply', timestamp: 10 }] }

  const transport = vi.fn<typeof fetch>().mockImplementation(async () => Response.json(snapshot))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(client.nativeHistory('canonical-a')).resolves.toEqual(snapshot)
  await expect(client.nativeHistory('foreign')).rejects.toThrow('canonical')
  expect(transport.mock.calls[0][0]).toBe('https://cloud.example/api/winman/history/canonical-a')
})

it('uses server-owned keyset cursors without changing conversation identity', async () => {
  const transport = vi.fn<typeof fetch>().mockResolvedValue(Response.json({ sessionId: 'original', messages: [], nextCursor: '218', hasMore: false }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(client.history('original', '218')).resolves.toMatchObject({ sessionId: 'original', nextCursor: '218', messages: [] })
  expect(transport.mock.calls[0][0]).toBe('https://cloud.example/api/history?sessionKey=original&afterId=218')
  await expect(client.history('original', '218&other=1')).rejects.toThrow('Invalid message cursor')
  expect(transport).toHaveBeenCalledTimes(1)
})

it('addresses retained SessionDB history explicitly and preserves the Core history owner', async () => {
  const transport = vi.fn<typeof fetch>().mockImplementation(async input => {
    const url = new URL(String(input))
    return Response.json({ sessionId: url.searchParams.get('sessionKey'), messages: [] })
  })
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)

  await client.history('session_original', '218')
  await client.history('conversation_original')

  expect(transport.mock.calls.map(([url]) => url)).toEqual([
    'https://cloud.example/api/history?sessionKey=session_original&afterId=218&owner=sessiondb',
    'https://cloud.example/api/history?sessionKey=conversation_original',
  ])
})

it('ensures only the server canonical Chat with an empty JSON request and no POST retry', async () => {
  const response={bot_id:'bot_a',native_profile_id:'/owned/winman-a',profile:{name:'winman-a',path:'/owned/winman-a',canonical_session:{id:'canonical-a'}}}
  const transport=vi.fn<typeof fetch>().mockResolvedValueOnce(Response.json(response)).mockRejectedValueOnce(new TypeError('lost response'))
  const client=createSemantierWorkspaceClient('https://cloud.example',transport)
  await expect(client.ensureWingmanChat()).resolves.toEqual(response)
  expect(transport.mock.calls[0]).toMatchObject(['https://cloud.example/api/winman',{method:'POST',body:'{}',credentials:'include',redirect:'error'}])
  await expect(client.ensureWingmanChat()).rejects.toThrow('lost response')
  expect(transport).toHaveBeenCalledTimes(2)
})

it('retains the server Main binding and Native request identity without retrying a lost send', async () => {
  const transport=vi.fn<typeof fetch>().mockResolvedValueOnce(Response.json({binding_id:'server-token',original_conversation:{session_key:'main-a'}}))
    .mockRejectedValueOnce(new TypeError('Connection lost'))

  const client=createSemantierWorkspaceClient('https://cloud.example',transport)
  await expect(client.bindNativeContext('canonical-a','main-a')).resolves.toMatchObject({binding_id:'server-token'})
  await expect(client.sendNative('canonical-a','Hello','same-request','server-token')).rejects.toThrow('Connection lost')
  expect(transport).toHaveBeenCalledTimes(2)
  expect(JSON.parse(String(transport.mock.calls[1][1]?.body))).toEqual({text:'Hello',request_id:'same-request',binding_id:'server-token'})
})

it('reconciles a completed Native admission by reads and refuses an unknown outcome', async () => {
  const { requireNativeCompletion }=await import('./semantier-workspace-client')
  const id='a'.repeat(32)
  const snapshot={session_id:'canonical-a',canonical_session:{id:'canonical-a'},bot_id:'bot-a',native_profile_id:'profile-a',messages:[],admission_receipt:{admission_id:id,status:'terminal' as const,outcome:'completed'}}
  const nativeHistory=vi.fn().mockResolvedValue(snapshot)
  await expect(requireNativeCompletion({nativeHistory},'canonical-a',id)).resolves.toEqual(snapshot)
  expect(nativeHistory).toHaveBeenCalledExactlyOnceWith('canonical-a',id)
  nativeHistory.mockResolvedValue({...snapshot,admission_receipt:{admission_id:id,status:'unknown',outcome:null}})
  await expect(requireNativeCompletion({nativeHistory},'canonical-a',id)).rejects.toThrow('unknown')
  expect(nativeHistory).toHaveBeenCalledTimes(2)
})

it('projects real configured BYOK and managed rows without copying credentials or entitlements', async () => {
  const query = { discovery_contract: 'provider-query-v1', providers: [{slug:'openai',name:'OpenAI',authenticated:true,models:['returned-model'],discovery_state:'fresh',discovery_source_id:'opaque',discovery_fetched_at:'2026-11-08T00:00:00Z'}] }
  const transport = vi.fn<typeof fetch>().mockImplementation(async url => new Response(JSON.stringify(String(url).includes('available-models') ? query : String(url).includes('catalog') ? {object:'list',data:[{id:'managed-profile',capabilities:{},request_parameters:{}}]} : {activeProvider:'openai',activeModel:'returned-model'})))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const result = await workspaceDesktopRead(client, '/api/model/options?query_only=1&refresh=1') as any
  expect(result.discovery_contract).toBe('provider-query-v1')
  expect(result.providers[0]).toMatchObject({slug:'openai',models:['returned-model']})
  expect(result.providers[0].eligible_models).toBeUndefined()
  expect(result.providers[1]).toMatchObject({slug:'semantier-cloud',models:['managed-profile'],eligible_models:['managed-profile']})
  expect(transport.mock.calls.map(([url])=>String(url))).toContain('https://cloud.example/api/hermes-proxy/api/available-models?provider=configured&refresh=true')
})

it('keeps provider identity and native credential pointers in an explicit Main save; never copies a key', async () => {
  const transport = vi.fn<typeof fetch>().mockImplementation(async (_url, init) => new Response(JSON.stringify(init?.method === 'PATCH' ? {ok:true} : {config:{providers:{openai:{base_url:'https://api.openai.com/v1',key_env:'OPENAI_API_KEY',api_key:'[configured]'}}}})))
  const client = createSemantierWorkspaceClient('https://cloud.example',transport)
  await expect(client.setMainModel({scope:'main',provider:'openai',model:'actual-model'},{userId:'a',workspaceId:'wa',organizationId:'org'})).resolves.toMatchObject({ok:true,provider:'openai',model:'actual-model'})
  const [,options] = transport.mock.calls[1]
  expect(options?.method).toBe('PATCH')
  expect(JSON.parse(String(options?.body))).toMatchObject({expected_scope:{user_id:'a',workspace_id:'wa',organization_id:'org'},config:{model:{provider:'openai',default:'actual-model',key_env:'OPENAI_API_KEY',api_key:''}}})
  await expect(client.setMainModel({scope:'main',provider:'openai',model:'actual-model',api_key:'forbidden'},{userId:'a',workspaceId:'wa',organizationId:'org'})).rejects.toThrow()
  expect(transport).toHaveBeenCalledTimes(2)
})

const nextPromptId = 'context_aware_next_prompt'

const workspacePlugin = {
  id: nextPromptId, sourceTier: 'workspace', enabled: true,
  rendererModule: {
    firstPartyPinned: true, sdkContract: 'hermes.plugin-sdk.v1', path: 'desktop/plugin.js',
    sha256: 'c81f2b51dbe017608c58ca16df2df3b9114fbc07ff0bd25ea48a75f6c4e9f44f', routes: [], contributionRoutes: ['/chat']
  }
}

const auxScope = { userId: 'a', workspaceId: 'wa', organizationId: 'org' }

const auxCatalog = {
  object: 'list', organization_id: 'org', supported_purposes: [nextPromptId],
  data: [{ id: 'advisory', account_id: 'payer', revision: 'r1' }]
}

function workspaceAuxiliary(inventory: () => Response, catalog: () => unknown = () => auxCatalog) {
  const transport = vi.fn<typeof fetch>().mockImplementation(async input => {
    switch (new URL(String(input)).pathname) {
      case '/api/hermes-config':
        // Inference config may still claim opt-in and contain a stale task after revocation.
        return Response.json({ config: {
          model: { provider: 'semantier-cloud', default: 'foreground' },
          plugins: { enabled: [nextPromptId] },
          auxiliary: { [nextPromptId]: { provider: 'custom', model: 'stale' } }
        } })

      case '/api/semantier-proxy/system/plugins': return inventory()

      case '/api/hermes-proxy/api/cloud-provider/catalog': return Response.json(catalog())

      default: throw new Error('Unexpected auxiliary read')
    }
  })

  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const read = () => workspaceDesktopRead(client, '/api/model/auxiliary', 'default', auxScope)

  return { client, read, transport }
}

it('lists opted-in Next-Prompt as explicitly unconfigured and reads its authoritative assignment', async () => {
  const task = nextPromptId
  let enabled = true
  let selected = false

  const { read, transport } = workspaceAuxiliary(
    () => Response.json({ plugins: [{ ...workspacePlugin, enabled }] }),
    () => ({ ...auxCatalog, assignments: { auxiliary: { [task]: selected
      ? { provider: 'semantier-cloud', model: 'advisory', account_id: 'payer', revision: 'r1' } : null } } })
  )

  await expect(read()).resolves.toMatchObject({ tasks: [{ task, model: '', provider: '', managed_explicit: true }] })
  selected = true
  await expect(read()).resolves.toMatchObject({ tasks: [{ task, model: 'advisory', provider: 'semantier-cloud', managed_explicit: true }] })
  enabled = false
  await expect(read()).resolves.toMatchObject({ tasks: [] })
  const calls = transport.mock.calls.filter(([url]) => String(url).endsWith('/system/plugins'))
  expect(calls).toHaveLength(3)

  for (const [, init] of calls) {
    expect(init).toMatchObject({
      method: 'GET', credentials: 'include', cache: 'no-store', redirect: 'error',
      headers: { 'X-Semantier-User-Id': 'a', 'X-Semantier-Workspace-Id': 'wa', 'X-Semantier-Organization-Id': 'org' }
    })
  }

  expect(transport.mock.calls.filter(([url]) => String(url).endsWith('/catalog'))).toHaveLength(2)
})

it.each<[string, unknown]>([
  ['absent', {}],
  ['missing plugin', { plugins: [] }],
  ['foreign task', { plugins: [{ ...workspacePlugin, id: 'other' }] }],
  ['application tier', { plugins: [{ ...workspacePlugin, sourceTier: 'application' }] }],
  ['ambiguous', { plugins: [workspacePlugin, { ...workspacePlugin, enabled: false }] }],
  ['disabled', { plugins: [{ ...workspacePlugin, enabled: false }] }],
  ['malformed enable', { plugins: [{ ...workspacePlugin, enabled: 'true' }] }],
  ['missing declaration', { plugins: [{ ...workspacePlugin, rendererModule: null }] }],
  ...[{ firstPartyPinned: false }, { firstPartyPinned: 'true' }, { sdkContract: 'unknown' }, { sha256: 'invalid' }]
    .map<[string, unknown]>(change => [JSON.stringify(change), { plugins: [{ ...workspacePlugin, rendererModule: { ...workspacePlugin.rendererModule, ...change } }] }])
])('excludes Next-Prompt for %s inventory despite inference opt-in', async (_label, inventory) => {
  const { read, transport } = workspaceAuxiliary(() => Response.json(inventory))

  await expect(read()).resolves.toMatchObject({ tasks: [] })
  expect(transport.mock.calls.some(([url]) => String(url).endsWith('/catalog'))).toBe(false)
})

it.each([401, 403, 404])('propagates a refused Next-Prompt inventory read (%i)', async status => {
  const { read, transport } = workspaceAuxiliary(() => new Response(null, { status }))
  await expect(read()).rejects.toMatchObject({ statusCode: status })
  expect(transport.mock.calls.some(([url]) => String(url).endsWith('/catalog'))).toBe(false)
})

it('keeps Next-Prompt gated by the signed scope and supported purpose', async () => {
  let catalog = { ...auxCatalog, supported_purposes: ['vision'] }
  const { client, read } = workspaceAuxiliary(() => Response.json({ plugins: [workspacePlugin] }), () => catalog)

  await expect(read()).resolves.toMatchObject({ tasks: [] })
  catalog = { ...auxCatalog, organization_id: 'foreign' }
  await expect(read()).resolves.toMatchObject({ tasks: [] })
  catalog = auxCatalog
  await expect(workspaceDesktopRead(client, '/api/model/auxiliary', 'default')).resolves.toMatchObject({ tasks: [] })
})

it('saves the explicit scoped Next-Prompt selection with the unique authorized managed profile', async () => {
  const scope = {userId:'a',workspaceId:'wa',organizationId:'org'}
  const task = 'context_aware_next_prompt'
  const body = {scope:'auxiliary',task,provider:'semantier-cloud',model:'advisory',account_id:'payer',revision:'r1'}
  let changed = false
  let duplicate = false
  const profile = {id:'advisory',account_id:'payer',revision:'r1'}
  const transport = vi.fn<typeof fetch>().mockImplementation(async (url,init) => {
    if (String(url).endsWith('/auth/context')) {return Response.json({authenticated:true,user:{user_id:changed?'foreign':'a',workspace_id:'wa'},workspace:{id:'wa'},organization_id:'org'})}
    if (String(url).includes('catalog')) {return Response.json({object:'list',organization_id:'org',supported_purposes:[task],data:duplicate?[profile,profile]:[profile]})}
    if (String(url).endsWith('/api/model/set') && init?.method === 'POST') {return Response.json({ok:true})}
    throw new Error('Unexpected fixture route')
  })
  const client = createSemantierWorkspaceClient('https://cloud.example',transport)
  await expect(client.setRegistryModelAssignment(body,scope,scope)).resolves.toEqual({ok:true,provider:'semantier-cloud',model:'advisory'})
  const posts = () => transport.mock.calls.filter(([url])=>String(url).endsWith('/api/model/set'))
  expect(posts()).toHaveLength(1)
  expect(JSON.parse(String(posts()[0][1]?.body))).toEqual({...body,account_id:'payer',revision:'r1',expected_scope:{user_id:'a',workspace_id:'wa',organization_id:'org'}})
  for (const invalid of [{...body,scope:'main'}, {...body,task:'vision'}, {...body,provider:'auto'}, {...body,revision:'old'}, {...body,account_id:'foreign'}, {...body,reasoning_effort:null}, {...body,base_url:'https://invalid.example'}]) {
    await expect(client.setRegistryModelAssignment(invalid,scope,scope)).rejects.toThrow()
  }
  await expect(client.setRegistryModelAssignment(body,scope,{...scope,workspaceId:'foreign'})).rejects.toThrow()
  await expect(client.setRegistryModelAssignment(body,scope,scope,{})).rejects.toThrow()
  duplicate = true
  await expect(client.setRegistryModelAssignment(body,scope,scope)).rejects.toThrow()
  changed = true
  await expect(client.setRegistryModelAssignment(body,scope,scope)).rejects.toThrow()
  expect(posts()).toHaveLength(1)
})

it('refuses a foreign profile before querying any inventory', async () => {
  const transport = vi.fn<typeof fetch>().mockImplementation(async () => Response.json({
    bot_id: 'bot', native_profile_id: 'native', profile: { name: 'winman', path: 'native' }
  }))

  const client = createSemantierWorkspaceClient('https://cloud.example',transport)
  await expect(workspaceDesktopRead(client,'/api/model/options?profile=foreign','default')).rejects.toMatchObject({statusCode:404})
  expect(transport.mock.calls.every(([url])=>!String(url).includes('available-models'))).toBe(true)

  await expect(workspaceDesktopRead(client, '/api/model/auxiliary', 'foreign', auxScope)).rejects.toMatchObject({ statusCode: 404 })
  expect(transport.mock.calls.some(([url]) => String(url).includes('/system/plugins'))).toBe(false)
})

it.each([403,503])('keeps managed refusal %s separate from BYOK discovery and grants', async status => {
 const transport=vi.fn<typeof fetch>().mockImplementation(async url=>String(url).includes('catalog')?new Response('{}',{status}):new Response(JSON.stringify(String(url).includes('available-models')?{discovery_contract:'provider-query-v1',providers:[{slug:'custom',models:['returned'],discovery_state:'fresh',discovery_source_id:'same-source',discovery_fetched_at:'2026-11-08T00:00:00Z'}]}:{activeProvider:'custom',activeModel:'returned'})))
 const result=await createSemantierWorkspaceClient('https://cloud.example',transport).modelOptions(true)
 expect(result.providers[0].models).toEqual(['returned'])
 expect(result.providers[1]).toMatchObject({slug:'semantier-cloud',authenticated:false,discovery_state:'error',models:[],eligible_models:[]})
})

it('creates Main through the existing Workspace owner with a retained request identity', async () => {
  const transport = vi.fn<typeof fetch>().mockResolvedValue(new Response(JSON.stringify({ok:true,sessionKey:'session_desktop_create-001',entry:{key:'session_desktop_create-001'}})))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(client.createSession('New Main', 'create-001')).resolves.toMatchObject({sessionKey:'session_desktop_create-001'})
  expect(transport).toHaveBeenCalledTimes(1)
  expect(JSON.parse(String(transport.mock.calls[0][1]?.body))).toEqual({label:'New Main',requestIdentity:'create-001'})
})

it('never retries an uncertain Main creation', async () => {
  const transport = vi.fn<typeof fetch>().mockRejectedValue(new TypeError('Connection lost'))
  await expect(createSemantierWorkspaceClient('https://cloud.example',transport).createSession('', 'create-001')).rejects.toThrow()
  expect(transport).toHaveBeenCalledTimes(1)
})

it('cancels only a retained Native admission and validates the returned receipt', async () => {
  const fetch = vi.fn().mockResolvedValue(Response.json({ cancel_requested:true, receipt:{admission_id:'a'.repeat(32),status:'terminal',outcome:'cancelled'} }))
  const client = createSemantierWorkspaceClient('https://cloud.example',fetch)
  await expect(client.cancelNative('canonical-a','invalid')).rejects.toThrow('admission')
  expect(fetch).not.toHaveBeenCalled()
  await expect(client.cancelNative('canonical-a','a'.repeat(32))).resolves.toMatchObject({cancel_requested:true})
  expect(fetch).toHaveBeenCalledWith('https://cloud.example/api/winman/messages/canonical-a/cancel',expect.objectContaining({method:'POST',body:JSON.stringify({admission_id:'a'.repeat(32)})}))
  fetch.mockResolvedValue(Response.json({cancel_requested:true,receipt:{admission_id:'b'.repeat(32)}}))
  await expect(client.cancelNative('canonical-a','a'.repeat(32))).rejects.toThrow('receipt')
})


it.each([404, 503])('keeps authenticated Main available when optional Native Wingman returns %s', async status => {
  const transport = vi.fn<typeof fetch>().mockResolvedValue(new Response('', { status }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(workspaceDesktopRead(client, '/api/profiles')).resolves.toEqual({ profiles: [], unavailable: true })
  await expect(workspaceDesktopRead(client, '/api/profiles', 'native-owner')).rejects.toMatchObject({ statusCode: status })
})

it.each([401, 403])('preserves profile authority refusal %s despite optional Native support', async status => {
  const transport = vi.fn<typeof fetch>().mockResolvedValue(new Response('', { status }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(workspaceDesktopRead(client, '/api/profiles')).rejects.toMatchObject({ statusCode: status })
})

it('keeps retired application-specific device proof methods out of the Workspace client', () => {
  const transport = vi.fn<typeof fetch>()
  const client = createSemantierWorkspaceClient('https://cloud.example', transport, new AbortController().signal)

  expect(client).not.toHaveProperty('geoChallenge')
  expect(client).not.toHaveProperty('geoExchange')
})

it('uses the existing authenticated session for managed-device consent and replacement', async () => {
  const transport = vi.fn<typeof fetch>().mockImplementation(async () => Response.json({ status: 'fixture' }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await client.managedDevices()
  await client.managedDeviceChallenge({ public_key: 'PUBLIC KEY ONLY', intent: 'replace', replaces_device_id: 'old-device' })
  await client.managedDeviceEnroll({ challenge_id: 'challenge', signature: 'DER-signature-base64', attestation: { evidence: 'unverified-test-data' } })
  await client.managedDeviceConsent('new-device', ['skills:sync'])
  await client.managedDeviceRevoke('old-device')
  expect(transport.mock.calls.map(([url]) => url)).toEqual([
    'https://cloud.example/api/cloud-provider/device/managed',
    ...['challenge', 'enroll', 'consent', 'revoke'].map(p => `https://cloud.example/api/cloud-provider/device/managed/${p}`)
  ])
  expect(transport.mock.calls[0][1]).toMatchObject({ method: 'GET', credentials: 'include', redirect: 'error' })

  for (const [, options] of transport.mock.calls.slice(1)) {
    expect(options).toMatchObject({ method: 'POST', credentials: 'include', redirect: 'error', headers: { Origin: 'https://cloud.example', 'X-Semantier-CSRF': '1' } })
  }

  expect(JSON.parse(String(transport.mock.calls[1][1]?.body))).toEqual({ public_key: 'PUBLIC KEY ONLY', intent: 'replace', replaces_device_id: 'old-device' })
  expect(JSON.parse(String(transport.mock.calls[3][1]?.body))).toEqual({ device_id: 'new-device', permissions: ['skills:sync'] })
})

it('retains managed quota refusal without retrying or reporting a sign-in failure', async () => {
  const transport = vi.fn<typeof fetch>().mockResolvedValue(Response.json({ detail: 'TECHNICAL_DEVICE_LIMIT' }, { status: 409 }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(client.managedDeviceEnroll({ challenge_id: 'challenge', signature: 'proof', attestation: {} })).rejects.toMatchObject({
    statusCode: 409, managedDeviceCode: 'TECHNICAL_DEVICE_LIMIT', needsWorkspaceLogin: false
  })
  expect(transport).toHaveBeenCalledTimes(1)
})

it('surfaces an exact Project conflict through the signed Workspace transport', async () => {
  const transport = vi.fn<typeof fetch>().mockResolvedValue(
    Response.json({ detail: 'PROJECT_HEAD_CONFLICT' }, { status: 409 })
  )

  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const ref = 'project:' + 'a'.repeat(32)
  const note = { artifact_kind: 'workspace_artifact', artifact_ref: 'note', artifact_hash: 'sha256:' + 'b'.repeat(64) }
  const decision = { request_id: 'first', expected_head: null, note, goal: 'Pilot', question: 'Extend?', claim: 'Wait', rationale: 'Scope' }

  await expect(client.commitProject(ref, decision)).rejects.toThrow('PROJECT_HEAD_CONFLICT')
  expect(transport).toHaveBeenCalledTimes(1)
  const [url, init] = transport.mock.calls[0]

  expect(url).toBe('https://cloud.example/api/workbench/projects/' + encodeURIComponent(ref) + '/heads')
  expect(init).toMatchObject({ method: 'POST', credentials: 'include', redirect: 'error' })
  expect(new Headers(init?.headers).get('X-Semantier-CSRF')).toBe('1')
  expect(JSON.parse(String(init?.body))).toEqual(decision)
})

it('resumes the requested Tutor plan with its exact source entry', async () => {
  const project = 'project:' + 'a'.repeat(32)
  const plan = 'tutor_plan:24'

  const progress = {project_ref: project, plan_ref: plan, revision: 3, objectives: [
    {lessons: [{sources: [{evidence: {artifact_ref: 'evidence:1'}, source_version: '2',
      locator: {selector: {exact_quote: 'The selected passage.'}}}]}]}]}

  const transport = vi.fn<typeof fetch>()
    .mockResolvedValueOnce(Response.json(progress))
    .mockResolvedValueOnce(Response.json({...progress, plan_ref: 'other'}))

  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  expect(await client.tutorProgress(project, plan)).toEqual(progress)
  const [url, options] = transport.mock.calls[0]
  expect(url).toBe('https://cloud.example/api/workbench/projects/' + encodeURIComponent(project) +
    '/tutor/progress?plan_ref=' + encodeURIComponent(plan))
  expect(options).toMatchObject({credentials: 'include', redirect: 'error'})
  await expect(client.tutorProgress(project, plan)).rejects.toThrow('Tutor plan mismatch')
})

it('reads the origin-owned Billing state without forwarding a caller-selected payer', async () => {
  const transport = vi.fn().mockResolvedValue(Response.json({ schema_version: 'semantier.billing.v2' }))
  const client = createSemantierWorkspaceClient('https://localhost:19443', transport)

  await expect(workspaceDesktopRead(client, '/api/billing/commerce/state', 'default'))
    .resolves.toMatchObject({ schema_version: 'semantier.billing.v2' })
  expect(transport).toHaveBeenCalledWith('https://localhost:19443/api/billing/commerce/state',
    expect.objectContaining({ method: 'GET', credentials: 'include' }))
  await expect(workspaceDesktopRead(client, '/api/billing/commerce/state?account_id=foreign', 'default'))
    .rejects.toMatchObject({ statusCode: 404 })
  expect(transport).toHaveBeenCalledTimes(1)
})

it('reads persisted managed model selection from the signed catalog when the Workspace file config is empty', async () => {
  const model = { id: 'qwen3.5-plus', account_id: 'payer', revision: 'pin', context_window: 128000, capabilities: { reasoning: true } }

  const catalog = { object: 'list', data: [model], assignments: { main: {
    provider: 'semantier-cloud', model: model.id, account_id: model.account_id, revision: model.revision
  } } }

  const transport = vi.fn<typeof fetch>().mockImplementation(async path => {
    if (String(path).endsWith('/api/hermes-config')) {
      return Response.json({ config: { agent: { reasoning_effort: 'medium' } }, activeModel: '', activeProvider: '' })
    }

    return Response.json(catalog)
  })

  const client = createSemantierWorkspaceClient('https://localhost:19443', transport)

  await expect(workspaceDesktopRead(client, '/api/model/info', 'default')).resolves.toMatchObject({
    model: model.id, provider: 'semantier-cloud', effective_context_length: 128000, cloud_profile: model
  })
  await expect(workspaceDesktopRead(client, '/api/config', 'default')).resolves.toEqual({ agent: { reasoning_effort: 'medium' } })
})

it('retains scoped WeChat work identity and reads its owner QR', async () => {
  const scope = {userId: 'user', workspaceId: 'workspace', organizationId: 'org'}

  const turn = {id: 'turn', work_id: 'managed-work', connector: 'weixin_pc',
    state: 'running', weixin_login: 'pending'}

  const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 1])

  const transport = vi.fn<typeof fetch>()
    .mockResolvedValueOnce(Response.json({id: 'conversation'}))
    .mockResolvedValueOnce(Response.json({id: 'conversation', turns: [turn]}))
    .mockResolvedValueOnce(new Response(null, {status: 204}))
    .mockResolvedValueOnce(new Response(png, {headers: {'Content-Type': 'image/png'}}))
    .mockResolvedValueOnce(Response.json({id: 'foreign', turns: [turn]}))

  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  await expect(client.createWeixinWork(scope, 'conversation', 'turn', 'WeChat task', 'Check WeChat',
    {sessionId: 'native-session', bindingId: 'bound'}))
    .resolves.toEqual({conversationId: 'conversation', turnId: 'turn', workId: 'managed-work',
      state: 'running', awaitingScan: true})
  expect(JSON.parse(String(transport.mock.calls[1][1]?.body))).toEqual({
    request_id: 'turn', content: 'Check WeChat', connector: 'weixin_pc',
    native_wingman: {session_id: 'native-session', binding_id: 'bound'},
  })
  expect(transport.mock.calls[1][1]?.headers).toMatchObject({
    'X-Semantier-Workspace-Id': 'workspace', 'X-Semantier-CSRF': '1',
  })
  await expect(client.weixinWorkQr(scope, 'conversation', 'turn')).resolves.toBeNull()
  await expect(client.weixinWorkQr(scope, 'conversation', 'turn')).resolves.toMatch(/^data:image\/png;base64,/)
  expect(transport.mock.calls[3][0]).toBe('https://cloud.example/api/conversations/conversation/turns/turn/weixin-qr')
  await expect(client.weixinWork(scope, 'conversation', 'turn')).rejects.toThrow('unavailable')
  await expect(client.weixinWorkQr(scope, 'conversation', '../other')).rejects.toThrow('Invalid')
  expect(transport).toHaveBeenCalledTimes(5)
})

it('posts only the exact retained WeChat proposal for approval', async () => {
  const scope = {userId: 'user', workspaceId: 'workspace', organizationId: 'org'}
  const transport = vi.fn<typeof fetch>().mockResolvedValue(Response.json({state: 'approved'}))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const draft = {round: 1, peer_name: 'Fixture peer', text: 'Exact proposal'}

  await client.approveWeixin(scope, 'conversation', 'turn', {kind: 'text', ...draft})
  expect(transport).toHaveBeenCalledTimes(1)
  const [url, options] = transport.mock.calls[0]

  expect(url).toBe('https://cloud.example/api/conversations/conversation/turns/turn/weixin-text-approval')
  expect(JSON.parse(String(options?.body))).toEqual(draft)
  expect(options?.headers).toMatchObject({'X-Semantier-CSRF': '1', 'X-Semantier-Workspace-Id': 'workspace'})
})

it('waits for the Workspace proxy to read a retained Weixin task', async () => {
  const timeout = vi.spyOn(AbortSignal, 'timeout')

  const transport = vi.fn<typeof fetch>().mockResolvedValue(Response.json({
    id: 'conversation',
    turns: [{ id: 'turn', work_id: 'work', connector: 'weixin_pc', state: 'uncertain' }],
  }))

  const scope = {userId: 'user', workspaceId: 'workspace', organizationId: 'org'}

  try {
    const client = createSemantierWorkspaceClient('https://cloud.example', transport)
    await expect(client.weixinWork(scope, 'conversation', 'turn')).resolves.toMatchObject({ workId: 'work' })
    expect(timeout).toHaveBeenCalledWith(70_000)
  } finally {
    timeout.mockRestore()
  }
})

it('waits for the Workspace proxy to read the signed schedule projection', async () => {
  const timeout = vi.spyOn(AbortSignal, 'timeout')
  const transport = vi.fn<typeof fetch>().mockResolvedValue(Response.json({items: []}))
  const scope = {userId: 'user', workspaceId: 'workspace', organizationId: 'org'}

  try {
    const client = createSemantierWorkspaceClient('https://cloud.example', transport)
    const response = await client.operationsRead('/api/scheduled-work', scope)
    expect(response).toEqual({items: []})
    expect(timeout).toHaveBeenCalledWith(70_000)
  } finally {
    timeout.mockRestore()
  }
})

it('reads prepared source bytes through the signed scoped route and verifies the revision', async () => {
  const scope = { userId: 'user', workspaceId: 'workspace', organizationId: 'org' }
  const source = {
    sourceIdentityRef: 'governed-source:prepared_123',
    sourceHash: 'sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    mediaType: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
  }
  const transport = vi.fn<typeof fetch>().mockImplementation(async () =>
    new Response('abc', { headers: { 'Content-Type': source.mediaType } })
  )
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)

  await expect(client.readPreparedSourceDocument(scope, 'session_123', source)).resolves.toEqual(Buffer.from('abc'))
  expect(transport).toHaveBeenCalledWith(
    'https://cloud.example/api/semantier-proxy/api/contextgraph/source-documents/governed-source%3Aprepared_123/content?representation=original',
    expect.objectContaining({
      method: 'GET',
      credentials: 'include',
      redirect: 'error',
      headers: expect.objectContaining({
        'X-Workbench-Session-Ref': 'session_123',
        'X-Semantier-User-Id': 'user',
        'X-Semantier-Workspace-Id': 'workspace',
        'X-Semantier-Organization-Id': 'org'
      })
    })
  )
  await expect(client.readPreparedSourceDocument(scope, 'session_123', {
    ...source, sourceHash: 'sha256:' + '0'.repeat(64)
  })).rejects.toThrow('do not match')
  await expect(client.readPreparedSourceDocument(scope, 'session_123', {
    ...source, sourceIdentityRef: '../../unmanaged.docx'
  })).rejects.toThrow('pinned prepared source')
  expect(transport).toHaveBeenCalledTimes(2)
})

it('posts the retained FileX path and digest to the file approval route', async () => {
  const scope = {userId: 'user', workspaceId: 'workspace', organizationId: 'org'}
  const draft = {round: 1, peer_name: 'Fixture peer', path: 'published/agenda.docx', sha256: 'a'.repeat(64)}

  const transport = vi.fn<typeof fetch>()
    .mockResolvedValueOnce(Response.json({id: 'conversation', turns: [{id: 'turn', work_id: 'work',
      connector: 'weixin_pc', state: 'waiting_for_owner', weixin_file_drafts: [{...draft, approved: false}]}]}))
    .mockResolvedValueOnce(Response.json({state: 'approved'}))

  const client = createSemantierWorkspaceClient('https://cloud.example', transport)

  await expect(client.weixinWork(scope, 'conversation', 'turn')).resolves.toMatchObject({
    drafts: [{kind: 'file', ...draft, approved: false}],
  })

  await expect(client.approveWeixin(scope, 'conversation', 'turn',
    {kind: 'file', ...draft, path: '../agenda.docx'})).rejects.toThrow('exact WeChat proposal')
  await client.approveWeixin(scope, 'conversation', 'turn', {kind: 'file', ...draft})
  expect(transport).toHaveBeenCalledTimes(2)
  const [url, options] = transport.mock.calls[1]

  expect(url).toBe('https://cloud.example/api/conversations/conversation/turns/turn/weixin-file-approval')
  expect(JSON.parse(String(options?.body))).toEqual(draft)
})


it('keeps Cloud worker credentials and the signed workspace in the owned fetch transport', async () => {
  const executionRef = 'a'.repeat(32)
  const claim = 'b'.repeat(43)
  const scope = { userId: 'owner', workspaceId: 'workspace', organizationId: 'org' }

  const transport = vi.fn<typeof fetch>()
    .mockResolvedValueOnce(Response.json({
      session_id: 'workspace:session', execution_id: 'cloud:' + executionRef, owner_epoch: 3, generation: 2,
      launch: { model: 'pinned-model', account_id: 'payer', revision: 'pinned-revision' }
    }))
    .mockRejectedValueOnce(new TypeError('Connection lost'))

  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const worker = await client.openCloudWorker('session', scope, executionRef, claim, '/owned/local', 'submission-1')
  scope.workspaceId = 'changed'

  const bootstrap = worker.bootstrap(4321)

  expect(bootstrap).toEqual({
    sessiondb_transport: 'cloud-owner', request_identity: 'submission-1',
    policy: { model: 'pinned-model', account_id: 'payer', revision: 'pinned-revision',
      origin: 'https://cloud.example', cwd: '/owned/local' },
    scope: { session_id: 'workspace:session', execution_id: 'cloud:' + executionRef, epoch: 3, generation: 2, pid: 4321 }
  })

  const frame = { ...bootstrap.scope, type: 'sessiondb.persist', id: '1'.repeat(32),
    sequence: 1, operation: 'session.context', payload: {} }

  await expect(worker.relay({ ...frame, generation: 99 })).rejects.toThrow('Invalid Cloud worker receipt')
  await expect(worker.relay(frame)).resolves.toEqual({
    type: 'sessiondb.receipt', id: frame.id, error: 'cloud_worker_receipt_unavailable'
  })
  expect(transport).toHaveBeenCalledTimes(2)
  const [[assignmentUrl, assignmentRequest], [receiptUrl, receiptRequest]] = transport.mock.calls
  expect(assignmentUrl).toBe('https://cloud.example/api/sessions/workspace%3Asession/worker-assignment')
  expect(assignmentRequest?.headers).toMatchObject({ 'X-Semantier-Worker-Execution': executionRef, 'X-Semantier-Worker-Local-Turn': '1' })
  expect(receiptUrl).toBe('https://cloud.example/api/sessions/workspace%3Asession/worker-receipts')
  expect(receiptRequest).toMatchObject({
    credentials: 'include', redirect: 'error', method: 'POST',
    headers: { 'X-Semantier-Workspace-Id': 'workspace', 'X-Semantier-Worker-Claim': claim }
  })
  expect(JSON.parse(String(receiptRequest?.body))).toEqual({
    epoch: 3, generation: 2, execution_id: 'cloud:' + executionRef,
    sequence: 1, operation: 'session.context', payload: {}
  })
})

it('recovers a lost Cloud admission response with the exact same claim and execution', async () => {
  const executionRef = 'e'.repeat(32)
  const claim = 'f'.repeat(43)
  const scope = { userId: 'owner', workspaceId: 'workspace', organizationId: 'org' }
  const transport = vi.fn<typeof fetch>()
    .mockRejectedValueOnce(new TypeError('Connection lost after admission'))
    .mockResolvedValueOnce(Response.json({
      session_id: 'workspace:session', execution_id: 'cloud:' + executionRef, owner_epoch: 3, generation: 2,
      launch: { model: 'pinned-model', account_id: 'payer', revision: 'pinned-revision' }
    }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const worker = await client.openCloudWorker('session', scope, executionRef, claim, '/owned/local', 'submission-1')

  expect(transport).toHaveBeenCalledTimes(2)
  const [[firstUrl, first], [retryUrl, retry]] = transport.mock.calls

  expect(retryUrl).toBe(firstUrl)
  expect(retry?.headers).toEqual(first?.headers)
  expect(retry?.body).toBe(first?.body)
  expect(retry?.headers).toMatchObject({
    'X-Semantier-Worker-Claim': claim, 'X-Semantier-Worker-Execution': executionRef,
    'X-Semantier-Workspace-Id': scope.workspaceId
  })
  expect(worker.bootstrap(4321).scope).toMatchObject({ execution_id: 'cloud:' + executionRef, epoch: 3 })
})

it('does not retry a rejected Cloud assignment', async () => {
  const transport = vi.fn<typeof fetch>().mockResolvedValueOnce(new Response(null, { status: 409 }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)

  await expect(client.openCloudWorker('session', { userId: 'owner', workspaceId: 'workspace', organizationId: 'org' },
    'e'.repeat(32), 'f'.repeat(43), '/owned/local', 'submission-1')).rejects.toMatchObject({ statusCode: 409 })
  expect(transport).toHaveBeenCalledTimes(1)
})

it('uses the existing read-only Runtime inventory for the selected Workspace', async () => {
  const inventory = { plugins: [{ id: 'tender_journey', version: '0.4.9' }] }
  const fetch = vi.fn().mockImplementation(async () => Response.json(inventory))
  const client = createSemantierWorkspaceClient('https://cloud.example', fetch)

  await expect(workspaceDesktopRead(client, '/api/system/plugins', 'winman-a')).resolves.toEqual(inventory)
  expect(fetch).toHaveBeenCalledExactlyOnceWith(
    'https://cloud.example/api/semantier-proxy/system/plugins',
    expect.objectContaining({ method: 'GET', credentials: 'include', redirect: 'error' })
  )
})

it('projects signed SessionDB tool pairs for Inspector without changing the ordinary transcript', async () => {
  const sessionId = 'session_a15'
  const messages = [
    { messageId: '21', role: 'assistant', text: '', content: [
      { type: 'toolCall', id: 'call-1', name: 'read_file', arguments: {} },
    ] },
    { messageId: '22', role: 'toolResult', text: 'retained result', toolCallId: 'call-1' },
  ]
  const transport = vi.fn<typeof fetch>().mockImplementation(async () => Response.json({ sessionId, messages }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const path = `/api/sessions/${sessionId}/messages?order=latest`

  await expect(workspaceDesktopRead(client, path)).resolves.toMatchObject({
    messages: [
      { role: 'assistant', content: '' },
      { role: 'toolResult', content: 'retained result', toolCallId: 'call-1' },
    ],
  })
  await expect(workspaceDesktopRead(client, path + '&inspect_activity=1')).resolves.toMatchObject({
    messages: [
      { session_id: sessionId, tool_calls: [{ id: 'call-1', function: { name: 'read_file', arguments: '{}' } }] },
      { session_id: sessionId, role: 'tool', tool_call_id: 'call-1', content: 'retained result' },
    ],
  })
})

it('binds diligence to a single signed Workspace POST with no caller-supplied route', async () => {
  const scope = { userId: 'u', workspaceId: 'w', organizationId: 'o' }
  const transport = vi.fn<typeof fetch>().mockResolvedValueOnce(Response.json({ targets: [] }))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const command = { action: 'open' }
  await expect(client.maDueDiligence(scope, command)).resolves.toEqual({ targets: [] })
  expect(transport).toHaveBeenCalledExactlyOnceWith(
    'https://cloud.example/api/semantier-proxy/api/plugins/ma_due_diligence/v1',
    expect.objectContaining({
      method: 'POST', redirect: 'error', credentials: 'include', body: JSON.stringify(command),
      headers: expect.objectContaining({
        Origin: 'https://cloud.example', 'X-Semantier-CSRF': '1',
        'X-Semantier-User-Id': 'u', 'X-Semantier-Workspace-Id': 'w', 'X-Semantier-Organization-Id': 'o'
      })
    })
  )
})

it('projects only a selected signed Social development qualification into the private worker bootstrap', async()=>{
  const executionRef='a'.repeat(32)
  const claim='b'.repeat(43)
  const scope={userId:'owner',workspaceId:'workspace',organizationId:'org'}
  const client=createSemantierWorkspaceClient('https://cloud.example',vi.fn<typeof fetch>().mockResolvedValueOnce(Response.json({
    session_id:'workspace:session',execution_id:'cloud:'+executionRef,owner_epoch:3,generation:2,
    launch:{model:'pinned-model',account_id:'payer',revision:'pinned-revision',social_draft_qualification:true}
  })))
  const worker=await client.openCloudWorker('session',scope,executionRef,claim,'/owned/local','submit')
  expect(worker.socialDraftQualification).toBe(true)
  expect(worker.bootstrap(1234)).toMatchObject({social_draft_qualification:true,scope:{pid:1234,session_id:'workspace:session'}})
  expect(JSON.stringify(worker.bootstrap(1234))).not.toContain(claim)
})

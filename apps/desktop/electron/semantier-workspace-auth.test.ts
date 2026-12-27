import { createHash } from 'node:crypto'

import { beforeEach, expect, it, vi } from 'vitest'

import { registerSemantierWorkspaceIpc } from './semantier-workspace-ipc'

const electron = vi.hoisted(() => ({
  BrowserWindow: vi.fn(),
  contextBridge: { exposeInMainWorld: vi.fn() },
  ipcMain: { handle: vi.fn() },
  ipcRenderer: { invoke: vi.fn(), on: vi.fn(), removeListener: vi.fn(), send: vi.fn(), sendSync: vi.fn(() => ({})) },
  session: { fromPartition: vi.fn() },
  webFrame: {},
  webUtils: {}
}))

vi.mock('electron', () => electron)
vi.mock('./cloud-worker-turn', () => ({ launchCloudWorkerTurn: vi.fn() }))

const origin = 'https://regional.example.invalid'
const signed = { authenticated: true, protected_weixin_account_linking: true, user: { user_id: 'a', workspace_id: 'wa' }, workspace: { id: 'wa' }, organization_id: 'org' }
const registered = { ok: true, authenticated: true, user: { user_id: 'a' } }
const state = 'a'.repeat(32)
const challenge = { state, status: 'wait', qr_scan_data: 'synthetic QR fixture' }
const confirmed = { status: 'confirmed', authenticated: true }
const fetchSession = vi.fn()
const flushStore = vi.fn()
const changed = vi.fn()
const changing = vi.fn()
const sender = { id: 16, isDestroyed: () => false }
const handler = (name: string) => electron.ipcMain.handle.mock.calls.find(([channel]) => channel === 'hermes:workspace:' + name)?.[1]
const invoke = (name: string, ...args: unknown[]) => handler(name)({ sender }, origin, ...args)

const reply = (...items: unknown[]) => {
  for (const item of items) {fetchSession.mockResolvedValueOnce(item instanceof Response ? item : Response.json(item))}
}

beforeEach(() => {
  vi.clearAllMocks()
  fetchSession.mockReset()
  electron.session.fromPartition.mockReturnValue({ fetch: fetchSession, cookies: { on: vi.fn(), flushStore } })
  registerSemantierWorkspaceIpc(changed, changing)
})

it('retires the Workspace login window from the registered IPC table and the actual preload', async () => {
  await import('./preload')
  const bridge = electron.contextBridge.exposeInMainWorld.mock.calls.find(([name]) => name === 'hermesDesktop')![1]
  expect(handler('login')).toBeUndefined()
  expect(bridge.workspace.login).toBeUndefined()
  expect(bridge.oauthLoginConnectionConfig).toBeTypeOf('function')
  await bridge.workspace.passwordRegister(origin, 'user', 'example', 'example', 'platform_recommended')
  expect(electron.ipcRenderer.invoke).toHaveBeenCalledWith('hermes:workspace:password-register',
    origin, 'user', 'example', 'example', 'platform_recommended')
  expect(electron.BrowserWindow).not.toHaveBeenCalled()
})

it('registers once in the selected partition then flushes and notifies only on matching signed context', async () => {
  reply(registered, signed)
  await expect(invoke('password-register', 'user', 'example', 'example', 'preference-a')).resolves.toEqual(signed)
  expect(electron.session.fromPartition).toHaveBeenCalledWith(
    'persist:semantier-workspace-' + createHash('sha256').update(origin).digest('hex'))
  expect(fetchSession.mock.calls.map(([url]) => url)).toEqual([origin + '/auth/password/register', origin + '/auth/context'])
  const init = fetchSession.mock.calls[0][1]
  expect(init).toMatchObject({ method: 'POST', credentials: 'include', redirect: 'error',
    headers: { Origin: origin, 'X-Semantier-CSRF': '1' } })
  expect(JSON.parse(init.body)).toEqual({
    login: 'user', password: 'example', password_confirm: 'example', model_preference: 'preference-a'
  })
  expect(changing).toHaveBeenCalledWith(origin)
  expect(flushStore).toHaveBeenCalledOnce()
  expect(changed).toHaveBeenCalledWith(origin, true)
  expect(changed).toHaveBeenCalledOnce()
  expect(electron.BrowserWindow).not.toHaveBeenCalled()
})

it('does not cross the session boundary with a mismatched password confirmation', async () => {
  await expect(invoke('password-register', 'user', 'abc', 'xyz', 'platform_recommended')).rejects.toThrow()
  expect(fetchSession).not.toHaveBeenCalled()
  expect(changing).not.toHaveBeenCalled()
  expect(changed).not.toHaveBeenCalled()
})

it.each(['password-login', 'password-register'])('rejects an unrelated signed identity after %s', async name => {
  reply(registered, { ...signed, user: { ...signed.user, user_id: 'foreign' } })
  await expect(invoke(name, 'user', 'example', 'example', 'platform_recommended')).rejects.toThrow()
  expect(changed).not.toHaveBeenCalled()
  expect(flushStore).not.toHaveBeenCalled()
})

it('keeps a refused registration generic without following a prior session or echoing a response', async () => {
  reply(Response.json({ detail: 'synthetic-private-marker' }, { status: 409 }))
  await expect(invoke('password-register', 'user', 'example', 'example', 'platform_recommended'))
    .rejects.toThrow(/^Semantier workspace request failed \(409\)\.$/)
  expect(fetchSession).toHaveBeenCalledOnce()
  expect(changed).not.toHaveBeenCalled()
})

it('uses ordinary Weixin with the default preference and requires signed identity after confirmation', async () => {
  reply(challenge, confirmed, signed)
  await invoke('start-weixin')
  expect(JSON.parse(fetchSession.mock.calls[0][1].body)).toEqual({ purpose: 'login', model_preference: 'platform_recommended' })
  await expect(invoke('weixin-status', state)).resolves.toMatchObject({ status: 'confirmed', identity: signed })
  expect(changed).toHaveBeenCalledOnce()
  expect(flushStore).toHaveBeenCalledOnce()
  await expect(invoke('weixin-status', state)).rejects.toThrow()
  expect(fetchSession).toHaveBeenCalledTimes(3)
})

it.each([
  ['unsigned', { authenticated: false }],
  ['incomplete', { authenticated: true }],
  ['wrong workspace', { ...signed, workspace: { id: 'foreign' } }]
])('rejects raw confirmation with %s context', async (_reason, identity) => {
  reply(challenge, confirmed, identity)
  await invoke('start-weixin')
  await expect(invoke('weixin-status', state)).rejects.toThrow()
  expect(flushStore).not.toHaveBeenCalled()
  expect(changed).not.toHaveBeenCalled()
})

it('rejects an explicitly denied QR result even if an earlier session remains readable', async () => {
  reply(challenge, { status: 'confirmed', authenticated: false }, signed)
  await invoke('start-weixin')
  await expect(invoke('weixin-status', state)).rejects.toThrow()
  expect(fetchSession).toHaveBeenCalledTimes(2)
  expect(changed).not.toHaveBeenCalled()
})

it('loads only public model labels on the selected origin and keeps the chosen preference for ordinary signup', async () => {
  reply({ models: [{ id: 'preference-a', label: 'Example', ignored: 'not-for-renderer' }, { id: 45, label: 'Malformed' }] }, challenge)
  await expect(invoke('model-preferences')).resolves.toEqual([{ id: 'preference-a', label: 'Example' }])
  expect(fetchSession.mock.calls[0][0]).toBe(origin + '/auth/model-preferences')
  await invoke('start-weixin', 'weixin', 'login', 'preference-a')
  expect(JSON.parse(fetchSession.mock.calls[1][1].body)).toEqual({ purpose: 'login', model_preference: 'preference-a' })
  expect(changed).not.toHaveBeenCalled()
})

it('keeps a challenge in its owning origin and renderer and consumes cancellation without another poll', async () => {
  reply(challenge, confirmed, signed)
  await invoke('start-weixin')
  await expect(handler('weixin-status')({ sender: { ...sender, id: 17 } }, origin, state)).rejects.toThrow()
  await expect(handler('weixin-status')({ sender }, 'https://elsewhere.example.invalid', state)).rejects.toThrow()
  await expect(invoke('weixin-status', 'b'.repeat(32))).rejects.toThrow()
  await invoke('cancel-weixin', state)
  await expect(invoke('weixin-status', state)).rejects.toThrow()
  expect(fetchSession).toHaveBeenCalledOnce()
  expect(changed).not.toHaveBeenCalled()
})

it('rejects a late response after cancellation even when the transport ignores abort', async () => {
  let respond!: (response: Response) => void
  const deferred = new Promise<Response>(resolve => {respond = resolve})
  reply(challenge)
  await invoke('start-weixin')
  fetchSession.mockReturnValueOnce(deferred)
  const pending = invoke('weixin-status', state)
  await vi.waitFor(() => expect(fetchSession).toHaveBeenCalledTimes(2))
  await invoke('cancel-weixin', state)
  expect(fetchSession.mock.calls[1][1].signal.aborted).toBe(true)
  respond(Response.json(confirmed))
  await expect(pending).rejects.toThrow()
  expect(changed).not.toHaveBeenCalled()
  expect(flushStore).not.toHaveBeenCalled()
})

it('does not turn login into linking or use the PC route without current capability', async () => {
  reply({ authenticated: false, protected_weixin_pc_qr: false }, challenge, { status: 'linked', authenticated: true }, signed)
  await expect(invoke('start-weixin', 'weixin_pc', 'login')).rejects.toThrow()
  expect(fetchSession.mock.calls[0][0]).toBe(origin + '/auth/context')
  await invoke('start-weixin')
  await expect(invoke('weixin-status', state)).rejects.toThrow()
  expect(changed).not.toHaveBeenCalled()
})

it('requires the same verified scope on link, including immediate PC link, and omits signup preferences', async () => {
  const pc = { ...signed, protected_weixin_pc_qr: true }
  reply(pc, { status: 'linked', authenticated: true }, pc)
  await expect(invoke('start-weixin', 'weixin_pc', 'link')).resolves.toMatchObject({ status: 'linked', identity: pc })
  expect(JSON.parse(fetchSession.mock.calls[1][1].body)).toEqual({ purpose: 'link', provider: 'weixin_pc' })
  expect(changing).not.toHaveBeenCalled()
  expect(changed).toHaveBeenCalledOnce()
  expect(flushStore).toHaveBeenCalledOnce()
})

it('rejects a changed account on ordinary link even after a successful QR response', async () => {
  reply(signed, challenge, confirmed, { ...signed, user: { ...signed.user, user_id: 'other' } })
  await invoke('start-weixin', 'weixin', 'link')
  expect(JSON.parse(fetchSession.mock.calls[1][1].body)).toEqual({ purpose: 'link' })
  await expect(invoke('weixin-status', state)).rejects.toThrow()
  expect(changed).not.toHaveBeenCalled()
  expect(flushStore).not.toHaveBeenCalled()
})

it('pins resolution to the actual challenge and offered choice and never treats HTTP 200 expired as confirmation', async () => {
  reply(challenge, { status: 'existing_account_choice_required', resolution: state }, { status: 'expired' }, signed)
  await invoke('start-weixin')
  await invoke('weixin-status', state)
  await expect(invoke('resolve-weixin', 'different', 'switch_existing')).rejects.toThrow()
  await expect(invoke('resolve-weixin', state, 'create_new_and_rebind')).rejects.toThrow()
  expect(fetchSession).toHaveBeenCalledTimes(2)
  await expect(invoke('resolve-weixin', state, 'switch_existing')).rejects.toThrow()
  await expect(invoke('resolve-weixin', state, 'switch_existing')).rejects.toThrow()
  expect(fetchSession).toHaveBeenCalledTimes(3)
  expect(changed).not.toHaveBeenCalled()
})

it('permits an explicit existing-account switch only after the exact choice and a signed readback', async () => {
  reply(signed, challenge, { status: 'existing_account_choice_required', resolution: state }, signed, confirmed,
    { ...signed, user: { ...signed.user, user_id: 'selected' } })
  await invoke('start-weixin', 'weixin', 'link')
  await invoke('weixin-status', state)
  await expect(invoke('resolve-weixin', state, 'switch_existing')).resolves.toMatchObject({ user: { user_id: 'selected' } })
  expect(JSON.parse(fetchSession.mock.calls[4][1].body)).toEqual({ resolution: state, action: 'switch_existing' })
  expect(changed).toHaveBeenCalledOnce()
})

it.each([
  ['wrong organization', { ...signed, user: { ...signed.user, organization_id: 'another-org' } }],
  ['wrong current workspace', { ...signed, currentWorkspaceId: 'another-workspace' }],
  ['inactive membership', { ...signed, membership_status: 'revoked' }],
  ['non-boolean authentication', { ...signed, authenticated: 'true' }]
])('does not admit %s even after QR confirmation', async (_reason, identity) => {
  reply(challenge, confirmed, identity)
  await invoke('start-weixin')
  await expect(invoke('weixin-status', state)).rejects.toThrow()
  expect(changed).not.toHaveBeenCalled()
  expect(flushStore).not.toHaveBeenCalled()
})

it('keeps an unsigned link request separate from ordinary login with no QR attempt', async () => {
  reply(new Response(null, { status: 401 }))
  await expect(invoke('start-weixin', 'weixin', 'link')).resolves.toEqual({ status: 'sign_in_required', state: '', scanData: '' })
  expect(fetchSession).toHaveBeenCalledOnce()
  expect(changing).not.toHaveBeenCalled()
  expect(changed).not.toHaveBeenCalled()
})

it('does not expose a body excerpt on malformed account responses', async () => {
  const invalid = () => new Response('SENSITIVE_SYNTHETIC_RESPONSE_NOT_JSON')
  reply(invalid(), registered, invalid())

  for (const name of ['password-login', 'password-register']) {
    await expect(invoke(name, 'user', 'example', 'example', 'platform_recommended'))
      .rejects.toThrow(/^Invalid Semantier account response\.$/)
  }

  expect(fetchSession).toHaveBeenCalledTimes(3)
  expect(changed).not.toHaveBeenCalled()
  expect(flushStore).not.toHaveBeenCalled()
})

it('exposes no sign-in or resolution from a nonterminal status and never replays an expired challenge', async () => {
  reply({ ...challenge, authenticated: true }, { status: 'wait', resolution: state, authenticated: true }, { status: 'expired' })
  await expect(invoke('start-weixin', 'weixin', 'login', 'custom-model')).resolves
    .toEqual({ state, scanData: challenge.qr_scan_data, status: 'wait' })
  expect(JSON.parse(fetchSession.mock.calls[0][1].body)).toEqual({ purpose: 'login', model_preference: 'custom-model' })
  await expect(invoke('weixin-status', state)).resolves.toEqual({ status: 'wait' })
  await expect(invoke('weixin-status', state)).resolves.toEqual({ status: 'expired' })
  await expect(invoke('weixin-status', state)).rejects.toThrow()
  expect(fetchSession).toHaveBeenCalledTimes(3)
  expect(changed).not.toHaveBeenCalled()
})

it('accepts only public catalog identifiers and labels from this origin', async () => {
  reply({ models: [{ id: 'platform_recommended', label: 'Duplicate' },
    { id: 'invalid id', label: 'Unsupported' }, { id: 'example-a', label: 'Example A', private: 'unexpected' }] })
  await expect(invoke('model-preferences')).resolves.toEqual([{ id: 'example-a', label: 'Example A' }])
  expect(fetchSession.mock.calls[0][0]).toBe(origin + '/auth/model-preferences')
  expect(fetchSession.mock.calls[0][1].method).toBe('GET')
  expect(changing).not.toHaveBeenCalled()
})

it.each([
  ['https://CLOUD.semantier.cn:443/', undefined],
  [origin + '/auth', undefined],
  ['https://another.example.invalid/', 'regional']
])('refuses a Workspace destination or registered identity before generic OAuth (%s)', async (url, id) => {
  const { externalGatewayLoginUrl } = await import('./semantier-workspace-auth')
  const sources = [{ id: 'regional', url: origin, transport: 'semantier-workspace-http' as const }]
  expect(() => externalGatewayLoginUrl(url, sources, id)).toThrow(/Semantier Cloud/)
})

it('retains independently scoped upstream OAuth and distinct non-Workspace origins', async () => {
  const { externalGatewayLoginUrl } = await import('./semantier-workspace-auth')
  const url = 'https://cloud.semantier.cn.example.invalid'
  const sources = [{ id: 'upstream', url }, { id: 'regional', url: origin, transport: 'semantier-workspace-http' as const }]
  expect(externalGatewayLoginUrl(url, sources, 'upstream')).toBe(url)
  expect(externalGatewayLoginUrl(origin + ':8443', sources)).toBe(origin + ':8443')
})

it('refuses a successful password response for a different workspace of the same user', async () => {
  reply({ ...registered, workspace_slug: 'target' }, { ...signed, workspace: { id: 'wa', slug: 'other' } })
  await expect(invoke('password-login', 'user', 'example')).rejects.toThrow()
  expect(changed).not.toHaveBeenCalled()
  expect(flushStore).not.toHaveBeenCalled()
})

it('refuses an explicit QR status state mismatch before any identity read', async () => {
  reply(challenge, { ...confirmed, state: 'b'.repeat(32) }, signed)
  await invoke('start-weixin')
  await expect(invoke('weixin-status', state)).rejects.toThrow()
  expect(fetchSession).toHaveBeenCalledTimes(2)
  expect(changed).not.toHaveBeenCalled()
})

it('does not issue a link resolution or prepare a switch after the original account changed', async () => {
  const different = { ...signed, user: { ...signed.user, user_id: 'different' } }
  reply(signed, challenge, { status: 'existing_account_choice_required', resolution: state }, different)
  await invoke('start-weixin', 'weixin', 'link')
  await invoke('weixin-status', state)
  await expect(invoke('resolve-weixin', state, 'switch_existing')).rejects.toThrow()
  expect(fetchSession.mock.calls.at(-1)?.[0]).toBe(origin + '/auth/context')
  expect(fetchSession).toHaveBeenCalledTimes(4)
  expect(changing).not.toHaveBeenCalled()
  expect(changed).not.toHaveBeenCalled()
})

it('respects an unavailable link capability without disabling ordinary sign-in', async () => {
  reply({ ...signed, protected_weixin_account_linking: false }, challenge)
  await expect(invoke('start-weixin', 'weixin', 'link')).rejects.toThrow(/linking is unavailable/)
  expect(changing).not.toHaveBeenCalled()
  await expect(invoke('start-weixin', 'weixin', 'login')).resolves.toMatchObject({ status: 'wait', state })
  expect(fetchSession).toHaveBeenCalledTimes(2)
  expect(changed).not.toHaveBeenCalled()
})

it('keeps a second window out of the same partition until sign-out has finished clearing it', async () => {
  let finish!: () => void
  const clearing = new Promise<void>(resolve => { finish = resolve })
  const clearCache = vi.fn(() => clearing)
  electron.session.fromPartition.mockReturnValue({
    fetch: fetchSession, cookies: { on: vi.fn(), flushStore }, clearStorageData: vi.fn(), clearCache
  })
  reply({}, registered, signed)
  const logout = invoke('logout')
  await vi.waitFor(() => expect(clearCache).toHaveBeenCalledOnce())

  const login = () => handler('password-login')({ sender: { ...sender, id: 17 } }, origin, 'user', 'example')

  try {
    await expect(login()).rejects.toThrow(/sign-out/)
    expect(fetchSession).toHaveBeenCalledOnce()
    expect(changed).not.toHaveBeenCalled()
  } finally {
    finish()
    await logout
  }

  await expect(login()).resolves.toEqual(signed)
  expect(changed.mock.calls).toEqual([[origin, false], [origin, true]])
})

it('aborts a pending registration request on sign-out and never adopts its late response', async () => {
  let finish!: (response: Response) => void
  const pending = new Promise<Response>(resolve => { finish = resolve })
  electron.session.fromPartition.mockReturnValue({
    fetch: fetchSession, cookies: { on: vi.fn(), flushStore }, clearStorageData: vi.fn(), clearCache: vi.fn()
  })
  fetchSession.mockReturnValueOnce(pending)
  reply({})
  const signup = invoke('password-register', 'user', 'example', 'example')
  await vi.waitFor(() => expect(fetchSession).toHaveBeenCalledOnce())
  const { signal } = fetchSession.mock.calls[0][1]
  await invoke('logout')
  finish(Response.json(registered))
  await expect(signup).rejects.toThrow(/cancelled/)
  expect(signal.aborted).toBe(true)
  expect(changed.mock.calls).toEqual([[origin, false]])
  expect(flushStore).not.toHaveBeenCalled()
})

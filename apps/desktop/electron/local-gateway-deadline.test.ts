import { EventEmitter } from 'node:events'

import { afterEach, expect, test, vi } from 'vitest'

afterEach(() => { vi.useRealTimers(); vi.doUnmock('node:child_process'); vi.resetModules() })

test('an ensure client that ignores termination is killed and its promise rejects within a second deadline', async () => {
  vi.useFakeTimers()

  const child = Object.assign(new EventEmitter(), {
    stdout: new EventEmitter(), stderr: new EventEmitter(), kill: vi.fn(() => true)
  })

  vi.doMock('node:child_process', () => ({ spawn: () => child }))
  const { runGatewayEnsure } = await import('./local-gateway')
  const result = runGatewayEnsure({ command: 'owned-client', args: [], env: {}, shell: false }, '.', 'profile', {}, { timeoutMs: 10 })
  const rejected = expect(result).rejects.toThrow('timed out')
  await vi.advanceTimersByTimeAsync(10)
  expect(child.kill.mock.calls).toEqual([[]])
  await vi.advanceTimersByTimeAsync(1000)
  await rejected
  expect(child.kill.mock.calls).toEqual([[], ['SIGKILL']])
})

// restartLocalGatewayOwner (main.ts) logs a non-zero restart exit and lets the re-ensure report
// what answers. A restart client that times out but exits on SIGTERM must keep that contract:
// resolve exit 7 naming the deadline, then re-ensure and attach — not throw past the restart.
test('a stale-owner restart client that times out but obeys SIGTERM is logged and the re-ensure attaches', async () => {
  vi.useFakeTimers()

  const child = Object.assign(new EventEmitter(), {
    stdout: new EventEmitter(), stderr: new EventEmitter(),
    kill: vi.fn((signal?: string) => {
      if (!signal) { queueMicrotask(() => child.emit('close', null)) }

      return true
    })
  })

  vi.doMock('node:child_process', () => ({ spawn: () => child }))
  const { createStaleGatewayRestarter, ensureLocalGateway, runGatewayEnsure } = await import('./local-gateway')
  const logs: string[] = []

  const restartOwner = async (owner: string) => {
    const result = await runGatewayEnsure({ command: 'owned-client', args: [], env: {}, shell: false }, '.', owner, {}, { timeoutMs: 10, label: 'hermes gateway restart' })
    const reason = `${result.stdout}\n${result.stderr}`.trim().split(/\r?\n/).filter(Boolean).pop()
    logs.push(`gateway restart exited ${result.code}${reason ? `: ${reason}` : ''}`)
  }

  const endpoint = { profile_id: '/h', instance_id: 'old', authority_epoch: 1, runtime_protocol: 1, api_origin: 'http://127.0.0.1:1234', capabilities: ['session-authority-v1'], supervisor: 'none' }
  const answers = [{ ...endpoint, code_sha: 'old' }, { ...endpoint, instance_id: 'new', code_sha: 'new' }]
  let ensures = 0

  const attached = ensureLocalGateway(async () => {
    ensures += 1

    return { code: 0, stdout: JSON.stringify({ state: 'ready', endpoint: answers.shift(), client_code_sha: 'new' }) }
  }, undefined, createStaleGatewayRestarter(restartOwner, () => undefined))

  await vi.advanceTimersByTimeAsync(10)
  await expect(attached).resolves.toMatchObject({ gatewayEndpoint: { instance_id: 'new' } })
  expect(child.kill.mock.calls).toEqual([[]])
  expect(ensures).toBe(2)
  expect(logs).toEqual(['gateway restart exited 7: hermes gateway restart timed out'])
})

// `hermes gateway ensure` owns a 60 s startup deadline (hermes_cli/gateway_runtime.py
// DEFAULT_ENSURE_TIMEOUT) and always answers with a protocol verdict by then. Killing the client
// earlier turned a slow-but-valid cold start into "produced no result … Update Hermes".
test('the default ensure client outlives the protocol deadline and reads a late verdict', async () => {
  vi.useFakeTimers()

  const child = Object.assign(new EventEmitter(), {
    stdout: new EventEmitter(), stderr: new EventEmitter(), kill: vi.fn(() => true)
  })

  vi.doMock('node:child_process', () => ({ spawn: () => child }))
  const { runGatewayEnsure } = await import('./local-gateway')
  const result = runGatewayEnsure({ command: 'owned-client', args: [], env: {}, shell: false }, '.', 'profile', {})
  await vi.advanceTimersByTimeAsync(60_000)
  child.stdout.emit('data', Buffer.from('{"state":"starting","reason_code":"deadline"}'))
  child.emit('close', 5)
  await expect(result).resolves.toEqual({ code: 5, stdout: '{"state":"starting","reason_code":"deadline"}', stderr: '' })
  expect(child.kill).not.toHaveBeenCalled()
})

test('a cold client timeout rechecks the local gateway once and attaches to the late owner', async () => {
  vi.useFakeTimers()

  const child = Object.assign(new EventEmitter(), {
    stdout: new EventEmitter(), stderr: new EventEmitter(),
    kill: vi.fn(() => {
      queueMicrotask(() => child.emit('close', null))

      return true
    })
  })

  vi.doMock('node:child_process', () => ({ spawn: () => child }))
  const { ensureLocalGateway, runGatewayEnsure } = await import('./local-gateway')

  const endpoint = {
    profile_id: '/h', instance_id: 'late', authority_epoch: 1, runtime_protocol: 1,
    api_origin: 'http://127.0.0.1:1234', capabilities: ['session-authority-v1'], supervisor: 'none'
  }

  const run = vi.fn()
    .mockImplementationOnce(() => runGatewayEnsure({ command: 'owned-client', args: [], env: {} }, '.', '/h', {}, { timeoutMs: 10 }))
    .mockResolvedValueOnce({ code: 0, stdout: JSON.stringify({ state: 'ready', endpoint }) })

  const attached = expect(ensureLocalGateway(run)).resolves.toMatchObject({ gatewayEndpoint: endpoint })
  await vi.advanceTimersByTimeAsync(10)
  await attached
  expect(run).toHaveBeenCalledTimes(2)
  expect(child.kill.mock.calls).toEqual([[]])
})

test('a pending owner has one recheck and a retryable failure, while a real CLI refusal stays terminal', async () => {
  const { ensureLocalGateway } = await import('./local-gateway')
  const { shouldLatchBackendStartFailure } = await import('./backend-start-failure')
  const deadline = vi.fn(async () => ({ code: 5, stdout: '{"state":"starting","reason_code":"deadline"}' }))
  const failure = await ensureLocalGateway(deadline).catch(error => error)
  expect(deadline).toHaveBeenCalledTimes(2)
  expect(failure.message).toContain('Local gateway startup timed out')
  expect(shouldLatchBackendStartFailure({ attemptedRemote: false, error: failure })).toBe(false)

  const invalid = vi.fn(async () => ({ code: 7, stdout: '', stderr: 'unrecognized option' }))
  const refusal = await ensureLocalGateway(invalid).catch(error => error)
  expect(invalid).toHaveBeenCalledTimes(1)
  expect(refusal.message).toContain('unrecognized option')
  expect(shouldLatchBackendStartFailure({ attemptedRemote: false, error: refusal })).toBe(true)
})

test('a lifecycle veto between a deadline and its follow-up prevents a second launch', async () => {
  const { ensureLocalGateway } = await import('./local-gateway')
  const run = vi.fn(async () => ({ code: 5, stdout: '{"state":"starting","reason_code":"deadline"}' }))
  const gate = vi.fn().mockResolvedValueOnce(undefined).mockRejectedValueOnce(new Error('profile retired'))
  await expect(ensureLocalGateway(run, gate)).rejects.toThrow('profile retired')
  expect(run).toHaveBeenCalledTimes(1)
})

test.each([
  { code: 5, stdout: '{"state":"starting","reason_code":"unrecognized"}' },
  { code: 7, stdout: '{"state":"inaccessible","reason_code":"deadline"}' },
  { code: 7, stdout: 'not json', stderr: 'hermes gateway ensure timed out' }
])('unrecognized failures never gain retries by message alone ($stdout)', async result => {
  const { ensureLocalGateway } = await import('./local-gateway')
  const { shouldLatchBackendStartFailure } = await import('./backend-start-failure')
  const run = vi.fn(async () => result)
  const error = await ensureLocalGateway(run).catch(cause => cause)
  expect(error).toBeInstanceOf(Error)
  expect(run).toHaveBeenCalledTimes(1)
  expect(shouldLatchBackendStartFailure({ attemptedRemote: false, error })).toBe(true)
})

test('package handoff waits for helper exit and refuses to swap a still-open image', async () => {
  vi.useFakeTimers()

  const child = Object.assign(new EventEmitter(), {
    stdin: Object.assign(new EventEmitter(), { write: vi.fn() }),
    stdout: Object.assign(new EventEmitter(), { setEncoding: vi.fn() }),
    stderr: { resume: vi.fn() },
    kill: vi.fn(() => true)
  })

  vi.doMock('node:child_process', () => ({ spawn: () => child }))
  const { drainGatewayTicketBridges, mintGatewayTicketWithPython } = await import('./local-gateway-python')
  const endpoint = { profile_id: '/h', instance_id: 'owner', runtime_protocol: 1 }
  const ticket = mintGatewayTicketWithPython({ command: 'ticket-helper' }, '.', endpoint, 'interactive')
  const rejected = expect(ticket).rejects.toThrow('Gateway ticket')
  const refused = expect(drainGatewayTicketBridges()).rejects.toThrow('helper did not exit')
  await rejected
  await vi.advanceTimersByTimeAsync(5000)
  await refused
  expect(child.kill).toHaveBeenCalledOnce()

  const retry = drainGatewayTicketBridges()
  child.emit('close', null)
  await retry
  expect(vi.getTimerCount()).toBe(0)
})

test('a runtime resolving during handoff cannot spawn a new helper after the drain', async () => {
  const spawn = vi.fn()
  vi.doMock('node:child_process', () => ({ spawn }))
  const { drainGatewayTicketBridges, createGatewayTicketResolver } = await import('./local-gateway-python')
  const mint = createGatewayTicketResolver(async () => ({ kind: 'python', command: 'ticket-helper' }), () => '.')
  const pending = mint({ profile_id: '/h', instance_id: 'owner', runtime_protocol: 1 }, 'interactive')
  const rejected = expect(pending).rejects.toThrow('Gateway ticket runtime changed')
  await drainGatewayTicketBridges()
  await rejected
  expect(spawn).not.toHaveBeenCalled()
})

import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { access, chmod, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, it, vi } from 'vitest'

import { cloudWorkerEnvironment, driveCloudWorkerTurn, launchCloudWorkerTurn } from './cloud-worker-turn'

it('keeps the Linux keyring session available without inheriting Cloud or database credentials', () => {
  const parent = {
    PATH: '/usr/bin', DBUS_SESSION_BUS_ADDRESS: 'unix:path=/session/bus', XDG_RUNTIME_DIR: '/session',
    HERMES_DATABASE_URL: 'fixture-database', SEMANTIER_CLOUD_API_KEY: 'fixture-secret'
  }

  expect(cloudWorkerEnvironment({ PATH: '/runtime/bin' }, parent, 'linux')).toEqual({
    PATH: '/runtime/bin', DBUS_SESSION_BUS_ADDRESS: 'unix:path=/session/bus', XDG_RUNTIME_DIR: '/session'
  })
  expect(cloudWorkerEnvironment({}, parent, 'win32')).toEqual({ PATH: '/usr/bin' })
})

it('drives the private process pipe through the terminal Cloud receipt', async () => {
  const child = spawn(process.execPath, ['-e', `
    const readline = require("node:readline");
    const input = readline.createInterface({ input: process.stdin });
    const send = frame => process.stdout.write(JSON.stringify(frame) + "\\n");
    let stage = 0;
    input.on("line", line => {
      const frame = JSON.parse(line);
      if (stage === 0 && frame.scope?.pid === process.pid &&
          frame.sessiondb_transport === "cloud-owner" && !frame.scope.secret) {
        stage++;
        send({ type: "ready", pid: process.pid });
        send({ type: "delta", text: "answer" });
        send({ type: "result", result: { final_response: "answer" } });
      } else if (stage === 1 && frame.type === "finish") {
        stage++;
        send({ type: "sessiondb.persist", id: "terminal", operation: "execution.finish" });
      } else if (stage === 2 && frame.id === "terminal" && frame.result?.status === "terminal") {
        send({ type: "finished" });
        input.close();
      } else {
        process.exit(2);
      }
    });
    send({ type: "hello", pid: process.pid });
  `], { stdio: ['pipe', 'pipe', 'ignore'] })

  const exited = once(child, 'exit')
  const relay = vi.fn().mockResolvedValue({ type: 'sessiondb.receipt', id: 'terminal', result: { status: 'terminal' } })
  const onEvent = vi.fn().mockResolvedValue(undefined)

  try {
    await expect(driveCloudWorkerTurn({
      stdout: child.stdout,
      write: async frame => {
        await new Promise<void>((resolve, reject) => child.stdin.write(JSON.stringify(frame) + '\n',
          error => error ? reject(error) : resolve()))
      },
      verifyWorker: async hello => hello.pid === child.pid,
      turn: { version: 1, text: 'continue' },
      worker: { bootstrap: pid => ({ sessiondb_transport: 'cloud-owner', scope: { pid } }), relay },
      onEvent
    })).resolves.toEqual({ final_response: 'answer' })
    expect(relay).toHaveBeenCalledWith({ type: 'sessiondb.persist', id: 'terminal', operation: 'execution.finish' })
    expect(onEvent).toHaveBeenCalledWith({ type: 'delta', text: 'answer' })
  } finally {
    child.stdin.end()
    await exited
  }
})

it('refuses completion without a committed terminal receipt', async () => {
  async function* stdout() {
    yield Buffer.from([
      { type: 'hello', pid: 123 }, { type: 'ready', pid: 123 },
      { type: 'result', result: { final_response: 'uncertain' } }, { type: 'finished' }
    ].map(frame => JSON.stringify(frame) + '\n').join(''))
  }

  await expect(driveCloudWorkerTurn({
    stdout: stdout(), write: async () => {}, verifyWorker: async () => true, turn: {},
    worker: { bootstrap: () => ({}), relay: async () => ({}) }, onEvent: async () => {}
  })).rejects.toThrow('Unexpected managed worker frame')
})

it.skipIf(!process.env.PYTHON)('launches the managed worker module with private pipes', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'cloud-worker-owner-'))

  try {
    await mkdir(join(cwd, 'agent'))
    await writeFile(join(cwd, 'agent', '__init__.py'), '')
    await writeFile(join(cwd, 'agent', 'managed_worker.py'), `
import json, os, sys
def send(**frame):
    print(json.dumps(frame), flush=True)
send(type="hello", pid=os.getpid())
bootstrap = json.loads(sys.stdin.readline())
assert bootstrap["scope"]["pid"] == os.getpid()
assert bootstrap["sessiondb_transport"] == "cloud-owner"
send(type="ready", pid=os.getpid())
send(type="result", result={"final_response": "local process"})
assert json.loads(sys.stdin.readline()) == {"type": "finish"}
send(type="sessiondb.persist", operation="execution.finish")
assert json.loads(sys.stdin.readline())["result"]["status"] == "terminal"
send(type="finished")
`)

    await expect(launchCloudWorkerTurn({
      python: process.env.PYTHON!, cwd, env: { ...process.env, PYTHONPATH: cwd }, turn: { version: 1 },
      worker: {
        bootstrap: pid => ({ sessiondb_transport: 'cloud-owner', scope: { pid } }),
        relay: async () => ({ type: 'sessiondb.receipt', result: { status: 'terminal' } })
      },
      onEvent: async () => {}
    })).resolves.toEqual({ final_response: 'local process' })
  } finally {
    await rm(cwd, { recursive: true, force: true })
  }
})

it('retires only a proven unstarted assignment', async () => {
  async function* stdout(withReceipt: boolean) {
    const frames = [{ type: 'hello', pid: 123 }, ...(withReceipt ? [{ type: 'sessiondb.persist' }] : []),
      { type: 'error', reason: 'cloud_worker_not_started' }]

    yield Buffer.from(frames.map(frame => JSON.stringify(frame) + '\n').join(''))
  }

  const retireUnstarted = vi.fn().mockResolvedValue(undefined)

  const options = {
    write: async () => {}, verifyWorker: async () => true, turn: {},
    worker: { bootstrap: () => ({}), relay: async () => ({}), retireUnstarted }, onEvent: async () => {}
  }

  await expect(driveCloudWorkerTurn({ stdout: stdout(false), ...options })).rejects.toThrow('could not start')
  expect(retireUnstarted).toHaveBeenCalledTimes(1)
  await expect(driveCloudWorkerTurn({ stdout: stdout(true), ...options })).rejects.toThrow('Unexpected managed worker frame')
  expect(retireUnstarted).toHaveBeenCalledTimes(1)
})

it('drains the terminal receipt after an unhandled approval stops the turn', async () => {
  async function* stdout() {
    yield Buffer.from([
      { type: 'hello', pid: 123 }, { type: 'ready', pid: 123 }, { type: 'approval' },
      { type: 'result', result: { final_response: '', interrupted: true } },
      { type: 'sessiondb.persist', operation: 'execution.finish' }, { type: 'finished' }
    ].map(frame => JSON.stringify(frame) + '\n').join(''))
  }

  const write = vi.fn().mockResolvedValue(undefined)

  await expect(driveCloudWorkerTurn({
    stdout: stdout(), write, verifyWorker: async () => true, turn: {},
    worker: { bootstrap: () => ({ version: 1 }), relay: async () => ({ result: { status: 'terminal' } }) },
    onEvent: async () => {throw new Error('Interactive response needed.')}
  })).rejects.toThrow('Interactive response needed.')
  expect(write.mock.calls.map(call => call[0])).toEqual([
    { version: 1 }, { type: 'stop' }, { type: 'finish' }, { result: { status: 'terminal' } }
  ])
})

it.skipIf(!process.env.PYTHON)('retires Cloud admission if Stop arrives before worker bootstrap', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'cloud-worker-before-hello-'))

  try {
    await mkdir(join(cwd, 'agent'))
    await writeFile(join(cwd, 'agent', '__init__.py'), '')
    await writeFile(join(cwd, 'agent', 'managed_worker.py'), `
from pathlib import Path
import json, os, time
Path("started").touch()
time.sleep(0.5)
print(json.dumps({"type": "hello", "pid": os.getpid()}), flush=True)
`)

    const controller = new AbortController()
    const retireUnstarted = vi.fn().mockResolvedValue(undefined)
    const bootstrap = vi.fn()
    const relay = vi.fn()

    const stopped = expect(launchCloudWorkerTurn({
      python: process.env.PYTHON!, cwd, env: { ...process.env, PYTHONPATH: cwd },
      signal: controller.signal, turn: { version: 1 },
      worker: { bootstrap, relay, retireUnstarted },
      onEvent: async () => {}
    })).rejects.toThrow()

    await vi.waitFor(() => access(join(cwd, 'started')))
    controller.abort()
    await stopped
    expect(retireUnstarted).toHaveBeenCalledTimes(1)
    expect(bootstrap).not.toHaveBeenCalled()
    expect(relay).not.toHaveBeenCalled()
  } finally {
    await rm(cwd, { recursive: true, force: true })
  }
})

it.skipIf(!process.env.PYTHON).each(['direct', 'via launcher'])('retires the production worker after a profile refusal (%s)', async mode => {
  if (mode === 'via launcher' && process.platform === 'win32') {return}
  const cwd = await mkdtemp(join(tmpdir(), 'cloud-worker-empty-profile-'))
  const source = fileURLToPath(new URL('../../../', import.meta.url))
  const executionId = 'cloud:' + 'a'.repeat(32)
  const sessionId = 'workspace:session'
  const retireUnstarted = vi.fn().mockResolvedValue(undefined)
  const relay = vi.fn()

  try {
    let python = process.env.PYTHON!

    if (mode === 'via launcher') {
      python = join(cwd, 'python-launcher')
      await writeFile(python, '#!/bin/sh\n"$FIXTURE_PYTHON" "$@"\n')
      await chmod(python, 0o700)
    }

    await expect(launchCloudWorkerTurn({
      python, cwd, env: { PATH: process.env.PATH, PYTHONPATH: source, HERMES_HOME: cwd, FIXTURE_PYTHON: process.env.PYTHON },
      turn: {
        version: 1, home: cwd, api_key: null, text: 'hello', route: executionId,
        user_id: 'account', chat_id: sessionId, turn_author: null,
        safe_mode: false, ignore_user_config: false
      },
      worker: {
        bootstrap: pid => ({
          sessiondb_transport: 'cloud-owner', request_identity: 'request',
          scope: { session_id: sessionId, execution_id: executionId, epoch: 1, generation: 0, pid },
          policy: { origin: 'https://cloud.example', model: 'model', account_id: 'payer', revision: 'revision', cwd }
        }),
        relay, retireUnstarted
      },
      onEvent: async () => {}
    })).rejects.toThrow('The native profile could not start this Cloud turn.')
    expect(relay).not.toHaveBeenCalled()
    expect(retireUnstarted).toHaveBeenCalledTimes(1)
    await expect(access(join(cwd, 'state.db'))).rejects.toMatchObject({ code: 'ENOENT' })
  } finally {
    await rm(cwd, { recursive: true, force: true })
  }
})

const socialScope = { session_id: 'ws:chat', execution_id: 'cloud:exec', epoch: 9, generation: 4 }
const socialId = '1'.repeat(32)

const socialFrame = { type: 'social.preview.request', id: socialId, ...socialScope,
  method: 'preview.context', params: {} }

async function exerciseSocialFrames(requests: Record<string, unknown>[], onSocialPreview?: (frame: Record<string, unknown>) => Promise<Record<string, unknown>>) {
  async function* stdout() {
    yield Buffer.from([
      { type: 'hello', pid: 123 }, { type: 'ready', pid: 123 }, ...requests,
      { type: 'result', result: { final_response: 'done' } },
      { type: 'sessiondb.persist', id: 'terminal', operation: 'execution.finish' },
      { type: 'finished' }
    ].map(frame => JSON.stringify(frame) + '\n').join(''))
  }

  const write = vi.fn().mockResolvedValue(undefined)
  const relay = vi.fn().mockResolvedValue({ type: 'sessiondb.receipt', id: 'terminal', result: { status: 'terminal' } })

  const run = driveCloudWorkerTurn({
    stdout: stdout(), write, verifyWorker: async () => true, turn: {},
    worker: { bootstrap: pid => ({ scope: { ...socialScope, pid } }), relay },
    onEvent: async () => {}, onSocialPreview
  })

  return { run, write, relay }
}

it('passes exactly one admitted Social context request to the owned callback, never the generic persistence relay', async () => {
  const observe = vi.fn().mockResolvedValue({ value: 'actual owner response' })
  const { run, write, relay } = await exerciseSocialFrames([socialFrame], observe)

  await expect(run).resolves.toEqual({ final_response: 'done' })
  expect(observe).toHaveBeenCalledExactlyOnceWith(socialFrame)
  expect(write).toHaveBeenCalledWith({ type: 'social.preview.response', id: socialId, result: { value: 'actual owner response' } })
  expect(relay).toHaveBeenCalledTimes(1)
  expect(relay).toHaveBeenCalledWith(expect.objectContaining({ operation: 'execution.finish' }))
})

it.each([
  [{ epoch: 10 }, 'wrong epoch'],
  [{ generation: 5 }, 'wrong generation'],
  [{ session_id: 'other:chat' }, 'foreign session'],
  [{ execution_id: 'cloud:foreign' }, 'wrong execution'],
  [{ method: 'window.read' }, 'generic window relay'],
  [{ method: 'preview.act', params: { action: 'publish' } }, 'publication'],
  [{ method: 'preview.act', params: { action: 'click' } }, 'generic click'],
  [{ method: 'preview.act', params: { action: 'import_word', word_input_authorized: true } }, 'forged authorization'],
  [{ method: 'preview.context', params: { guest_id: 99 } }, 'unowned context'],
  [{ ignored: true }, 'unrecognized fields']
])('refuses %s (%s) before any owned callback', async (overrides, _reason) => {
  const observe = vi.fn().mockResolvedValue({})
  const { run } = await exerciseSocialFrames([{ ...socialFrame, ...overrides }], observe)

  await expect(run).rejects.toThrow('Invalid managed Social preview request')
  expect(observe).not.toHaveBeenCalled()
})

it('refuses replay of the same Social correlation ID and absence of an actual owner callback', async () => {
  const observe = vi.fn().mockResolvedValue({})
  const repeated = await exerciseSocialFrames([socialFrame, socialFrame], observe)

  await expect(repeated.run).rejects.toThrow('Invalid managed Social preview request')
  expect(observe).toHaveBeenCalledTimes(1)

  const unbound = await exerciseSocialFrames([socialFrame])
  await expect(unbound.run).rejects.toThrow('Invalid managed Social preview request')
})

it('does not let the generic persistence relay forward a Social side-effect operation without its actual owner', async () => {
  const receipt = { type: 'sessiondb.persist', id: '2'.repeat(32), ...socialScope,
    operation:'social.draft.receipt', sequence:1, payload:{} }

  const {run, relay} = await exerciseSocialFrames([receipt])

  await expect(run).rejects.toThrow('Invalid managed Social receipt request')
  expect(relay).not.toHaveBeenCalled()
})

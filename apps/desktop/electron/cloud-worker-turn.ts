import { execFile, spawn } from 'node:child_process'
import { promisify } from 'node:util'

import { hiddenWindowsChildOptions } from './windows-child-options'

/** Drive the managed worker's existing bootstrap, controls and terminal receipt. */

const MAX_FRAME_BYTES = 4 * 1024 * 1024
const verifyWrappedWorker = promisify(execFile)

const VERIFY_WORKER_SCRIPT = `
import json, sys
from gateway.session_worker_reservation import verify_worker_process
verify_worker_process(int(sys.argv[1]), int(sys.argv[2]), json.loads(sys.argv[3]))
`

type Frame = Record<string, unknown>

function record(value: unknown): value is Frame {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value))
}

// Named Social actions only. Actual effect permission is never supplied by
// this worker frame: the origin-owned host checks real viewer observations,
// one-shot approval and its private signed receipt before dispatch.
function validSocialPreview(frame: Frame, scope: Frame | undefined) {
  const fields = ['type', 'id', 'session_id', 'execution_id', 'epoch', 'generation', 'method', 'params']
  const { method, params } = frame

  if (!scope || Object.keys(frame).length !== fields.length || !fields.every(key => key in frame) ||
      typeof frame.id !== 'string' || !/^[a-f0-9]{32}$/.test(frame.id) ||
      !['session_id', 'execution_id', 'epoch', 'generation'].every(key => frame[key] === scope[key]) ||
      typeof scope.session_id !== 'string' || typeof scope.execution_id !== 'string' ||
      !Number.isSafeInteger(scope.epoch) || !Number.isSafeInteger(scope.generation) || !record(params)) {return false}

  if (method === 'preview.context') {return Object.keys(params).length === 0}

  if (method === 'preview.read') {
    return Object.keys(params).every(key => ['start', 'count', 'expected_binding', 'require_live', 'refresh_binding'].includes(key)) &&
      ['start', 'count'].every(key => !(key in params) || params[key] === null || (typeof params[key] === 'number' &&
        Number.isSafeInteger(params[key]) && Number(params[key]) >= 0)) &&
      record(params.expected_binding) && params.require_live === true && typeof params.refresh_binding === 'boolean'
  }

  if (method === 'preview.act' && params.action === 'elements') {
    return Object.keys(params).sort().join(',') === 'action,expected_binding' && record(params.expected_binding)
  }

  if (method === 'preview.act' && params.action === 'pin_word') {
    return Object.keys(params).sort().join(',') === 'action,expected_binding,word_source' &&
      record(params.expected_binding) && record(params.word_source)
  }

  if (method === 'social.approval' || method === 'preview.act') {
    const actions = method === 'social.approval' ? ['reserve_import', 'reserve_save']
      : ['import_word', 'verify_word_preview', 'save_word_draft', 'observe_word_draft_listing', 'verify_word_draft_readback', 'open_word_draft_listing', 'open_verified_word_draft']

    return actions.includes(String(params.action)) && Object.keys(params).sort().join(',') === 'action,expected_binding,word_input' &&
      record(params.expected_binding) && record(params.word_input)
  }

  return false
}

export function cloudWorkerEnvironment(runtime: NodeJS.ProcessEnv = {},
  parent: NodeJS.ProcessEnv = process.env, platform = process.platform): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {}

  const keys = ['PATH', 'HOME', 'USERPROFILE', 'SystemRoot', 'TEMP', 'TMP', 'TMPDIR',
    'APPDATA', 'LOCALAPPDATA', 'LANG', 'SSL_CERT_FILE', 'SSL_CERT_DIR', 'PYTHONPATH']

  // secret-tool resolves the existing protected device credential over the desktop session bus.
  if (platform === 'linux') {keys.push('DBUS_SESSION_BUS_ADDRESS', 'XDG_RUNTIME_DIR')}

  for (const key of keys) {
    const value = runtime[key] ?? parent[key]

    if (value !== undefined) {env[key] = value}
  }

  return env
}

async function* frames(chunks: AsyncIterable<Buffer>): AsyncGenerator<Frame> {
  let parts: Buffer[] = []
  let pendingBytes = 0

  for await (const chunk of chunks) {
    let start = 0

    while (start < chunk.length) {
      const newline = chunk.indexOf(10, start)
      const end = newline < 0 ? chunk.length : newline + 1

      pendingBytes += end - start

      if (pendingBytes > MAX_FRAME_BYTES) {
        throw new Error('Managed worker frame exceeded its limit.')
      }

      parts.push(chunk.subarray(start, end))
      start = end

      if (newline < 0) {continue}

      const data: unknown = JSON.parse(Buffer.concat(parts, pendingBytes).toString('utf8'))

      if (!data || typeof data !== 'object' || Array.isArray(data)) {
        throw new Error('Invalid managed worker frame.')
      }

      parts = []
      pendingBytes = 0
      yield data as Frame
    }
  }

  if (pendingBytes) {throw new Error('Incomplete managed worker frame.')}
}

interface CloudWorkerTurn {
  stdout: AsyncIterable<Buffer>
  write: (frame: Frame) => Promise<void>
  verifyWorker: (hello: Frame) => Promise<boolean>
  turn: Frame
  worker: {
    bootstrap: (pid: number) => Frame
    relay: (frame: Frame) => Promise<Frame>
    retireUnstarted?: () => Promise<void>
  }
  onEvent: (frame: Frame) => Promise<void>
  onSocialPreview?: (frame: Frame) => Promise<Frame>
  onSocialReceipt?: (frame: Frame, relay: (frame: Frame) => Promise<Frame>) => Promise<Frame>
  requestStop?: () => void
}

export async function driveCloudWorkerTurn({ stdout, write, verifyWorker, turn, worker, onEvent,
  requestStop, onSocialPreview, onSocialReceipt }: CloudWorkerTurn) {
  let pid: number | undefined
  let ready = false
  let result: Frame | undefined
  let terminalReceipt = false
  let requestedReceipt = false
  let eventFailure: { error: unknown } | undefined
  let admittedScope: Frame | undefined
  const socialRequests = new Set<string>()

  for await (const frame of frames(stdout)) {
    if (pid === undefined) {
      if (frame.type !== 'hello' || typeof frame.pid !== 'number' || !Number.isSafeInteger(frame.pid) ||
          frame.pid < 1 || !await verifyWorker(frame)) {
        throw new Error('Managed worker process identity refused.')
      }

      pid = frame.pid
      const bootstrap = worker.bootstrap(pid)

      if (record(bootstrap.scope)) {admittedScope = bootstrap.scope}
      await write({ ...turn, ...bootstrap })

      continue
    }

    if (frame.type === 'error' && frame.reason === 'cloud_worker_not_started' && !ready && !requestedReceipt) {
      await worker.retireUnstarted?.()
      throw new Error('The native profile could not start this Cloud turn.')
    }

    if (frame.type === 'social.preview.request') {
      if (!ready || result || eventFailure || !onSocialPreview || !validSocialPreview(frame, admittedScope) ||
          socialRequests.size >= 256 || socialRequests.has(String(frame.id))) {
        throw new Error('Invalid managed Social preview request.')
      }

      socialRequests.add(String(frame.id))
      const observed = await onSocialPreview(frame)

      if (!record(observed)) { throw new Error('Invalid managed Social preview response.') }
      await write({ type: 'social.preview.response', id: frame.id, result: observed })

      continue
    }

    if (frame.type === 'sessiondb.persist') {
      requestedReceipt = true

      if (frame.operation === 'execution.finish' && !result) {
        throw new Error('Managed worker requested completion before publishing its result.')
      }

      if (frame.operation === 'social.draft.receipt' && (!ready || !onSocialReceipt || eventFailure || result ||
          !admittedScope || !['session_id', 'execution_id', 'epoch', 'generation'].every(key => frame[key] === admittedScope![key]))) {
        throw new Error('Invalid managed Social receipt request.')
      }

      const receipt = frame.operation === 'social.draft.receipt'
        ? await onSocialReceipt!(frame, request => worker.relay(request))
        : await worker.relay(frame)

      if (frame.operation === 'execution.finish' && (receipt.result as Frame | undefined)?.status === 'terminal') {
        terminalReceipt = true
      }

      await write(receipt)

      continue
    }

    if (frame.type === 'ready' && frame.pid === pid && !ready) {
      ready = true

      continue
    }

    if (ready && !result && frame.type === 'result') {
      const response = frame.result as Frame | null

      if (!response || typeof response.final_response !== 'string') {
        throw new Error('Invalid managed worker result.')
      }

      result = response
      await write({ type: 'finish' })

      continue
    }

    if (result && terminalReceipt && frame.type === 'finished') {
      if (eventFailure) {throw eventFailure.error}

      return result
    }

    if (ready && !result && ['delta', 'tool.start', 'tool.complete', 'approval', 'clarify', 'prompt_settled'].includes(String(frame.type))) {
      if (!eventFailure) {
        try {
          await onEvent(frame)
        } catch (error) {
          eventFailure = { error }

          if (requestStop) {requestStop()} else {await write({ type: 'stop' })}
        }
      }

      continue
    }

    throw new Error('Unexpected managed worker frame.')
  }

  throw new Error('Managed worker stopped before its terminal receipt.')
}

interface CloudWorkerLaunch extends Pick<CloudWorkerTurn, 'turn' | 'worker' | 'onEvent' | 'onSocialPreview' | 'onSocialReceipt'> {
  /** Trusted local runtime resolver supplies the exact Python interpreter and its environment. */
  python: string
  cwd: string
  env: NodeJS.ProcessEnv
  signal?: AbortSignal
}

export async function launchCloudWorkerTurn({ python, cwd, env, signal, ...turn }: CloudWorkerLaunch) {
  signal?.throwIfAborted()

  const child = spawn(python, ['-P', '-u', '-m', 'agent.managed_worker'], hiddenWindowsChildOptions({
    cwd, env, shell: false, stdio: ['pipe', 'pipe', 'ignore']
  }))

  const stdin = child.stdin!
  const stdout = child.stdout!
  let closed = false
  let bootstrapAttempted = false
  let stopTimer: ReturnType<typeof setTimeout> | undefined

  const exited = new Promise<void>(resolve => {
    child.once('close', () => {
      closed = true
      resolve()
    })
  })

  function write(frame: Frame) {
    const line = JSON.stringify(frame) + '\n'

    if (Buffer.byteLength(line) > MAX_FRAME_BYTES) {
      return Promise.reject(new Error('Managed worker control frame exceeded its limit.'))
    }

    return new Promise<void>((resolve, reject) => {
      stdin.write(line, error => error ? reject(error) : resolve())
    })
  }

  function stop() {
    if (closed || stopTimer) {return}

    stopTimer = setTimeout(() => child.kill('SIGKILL'), 30_000)

    if (!bootstrapAttempted) {
      child.kill()

      return
    }

    void write({ type: 'stop' }).catch(() => child.kill())
  }

  // The child may exit while the owner is waiting for an HTTPS receipt.
  // Write callbacks and the stdout iterator carry the failures to the turn.
  stdin.on('error', () => {})
  child.on('error', () => {})
  signal?.addEventListener('abort', stop, { once: true })

  try {
    return await driveCloudWorkerTurn({
      ...turn, stdout, write: frame => {
        if (!bootstrapAttempted) {signal?.throwIfAborted()}
        bootstrapAttempted = true

        return write(frame)
      }, requestStop: stop, verifyWorker: async hello => {
        signal?.throwIfAborted()

        if (!child.pid || child.exitCode !== null || child.signalCode !== null) {return false}

        if (hello.pid === child.pid) {return true}

        const { type, pid, birth, ancestors } = hello

        if (!Array.isArray(ancestors) || ancestors.length > 3 || !ancestors.every(Number.isSafeInteger) ||
            typeof birth !== 'number' || !Number.isFinite(birth)) {return false}

        try {
          await verifyWrappedWorker(python, [
            '-P', '-c', VERIFY_WORKER_SCRIPT, String(process.pid), String(child.pid),
            JSON.stringify({ type, pid, birth, ancestors })
          ], hiddenWindowsChildOptions({ cwd, env, signal, timeout: 5000, maxBuffer: 16384 }))
        } catch {
          return false
        }

        return child.exitCode === null && child.signalCode === null
      }
    })
  } catch (error) {
    if (!bootstrapAttempted) {await turn.worker.retireUnstarted?.()}
    throw error
  } finally {
    signal?.removeEventListener('abort', stop)
    clearTimeout(stopTimer)
    stdin.end()

    if (!closed) {child.kill('SIGKILL')}
    await exited
  }
}

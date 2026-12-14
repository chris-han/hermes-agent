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

function startupFailureDetail(frame: Frame): string {
  if (frame.stage === 'bind_policy') {return ' The Worker could not bind the resolved policy.'}
  if (frame.stage !== 'resolve_profile') {return ''}

  switch (frame.category) {
    case 'profile_changed': return ' The selected local profile changed before launch.'
    case 'device_connection_required': return ' The configured Cloud device connection could not be verified.'
    case 'model_selection_changed': return ' The selected model or account changed before launch.'
    case 'catalog_unavailable': return ' The Cloud model catalog could not be read.'
    case 'profile_timeout': return ' Profile resolution did not complete in time.'
    default: return ' The profile could not be resolved.'
  }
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
  requestStop?: () => void
}

export async function driveCloudWorkerTurn({ stdout, write, verifyWorker, turn, worker, onEvent,
  requestStop }: CloudWorkerTurn) {
  let pid: number | undefined
  let ready = false
  let result: Frame | undefined
  let terminalReceipt = false
  let requestedReceipt = false
  let eventFailure: { error: unknown } | undefined

  for await (const frame of frames(stdout)) {
    if (pid === undefined) {
      if (frame.type !== 'hello' || typeof frame.pid !== 'number' || !Number.isSafeInteger(frame.pid) ||
          frame.pid < 1 || !await verifyWorker(frame)) {
        throw new Error('Managed worker process identity refused.')
      }

      pid = frame.pid
      await write({ ...turn, ...worker.bootstrap(pid) })

      continue
    }

    if (frame.type === 'error' && frame.reason === 'cloud_worker_not_started' && !ready && !requestedReceipt) {
      await worker.retireUnstarted?.()
      throw new Error('The native profile could not start this Cloud turn.' + startupFailureDetail(frame))
    }

    if (frame.type === 'sessiondb.persist') {
      requestedReceipt = true

      if (frame.operation === 'execution.finish' && !result) {
        throw new Error('Managed worker requested completion before publishing its result.')
      }

      const receipt = await worker.relay(frame)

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

interface CloudWorkerLaunch extends Pick<CloudWorkerTurn, 'turn' | 'worker' | 'onEvent'> {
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

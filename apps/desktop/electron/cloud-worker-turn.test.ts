import { spawn } from 'node:child_process'
import { once } from 'node:events'

import { expect, it, vi } from 'vitest'

import { driveCloudWorkerTurn } from './cloud-worker-turn'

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

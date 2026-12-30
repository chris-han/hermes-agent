const assert = require('node:assert/strict')
const { PassThrough } = require('node:stream')
const test = require('node:test')
const { EventEmitter } = require('node:events')
const { rendererTransport, verifyFacts, runPty, within, supervise, acceptancePaths } = require('./accept-installed.cjs')

test('private renderer pipe frames fragmented UTF-8 and closes on invalid input', () => {
  const writer = new PassThrough()
  const reader = new PassThrough()
  const transport = rendererTransport({ stdio: [null, null, null, writer, reader] })
  const messages = []
  transport.onmessage = value => messages.push(value)
  transport.send({ id: 1 })
  assert.equal(writer.read().toString(), '{"id":1}\0')
  const reply = Buffer.from('{"label":"中"}\0{"id":2}\0')
  reader.write(reply.subarray(0, 11))
  assert.deepEqual(messages, [])
  reader.write(reply.subarray(11))
  assert.deepEqual(messages, [{ label: '中' }, { id: 2 }])
  const closed = []
  transport.onclose = reason => closed.push(reason)
  reader.write('malformed\0')
  transport.close()
  assert.equal(closed.length, 1)
  assert.match(closed[0], /Invalid renderer pipe message/)
  assert.ok(reader.destroyed && writer.destroyed)
})

test('installed rehearsal and packaged desktop agree on a single private home', async () => {
  const { resolveDesktopHermesHome } = await import('../../apps/desktop/electron/data-paths.mjs')
  const env = acceptancePaths('D:\\isolated\\attempt')
  assert.equal(env.HERMES_DESKTOP_USER_DATA_DIR, 'D:\\isolated\\attempt\\userdata')
  assert.equal(env.HERMES_HOME, 'D:\\isolated\\attempt\\userdata\\hermes-home')
  const { applyBundleEnvironment } = await import('../../apps/desktop/scripts/bundle-env.mjs')
  const bundled = applyBundleEnvironment(env, { HERMES_HOME: null, HERMES_DATA_DIR_SUFFIX: '-semantier-acceptance' })
  for (const effective of [env, bundled]) {
    const home = resolveDesktopHermesHome({ home: 'C:\\elsewhere', env: effective, platform: 'win32' })
    assert.equal(home, env.HERMES_HOME)
  }
})

test('only the installed, visible, isolated bundle at the bound revision qualifies', () => {
  const binding = {
    version: '0.0.123', sourceCommit: 'a'.repeat(40),
    executable: 'C:\\fixture\\app\\Semantier Agent.exe', output: 'D:\\run'
  }
  const native = {
    path: binding.executable, registered: binding.executable, version: '0.0.123.0',
    windowVisible: true, windowVisibleWaitMs: 14
  }
  const app = {
    platform: 'win32', payload: 'bundled', appVersion: binding.version, commit: binding.sourceCommit,
    hermesHome: 'D:\\run\\userdata\\hermes-home'
  }
  assert.equal(verifyFacts(binding, native, app).version, binding.version)
  for (const delta of [{ path: 'C:\\user.exe' }, { registered: 'C:\\other.exe' },
    { windowVisible: false }, { version: '0.0.122.0' }]) {
    assert.throws(() => verifyFacts(binding, { ...native, ...delta }, app))
  }
  for (const delta of [{ platform: 'linux' }, { payload: 'light' }, { appVersion: '0.0.124' },
    { commit: 'b'.repeat(40) }, { hermesHome: 'D:\\user' },
    { hermesHome: 'D:\\run\\hermes-home' }, { hermesHome: 'D:\\run\\userdata' },
    { hermesHome: 'D:\\other\\userdata\\hermes-home' }]) {
    assert.throws(() => verifyFacts(binding, native, { ...app, ...delta }))
  }
})

test('PTY checks expanded output and disposes on write failure', async () => {
  const steps = []
  const terminal = {
    start: async () => ({ id: 'p', shell: 'cmd' }),
    onData(id, fn) { this.receive = fn; return () => steps.push('off') },
    attach: async id => steps.push('attach:' + id),
    write: async () => { throw new Error('write refused') },
    dispose: async id => steps.push('dispose:' + id)
  }
  await assert.rejects(runPty(terminal), /write refused/)
  assert.deepEqual(steps, ['attach:p', 'off', 'dispose:p'])
  terminal.write = async (id, data) => {
    assert.equal(id, 'p')
    assert.ok(!data.includes('AMD64'))
    terminal.receive(data)
    terminal.receive('SEMANTIER_REAL_PTY_AM')
    terminal.receive('D64_OK')
  }
  const result = await runPty(terminal)
  assert.equal(result.shell, 'cmd')
  assert.ok(result.output.includes('SEMANTIER_REAL_PTY_AMD64_OK'))
  assert.deepEqual(steps.slice(3), ['attach:p', 'off', 'dispose:p'])
})

const stall = () => new Promise(() => {})

test('PTY deadline includes a blocked renderer, start and dispose', async () => {
  for (const phase of ['evaluate', 'start', 'dispose']) {
    const terminal = {
      start: async () => phase === 'start' ? stall() : { id: 'p' },
      onData(id, fn) { this.receive = fn },
      attach: async () => {},
      write: async () => terminal.receive('SEMANTIER_REAL_PTY_AMD64_OK'),
      dispose: stall
    }
    const task = phase === 'evaluate' ? stall() : runPty(terminal)
    await assert.rejects(within(task, 5, 'PTY IPC'), /PTY IPC deadline exceeded/)
  }
})

test('window deadline still requests a clean exit and never kills an exited child', async () => {
  const child = new EventEmitter()
  child.kill = () => assert.fail('child already exited')
  const shutdown = async () => {
    child.exitCode = 0
    child.emit('close', 0)
  }
  await assert.rejects(supervise(child, stall, shutdown, 5, 50), /window and PTY deadline exceeded/)
  assert.equal(child.exitCode, 0)
})

test('a stalled close terminates only the owned process handle, exactly once', async () => {
  const child = new EventEmitter()
  let kills = 0
  child.kill = function () {
    assert.equal(this, child)
    kills++
    this.killed = true
  }
  await assert.rejects(supervise(child, async () => {}, stall, 50, 5), /shutdown deadline exceeded/)
  assert.equal(kills, 1)
  child.signalCode = 'SIGTERM'
  await assert.rejects(supervise(child, async () => {}, stall, 50, 5), /shutdown deadline exceeded/)
  assert.equal(kills, 1)
})

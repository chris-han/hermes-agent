const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const { spawn, execFile } = require('node:child_process')
const { once } = require('node:events')
const { promisify } = require('node:util')

// Playwright's Electron launcher requires the Node inspector. The signed
// package disables it. Use Chromium's inherited child pipes only, never a
// listening socket, and retain the actual process for identity and stderr.
function rendererTransport(child) {
  const [, , , writer, reader] = child.stdio
  let pending = ''
  let closed = false
  const transport = {
    send(message) { writer.write(JSON.stringify(message) + '\0') },
    close(reason) {
      if (closed) return
      closed = true
      writer.destroy()
      reader.destroy()
      transport.onclose?.(reason)
    }
  }
  reader.setEncoding('utf8')
  reader.on('data', chunk => {
    const records = (pending + chunk).split('\0')
    pending = records.pop()
    for (const record of records) {
      try { transport.onmessage(JSON.parse(record)) }
      catch { return transport.close('Invalid renderer pipe message') }
    }
  })
  reader.on('end', () => transport.close())
  for (const pipe of [writer, reader]) {
    pipe.on('error', error => transport.close(error.message))
  }
  return transport
}

async function installedWindow(pid) {
  assert.ok(Number.isSafeInteger(pid) && pid > 0)
  // MainWindowHandle, as in Get-NativeWindow, only identifies a visible
  // top-level window. Query the exact child, never another open installation.
  const command = `
    $ErrorActionPreference='Stop'
    [Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
    $process=Get-Process -Id ${pid}
    $timer=[Diagnostics.Stopwatch]::StartNew()
    while (!$process.MainWindowHandle) {
      if ($process.HasExited -or $timer.ElapsedMilliseconds -ge 60000) {throw 'No visible installed window'}
      Start-Sleep -Milliseconds 100
      $process.Refresh()
    }
    $wait=$timer.ElapsedMilliseconds
    $registered=@(Get-AppxPackage -Name Semantier.Agent.Acceptance)
    if ($registered.Count -ne 1 -or $registered[0].Status -ne 'Ok') {throw 'Installed registration unavailable'}
    [ordered]@{
      path=$process.Path
      registered=Join-Path $registered[0].InstallLocation 'app\\Semantier Agent.exe'
      version=$registered[0].Version.ToString()
      windowVisible=($process.MainWindowHandle -ne 0)
      windowVisibleWaitMs=$wait
    } | ConvertTo-Json -Compress`
  const shell = path.join(process.env.SYSTEMROOT, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')
  const { stdout } = await promisify(execFile)(shell, ['-NoProfile', '-NonInteractive', '-Command', command], {
    timeout: 80000, windowsHide: true
  })
  return JSON.parse(stdout)
}

// The Acceptance bundle clears HERMES_HOME before desktop path resolution.
// Pin both launch paths to the same private directory as a fresh installation.
function acceptancePaths(output) {
  const userdata = path.win32.join(output, 'userdata')
  return {
    HERMES_DESKTOP_USER_DATA_DIR: userdata,
    HERMES_HOME: path.win32.join(userdata, 'hermes-home')
  }
}

function verifyFacts(binding, native, app) {
  const local = name => path.win32.resolve(name).toLowerCase()
  assert.equal(local(native.path), local(binding.executable))
  assert.equal(local(native.registered), local(binding.executable))
  assert.equal(native.version.split('.').slice(0, 3).join('.'), binding.version)
  assert.equal(native.windowVisible, true)
  assert.equal(app.platform, 'win32')
  assert.equal(app.payload, 'bundled')
  assert.equal(app.commit, binding.sourceCommit)
  assert.equal(app.appVersion, binding.version)
  assert.equal(local(app.hermesHome), local(acceptancePaths(binding.output).HERMES_HOME))
  return {
    packaged: true, version: app.appVersion, platform: app.platform, executable: native.path,
    commit: app.commit, packageVersion: native.version, windowVisible: native.windowVisible,
    windowVisibleWaitMs: native.windowVisibleWaitMs
  }
}

async function runPty(api = window.hermesDesktop.terminal) {
  const session = await api.start({ cols: 100, rows: 30 })
  let off, timer
  try {
    return await new Promise((resolve, reject) => {
      let output = ''
      timer = setTimeout(() => reject(Error('PTY deadline exceeded')), 30000)
      off = api.onData(session.id, data => {
        output += typeof data === 'string' ? data : JSON.stringify(data)
        if (output.includes('SEMANTIER_REAL_PTY_AMD64_OK')) resolve({ shell: session.shell, output })
      })
      api.attach(session.id).then(() => api.write(session.id,
        'cmd.exe /d /c "echo SEMANTIER_REAL_PTY_%PROCESSOR_ARCHITECTURE%_OK"\r')).catch(reject)
    })
  } finally {
    clearTimeout(timer)
    off?.()
    await api.dispose(session.id)
  }
}

function launch(binding) {
  const env = Object.fromEntries(Object.entries(process.env).filter(([name]) =>
    /^(PATH|SYSTEMROOT|WINDIR|COMSPEC|PATHEXT|USERPROFILE|SYSTEMDRIVE|PROCESSOR_ARCHITECTURE|NUMBER_OF_PROCESSORS|APPDATA|LOCALAPPDATA|TEMP|TMP|PROGRAMFILES|PROGRAMFILES\(X86\))$/i.test(name)))
  return spawn(binding.executable, ['--remote-debugging-pipe'], {
    cwd: path.dirname(binding.executable), stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'],
    env: {
      ...env, ...acceptancePaths(binding.output),
      HERMES_DESKTOP_IGNORE_EXISTING: '1', HERMES_DESKTOP_SKIP_QUIT_CONFIRM: '1',
      HERMES_DESKTOP_SKIP_PROTOCOL_REGISTRATION: '1', HERMES_DESKTOP_CDP_PORT: 'off'
    }
  })
}

async function within(task, timeoutMs, label) {
  let timer
  try {
    return await Promise.race([task, new Promise((_, reject) => {
      timer = setTimeout(() => reject(Error(label + ' deadline exceeded')), timeoutMs)
    })])
  } finally {
    clearTimeout(timer)
  }
}

// Preserve the existing launch, visibility and backend waits. Keep shutdown
// independently bounded even if the renderer never returns an IPC reply.
async function supervise(child, inspect, shutdown, timeoutMs = 660000, shutdownMs = 30000) {
  const stopped = once(child, 'close')
  try {
    await within(inspect(), timeoutMs, 'Installed window and PTY')
  } finally {
    try {
      await within(Promise.all([shutdown(), stopped]), shutdownMs, 'Installed process shutdown')
    } finally {
      // Use only the original ChildProcess handle. No PID or image lookup.
      if (child.exitCode == null && child.signalCode == null && !child.killed) child.kill()
    }
  }
}

async function qualify(binding) {
  const { chromium } = require(binding.playwright)
  const child = launch(binding)
  const errors = []
  let tail = ''
  child.stderr.setEncoding('utf8').on('data', data => {
    const line = tail + data
    if (line.includes('ERR_MODULE_NOT_FOUND')) errors.push('ERR_MODULE_NOT_FOUND')
    tail = line.slice(-20)
  })
  await once(child, 'spawn')
  const transport = rendererTransport(child)
  let browser, page, facts, pty
  const inspect = async () => {
    browser = await chromium.connectOverCDP(transport, { noDefaults: true, timeout: 120000 })
    const context = browser.contexts()[0]
    page = context.pages()[0] || await context.waitForEvent('page', { timeout: 120000 })
    await page.waitForLoadState('domcontentloaded')
    assert.ok(await page.isVisible('body'))
    const native = await installedWindow(child.pid)
    await page.waitForFunction(async () => {
      try {
        const profile = await window.hermesDesktop.api({ path: '/api/profiles/active' })
        return typeof profile.current === 'string' && profile.current.length > 0
      } catch { return false }
    }, null, { timeout: 180000, polling: 2000 })
    const app = await page.evaluate(async () => {
      const { appVersion, commit, payload, platform, hermesHome } = await window.hermesDesktop.getVersion()
      return { appVersion, commit, payload, platform, hermesHome }
    })
    facts = verifyFacts(binding, native, app)
    pty = await within(page.evaluate(runPty), 45000, 'PTY IPC')
    await page.screenshot({ path: path.join(binding.output, 'window.png') })
  }
  try {
    await supervise(child, inspect, async () => {
      if (page && !page.isClosed()) await page.close()
      await browser?.close()
    })
  } finally {
    transport.close()
    child.stderr.destroy()
  }
  assert.equal(child.exitCode, 0, 'Installed process did not shut down cleanly')
  assert.deepEqual(errors, [])
  return { result: 'WINDOW_PTY_PASS', binding, facts, pty, errors }
}

if (require.main === module) {
  const binding = JSON.parse(fs.readFileSync(process.argv[2], 'utf8').replace(/^\uFEFF/, ''))
  fs.mkdirSync(binding.output, { recursive: true })
  qualify(binding).then(receipt => {
    fs.writeFileSync(path.join(binding.output, 'acceptance.json'), JSON.stringify(receipt, null, 2))
  }).catch(error => {
    fs.writeFileSync(path.join(binding.output, 'failure.txt'), error.stack)
    process.exitCode = 1
  })
}

module.exports = { rendererTransport, verifyFacts, runPty, within, supervise, acceptancePaths }

#!/usr/bin/env node
import { execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { appendFileSync, closeSync, lstatSync, openSync, readSync, mkdirSync, existsSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { open } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { delimiter, dirname, join, resolve, sep, win32 } from 'node:path'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

// Only package metadata that does not affect dependency/lifecycle resolution is omitted.
export function dependencyContents(bytes, lock = false, cosmeticVersion = true) {
  const value = JSON.parse(bytes)
  const cosmetic = object => {
    const copy = {...object}
    for (const key of [...(cosmeticVersion ? ['version'] : []), 'productName', 'description']) delete copy[key]
    return copy
  }
  if (!lock) return JSON.stringify(cosmetic(value))
  const packages = Object.fromEntries(Object.entries(value.packages || {}).map(([key, entry]) =>
    [key, key === '' || key === 'apps/desktop' ? cosmetic(entry) : entry]))
  return JSON.stringify({...cosmetic(value), packages})
}

export function cacheDiagnostic(source, scope, record) {
  const directory = join(source, '.cache/desktop-inputs/diagnostics')
  mkdirSync(directory, {recursive:true})
  appendFileSync(join(directory, scope + '.jsonl'), JSON.stringify({producedAt:new Date().toISOString(),...record}) + '\n')
}

// npm.cmd needs a shell. Use npm's JS entrypoint so paths remain argv on Windows.
export function npmCommand({ env = process.env } = {}) {
  const names = process.platform === 'win32' ? ['npm.cmd', 'npm'] : ['npm']
  const canonical = Object.fromEntries(Object.entries(env).map(([key, value]) => [key.toUpperCase(), value]))
  const candidates = [canonical.NPM_EXECPATH]
  for (const dir of (canonical.PATH || '').split(delimiter)) {
    for (const name of names) {
      const bin = join(dir, name)
      if (!existsSync(bin)) continue
      const prefix = dirname(realpathSync(bin))
      const lib = join(prefix, '../lib')
      candidates.push(
        join(prefix, 'node_modules/npm/bin/npm-cli.js'),
        join(prefix, '../lib/node_modules/npm/bin/npm-cli.js'),
        // Nix packages use lib/npm or a versioned lib/npm* directory.
        // Discover the installed JS entrypoint, never parse/execute its shell wrapper.
        ...(existsSync(lib) ? readdirSync(lib).filter(name => name.startsWith('npm')).sort()
          .map(name => join(lib, name, 'bin/npm-cli.js')) : []),
        realpathSync(bin),
      )
    }
  }
  const cli = candidates.find(path => path && path.endsWith('.js') && existsSync(path))
  if (!cli) throw new Error('npm CLI is required on PATH')
  return [process.execPath, cli]
}

// npm's own manifest states its version — no child spawn. A node-under-node spawn
// hits Windows Job-Object EBUSY (#123933), and the probe runs before the reuse
// short-circuit: a read-only version read must not abort an otherwise complete run.
// npm_execpath may point through a symlink; the manifest sits beside the resolved
// CLI, never beside the link. Layouts without a readable manifest return undefined
// so the caller falls back to the child probe, matching the pre-manifest behavior.
function npmManifestVersion(cli) {
  try {
    return JSON.parse(readFileSync(join(dirname(realpathSync(cli)), '..', 'package.json'), 'utf8')).version
  } catch {
    return undefined
  }
}

// Native builds retain the same checkout between revisions. The hidden npm
// lock records package selection, but cannot attest installed lifecycle bytes.
const compilerLink = 'apps/desktop/node_modules/.cache/hermes-react-compiler'
function nativeRoots(source, packages, env) {
  const roots = new Set(['node_modules'])
  for (const {link, resolved} of Object.values(packages)) {
    if (!link) continue
    if (!resolved || resolved.split(/[\\/]/).some(part => !part || part === '..' || part === '.' || part.includes(':'))) {
      throw new Error('Invalid native workspace path')
    }
    roots.add(resolved + '/node_modules')
  }
  for (const root of roots) {
    let parent = source
    for (const name of root.split('/')) {
      parent = join(parent, name)
      const info = lstatSync(parent, {throwIfNoEntry: false})
      if (!info) break
      // npm ci clears these directories on a miss. Never point it at a
      // borrowed dependency tree, even if its receipt would be valid.
      if (!info.isDirectory() || info.isSymbolicLink()) throw new Error('Refusing redirected dependency root: ' + root)
    }
  }
  // The Windows operator owns this one cache outside the checkout. It is
  // attached after preparation, so check its exact target but never walk it.
  const compiler = join(source, compilerLink)
  if (lstatSync(dirname(compiler), {throwIfNoEntry: false})?.isSymbolicLink()) {
    throw new Error('Refusing redirected compiler cache parent')
  }
  if (lstatSync(compiler, {throwIfNoEntry: false})?.isSymbolicLink()) {
    const tools = env.HERMES_RUNTIME_DIR
    if (!tools || realpathSync(compiler) !== resolve(tools, '../react-compiler/desktop')) {
      throw new Error('Refusing unowned compiler cache')
    }
  }
  return [...roots].sort()
}

function* installedEntries(source, packages, roots) {
  const prefix = realpathSync(source) + sep
  function* visit(path) {
    const file = join(source, path)
    // NTFS file identifiers can exceed Number's exact integer range.
    const info = lstatSync(file, { bigint: true })
    if (info.isSymbolicLink()) {
      if (path === compilerLink) return
      const target = realpathSync(file)
      const entry = packages[path]
      const workspace = entry?.link && target === realpathSync(join(source, entry.resolved))
      const executable = process.platform !== 'win32' && path.includes('/.bin/')
      if (!target.startsWith(prefix) || (!workspace && !executable)) throw new Error('Unexpected package link: ' + path)
      yield { path, target }
    } else if (info.isDirectory()) {
      for (const name of readdirSync(file).sort()) yield* visit(path + '/' + name)
    } else {
      if (!info.isFile() || info.nlink !== 1n) throw new Error('Shared or unsupported package file: ' + path)
      if (path === 'node_modules/.hermes-node-deps' || path === 'node_modules/.hermes-node-deps.native-toolchain') return
      yield { path, file, info }
    }
  }
  for (const root of roots) if (existsSync(join(source, root))) yield* visit(root)
}

const smallFile = 128 * 1024
async function readSmall({ file, info }, buffer) {
  const handle = await open(file, 'r')
  try {
    // Recheck the opened file after the bounded delay since traversal.
    const actual = await handle.stat({ bigint: true })
    if (!actual.isFile() || actual.nlink !== 1n || actual.size !== info.size ||
        actual.mode !== info.mode || actual.dev !== info.dev || actual.ino !== info.ino) {
      throw new Error('Package file changed during verification')
    }
    const size = Number(info.size) // limited to smallFile before opening
    let offset = 0
    for (;;) {
      const { bytesRead } = await handle.read(buffer, offset, size + 1 - offset, null)
      if (!bytesRead) break
      offset += bytesRead
      if (offset > size) throw new Error('Package file grew during verification')
    }
    if (offset !== size) throw new Error('Incomplete package file')
    return buffer.subarray(0, offset)
  } finally {
    await handle.close()
  }
}

// Windows cold opens dominate validation. Four fixed slots include a one-byte
// overrun probe apiece. Wait for every handle to close, including on failure.
async function readInOrder(entries, update) {
  const slots = Array.from({ length: 4 }, () => Buffer.allocUnsafe(smallFile + 1))
  const batch = []
  async function flush() {
    const reads = await Promise.allSettled(batch.map((entry, i) => readSmall(entry, slots[i])))
    for (const [i, result] of reads.entries()) {
      if (result.status === 'rejected') throw result.reason
      update(batch[i], result.value)
    }
    batch.length = 0
  }
  for (const entry of entries) {
    if (entry.info?.size <= smallFile) {
      batch.push(entry)
      if (batch.length === slots.length) await flush()
    } else {
      if (batch.length) await flush()
      update(entry)
    }
  }
  if (batch.length) await flush()
}

function installedDigest(source, packages, roots, readAhead = false) {
  const hash = createHash('sha256').update(readFileSync(new URL(import.meta.url)))
  const buffer = Buffer.allocUnsafe(256 * 1024)
  const entries = installedEntries(source, packages, roots)
  function update({ path, file, info, target }, bytes) {
    if (target) {
      hash.update('link\0').update(path).update('\0').update(target).update('\0')
      return
    }
    hash.update('file\0').update(path).update('\0').update(String(info.mode)).update('\0').update(String(info.size)).update('\0')
    if (bytes) return hash.update(bytes)
    const fd = openSync(file, 'r')
    try {
      let count
      while ((count = readSync(fd, buffer)) > 0) hash.update(buffer.subarray(0, count))
    } finally {
      closeSync(fd)
    }
  }
  if (readAhead) return readInOrder(entries, update).then(() => hash.digest('hex'))
  for (const entry of entries) update(entry)
  return hash.digest('hex')
}

function completedInstallReason({ source, receipt, hiddenLock, key, nativeKey, packages, roots, readAhead }) {
  if (!existsSync(receipt)) return 'missing-install-receipt'
  if (!existsSync(hiddenLock)) return 'missing-installed-lock'
  const installed = readFileSync(hiddenLock)
  const expected = `${key}\n${createHash('sha256').update(installed).digest('hex')}\n`
  if (nativeKey !== undefined) {
    const nativeReceipt = `${receipt}.native-toolchain`
    if (!existsSync(nativeReceipt)) return 'missing-native-toolchain-receipt'
    const stored = readFileSync(nativeReceipt, 'utf8')
    if (!stored.startsWith(expected) || !stored.endsWith(`${nativeKey}\n`)) return 'native-toolchain-or-install-inputs-changed'
    const verify = digest => stored === `${expected}${digest}\n${nativeKey}\n` ? manifests() : 'installed-content-changed'
    if (readAhead) return installedDigest(source, packages, roots, true).then(verify)
    return verify(installedDigest(source, packages, roots))
  }
  return manifests()

  function manifests() {
    // Probe each locked entry's manifest, not its directory: a partial cleanup or
    // snapshot restore can leave gutted directories behind, and product builders
    // resolve tools through these manifests (#128935). npm itself never repairs
    // such an entry — it trusts the hidden lockfile's claim that the package is
    // installed — so only rejecting the receipt here routes the update to npm ci.
    if (readFileSync(receipt, 'utf8') !== expected) return 'dependency-inputs-or-installed-lock-changed'
    if (!Object.keys(JSON.parse(installed).packages).every(path => existsSync(join(source,path,'package.json')))) return 'missing-package-manifest'
    return null
  }
}

// npm runs lifecycle scripts through cmd.exe, which cannot inherit an
// arbitrarily long PATH. Keep real toolchain entries, but discard duplicates
// and, only when needed, paths that do not exist. Never silently discard a
// usable compiler or other tool to make the result fit.
export function npmChildEnvironment(env, { platform = process.platform, node = process.execPath, pathExists = existsSync } = {}) {
  if (platform !== 'win32') return env
  const result = { ...env }
  const paths = Object.keys(result).filter(key => key.toLowerCase() === 'path')
    .flatMap(key => String(result[key] || '').split(';'))
  for (const key of Object.keys(result)) if (key.toLowerCase() === 'path') delete result[key]
  const systemRoot = Object.entries(env).find(([key]) => key.toLowerCase() === 'systemroot')?.[1]
  const required = [win32.dirname(node), ...(systemRoot ? [win32.join(systemRoot, 'System32'), systemRoot] : [])]
  const unique = entries => {
    const seen = new Set()
    return entries.filter(entry => {
      const clean = entry.trim().replace(/^"|"$/g, '')
      const key = win32.normalize(clean).toLowerCase()
      if (!clean || seen.has(key)) return false
      seen.add(key)
      return true
    })
  }
  let entries = unique([...required, ...paths])
  if (entries.join(';').length > 6000) {
    entries = unique([...required, ...paths.filter(entry => pathExists(entry.trim().replace(/^"|"$/g, '')))])
  }
  if (entries.join(';').length > 6000) {
    throw new Error('Windows PATH is too long for npm lifecycle scripts; remove unused PATH entries and retry')
  }
  result.PATH = entries.join(';')
  return result
}

// An interrupted Windows update can leave a nested .bin that npm ci's own rmdir
// cannot clear (ENOTEMPTY, #75584); only deleting node_modules recovers it. npm's
// debug log names the code while stdio stays on the terminal, so give each run
// its own logs dir and retry once only on that code. Other failures keep the tree.
function runNpmCi(node, npm, args, { source, env }) {
  const logsDir = mkdtempSync(join(tmpdir(), 'hermes-npm-logs-'))
  // Builders set CI=1, which turns npm's spinner off. Ask for it back: npm
  // still shows it only on a terminal. Kept out of `args`, which keys the receipt.
  const run = () => execFileSync(node, [npm, ...args, '--progress=true', `--logs-dir=${logsDir}`],
    { cwd: source, env, stdio: 'inherit' })
  try {
    run()
  } catch (error) {
    const logged = readdirSync(logsDir).some(name => readFileSync(join(logsDir, name), 'utf8').includes('ENOTEMPTY'))
    if (!logged) throw error
    console.log('node-deps: npm ci hit ENOTEMPTY; removing node_modules and retrying once...')
    rmSync(join(source, 'node_modules'), { recursive: true, force: true, maxRetries: 3 })
    run()
  } finally {
    rmSync(logsDir, { recursive: true, force: true })
  }
}

/** Install the full requested workspace union in one strict, locked operation. */
export function prepareNodeDependencies({ source, workspaces, env = process.env, reuse = false, install = true, nativeToolchain }) {
  source = resolve(source)
  if (!Array.isArray(workspaces) || workspaces.length === 0) {
    throw new Error('Select at least one workspace; implicit all-workspace installation is not allowed')
  }
  const manifest = JSON.parse(readFileSync(join(source, 'package.json'), 'utf8'))
  const lock = JSON.parse(readFileSync(join(source, 'package-lock.json'), 'utf8'))
  const roots = nativeToolchain === undefined ? [] : nativeRoots(source, lock.packages, env)
  const workspacePaths = Object.values(lock.packages || {})
    .filter(entry => entry.link)
    .map(entry => entry.resolved)
  const selected = [...new Set(workspaces.map(workspace => {
    const path = workspacePaths.find(path => path === workspace || lock.packages[path]?.name === workspace)
    if (!path || !existsSync(join(source, path, 'package.json'))) {
      throw new Error(`Unknown or missing locked workspace: ${workspace}`)
    }
    return path
  }))].sort()
  const [node, npm] = npmCommand({ env })
  const npmVersion = npmManifestVersion(npm) ?? execFileSync(
    node, [npm, '--version'], { cwd: source, env, encoding: 'utf8' }).trim()
  const { satisfies } = createRequire(npm)('semver')
  for (const [name, version] of [['node', process.versions.node], ['npm', npmVersion]]) {
    const range = manifest.engines?.[name]
    if (range && !satisfies(version, range)) throw new Error(`${name} ${version} violates ${range}`)
  }
  const args = ['ci', '--no-audit', '--no-fund', '--engine-strict', '--include=dev',
    '--include=optional', '--include-workspace-root=true',
    ...selected.flatMap(workspace => ['--workspace', workspace]),
  ]
  // This receipt certifies dependency preparation, never compiled product freshness.
  // Keep it inside the cached tree so a clean npm ci also removes the receipt.
  const receipt = join(source, 'node_modules/.hermes-node-deps')
  // Ordinary product builders consume the baseline receipt; preparation also
  // binds lifecycle outputs to its compiler/SDK identity. On a mismatch npm ci
  // removes arbitrary package lifecycle outputs, not just known node-pty paths.
  const nativeReceipt = `${receipt}.native-toolchain`
  const nativeKey = nativeToolchain === undefined ? undefined : JSON.stringify(nativeToolchain)
  const hiddenLock = join(source, 'node_modules/.package-lock.json')
  const inputs = createHash('sha256').update(JSON.stringify({
    node: process.versions.node, abi:process.versions.modules, npm: npmVersion, platform: process.platform, arch: process.arch, args,
    // npm names are case-insensitive; Windows Python uppercases inherited keys.
    config: Object.entries(Object.fromEntries(Object.entries(env).filter(([key]) => /^npm_config_/i.test(key) && !/^npm_config_(cache|offline|prefer_offline)$/i.test(key))
      .map(([key, value]) => [key.toLowerCase(), value]))).sort(),
  }))
  const files = ['package-lock.json', '.npmrc', ...Object.keys(lock.packages)
    .filter(path => !path.split('/').includes('node_modules'))
    .map(path => join(path, 'package.json'))].map(file => file.replaceAll('\\', '/')).sort()
  for (const file of files) {
    const bytes=existsSync(join(source,file)) ? readFileSync(join(source,file)) : null
    inputs.update(file).update('\0').update(bytes ? (file.endsWith('.json') ? dependencyContents(bytes,file==='package-lock.json',file==='package-lock.json'||file==='package.json'||file==='apps/desktop/package.json') : bytes) : '<missing>').update('\0')
  }
  const key = inputs.digest('hex')
  // Only the Windows CLI's retained native receipt check runs asynchronously.
  // Imported callers and fresh installation receipts remain synchronous.
  const readAhead = commandLine && process.platform === 'win32' && reuse && nativeKey !== undefined
  const unreadable = 'unreadable-install-receipt'
  let reason
  try {
    reason = completedInstallReason({ source, receipt, hiddenLock, key, nativeKey, packages: lock.packages, roots, readAhead })
  } catch { reason = unreadable }
  if (reason instanceof Promise) return reason.catch(() => unreadable).then(finish)
  return finish(reason)

  function finish(reason) {
    cacheDiagnostic(source,'node-deps',{result:reuse && !reason ? 'hit':'miss',reason:reason || (reuse ? 'verified':'reuse-disabled'),key,
      node:process.versions.node,abi:process.versions.modules,npm:npmVersion,platform:process.platform,arch:process.arch,
      workspaces:selected,nativeToolchain:nativeToolchain === undefined ? null:createHash('sha256').update(nativeKey).digest('hex')})
    if (reuse && !reason) {
      console.log(`node-deps: reusing completed install (${selected.join(', ')})`)
      return { source, workspaces: selected }
    }
    if (!install) throw new Error('Workspace dependencies are stale or missing and lazy installs are disabled; run an explicit build/update')
    // npm can fail during validation before deleting node_modules. Invalidate first.
    rmSync(receipt, { force: true })
    rmSync(nativeReceipt, { force: true })
    console.log(`node-deps: installing workspace dependencies with npm ci (${selected.join(', ')})...`)
    runNpmCi(node, npm, args, { source, env: npmChildEnvironment(env, { node }) })
    if (reuse) {
      const completed = `${key}\n${createHash('sha256').update(readFileSync(hiddenLock)).digest('hex')}\n`
      writeFileSync(receipt, completed)
      if (nativeKey !== undefined) {
        const digest = installedDigest(source, lock.packages, nativeRoots(source, lock.packages, env))
        writeFileSync(nativeReceipt, `${completed}${digest}\n${nativeKey}\n`)
      }
    }
    return { source, workspaces: selected }
  }
}

const commandLine = process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href
if (commandLine) {
  // The Python bundle driver uses this same resolver, not a second layout probe.
  if (process.argv[2] === '--npm') {
    const [node, ...command] = npmCommand()
    const child = spawnSync(node, [...command, ...process.argv.slice(3)], { stdio: 'inherit' })
    if (child.error) throw child.error
    process.exit(child.status ?? 1)
  }
  const { values } = parseArgs({ options: {
    source: { type: 'string' }, workspace: { type: 'string', multiple: true },
    reuse: { type: 'boolean', default: false },
    'no-install': { type: 'boolean', default: false },
    'native-toolchain': { type: 'string' },
  } })
  if (!values.source) throw new Error('--source is required')
  const result = prepareNodeDependencies({ source: values.source, workspaces: values.workspace, reuse: values.reuse, install: !values['no-install'], nativeToolchain: values['native-toolchain'] })
  if (result instanceof Promise) result.catch(error => { console.error(error); process.exitCode = 1 })
}

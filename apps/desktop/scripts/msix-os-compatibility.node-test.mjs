// No pack/sign/install: execute the actual config and extension staging on a
// disposable manifest/payload fixture. Native Win10/11 gates remain separate.
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'

const desktop = path.dirname(path.dirname(fileURLToPath(import.meta.url)))
const script = String.raw`
import fs from 'node:fs'
import path from 'node:path'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
const [desktop, fixture] = process.argv.slice(1)
const require = createRequire(path.join(desktop, 'package.json'))
const config = require('./electron-builder.config.cjs')
const identity = require('./product-identity.cjs')
const { writeMsixExtensions } = await import(pathToFileURL(path.join(desktop, 'scripts/before-build.mjs')))
writeMsixExtensions(fixture)
const extensions = fs.readFileSync(path.join(fixture, 'build/msix-extensions.xml'), 'utf8')
const generated = path.join(fixture, 'build/msix-manifest.xml')
const template = fs.readFileSync(path.join(fixture, 'assets/msix-manifest.xml'), 'utf8')
console.log(JSON.stringify({
  min: config.msix.minVersion,
  max: config.msix.maxVersionTested,
  capabilities: config.msix.capabilities,
  protocols: config.protocols.flatMap(p => p.schemes),
  extensions, manifest: fs.existsSync(generated) ? fs.readFileSync(generated, 'utf8') : template,
  nonstable: identity.appNamePascal !== identity.artifactNamePascal,
  light: identity.light
}))
`

function evaluate(variant, commit = '') {
  const fixture = fs.mkdtempSync(path.join(os.tmpdir(), 'msix-compatibility-'))
  try {
    fs.mkdirSync(path.join(fixture, 'assets'), { recursive: true })
    fs.copyFileSync(path.join(desktop, 'assets/msix-manifest.xml'), path.join(fixture, 'assets/msix-manifest.xml'))
    fs.mkdirSync(path.join(fixture, 'build/agent-payload'), { recursive: true })
    fs.writeFileSync(path.join(fixture, 'build/agent-payload/manifest.json'), JSON.stringify({ launchers: ['hermes', 'semantier-cli'] }))
    // Use a fresh process so each actual product identity/config sees only
    // its own variant; never reuse a real channel request or credentials.
    const env = Object.fromEntries(Object.entries(process.env).filter(([key]) =>
      /^(PATH|Path|SystemRoot|SYSTEMROOT|WINDIR|TEMP|TMP|HOME|USERPROFILE)$/i.test(key)))
    env.HERMES_DESKTOP_VARIANT = variant
    if (commit) env.HERMES_BUILD_COMMIT = commit
    const run = spawnSync(process.execPath, ['--input-type=module', '-e', script, desktop, fixture], {
      env, encoding: 'utf8', timeout: 30000
    })
    assert.equal(run.status, 0, run.stderr)
    return JSON.parse(run.stdout)
  } finally {
    fs.rmSync(fixture, { recursive: true, force: true })
  }
}

function assertCommon(result) {
  assert.equal(result.min, '10.0.19045.0')
  assert.equal(result.max, '10.0.26100.0')
  assert.ok(result.capabilities.includes('unvirtualizedResources'))
  assert.deepEqual(result.protocols, ['hermes'])
  assert.doesNotMatch(result.extensions + result.manifest, /com\.microsoft\.windows\.copilotkeyprovider/)
  assert.match(result.manifest, /FileSystemWriteVirtualization[^>]*>disabled</)
  assert.match(result.manifest, /RegistryWriteVirtualization[^>]*>disabled</)
}

test('ordinary full bundled MSIX preserves stable launch aliases', () => {
  const result = evaluate('bundled')
  assertCommon(result)
  assert.equal(result.light, false)
  assert.equal(result.nonstable, false)
  assert.match(result.extensions, /Alias="hermes\.exe"/)
  assert.match(result.extensions, /Alias="semantier-cli\.exe"/)
})

test('nonstable full bundled MSIX preserves separate CLI applications', () => {
  const result = evaluate('bundled', 'a'.repeat(40))
  assertCommon(result)
  assert.equal(result.nonstable, true)
  assert.equal(result.extensions, '')
  assert.match(result.manifest, /Alias="hermes\.exe"/)
  assert.match(result.manifest, /Alias="semantier-cli\.exe"/)
  assert.match(result.manifest, /Id="HermesBundledCommitaaaaaaaCli0"/)
  assert.match(result.manifest, /Id="HermesBundledCommitaaaaaaaCli1"/)
})

test('Store variant keeps stable alias and virtualization contracts', () => {
  const result = evaluate('store')
  assertCommon(result)
  assert.match(result.extensions, /Alias="hermes\.exe"/)
  assert.match(result.extensions, /Alias="semantier-cli\.exe"/)
})

test('light remains separate and does not gain local launch aliases', () => {
  const result = evaluate('light')
  assertCommon(result)
  assert.equal(result.light, true)
  assert.equal(result.extensions, '')
  assert.doesNotMatch(result.manifest, /Alias="semantier-cli\.exe"/)
})

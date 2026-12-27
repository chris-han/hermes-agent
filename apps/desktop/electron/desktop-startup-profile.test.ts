import assert from 'node:assert/strict'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test, vi } from 'vitest'

import { migrateV1ToRegistry, normalizeRegistry, setConnectionLaunchMode, setLastUsedConnection } from './connection-registry'
import { createDesktopProfilePreferences } from './desktop-profile'
import { desktopStartupRoute, prepareDesktopStartupProfile, resolveDesktopStartupProfile } from './desktop-startup-profile'
import { resolveSourcePython } from './source-python'

test('a missing saved profile cannot be silently replaced by default or fall through from a remote', async () => {
  const events: string[] = []

  const deps = {
    preference: { profile: 'retired', defaultRoute: null },
    explicitProfile: null,
    isLocalConnection: () => false,
    isRemote: () => false,
    resolve: async () => {
      events.push('resolve')

      return { profile: 'default', recovered: true }
    },
    remember: (profile: string) => {
      events.push(`remember:${profile}`)
    },
    log: () => {}
  }

  await assert.rejects(prepareDesktopStartupProfile(deps), /This device.*retired/)
  assert.deepEqual(events, ['resolve'])
  events.length = 0
  await prepareDesktopStartupProfile({
    ...deps,
    preference: {
      profile: 'remote-work',
      defaultRoute: { connectionId: 'remote', profile: 'remote-work' }
    }
  })
  assert.deepEqual(events, [])
})

test('unavailable runtime defers profile ownership without changing preferences', async () => {
  const remember = vi.fn()

  const result = await prepareDesktopStartupProfile({
    preference: { profile: null, defaultRoute: null },
    explicitProfile: null,
    isLocalConnection: () => true,
    isRemote: () => false,
    resolve: async () => null,
    remember,
    log: () => {}
  })

  assert.equal(result, 'deferred')
  assert.equal(remember.mock.calls.length, 0)
})

test('startup refuses unreadable preferences instead of overwriting them with a fallback', () => {
  const root = mkdtempSync(path.join(os.tmpdir(), 'desktop-startup-preference-'))
  const file = path.join(root, 'active-profile.json')

  try {
    writeFileSync(file, '{broken')
    assert.throws(() => createDesktopProfilePreferences(file).readStartup())
    assert.equal(readFileSync(file, 'utf8'), '{broken')
    writeFileSync(file, JSON.stringify({ profile: 'work', defaultRoute: { connectionId: null, profile: 'work' } }))
    assert.equal(createDesktopProfilePreferences(file).readStartup().defaultRoute?.profile, 'work')
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

const sourceRoot = path.resolve('../..')
const python = resolveSourcePython(sourceRoot)

test.skipIf(!python)('native bridge resolves the real Python profile owner without booting a gateway', async () => {
  const root = mkdtempSync(path.join(os.tmpdir(), 'desktop-startup-owner-'))
  const backend = { command: python!, kind: 'python', root: sourceRoot, env: { PYTHONPATH: sourceRoot } }

  try {
    const first = await resolveDesktopStartupProfile(backend, root, 'registered-retired', false)
    assert.equal(first.profile, 'default')
    const protectedStore = path.join(root, '.cloud-device.bin')
    writeFileSync(protectedStore, 'opaque retained credential')

    const repeated = await Promise.all(
      Array.from({ length: 3 }, () => resolveDesktopStartupProfile(backend, root, null, false))
    )

    assert.ok(repeated.every(result => result.profile === first.profile))
    assert.equal(readFileSync(protectedStore, 'utf8'), 'opaque retained credential')
    await assert.rejects(
      resolveDesktopStartupProfile(backend, root, 'deliberately-missing', true),
      /Local profile unavailable/
    )
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test.skipIf(!python)('default migration repairs remembered routes while preserving legacy data', async () => {
  const root = mkdtempSync(path.join(os.tmpdir(), 'desktop-internal-retirement-'))
  const backend = { command: python!, kind: 'python', root: sourceRoot, env: { PYTHONPATH: sourceRoot } }
  const legacy = path.join(root, 'profiles', 'tender-runtime-expert')
  const file = path.join(root, 'active-profile.json')

  try {
    mkdirSync(legacy, { recursive: true })
    writeFileSync(path.join(legacy, 'config.yaml'), 'display:\n  language: en\n')
    writeFileSync(path.join(legacy, '.env'), 'fixture-secret-retained')
    writeFileSync(
      file,
      JSON.stringify({
        profile: 'tender-runtime-expert',
        defaultRoute: { connectionId: null, profile: 'tender-runtime-expert' }
      })
    )
    const preferences = createDesktopProfilePreferences(file)
    await prepareDesktopStartupProfile({
      preference: preferences.readStartup(),
      explicitProfile: null,
      isLocalConnection: () => true,
      isRemote: () => false,
      resolve: (profile, explicit) => resolveDesktopStartupProfile(backend, root, profile, explicit),
      remember: name => {
        preferences.remember(name)
      },
      log: () => {}
    })
    assert.equal(preferences.readStartup().profile, 'tender-runtime-expert')
    assert.equal(preferences.readStartup().defaultRoute?.profile, 'tender-runtime-expert')
    assert.equal(existsSync(legacy), true)
    assert.equal(readFileSync(path.join(legacy, '.env'), 'utf8'), 'fixture-secret-retained')
    assert.equal(existsSync(path.join(root, '.desktop-retired-profiles')), false)
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('a fresh local profile does not become an explicit launch override on either cold start', async () => {
  const root = mkdtempSync(path.join(os.tmpdir(), 'desktop-cold-'))
  const prefs = createDesktopProfilePreferences(path.join(root, 'active-profile.json'))

  try {
    for (const previous of [null, 'default']) {
      await prepareDesktopStartupProfile({
        preference: prefs.readStartup(), explicitProfile: null,
        isLocalConnection: () => true, isRemote: () => false,
        resolve: async profile => {
          assert.equal(profile, previous)

          return { profile: 'default', recovered: false }
        },
        remember: prefs.remember, log: () => {}
      })
      assert.equal(prefs.getDefault(), null)
      assert.equal(prefs.readActive(), 'default')
    }
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('cold launch selects the last confirmed pair unless the user selected another launch owner', () => {
  const v1 = { mode: 'ssh', remote: { host: 'lab.test', user: 'dev' } }
  const original = JSON.stringify(v1)
  const migrated = migrateV1ToRegistry(v1)
  const preference = { profile: 'work', defaultRoute: { connectionId: null, profile: 'default' } }
  assert.notEqual(migrated.primary, 'local')
  assert.equal(desktopStartupRoute(preference, migrated, false, true), null) // v1 owner
  assert.equal(JSON.stringify(v1), original)

  for (const connectionId of ['local', migrated.primary, 'cloud']) {
    const registry = normalizeRegistry({ ...migrated, connections: [
      ...migrated.connections, { id: 'cloud', label: 'Office', kind: 'cloud', url: 'https://office.test' }
    ] })

    const saved = setLastUsedConnection(registry, connectionId, 'research')
    const cold = normalizeRegistry(JSON.parse(JSON.stringify(saved)))
    assert.deepEqual(desktopStartupRoute(preference, cold, false), { connectionId, profile: 'research' })
    assert.equal(desktopStartupRoute(preference, cold, true), null)
    assert.deepEqual(desktopStartupRoute({ ...preference, explicitDefault: true }, cold, false), preference.defaultRoute)
    const primary = normalizeRegistry(setConnectionLaunchMode(cold, 'primary'))
    assert.equal(desktopStartupRoute(preference, primary, false)?.connectionId, migrated.primary)
    const missing = normalizeRegistry({ ...cold, connections: [] })
    assert.deepEqual(desktopStartupRoute(preference, missing, false), { connectionId, profile: 'research' })
  }
})

test('an automatic registry seed, unavailable history and explicit local default remain distinct', () => {
  const migrated = migrateV1ToRegistry({ mode: 'ssh', remote: { host: 'lab.test', user: 'dev' } })
  const preference = { profile: null, defaultRoute: null }

  assert.deepEqual(desktopStartupRoute(preference, migrated, false), { connectionId: 'local', profile: 'default' })
  const dangling = normalizeRegistry({ ...migrated, lastUsed: 'missing' })

  assert.throws(() => desktopStartupRoute(preference, dangling, false), /saved connection is unavailable/)
  const home = mkdtempSync(path.join(os.tmpdir(), 'startup-explicit-'))

  try {
    const file = path.join(home, 'active-profile.json')
    const route = { connectionId: null, profile: 'default' }
    const selected = setLastUsedConnection(migrated, migrated.primary, 'research')

    createDesktopProfilePreferences(file).setDefault(route)
    assert.deepEqual(desktopStartupRoute(createDesktopProfilePreferences(file).readStartup(), selected, false), route)
  } finally {
    rmSync(home, { recursive: true, force: true })
  }
})

test('legacy automatic primary cannot hide a subsequent successful selection after a cold read', () => {
  const legacy = normalizeRegistry({
    version: 2, primary: 'local', launchMode: 'primary', lastUsed: 'local',
    connections: [{ id: 'lab', label: 'Lab', kind: 'ssh', host: 'lab.test' }]
  })

  const next = normalizeRegistry(JSON.parse(JSON.stringify(setLastUsedConnection(legacy, 'lab', 'work'))))
  assert.equal(next.launchMode, 'primary') // Historical bytes retain the old unmarked setting.
  assert.equal(next.lastSession?.connectionId, 'lab')
})

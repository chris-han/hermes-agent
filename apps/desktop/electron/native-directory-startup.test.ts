import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmdirSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { afterEach, expect, test, vi } from 'vitest'

import { ensureDesktopOwnedDirectory } from './product-identity'
import type { ChannelBuild } from './updater/channel-protocol'
import { recoverNativeUpdateHome } from './updater/channel-windows-host'

vi.mock('node:child_process', async (original) => ({
  ...await original<Record<string, unknown>>(),
  execFileSync: vi.fn()
}))

vi.mock('./payload-backend', () => ({
  requireBundledPayload: () => ({
    root: 'payload',
    repoDir: 'core',
    storePython: 'packaged-python.exe',
    sitePackages: 'signed-site'
  })
}))

afterEach(() => vi.resetAllMocks())

test.runIf(process.platform === 'win32')('creates managed roots with the packaged Windows owner and fails closed', () => {
  const directory = path.join(tmpdir(), '首次使用-' + process.pid + ' [1]')
  vi.mocked(execFileSync).mockImplementationOnce(() => { throw new Error('ACL refused') })
  expect(() => ensureDesktopOwnedDirectory(directory, 'resources')).toThrow(/directory/i)
  expect(execFileSync).toHaveBeenCalledOnce()
  expect(execFileSync).toHaveBeenCalledWith(
    'packaged-python.exe',
    ['-I', '-S', '-B', path.join('core', 'hermes_cli', 'windows_desktop_directory.py'), 'signed-site', directory],
    expect.objectContaining({ cwd: 'payload', windowsHide: true, timeout: 15_000 })
  )
})

test('avoids a script dependency for fresh profiles but keeps journal recovery authoritative', () => {
  const root = mkdtempSync(path.join(tmpdir(), 'identity-start-'))
  const updates = path.join(root, 'updates')
  const recover = (): string | null => recoverNativeUpdateHome('resources', root, {} as ChannelBuild, null)

  try {
    expect(recover()).toBeNull()
    expect(execFileSync).not.toHaveBeenCalled()
    mkdirSync(updates)
    try {
      vi.mocked(execFileSync).mockImplementationOnce(() => { throw new Error('unreadable journal') })
      expect(recover).toThrow(/could not prove/)
      expect(execFileSync).toHaveBeenCalledOnce()
    } finally {
      rmdirSync(updates)
    }
  } finally {
    rmdirSync(root)
  }
})

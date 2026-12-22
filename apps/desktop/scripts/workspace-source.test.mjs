import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { test } from 'vitest'
import { createWorkspaceSourceMatcher } from './workspace-source.mjs'

test('resolves aliases from the pinned Workspace across a staging junction', () => {
  const scratch = mkdtempSync(path.join(os.tmpdir(), 'workspace-source-'))

  try {
    const actual = path.join(scratch, 'checkout', 'hermes-workspace')
    const source = path.join(actual, 'src')
    const link = path.join(scratch, 'stage', 'hermes-workspace')
    mkdirSync(source, { recursive: true })
    mkdirSync(path.dirname(link), { recursive: true })
    symlinkSync(actual, link, process.platform === 'win32' ? 'junction' : 'dir')

    const linkedSource = path.join(link, 'src')
    const linkedFile = path.join(linkedSource, 'view.tsx')
    writeFileSync(linkedFile, 'export {}')
    const physicalFile = realpathSync.native(linkedFile)
    assert.notEqual(physicalFile, linkedFile)

    const owns = createWorkspaceSourceMatcher(linkedSource)
    assert.equal(owns(linkedFile), true)
    assert.equal(owns(physicalFile.replaceAll('\\', '/') + '?jsx'), true)
    if (process.platform === 'win32') { assert.equal(owns(physicalFile.toLowerCase()), true) }
    assert.equal(owns(path.join(actual, 'src-elsewhere', 'view.tsx')), false)
    assert.equal(owns(path.join(scratch, 'stage', 'hermes-agent', 'src', 'view.tsx')), false)
    assert.equal(owns('\0virtual:semantier-workspace-operations'), false)
    assert.equal(owns(undefined), false)
    assert.equal(createWorkspaceSourceMatcher(path.join(scratch, 'absent', 'src'))(linkedFile), false)
  } finally {
    rmSync(scratch, { recursive: true, force: true })
  }
})

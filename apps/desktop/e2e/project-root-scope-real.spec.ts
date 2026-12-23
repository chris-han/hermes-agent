import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

import { expect, test } from '@playwright/test'

import { DesktopFixtureSession } from './fixture-session'
import { buildAppEnv, createSandbox } from './fixtures'

// eslint-disable-next-line no-empty-pattern -- Electron supplies its own page; only TestInfo is used.
test('real native project roots follow the global selector without moving stored input', async ({}, info) => {
  test.skip(!process.env.HERMES_DESKTOP_DEV_SERVER, 'Use source Electron fixture runner')
  test.setTimeout(240_000)
  const sandbox = createSandbox('project-scope')
  const a = path.join(sandbox.root, 'project-a')
  const b = path.join(sandbox.root, 'project-b')
  for (const [root, label] of [
    [a, 'A'],
    [b, 'B']
  ]) {
    fs.mkdirSync(root)
    fs.writeFileSync(path.join(root, 'shared.txt'), label + ' exact original')
    fs.writeFileSync(path.join(root, label + '-only.txt'), label)
  }
  fs.writeFileSync(path.join(sandbox.hermesHome, 'config.yaml'), 'language: en\n')
  const env = buildAppEnv(sandbox, {
    HERMES_PYTHON: process.env.HERMES_PYTHON!,
    HERMES_DESKTOP_DEV_SERVER: process.env.HERMES_DESKTOP_DEV_SERVER!,
    HERMES_DESKTOP_CDP_PORT: 'off'
  })
  const source = path.resolve(import.meta.dirname, '../../..')
  const seed = spawnSync(
    env.HERMES_DESKTOP_PYTHON || env.HERMES_PYTHON,
    [
      '-c',
      [
        'import sys',
        'from pathlib import Path',
        'from hermes_cli import projects_db',
        'from hermes_state import SessionDB',
        'assert Path(projects_db.__file__).is_relative_to(Path.cwd())',
        'a,b=sys.argv[1:]',
        'with projects_db.connect_closing() as conn:',
        '    pa=projects_db.create_project(conn,name="VV Project A",folders=[a])',
        '    pb=projects_db.create_project(conn,name="VV Project B",folders=[b])',
        '    assert pa != pb',
        '    projects_db.set_active(conn,pa)',
        'db=SessionDB()',
        'db.create_session("session_vvprojecta","cli",cwd=a,profile_name="default")',
        'db.append_message("session_vvprojecta","user","Retained project A input")',
        'db.set_session_title("session_vvprojecta","VV A retained session")',
        'db.create_session("session_vvprojectb","cli",cwd=b,profile_name="default")',
        'db.append_message("session_vvprojectb","user","Retained project B input")',
        'db.set_session_title("session_vvprojectb","VV B retained session")',
        'db.close()'
      ].join('\n'),
      a,
      b
    ],
    { cwd: source, env, encoding: 'utf8' }
  )
  if (seed.status !== 0) {throw new Error('Actual project/session fixture seeding failed: ' + seed.stderr)}
  const fixture = new DesktopFixtureSession(sandbox, env, info)
  try {
    const { page } = await fixture.launch()
    page.on('pageerror', e => console.log('RENDERER_ERROR', String(e.message).slice(0, 300)))
    let outdatedOptimizer = false
    page.on('console', m => {
      if (m.type() === 'error') {
        console.log('RENDERER_CONSOLE_ERROR', m.text().slice(0, 300))
        if (m.text().includes('Outdated Optimize Dep')) {outdatedOptimizer = true}
      }
    })
    await fixture.stage('native.project-roots', async () => {
      const picker = page.getByRole('combobox', { name: 'Projects', exact: true })
      try {
        await expect(picker).toBeVisible({ timeout: 40_000 })
      } catch (failure) {
        if (!outdatedOptimizer) {throw failure}
        // Vite fixture disables HMR; recover once from documented optimizer reload.
        console.log('RECOVERY_DEV_OPTIMIZER_RELOAD')
        await page.reload({ waitUntil: 'commit', timeout: 30000 })
        await expect(picker).toBeVisible({ timeout: 90_000 })
      }
      await expect(
        page.getByRole('group', { name: 'Execution environment', exact: true }).getByRole('button')
      ).toHaveAccessibleName(/This device.*Connected/, { timeout: 90000 })
      const select = async (label: string) => {
        await picker.click()
        await page.getByRole('option', { name: label, exact: true }).click()
      }
      const showFiles = page.getByRole('button', { name: 'Show right sidebar', exact: true })
      if (await showFiles.isVisible()) {await showFiles.click()}
      const files = page.locator('aside[aria-label="Files"], aside[aria-label="Right sidebar"]')
      await select('VV Project A')
      await expect(page.getByRole('button', { name: 'VV A retained session', exact: true })).toBeVisible({
        timeout: 15000
      })
      await page.getByRole('button', { name: 'VV A retained session', exact: true }).click()
      await page.getByRole('button', { name: 'Contextual tools', exact: true }).click()
      await page.getByRole('menuitem', { name: 'Files', exact: true }).click()
      const fileTab = page.getByRole('tab', { name: 'Files', exact: true })
      if (await fileTab.isVisible()) {await fileTab.click()}
      await expect(files.locator('[title=' + JSON.stringify(path.join(a, 'shared.txt')) + ']')).toBeVisible()
      await expect(files.locator('[title=' + JSON.stringify(path.join(b, 'shared.txt')) + ']')).toHaveCount(0)
      await select('VV Project B')
      await expect(files.locator('[title=' + JSON.stringify(path.join(b, 'shared.txt')) + ']')).toBeVisible()
      await expect(files.locator('[title=' + JSON.stringify(path.join(a, 'shared.txt')) + ']')).toHaveCount(0)
      await select('VV Project A')
      await expect(files.locator('[title=' + JSON.stringify(path.join(a, 'shared.txt')) + ']')).toBeVisible()
      expect(fs.readFileSync(path.join(a, 'shared.txt'), 'utf8')).toBe('A exact original')
      expect(fs.readFileSync(path.join(b, 'shared.txt'), 'utf8')).toBe('B exact original')
      // Existing native project/session owner is genuine. Inspect actual persisted
      // cwd via the read-only DB owner before allowing fixture teardown.
      const check = spawnSync(
        env.HERMES_DESKTOP_PYTHON || env.HERMES_PYTHON,
        [
          '-c',
          [
            'import sys',
            'from hermes_state import SessionDB',
            'db=SessionDB(read_only=True)',
            'assert db.get_session("session_vvprojecta")["cwd"]==sys.argv[1]',
            'assert db.get_session("session_vvprojectb")["cwd"]==sys.argv[2]',
            'db.close()'
          ].join('\n'),
          a,
          b
        ],
        { cwd: source, env, encoding: 'utf8' }
      )
      expect(check.status, check.stderr).toBe(0)
    })
  } finally {
    await fixture.close()
  }
})

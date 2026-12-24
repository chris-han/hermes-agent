import { spawnSync } from 'node:child_process'
import * as path from 'node:path'

import { readChatIdentity } from '../../../tests-js/scripts/desktop-chat-smoke'

import { buildAppEnv, launchDesktop, setupMockBackend, waitForAppReady } from './fixtures'
import { expectOperationsRailSelection, expectSharedOperationsSearch, expectTaskRailSearch } from './operations-rail-oracle'
import { type ElectronApplication, expect, test } from './test'

const origin = process.env.OPERATIONS_NATIVE_DESKTOP_ORIGIN
const login = process.env.OPERATIONS_DEV_LOGIN
const password = process.env.OPERATIONS_DEV_PASSWORD
const label = 'Isolated Operations Workspace'
const retainedLocal = 'Isolated local-only retained execution output'

function seedNativeHistory(env: Record<string, string>) {
  const root = path.resolve(import.meta.dirname, '..', '..', '..')

  const python = env.HERMES_DESKTOP_PYTHON || path.join(root, '.venv',
    process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')

  const result = spawnSync(python, ['-c', [
    'import sys',
    'from cron.jobs import create_job, save_job_output',
    'from hermes_constants import get_hermes_home',
    "folder = get_hermes_home() / 'scripts'",
    'folder.mkdir(parents=True, exist_ok=True)',
    "(folder / 'history-owner.py').write_text('print(1)\\n', encoding='utf-8')",
    "job = create_job(prompt=None, script='history-owner.py', no_agent=True, schedule='24h',",
    "                 name='Isolated local-only schedule', deliver='local')",
    "save_job_output(job['id'], sys.argv[1] + '\\n')",
  ].join('\n'), retainedLocal], { cwd: root, env: { ...env, PYTHONPATH: root }, encoding: 'utf8' })

  if (result.status !== 0) {
    throw new Error('Could not prepare isolated native history: ' + (result.error?.message ?? result.stderr))
  }
}

test.skip(!origin || !login || !password, 'Requires the opt-in, signed disposable Runtime/Workspace harness.')
test.use({ screenshot: 'off', trace: 'off', video: 'off' })

test('installed-entry renderer opens native Operations over genuine signed Workspace owners', async () => {
  test.setTimeout(210_000)

  if (!origin || !login || !password || new URL(origin).hostname !== '127.0.0.1') {throw new Error('A signed loopback target is required.')}

  const title = process.env.OPERATIONS_NATIVE_WORK_TITLE ?? ''
  const workId = process.env.OPERATIONS_NATIVE_WORK_ID ?? ''
  const runId = process.env.OPERATIONS_NATIVE_RUN_ID ?? ''
  const chatId = process.env.OPERATIONS_NATIVE_CHAT ?? ''

  if (!title || !workId || !runId || !chatId) {throw new Error('Expected records from the actual test owners are required.')}

  const fixture = await setupMockBackend()
  let app: ElectronApplication | undefined
  let diagnosticPage: typeof fixture.page | undefined
  const rendererErrors: string[] = []

  try {
    if (process.env.OPERATIONS_ASSURANCE_NORMAL) {
      // This acceptance is a read-only signed Workspace journey, not a
      // Local mock-provider Chat test. Do require the actual native preload
      // and source identity before authenticating through its own bridge.
      await fixture.page.waitForFunction(() => {
        const native = (window as Window & { hermesDesktop?: {
          getVersion?: unknown; workspace?: {passwordLogin?: unknown};
          connections?: {save?: unknown; setPrimary?: unknown; setLaunchMode?: unknown}
        } }).hermesDesktop

        return typeof native?.getVersion === 'function' &&
          typeof native.workspace?.passwordLogin === 'function' &&
          typeof native.connections?.save === 'function' &&
          typeof native.connections?.setPrimary === 'function' &&
          typeof native.connections?.setLaunchMode === 'function'
      }, undefined, {timeout: 30_000})
      const identity = await readChatIdentity(fixture.page)
      expect(path.resolve(identity.hermesRoot)).toBe(path.resolve(import.meta.dirname, '..', '..', '..'))
      await fixture.page.evaluate(() => {
        localStorage.setItem('hermes-desktop-theme-v2', 'semantier')
        localStorage.setItem('hermes-desktop-mode-v1', 'dark')
      })
    } else {
      await waitForAppReady(fixture)
    }

    const authorized = await fixture.page.evaluate(async credentials => {
      const native = (window as Window & { hermesDesktop?: {
        workspace?: { passwordLogin: (origin: string, login: string, password: string) => Promise<{ authenticated: boolean }> }
        connections: {
          save: (source: { kind: 'cloud'; label: string; transport: 'semantier-workspace-http'; url: string }) => Promise<{ ok: boolean; connection: { id: string } }>
          setPrimary: (id: string) => Promise<unknown>
          setLaunchMode: (mode: 'primary') => Promise<unknown>
        }
      } }).hermesDesktop

      if (!native?.workspace) {return false}

      const identity = await native.workspace.passwordLogin(credentials.origin, credentials.login, credentials.password)

      if (!identity.authenticated) {return false}

      const result = await native.connections.save({ kind: 'cloud', label: credentials.label,
        transport: 'semantier-workspace-http', url: credentials.origin })

      if (!result.ok) {return false}

      await native.connections.setPrimary(result.connection.id)
      await native.connections.setLaunchMode('primary')

      return true
    }, { origin, login, password, label })

    expect(authorized).toBe(true)
    await fixture.app.close()
    const appEnv = buildAppEnv(fixture.sandbox)
    seedNativeHistory(appEnv)
    const launched = await launchDesktop(appEnv)
    const { page } = launched
    diagnosticPage = page
    page.on('pageerror', error => rendererErrors.push(error.message.slice(0, 200)))

    app = launched.app
    await page.setViewportSize({ width: 1500, height: 860 })
    const environment = page.getByRole('group', { name: 'Execution environment', exact: true })

    await expect(environment.getByRole('button')).toHaveAccessibleName(new RegExp(label + ' · Connected'), { timeout: 70_000 })
    const nav = page.getByRole('navigation', { name: 'Navigation', exact: true })
    const operations = nav.getByRole('button', { name: 'Operations', exact: true })

    await expect(operations).toBeVisible()
    await expect(nav.getByRole('button', { name: 'Job', exact: true })).toHaveCount(0)
    await operations.click()
    await page.getByRole('menuitem', { name: 'Tasks', exact: true }).click()
    const signed = page.locator('[data-operations-owner="workspace"]')
    const retained = signed.getByRole('button', { name: 'Open retained result for ' + title, exact: true })
    const inspector = page.locator('[data-slot="operations-preview-inspector"]')

    await expect(signed).toBeVisible({ timeout: 35_000 })
    await expect(retained).toBeVisible({ timeout: 35_000 })
    const board = signed.getByRole('region', { name: 'Kanban', exact: true })

    await expect(board).toHaveCSS('display', 'grid')
    expect(await board.evaluate(el => window.getComputedStyle(el).gridTemplateColumns.split(' ').length)).toBe(4)

    const headerHeight = await page.locator('[data-asimov-rail-header="true"]').first()
      .evaluate(el => window.getComputedStyle(el).height)

    await expect(signed.locator('[data-slot="asimov-center-rail-footer"]')).toHaveCSS('height', headerHeight)

    // Exercise the actual shared Work renderer inside the native Electron
    // connection and pane owner, with the same independently seeded Work
    // acceptance facts as the ordinary Workspace fixture.
    if (process.env.OPERATIONS_ASSURANCE_NORMAL) {
      const ids = ['NORMAL', 'RISK', 'STALE', 'PENDING'].map(tag =>
        process.env['OPERATIONS_ASSURANCE_' + tag] ?? '')

      expect(ids.every(id => /^chat-delegation-[a-f0-9]{40}$/.test(id))).toBe(true)

      for (const [index, id] of ids.entries()) {
        await expect(signed.locator('[data-kanban-task="' + id + '"] [data-andon-health]')).toHaveAttribute(
          'data-andon-health', ['normal', 'risk', 'unknown', 'unknown'][index])
      }

      const canvasWidth = () => board.evaluate(node =>
        Math.round(node.closest('[data-tree-group]')?.getBoundingClientRect().width ?? node.getBoundingClientRect().width))

      await signed.locator('[data-kanban-task="' + ids[0] + '"] [data-andon-health]').click()
      const assurance = page.getByRole('region', {name: 'Operational assurance'})
      await expect(assurance).toBeVisible()
      await expect(assurance).toContainText('Accepted dependency only')
      await expect(page.locator('html')).toHaveAttribute('data-hermes-design', 'asimov')
      await expect(page.locator('html')).toHaveAttribute('data-hermes-mode', 'dark')
      const wide = await canvasWidth()
      expect(wide).toBeGreaterThanOrEqual(420)
      await page.screenshot({path: test.info().outputPath('signed-pa-native-wide.png')})

      // The right rail was explicitly opened at wide width. Resize the
      // actual native renderer, then use its existing keyboard controls to
      // close/reopen, never an invented Operations-local overlay.
      await page.setViewportSize({width: 660, height: 920})
      await expect.poll(canvasWidth, {timeout: 15_000}).toBeGreaterThanOrEqual(420)
      const narrow = await canvasWidth()
      const rightToggle = page.locator('[data-tour="right-pane-toggle"]')

      if (await rightToggle.getAttribute('aria-pressed') === 'true') {
        await rightToggle.focus()
        await rightToggle.press('Enter')
      }

      await expect(rightToggle).toHaveAttribute('aria-pressed', 'false')
      await page.mouse.move(330, 300)
      await page.screenshot({path: test.info().outputPath('signed-pa-native-narrow.png')})
      await rightToggle.focus()
      await rightToggle.press('Enter')
      await expect(rightToggle).toHaveAttribute('aria-pressed', 'true')
      await expect(page.locator('[data-narrow-overlay]')).toBeVisible()
      expect(await canvasWidth()).toBeGreaterThanOrEqual(420)
      await rightToggle.focus()
      await rightToggle.press('Enter')
      await expect(rightToggle).toHaveAttribute('aria-pressed', 'false')
      await expect(page.locator('[data-narrow-overlay]')).toHaveCount(0)
      await page.setViewportSize({width: 1500, height: 860})
      await expect(rightToggle).toHaveAttribute('aria-pressed', 'false')
      expect(await canvasWidth()).toBeGreaterThanOrEqual(420)
      console.log('Native signed PA canvas:', JSON.stringify({wide, narrow, returned: await canvasWidth()}))

      return
    }

    const rails = await expectOperationsRailSelection(page, 'Tasks')
    await expectTaskRailSearch(page)
    await retained.click()
    await expect(inspector.getByText(workId, { exact: true })).toBeVisible()
    await expect(inspector.getByText('Verified source result', { exact: true })).toBeVisible()
    await expect(inspector.getByRole('button', { name: 'Request Running' })).toHaveCount(0)

    await operations.click()
    await page.getByRole('menuitem', { name: 'Schedules', exact: true }).click()
    await expect(page).toHaveURL(url => {
      const route = new URL(url.hash.slice(1), 'https://desktop.invalid')

      return route.pathname === '/operations' && route.searchParams.get('destination') === 'schedules'
    })
    const schedules = signed.getByRole('table', { name: 'Schedule definitions' })

    await expect(schedules).toBeVisible({ timeout: 22_000 })
    await expectSharedOperationsSearch(page, 'Search schedules')
    await schedules.getByRole('button', { name: title, exact: true }).click()
    await expect(inspector.getByText(workId, { exact: true })).toBeVisible()
    await inspector.getByRole('button', { name: /View this schedule.s attempts/ }).click()
    await expect(page).toHaveURL(url => {
      const route = new URL(url.hash.slice(1), 'https://desktop.invalid')

      return route.pathname === '/operations' && route.searchParams.get('destination') === 'execution-history'
    })
    await signed.getByRole('button', { name: title, exact: true }).click({ timeout: 35_000 })
    await expect(inspector.getByText(runId, { exact: true })).toBeVisible()
    await expectOperationsRailSelection(page, 'Execution History')
    await expectSharedOperationsSearch(page, 'Search executions')
    await expect(page.locator('[data-slot="asimov-operations-rail"]').getByText('Signed Workspace', { exact: true })).toHaveCount(1)
    const originalHistoryTab = await rails.getByRole('tab', { name: 'Execution History', exact: true }).elementHandle()
    await rails.screenshot({ path: test.info().outputPath('signed-operations-active-rail.png') })

    const atHistory = (url: URL) => {
      const route = new URL(url.hash.slice(1), 'https://desktop.invalid')

      return route.pathname === '/operations' && route.searchParams.get('destination') === 'execution-history'
    }

    // Change actual owners without leaving History. The destination persists;
    // an owner-specific selection never survives the crossing.
    await environment.getByRole('button').click()
    await page.getByRole('menuitemradio', { name: 'This device', exact: true }).click()
    await page.getByRole('dialog', { name: 'Switch to This device?' }).getByRole('button', { name: 'Switch', exact: true }).click()
    await expect(environment.getByRole('button')).toHaveAccessibleName(/This device · Connected/, { timeout: 55_000 })
    await expect(page).toHaveURL(atHistory)
    const local = page.locator('[data-operations-owner="native"]')
    const localRail = await expectOperationsRailSelection(page, 'Execution History')
    const localTab = localRail.getByRole('tab', { name: 'Execution History', exact: true })
    await localTab.press('End')
    await expect(localTab).toBeFocused()
    expect(await originalHistoryTab?.evaluate(element => element === document.activeElement)).toBe(true)
    await expect(local).toBeVisible()
    await expect(local.getByText(title, { exact: true })).toHaveCount(0)
    await expect(inspector.getByText(runId, { exact: true })).toHaveCount(0)
    await expect(signed).toHaveCount(0)
    const localResult = local.getByRole('button', { name: new RegExp(retainedLocal) })

    await localResult.click()
    await expect(page.getByRole('region', { name: 'Execution details', exact: true })).toContainText(retainedLocal)

    await environment.getByRole('button').click()
    await page.getByRole('menuitemradio', { name: label, exact: true }).click()
    await expect(page).toHaveURL(atHistory)
    await expect(signed.getByRole('status').filter({ hasText: 'Reading schedules…' })).toBeVisible({ timeout: 50_000 })
    const signedRail = await expectOperationsRailSelection(page, 'Execution History')
    const signedTab = signedRail.getByRole('tab', { name: 'Execution History', exact: true })
    await signedTab.press('End')
    await expect(signedTab).toBeFocused()
    expect(await originalHistoryTab?.evaluate(element => element === document.activeElement)).toBe(true)
    await expect(signedRail.getByRole('tab', { name: 'Execution History', selected: true })).toBeFocused()
    await expect(page.getByRole('region', { name: 'Execution details', exact: true })).toHaveCount(0)
    await expect(signed.getByText(retainedLocal, { exact: true })).toHaveCount(0)
    await expect(inspector.getByText(runId, { exact: true })).toHaveCount(0)
    await expect(environment.getByRole('button')).toHaveAccessibleName(new RegExp(label + ' · Connected'), { timeout: 50_000 })
    await expect(local).toHaveCount(0)
    await signed.getByRole('table', { name: 'Execution attempts', exact: true })
      .getByRole('button', { name: title, exact: true }).click({ timeout: 25_000 })
    await expect(inspector.getByText(runId, { exact: true })).toBeVisible()

    await inspector.getByRole('button', { name: 'Open exact task revision', exact: true }).click()
    await expect(inspector.getByText(workId, { exact: true })).toBeVisible()
    await inspector.getByRole('button', { name: 'Open original Chat', exact: true }).click()
    await expect(page).toHaveURL(new RegExp('#/' + chatId + '$'))
    await expect(page.locator('[data-slot="aui_directive-text"]').filter({ hasText: /^A harmless retained Chat for the operations result check\.$/ })).toBeVisible({ timeout: 25_000 })
  } catch (error) {
    if (diagnosticPage && !diagnosticPage.isClosed()) {
      const outline = await diagnosticPage.getByRole('main').ariaSnapshot({ timeout: 2000 }).catch(() => 'main not present')
      console.error('Synthetic Operations fixture: main outline / renderer errors',
        outline.slice(0, 1000), rendererErrors.slice(0, 5))
    }

    throw error
  } finally {
    await app?.close().catch(() => undefined)
    await fixture.cleanup()
  }
})

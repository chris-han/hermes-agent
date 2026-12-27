import { spawnSync } from 'node:child_process'
import * as path from 'node:path'

import type { Locator } from '@playwright/test'

import { readChatIdentity } from '../../../tests-js/scripts/desktop-chat-smoke'

import { buildAppEnv, launchDesktop, setupMockBackend, setupNoProvider, waitForAppReady } from './fixtures'
import { expectOperationsRailSelection, expectSharedOperationsSearch, expectTaskRailSearch } from './operations-rail-oracle'
import { type ElectronApplication, expect, type Page, test } from './test'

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

function requiredOperationsRecords() {
  const title = process.env.OPERATIONS_NATIVE_WORK_TITLE ?? ''
  const workId = process.env.OPERATIONS_NATIVE_WORK_ID ?? ''
  const runId = process.env.OPERATIONS_NATIVE_RUN_ID ?? ''
  const chatId = process.env.OPERATIONS_NATIVE_CHAT ?? ''

  if (!title || !workId || !runId || !chatId) {throw new Error('Expected records from the actual test owners are required.')}

  return { title, workId, runId, chatId }
}

function required(name: string) {
  const value = process.env['OPERATIONS_NATIVE_' + name]

  if (!value) {throw new Error('Missing independent Operations fixture field ' + name)}

  return value
}

type SignedDemoOwner = {
  connectionId: string
  scope: { userId: string; workspaceId: string; organizationId: string }
}

async function expectDemoCardState(card: Locator, key: 'SUCCESS' | 'UNKNOWN') {
  const status = card.locator('[data-demo-state]')
  const success = key === 'SUCCESS'

  await expect(status).toBeVisible()
  await expect(status).toHaveAttribute('data-demo-state', success ? 'SUCCESS' : 'EFFECT_UNKNOWN')
  await expect(status).toHaveText(success ? 'Demo receipt verified' : 'Demo effect unknown')
}

async function runDemoOnce(signed: Locator, board: Locator) {
  const control = signed.locator('[data-operations-demo]')
  const run = control.getByRole('button', { name: 'Run demo', exact: true })

  await expect(control.getByRole('status')).toContainText('Simulated execution')

  for (const name of ['SUCCESS', 'UNKNOWN']) {
    const card = board.locator('[data-kanban-task="' + required(name + '_WORK_ID') + '"]')

    await expect(card).toBeVisible()
    await expect(card.locator('[data-demo-state]')).toHaveCount(0)
  }

  await expect(run).toHaveAttribute('aria-disabled', 'false')
  await run.press('Enter')
  await expect(run).toHaveAttribute('aria-disabled', 'true')
  await expect(run).toBeFocused()
}

async function verifyDemoHistory(page: Page, { connectionId, scope }: SignedDemoOwner) {
  const signed = page.locator('[data-operations-owner="workspace"]')
  const view = signed.getByLabel('Operations view', { exact: true })

  await expect(view).toBeVisible({ timeout: 35_000 })
  if (!(await view.textContent())?.includes('History')) {
    await view.click()
    await page.getByRole('menuitemradio', { name: /^(Execution )?History$/ }).click()
  }

  for (const [name, current] of [['USER_ID', scope.userId], ['WORKSPACE_ID', scope.workspaceId], ['ORGANIZATION_ID', scope.organizationId]]) {
    if (process.env['OPERATIONS_NATIVE_' + name]) {expect(current).toBe(required(name))}
  }
  const proofs = []
  for (const key of ['SUCCESS', 'UNKNOWN']) {
    const work = required(key + '_WORK_ID')
    const run = required(key + '_RUN_ID')
    const effect = required(key + '_EFFECT_ID')
    const success = key === 'SUCCESS'
    const state = success ? 'SUCCESS' : 'EFFECT_UNKNOWN'
    const receipt = success ? 'demo:' + effect : null

    expect(work).toMatch(/^demo-[a-f0-9]{32}$/)
    expect(run).toMatch(/^[a-f0-9]{32}$/)
    expect(effect).toMatch(/^effect_[a-f0-9]{32}$/)
    if (success && process.env.OPERATIONS_NATIVE_SUCCESS_RECEIPT_REF) {
      expect(receipt).toBe(required('SUCCESS_RECEIPT_REF'))
    }

    const actual = await page.evaluate(async input => {
      const native = (window as unknown as { hermesDesktop: {
        workspace: { identity(origin: string): Promise<{ authenticated: boolean; user?: { user_id: string; workspace_id: string }; organization_id?: string }> }
        api(request: object): Promise<unknown>
      } }).hermesDesktop
      const identity = await native.workspace.identity(input.origin)
      if (!identity.authenticated || identity.user?.user_id !== input.scope.userId ||
          identity.user.workspace_id !== input.scope.workspaceId || identity.organization_id !== input.scope.organizationId) {
        throw new Error('Signed Demo owner changed')
      }
      const path = '/api/work-items/' + input.work
      const read = (suffix: string) => native.api({ connectionId: input.connectionId, workspaceScope: input.scope,
        profile: 'default', method: 'GET', path: path + suffix })
      const item = await read('') as { id: string; checkpoint_version: number; status: string; schedule?: unknown
        input: { kind: string; origin_session_ref: string }
        execution: { run_id: string; state: string; start?: unknown; lease_epoch: number }
        result?: { kind: string; outcome: string; attempt_id: string; effect_id: string; receipt_ref: string } }

      return { id: item.id, revision: item.checkpoint_version, status: item.status, scheduled: Boolean(item.schedule),
        run: item.execution.run_id, reservation: item.execution.state, started: Boolean(item.execution.start),
        source: item.input.kind, chat: item.input.origin_session_ref, lease: item.execution.lease_epoch,
        result: item.result ?? null, proof: await read('/operations-receipt') }
    }, { origin: origin!, scope, connectionId, work })

    // Compare two independently authenticated reads, then the same identities across processes.
    const { revision, lease } = actual

    expect(Number.isSafeInteger(revision) && revision >= 0).toBe(true)
    expect(Number.isSafeInteger(lease) && lease > 0).toBe(true)
    if (process.env['OPERATIONS_NATIVE_' + key + '_REVISION']) {
      expect(revision).toBe(Number(required(key + '_REVISION')))
    }
    expect(actual).toEqual({ id: work, revision, lease, source: 'operations_chat_delegation.v1',
      chat: required('CHAT'), status: success ? 'completed' : 'running', scheduled: false,
      run, reservation: success ? 'completed' : 'reserved', started: false,
      result: success ? { kind: 'operations_demo.v1', outcome: 'SUCCESS', attempt_id: run,
        effect_id: effect, receipt_ref: receipt } : null,
      proof: { schema_version: 'operations_demo_receipt.v1', work_id: work, revision, run_id: run,
        effect_id: effect, state, receipt_ref: receipt } })
    proofs.push(actual)
    const row = signed.locator('[data-native-run="' + run + '"]')
    await expect(row).toHaveCount(1)
    await expect(row).toContainText('Unscheduled')
    await expect(row).toContainText(success ? 'Finished' : 'Start unconfirmed')
    await row.getByRole('button').click()
    const inspector = page.getByLabel('Execution Inspector', { exact: true })
    await expect(inspector.getByText(run, { exact: true })).toBeVisible()
    const detail = inspector.locator('[data-demo-state="' + state + '"]')
    await expect(detail).toContainText(effect)
    if (receipt) {await expect(detail).toContainText(receipt)}
    else {await expect(detail.locator('code')).toHaveCount(0)}
  }

  expect(new Set(proofs.map(item => item.run)).size).toBe(2)

  return proofs
}

test.skip(!origin || !login || !password, 'Requires the opt-in, signed disposable Runtime/Workspace harness.')
test.use({ screenshot: 'off', trace: 'off', video: 'off' })

test('installed-entry renderer opens native Operations over genuine signed Workspace owners', async () => {
  test.setTimeout(210_000)

  if (!origin || !login || !password || new URL(origin).hostname !== '127.0.0.1') {throw new Error('A signed loopback target is required.')}

  const { title, workId, runId, chatId } = requiredOperationsRecords()
  const demo = process.env.OPERATIONS_E2E_DEMO === '1'
  const fixture = demo ? await setupNoProvider() : await setupMockBackend()
  let app: ElectronApplication | undefined
  let diagnosticPage: typeof fixture.page | undefined
  const rendererErrors: string[] = []

  try {
    if (demo || process.env.OPERATIONS_ASSURANCE_NORMAL) {
      // The isolated Demo uses one explicit, server-bound command only.
      // Both signed journeys require the actual native preload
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
        workspace?: { passwordLogin: (origin: string, login: string, password: string) => Promise<{ authenticated: boolean; user?: { user_id: string; workspace_id: string }; organization_id?: string }> }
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

      if (credentials.demo && (!identity.user?.user_id || !identity.user.workspace_id || !identity.organization_id)) {
        throw new Error('Missing signed Demo identity')
      }

      return { connectionId: result.connection.id, scope: { userId: identity.user?.user_id ?? '',
        workspaceId: identity.user?.workspace_id ?? '', organizationId: identity.organization_id ?? '' } }
    }, { origin, login, password, label, demo })

    if (!authorized) {throw new Error('Signed Workspace login failed')}
    await fixture.app.close()
    const appEnv = buildAppEnv(fixture.sandbox)

    if (!demo) {seedNativeHistory(appEnv)}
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

    if (demo) {
      await runDemoOnce(signed, board)
      const tabs = await expectOperationsRailSelection(page, 'Tasks')
      await expectTaskRailSearch(page)
      await expect(tabs.getByRole('tab', { name: 'Resources' })).toBeDisabled()

      for (const key of ['SUCCESS', 'UNKNOWN'] as const) {
        const prefix = 'OPERATIONS_NATIVE_' + key
        const id = process.env[prefix + '_WORK_ID'] ?? ''
        expect(id).toMatch(/^demo-[a-f0-9]{32}$/)
        expect(process.env[prefix + '_RUN_ID']).toBeTruthy()
        expect(process.env[prefix + '_EFFECT_ID']).toBeTruthy()
        const card = board.locator('[data-kanban-task="' + id + '"]')

        await expectDemoCardState(card, key)
        await expect(card.locator('[data-work-owner] [data-avatar-artwork-id]')).toHaveCount(1)
      }

      await page.screenshot({ path: test.info().outputPath('demo-tasks.png') })
      const first = await verifyDemoHistory(page, authorized)
      await tabs.getByRole('tab', { name: 'Organization' }).click()
      await expectSharedOperationsSearch(page, 'Search organization')
      await expect(signed.getByLabel('Organization view', { exact: true })).toBeVisible()
      const scope = signed.locator('button[data-agent-scope-ref]').first()
      await expect(scope).toBeVisible()
      await page.screenshot({ path: test.info().outputPath('demo-organization.png') })
      await scope.press('Enter')
      await expect(signed.getByLabel('Operations view', { exact: true })).toBeVisible()
      await expect(page.locator('[data-agent-scope-controls]')).toBeVisible()
      await app.close()
      const cold = await launchDesktop(appEnv)
      app = cold.app
      diagnosticPage = cold.page
      cold.page.on('pageerror', error => rendererErrors.push(error.message.slice(0, 200)))
      await cold.page.setViewportSize({ width: 1500, height: 860 })
      await expect(cold.page.getByRole('group', { name: 'Execution environment', exact: true }).getByRole('button'))
        .toHaveAccessibleName(new RegExp(label + ' · Connected'), { timeout: 70_000 })
      await cold.page.getByRole('navigation', { name: 'Navigation', exact: true })
        .getByRole('button', { name: 'Operations', exact: true }).click()
      await cold.page.getByRole('menuitem', { name: 'Tasks', exact: true }).click()
      await expect(cold.page.locator('[data-operations-owner="workspace"]')).toBeVisible({ timeout: 35_000 })
      const restored = cold.page.locator('[data-operations-demo]')

      await expect(restored.getByRole('status')).toContainText('Simulated execution')
      await expect(restored.getByRole('button', { name: 'Run demo', exact: true })).toHaveAttribute('aria-disabled', 'true')
      expect(await verifyDemoHistory(cold.page, authorized)).toEqual(first)
      expect(rendererErrors).toEqual([])

      return
    }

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

    await signed.getByLabel('Operations view', { exact: true }).click()
    await page.getByRole('menuitemradio', { name: 'Schedules', exact: true }).click()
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
    await expectOperationsRailSelection(page, 'Tasks')
    await expect(signed.getByLabel('Operations view', { exact: true })).toContainText('Execution History')
    await expectSharedOperationsSearch(page, 'Search executions')
    await expect(page.locator('[data-slot="asimov-operations-rail"]').getByText('Signed Workspace', { exact: true })).toHaveCount(1)
    const originalTasksTab = await rails.getByRole('tab', { name: 'Tasks', exact: true }).elementHandle()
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
    const localRail = await expectOperationsRailSelection(page, 'Tasks')
    const localTab = localRail.getByRole('tab', { name: 'Tasks', exact: true })
    await localTab.press('Home')
    await expect(localTab).toBeFocused()
    expect(await originalTasksTab?.evaluate(element => element === document.activeElement)).toBe(true)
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
    const signedRail = await expectOperationsRailSelection(page, 'Tasks')
    const signedTab = signedRail.getByRole('tab', { name: 'Tasks', exact: true })
    await signedTab.press('Home')
    await expect(signedTab).toBeFocused()
    expect(await originalTasksTab?.evaluate(element => element === document.activeElement)).toBe(true)
    await expect(signedRail.getByRole('tab', { name: 'Tasks', selected: true })).toBeFocused()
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

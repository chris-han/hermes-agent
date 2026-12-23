// Starts the compiled Electron entry with its genuine preload and an isolated
// Hermes backend. Only profile data is seeded; no request is intercepted.
import { spawnSync } from 'node:child_process'
import * as path from 'node:path'

import type { Page } from '@playwright/test'

import { writeEnvFile, writeMockProviderConfig } from '../../../tests-js/scripts/mock-provider-config'
import { startMockServer } from '../../../tests-js/scripts/mock-server'

import { stopFixtureGateway } from './fixture-session'
import { buildAppEnv, createSandbox, launchDesktop, waitForAppReady } from './fixtures'
import { type ElectronApplication, expect, test } from './test'

const root = path.resolve(import.meta.dirname, '..', '..', '..')
const scheduleName = 'Native operations retained schedule'
const taskName = 'Native operations board item'
const retained = 'Native operations retained output'

function seed(env: Record<string, string>) {
  const python = env.HERMES_DESKTOP_PYTHON || path.join(root, '.venv',
    process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')

  const program = [
    'import sys',
    'from cron.jobs import create_job, save_job_output',
    'from hermes_cli.kanban_db import create_task',
    'from hermes_cli.kanban_db_connect import connect_closing',
    'from hermes_constants import get_hermes_home',
    'title, schedule_name, retained = sys.argv[1:]',
    "with connect_closing(board='default') as board:",
    "    create_task(board, title=title, initial_status='blocked', board='default')",
    "folder = get_hermes_home() / 'scripts'",
    'folder.mkdir(parents=True, exist_ok=True)',
    "(folder / 'operations-proof.py').write_text('print(1)\\n', encoding='utf-8')",
    "job = create_job(prompt=None, script='operations-proof.py', no_agent=True, schedule='24h',",
    "                 name=schedule_name, deliver='local')",
    "save_job_output(job['id'], retained + '\\n')",
  ].join('\n')

  const result = spawnSync(python, ['-c', program, taskName, scheduleName, retained], {
    cwd: root,
    encoding: 'utf8',
    env: { ...env, PYTHONPATH: root },
  })

  if (result.status !== 0) {
    throw new Error('Could not seed isolated native owner: ' + (result.error?.message ?? result.stderr))
  }
}

async function expectOperationsRailSelection(page: Page, active: string) {
  const rail = page.getByRole('tablist', { name: 'Operations', exact: true })
  const tabs = rail.getByRole('tab')

  await expect(tabs).toHaveCount(3)
  await expect(rail.getByRole('tab', { name: active, exact: true, selected: true })).toBeVisible()

  const visual = await tabs.evaluateAll(elements => elements.map(tab => {
    const label = tab.querySelector('[data-slot="line-tab-label"]')

    if (!label) {throw new Error('Missing native line-tab label')}
    const underline = getComputedStyle(label, '::after')

    return {
      selected: tab.getAttribute('aria-selected') === 'true',
      painted: underline.content !== 'none' && parseFloat(underline.height) > 0
        && underline.backgroundColor !== 'rgba(0, 0, 0, 0)',
      paint: underline.backgroundColor,
      labelWidth: label.getBoundingClientRect().width,
      indicatorWidth: parseFloat(underline.width),
      width: tab.getBoundingClientRect().width,
    }
  }))

  expect(visual.map(tab => tab.painted)).toEqual(visual.map(tab => tab.selected))
  const selected = visual.find(tab => tab.selected)!
  expect(selected.paint).toBe('rgb(232, 201, 45)')
  expect(Math.abs(selected.indicatorWidth - selected.labelWidth)).toBeLessThanOrEqual(1)
  expect(Math.max(...visual.map(tab => tab.width)) - Math.min(...visual.map(tab => tab.width))).toBeLessThanOrEqual(1)
}

test('native Desktop Operations opens the real board, schedules and retained runs', async () => {
  test.setTimeout(180_000)
  const sandbox = createSandbox('native-operations')
  const inference = await startMockServer()
  let app: ElectronApplication | undefined
  const env = buildAppEnv(sandbox)

  try {
    writeMockProviderConfig(sandbox.hermesHome, inference.url)
    writeEnvFile(sandbox.hermesHome)
    seed(env)
    const launched = await launchDesktop(env)

    app = launched.app
    const { page } = launched

    await waitForAppReady(launched, 100_000)
    await page.setViewportSize({ width: 1500, height: 860 })
    const environment = page.getByRole('group', { name: 'Execution environment', exact: true })
    const navigation = page.getByRole('navigation', { name: 'Navigation', exact: true })
    const operations = navigation.getByRole('button', { name: 'Operations', exact: true })

    await expect(environment.getByRole('button')).toHaveAccessibleName(/This device · Connected/, { timeout: 50_000 })
    await expect(operations).toBeVisible()
    await expect(navigation.getByRole('button', { name: 'Job', exact: true })).toHaveCount(0)
    await operations.click()
    await page.getByRole('menuitem', { name: 'Tasks', exact: true }).click()
    await expect(page).toHaveURL(/#\/operations$/)
    const tasks = page.getByRole('region', { name: 'Tasks', exact: true })
    const rail = page.getByRole('tablist', { name: 'Operations', exact: true })
    await expectOperationsRailSelection(page, 'Tasks')
    await page.screenshot({ path: test.info().outputPath('operations-tasks.png') })

    await expect(tasks.getByRole('status')).toContainText('Kanban is not enabled')
    await rail.getByRole('tab', { name: 'Tasks', exact: true }).focus()
    await page.keyboard.press('ArrowRight')
    await expect(page).toHaveURL(/#\/operations\?destination=schedules/)
    await expectOperationsRailSelection(page, 'Schedules')
    const schedules = page.getByRole('region', { name: 'Schedules', exact: true })

    await schedules.getByRole('button', { name: scheduleName, exact: true }).click()
    const details = page.getByLabel('Schedule details', { exact: true })

    await expect(details).toBeVisible()
    await details.getByRole('button', { name: 'Pause', exact: true }).click()
    const resume = details.getByRole('button', { name: 'Resume', exact: true })

    await expect(resume).toBeVisible()
    await resume.click()
    await expect(details.getByRole('button', { name: 'Pause', exact: true })).toBeVisible()
    await details.getByRole('button', { name: 'View executions for this schedule', exact: true }).click()
    await expect(page).toHaveURL(/#\/operations\?destination=execution-history/)
    const history = page.getByRole('region', { name: 'Execution History', exact: true })
    await expectOperationsRailSelection(page, 'Execution History')
    await page.setViewportSize({ width: 980, height: 760 })
    await expectOperationsRailSelection(page, 'Execution History')
    const html = page.locator('html')
    const nextTheme = await html.getAttribute('data-hermes-mode') === 'dark' ? 'Light' : 'Dark'
    await page.getByRole('button', { name: nextTheme, exact: true }).click()
    await expect(html).toHaveAttribute('data-hermes-mode', nextTheme.toLowerCase())
    await expectOperationsRailSelection(page, 'Execution History')
    const schedule = history.getByRole('combobox', { name: 'Select schedule', exact: true })

    await expect(schedule).toBeVisible()

    const bounds = await schedule.evaluate(trigger => {
      const box = trigger.getBoundingClientRect()
      const header = trigger.closest('header')!.getBoundingClientRect()
      const panel = trigger.closest('[data-operations-owner]')!.getBoundingClientRect()

      return {
        height: box.height,
        fits: box.right <= Math.min(header.right, panel.right) && box.left >= panel.left,
      }
    })

    expect(bounds.height).toBe(24)
    expect(bounds.fits).toBe(true)
    await schedule.press('Space')
    await expect(page.getByRole('option', { name: scheduleName, exact: true })).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(schedule).toBeFocused()
    await expect(page).toHaveURL(/#\/operations\?destination=execution-history/)
    await page.screenshot({ path: test.info().outputPath('operations-execution-history-opposite-theme.png') })

    await history.getByRole('button', { name: new RegExp(retained) }).click()
    await expect(page.getByRole('region', { name: 'Execution details', exact: true })).toContainText(retained)
    await expect(page.getByRole('button', { name: 'Open original session', exact: true })).toHaveCount(0)

    await operations.click()
    await page.getByRole('menuitem', { name: 'Tasks', exact: true }).click()
    await tasks.getByRole('button', { name: 'Open Plugins', exact: true }).click()
    await expect(page).toHaveURL(/#\/capabilities\?tab=plugins/)
    const kanban = page.getByRole('switch', { name: 'Desktop: Kanban', exact: true })

    await expect(kanban).toBeVisible()
    await kanban.click()
    await expect(kanban).toBeChecked()
    await operations.click()
    await page.getByRole('menuitem', { name: 'Tasks', exact: true }).click()
    await expect(tasks.getByText(taskName, { exact: true })).toBeVisible({ timeout: 20_000 })
    await expectOperationsRailSelection(page, 'Tasks')
    const waiting = tasks.getByRole('group', { name: 'Waiting', exact: true })
    const card = waiting.getByRole('button').filter({ hasText: taskName })
    const search = page.getByLabel('Search tasks', { exact: true })

    for (const name of ['Ready', 'Waiting', 'Running', 'Closed']) {
      await expect(tasks.getByRole('group', { name, exact: true })).toHaveCount(1)
    }

    for (const name of ['Triage', 'Todo', 'Scheduled', 'Blocked']) {
      await expect(tasks.getByRole('group', { name, exact: true })).toHaveCount(0)
    }

    await expect(search).toBeVisible()
    await expect(tasks.getByLabel('Search tasks', { exact: true })).toHaveCount(0)
    await expect(tasks.getByLabel('Filter cards…', { exact: true })).toHaveCount(0)
    await search.fill('deliberately-no-match')
    await expect(card).toHaveCount(0)
    await search.clear()
    await expect(card).toContainText('Blocked')

    const edge = await card.evaluate(element => {
      const style = getComputedStyle(element)

      return [style.borderLeftWidth, style.borderRightWidth, style.borderLeftColor, style.borderRightColor]
    })

    expect(edge[0]).toBe(edge[1])
    expect(edge[2]).toBe(edge[3])
    await tasks.getByRole('group', { name: 'Closed', exact: true }).scrollIntoViewIfNeeded()
    await expect(tasks.getByRole('group', { name: 'Closed', exact: true })).toBeInViewport()
    await card.click()
    const globalInspector = page.locator('[data-slot="operations-preview-inspector"]')
    const detail = globalInspector.getByRole('region', { name: 'Task Inspector', exact: true })

    await expect(detail.getByRole('heading', { name: taskName, exact: true })).toBeVisible()
    await expect(page.getByRole('dialog')).toHaveCount(0)
    const feed = detail.getByRole('tablist', { name: 'Task Inspector', exact: true })
    const comments = feed.getByRole('tab', { name: /^Comments/ })
    const activity = feed.getByRole('tab', { name: /^Activity/ })

    await expect(comments).toHaveAttribute('aria-selected', 'true')
    await comments.focus()
    await page.keyboard.press('ArrowRight')
    await expect(activity).toHaveAttribute('aria-selected', 'true')
    await expect(detail.getByRole('tabpanel', { name: /^Activity/ })).toBeVisible()
    expect(await activity.locator('[data-slot="line-tab-label"]').evaluate(label =>
      getComputedStyle(label, '::after').backgroundColor,
    )).toBe('rgb(232, 201, 45)')
    await comments.click()
    await expect(detail.getByRole('tabpanel', { name: /^Comments/ })).toBeVisible()
    await page.screenshot({ path: test.info().outputPath('operations-native-card-global-inspector.png') })
  } finally {
    await app?.close().catch(() => undefined)
    await inference.close()
    await stopFixtureGateway(root, sandbox, env)
    sandbox.cleanup()
  }
})

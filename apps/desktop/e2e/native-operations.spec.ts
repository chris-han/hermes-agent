// Starts the compiled Electron entry with its genuine preload and an isolated
// Hermes backend. Only profile data is seeded; no request is intercepted.
import { spawnSync } from 'node:child_process'
import * as path from 'node:path'

import { writeEnvFile, writeMockProviderConfig } from '../../../tests-js/scripts/mock-provider-config'
import { startMockServer } from '../../../tests-js/scripts/mock-server'

import { stopFixtureGateway } from './fixture-session'
import { buildAppEnv, createSandbox, launchDesktop, waitForAppReady } from './fixtures'
import { expectOperationsRailSelection, expectTaskRailSearch } from './operations-rail-oracle'
import { type ElectronApplication, expect, type Page, test } from './test'

const root = path.resolve(import.meta.dirname, '..', '..', '..')
const scheduleName = 'Native operations retained schedule'
const taskName = 'Native operations board item'
const retained = 'Native operations retained output'

async function expectNativeTaskView(page: Page, name: 'Tasks' | 'Schedules' | 'Execution History') {
  const rail = await expectOperationsRailSelection(page, 'Tasks')

  await expect(rail.getByRole('tab')).toHaveText(['Tasks', 'Organization', 'Resources'])
  await expect(rail.getByRole('tab', { selected: true })).toHaveCount(1)
  await expect(rail.getByRole('tab', { name: 'Resources', exact: true })).toBeDisabled()

  const footer = page.locator('[data-operations-owner="native"] [data-slot="asimov-center-rail-footer"]')
  const view = footer.getByRole('combobox', { name: 'Operations view', exact: true })

  await expect(footer.getByText('VIEW', { exact: true })).toBeVisible()
  await expect(view).toBeVisible()
  await expect(view).toHaveText(name)

  return { rail, view }
}

async function openSchedulesByKeyboard(page: Page) {
  const { rail, view } = await expectNativeTaskView(page, 'Tasks')
  const tasks = rail.getByRole('tab', { name: 'Tasks', exact: true })

  // This fixture starts with Kanban disabled. Neither unavailable object can take focus.
  await expect(rail.getByRole('tab', { name: 'Organization', exact: true })).toBeDisabled()
  await tasks.focus()
  await page.keyboard.press('ArrowRight')
  await expect(tasks).toBeFocused()
  await expect(page).toHaveURL(/#\/operations$/)

  await view.press('Space')
  const list = page.getByRole('listbox')
  const schedules = list.getByRole('option', { name: 'Schedules', exact: true })

  await expect(list.getByRole('option')).toHaveText(['Tasks', 'Schedules', 'Execution History'])
  await expect(list.getByRole('option', { name: 'Tasks', exact: true })).toBeFocused()
  await page.keyboard.press('ArrowDown')
  await expect(schedules).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page).toHaveURL(/#\/operations\?destination=schedules$/)
  await expectNativeTaskView(page, 'Schedules')
  await expect(view).toBeFocused()
}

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
    await page.emulateMedia({ reducedMotion: 'no-preference' })
    const navMarker = navigation.locator('[data-slot="tab-indicator"]')

    await expect(navMarker).toHaveCount(1)
    const originalMarker = await navMarker.elementHandle()
    await navigation.evaluate(nav => {
      const line = nav.querySelector('[data-slot="tab-indicator"]')!
      const from = line.getBoundingClientRect().left
      line.addEventListener('transitionrun', () => {
        const samples: number[] = []
        const started = performance.now()

        function sample() {
          samples.push(line.getBoundingClientRect().left)

          if (performance.now() - started < 420) {requestAnimationFrame(sample)}
          else {nav.setAttribute('data-test-motion-samples', JSON.stringify({ from, samples }))}
        }

        requestAnimationFrame(sample)
      }, { once: true })
    })
    await operations.click()
    await page.getByRole('menuitem', { name: 'Tasks', exact: true }).click()
    await expect(page).toHaveURL(/#\/operations$/)
    await expect(operations).toHaveAttribute('aria-current', 'page')
    expect(await originalMarker?.evaluate(el => el.isConnected)).toBe(true)
    await expect.poll(async () => {
      const trace = await navigation.getAttribute('data-test-motion-samples')

      if (!trace) {return false}
      const { from, samples } = JSON.parse(trace) as { from: number; samples: number[] }
      const to = samples.at(-1) ?? from
      const bottom = Math.min(from, to) + 1
      const top = Math.max(from, to) - 1

      return samples.filter(sample => sample > bottom && sample < top).length >= 2
    }).toBe(true)

    const geometry = await navigation.evaluate(nav => {
      const line = nav.querySelector('[data-slot="tab-indicator"]')?.getBoundingClientRect()
      const active = nav.querySelector('[aria-current="page"]')?.getBoundingClientRect()
      const widths = Array.from(nav.querySelectorAll('[data-asimov-rail-cell]'), cell => cell.getBoundingClientRect().width)

      return line && active ? [Math.max(...widths) - Math.min(...widths), Math.abs(line.left - active.left),
        Math.abs(line.width - active.width), line.height] : []
    })

    expect(geometry).toHaveLength(4)
    expect(Math.max(...geometry.slice(0, 3))).toBeLessThanOrEqual(1)
    expect(geometry[3]).toBe(2)
    await page.emulateMedia({ reducedMotion: 'reduce' })
    await expect.poll(() => navMarker.evaluate(line => Number.parseFloat(getComputedStyle(line).transitionDuration)))
      .toBeLessThan(0.001)
    await page.emulateMedia({ reducedMotion: 'no-preference' })
    const tasks = page.getByRole('region', { name: 'Tasks', exact: true })
    await expectNativeTaskView(page, 'Tasks')
    await page.screenshot({ path: test.info().outputPath('operations-tasks.png') })

    await expect(tasks.getByRole('status')).toContainText('Kanban is not enabled')
    await openSchedulesByKeyboard(page)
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
    await expectNativeTaskView(page, 'Execution History')
    await page.setViewportSize({ width: 980, height: 760 })
    await expectNativeTaskView(page, 'Execution History')
    const html = page.locator('html')
    const nextTheme = await html.getAttribute('data-hermes-mode') === 'dark' ? 'Light' : 'Dark'
    await page.getByRole('button', { name: nextTheme, exact: true }).click()
    await expect(html).toHaveAttribute('data-hermes-mode', nextTheme.toLowerCase())
    await expectNativeTaskView(page, 'Execution History')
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
    await expectNativeTaskView(page, 'Tasks')
    const waiting = tasks.getByRole('group', { name: 'Waiting', exact: true })
    const card = waiting.getByRole('button').filter({ hasText: taskName })
    const search = page.getByLabel('Search tasks', { exact: true })
    await expectTaskRailSearch(page)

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
    const marker = feed.locator('[data-slot="tab-indicator"]')
    await expect(marker).toHaveCSS('background-color', 'rgb(232, 201, 45)')
    await expect.poll(async () => {
      const [tab, line] = await Promise.all([activity.boundingBox(), marker.boundingBox()])

      return tab && line ? Math.max(Math.abs(tab.x - line.x), Math.abs(tab.width - line.width)) : Infinity
    }).toBeLessThanOrEqual(1)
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

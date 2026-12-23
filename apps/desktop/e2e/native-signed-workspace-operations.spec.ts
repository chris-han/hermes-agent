import { buildAppEnv, launchDesktop, setupMockBackend, waitForAppReady } from './fixtures'
import { type ElectronApplication, expect, test } from './test'

const origin = process.env.OPERATIONS_NATIVE_DESKTOP_ORIGIN
const login = process.env.OPERATIONS_DEV_LOGIN
const password = process.env.OPERATIONS_DEV_PASSWORD
const label = 'Isolated Operations Workspace'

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

  try {
    await waitForAppReady(fixture)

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
    const launched = await launchDesktop(buildAppEnv(fixture.sandbox))
    const { page } = launched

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

    await expect(retained).toBeVisible({ timeout: 35_000 })
    const board = signed.getByRole('region', { name: 'Kanban', exact: true })

    await expect(board).toHaveCSS('display', 'grid')
    expect(await board.evaluate(el => window.getComputedStyle(el).gridTemplateColumns.split(' ').length)).toBe(4)

    const headerHeight = await page.locator('[data-asimov-rail-header="true"]').first()
      .evaluate(el => window.getComputedStyle(el).height)

    await expect(signed.locator('[data-slot="asimov-center-rail-footer"]')).toHaveCSS('height', headerHeight)
    const rails = page.getByRole('tablist', { name: 'Operations', exact: true })
    const marker = rails.locator('[data-slot="tab-indicator"]')

    await expect(rails).toHaveCSS('display', 'grid')
    await expect(rails.getByRole('tab', { name: 'Tasks', exact: true, selected: true })).toBeVisible()
    await expect(marker).toHaveCSS('background-color', 'rgb(232, 201, 45)')
    await expect(marker).toHaveCSS('position', 'absolute')
    expect((await marker.boundingBox())?.height).toBeGreaterThanOrEqual(2)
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
    await schedules.getByRole('button', { name: title, exact: true }).click()
    await expect(inspector.getByText(workId, { exact: true })).toBeVisible()
    await inspector.getByRole('button', { name: /View this schedule.s attempts/ }).click()
    await expect(page).toHaveURL(url => {
      const route = new URL(url.hash.slice(1), 'https://desktop.invalid')

      return route.pathname === '/operations' && route.searchParams.get('destination') === 'execution-history'
    })
    await signed.getByRole('button', { name: title, exact: true }).click({ timeout: 35_000 })
    await expect(inspector.getByText(runId, { exact: true })).toBeVisible()
    await expect(rails.getByRole('tab', { name: 'Execution History', exact: true, selected: true })).toBeVisible()
    const active = rails.getByRole('tab', { selected: true })

    await expect.poll(async () => {
      const [trigger, indicator] = await Promise.all([active.boundingBox(), marker.boundingBox()])

      return trigger && indicator ? Math.abs(trigger.x - indicator.x) : null
    }).toBeLessThanOrEqual(1)
    await rails.screenshot({ path: test.info().outputPath('signed-operations-active-rail.png') })
    await inspector.getByRole('button', { name: 'Open exact task revision', exact: true }).click()
    await expect(inspector.getByText(workId, { exact: true })).toBeVisible()
    await inspector.getByRole('button', { name: 'Open original Chat', exact: true }).click()
    await expect(page).toHaveURL(new RegExp('#/' + chatId + '$'))
    await expect(page.locator('[data-slot="aui_directive-text"]').filter({ hasText: /^A harmless retained Chat for the operations result check\.$/ })).toBeVisible({ timeout: 25_000 })

    // After both modes are ready, switch through the normal footer selector in
    // this same Electron window. A remote read must not leak into local Tasks.
    await environment.getByRole('button').click()
    await page.getByRole('menuitemradio', { name: 'This device', exact: true }).click()
    await page.getByRole('dialog', { name: 'Switch to This device?' }).getByRole('button', { name: 'Switch', exact: true }).click()
    await expect(environment.getByRole('button')).toHaveAccessibleName(/This device · Connected/, { timeout: 55_000 })
    await operations.click()
    await page.getByRole('menuitem', { name: 'Tasks', exact: true }).click()
    const local = page.locator('[data-operations-owner="native"]')

    await expect(local).toBeVisible()
    await expect(local.getByText(title, { exact: true })).toHaveCount(0)
    await expect(signed).toHaveCount(0)

    await environment.getByRole('button').click()
    await page.getByRole('menuitemradio', { name: label, exact: true }).click()
    await expect(environment.getByRole('button')).toHaveAccessibleName(new RegExp(label + ' · Connected'), { timeout: 50_000 })
    await operations.click()
    await page.getByRole('menuitem', { name: 'Tasks', exact: true }).click()
    await expect(retained).toBeVisible({ timeout: 25_000 })
    await page.getByRole('region', { name: 'Tasks Panel', exact: true }).getByRole('button', { name: 'Refresh', exact: true }).click()
    await retained.click()
    await expect(inspector.getByText(workId, { exact: true })).toBeVisible()
    await expect(environment.getByRole('button')).toHaveAccessibleName(new RegExp(label + ' · Connected'))
    await expect(local).toHaveCount(0)
  } finally {
    await app?.close().catch(() => undefined)
    await fixture.cleanup()
  }
})

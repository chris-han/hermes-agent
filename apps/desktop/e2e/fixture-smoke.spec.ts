import fs from 'node:fs'

import { expect, type Page, test } from '@playwright/test'

import { DesktopFixtureSession } from './fixture-session'
import { buildAppEnv, createSandbox, setupNoProvider } from './fixtures'

async function expectReadyDefaultProfile(page: Page) {
  await expect(page.getByRole('button', { name: /Sign in to Semantier Model Provider|登录 Semantier 模型服务/ })).toBeVisible({
    timeout: process.platform === 'win32' ? 180_000 : 90_000
  })

  const active = await page.evaluate(() => {
    const desktop = (window as Window & {
      hermesDesktop: { profile: { get: () => Promise<{ profile: string }> } }
    }).hermesDesktop

    return desktop.profile.get()
  })

  expect(active.profile).toBe('default')
}

// eslint-disable-next-line no-empty-pattern -- Electron supplies its own page; only Playwright TestInfo is used.
test('source Electron fixture boots canonical default and produces useful failure diagnostics', async ({}, info) => {
  test.skip(!process.env.HERMES_DESKTOP_DEV_SERVER, 'Use scripts/run-fixture-e2e.mjs')
  // Native Windows source transforms can exceed the WSL startup budget on a cold renderer.
  test.setTimeout(process.platform === 'win32' ? 300_000 : 150_000)
  const sandbox = createSandbox('smoke')
  fs.writeFileSync(sandbox.hermesHome + '/config.yaml', 'language: en\n')

  const env = buildAppEnv(sandbox, {
    HERMES_PYTHON: process.env.HERMES_PYTHON!,
    HERMES_DESKTOP_DEV_SERVER: process.env.HERMES_DESKTOP_DEV_SERVER!,
    HERMES_DESKTOP_CDP_PORT: 'off'
  })

  const fixture = new DesktopFixtureSession(sandbox, env, info)

  try {
    const { page } = await fixture.launch()
    await fixture.stage('desktop.ready', async () => {
      await expectReadyDefaultProfile(page)
    })
    await fixture.stage('desktop.shell-geometry', async () => {
      await page.setViewportSize({ width: 1440, height: 900 })

      const geometry = await page.evaluate(() => {
        const rect = (element: Element) => element.getBoundingClientRect().toJSON()
        const header = document.querySelector('[data-asimov-global-header]')!
        const divider = header.querySelector('[data-titlebar-lane-divider]')!
        const status = document.querySelector('[data-slot="statusbar"]')!

        const groups = [...document.querySelectorAll('[data-tree-group]:not([data-pane-host])')]
          .filter(element => !element.parentElement?.closest('[data-tree-group]'))
          .map(element => ({ id: element.getAttribute('data-tree-group'), ...rect(element) }))
          .filter(group => group.width > 40 && group.height > 40)
          .sort((left, right) => left.x - right.x)

        return { header: rect(header), divider: rect(divider), status: rect(status), groups }
      })

      await info.attach('shell-geometry', { body: JSON.stringify(geometry), contentType: 'application/json' })
      await info.attach('native-shell', { body: await page.screenshot(), contentType: 'image/png' })
      expect(geometry.groups).toHaveLength(3)
      const [left, center, right] = geometry.groups

      expect(Math.abs(center.top - geometry.header.bottom)).toBeLessThanOrEqual(1)
      expect(Math.abs(left.top - center.top)).toBeLessThanOrEqual(2)
      expect(Math.abs(right.top - center.top)).toBeLessThanOrEqual(2)
      expect(geometry.divider.width).toBeCloseTo(1, 1)
      expect(geometry.divider.height).toBeCloseTo(12, 1)
      expect(Math.abs(geometry.divider.x + geometry.divider.width / 2 - (left.right + center.left) / 2)).toBeLessThanOrEqual(2)
      expect(geometry.status.height).toBeCloseTo(28, 1)
    })
    await fixture.stage('desktop.lane-keyboard', async () => {
      const header = page.locator('[data-asimov-global-header]')
      const left = header.getByRole('button').filter({ has: page.locator('[data-asimov-lane-indicator="left"]') })
      const right = header.getByRole('button').filter({ has: page.locator('[data-asimov-lane-indicator="right"]') })

      for (const [target, other] of [[left, right], [right, left]]) {
        await expect(target).toHaveAttribute('aria-pressed', 'true')
        await target.focus()
        await expect(target).toBeFocused()
        await target.press('Enter')
        await expect(target).toHaveAttribute('aria-pressed', 'false')
        await expect(other).toHaveAttribute('aria-pressed', 'true')
        await target.press('Enter')
        await expect(target).toHaveAttribute('aria-pressed', 'true')
      }
    })
    // A deliberate caught failure qualifies the diagnostic path on actual Electron DOM.
    await expect(
      fixture.stage('diagnostic.counterexample', async () => {
        throw new Error('synthetic diagnostic counterexample')
      })
    ).rejects.toThrow('synthetic diagnostic counterexample')
    expect(fixture.records.at(-1)?.accessibility).toMatch(/Sign in to Semantier Model Provider|登录 Semantier 模型服务/)
    expect(fs.existsSync(sandbox.hermesHome + '/profiles/semantier-local')).toBe(false)
  } finally {
    await fixture.close()
  }
})


test('existing no-provider fixture also uses the source-renderer lane without a full build', async () => {
  test.skip(!process.env.HERMES_DESKTOP_DEV_SERVER, 'Use scripts/run-fixture-e2e.mjs')
  test.setTimeout(120_000)
  const fixture = await setupNoProvider()

  try {
    await expectReadyDefaultProfile(fixture.page)
  } finally { await fixture.cleanup() }
})

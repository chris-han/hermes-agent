import fs from 'node:fs'

import { expect, test } from '@playwright/test'

import { DesktopFixtureSession } from './fixture-session'
import { buildAppEnv, createSandbox } from './fixtures'

// eslint-disable-next-line no-empty-pattern -- Native Electron owns the page.
test('Electron source keeps the shared Asimov shell and returns from its native Work route', async ({}, info) => {
  test.skip(!process.env.HERMES_DESKTOP_DEV_SERVER, 'Use scripts/run-fixture-e2e.mjs')
  test.setTimeout(150_000)
  const sandbox = createSandbox('operations-shell')
  fs.writeFileSync(sandbox.hermesHome + '/config.yaml', 'language: en\n')

  const env = buildAppEnv(sandbox, {
    HERMES_PYTHON: process.env.HERMES_PYTHON!,
    HERMES_DESKTOP_DEV_SERVER: process.env.HERMES_DESKTOP_DEV_SERVER!,
    HERMES_DESKTOP_CDP_PORT: 'off'
  })

  const fixture = new DesktopFixtureSession(sandbox, env, info)

  try {
    const { page } = await fixture.launch()
    const rendererErrors: string[] = []
    page.on('pageerror', error => rendererErrors.push(error.message))
    page.on('console', message => { if (message.type() === 'error') {rendererErrors.push(message.text())} })
    const reported = new Set<string>()
    let nextTransient: (() => void) | undefined

    const startupFault = (key: string) => {
      if (reported.has(key)) {return}
      reported.add(key)
      nextTransient?.()
    }

    page.on('response', response => {
      const pathname = new URL(response.url()).pathname

      if (response.status() >= 400) {rendererErrors.push(response.status() + ' ' + pathname.split('/').at(-1))}

      if (response.status() === 504 && response.statusText() === 'Outdated Optimize Dep') {startupFault('vite-cache')}
    })
    page.on('requestfailed', request => {
      if (request.failure()?.errorText === 'net::ERR_NETWORK_CHANGED' && new URL(request.url()).hostname === '127.0.0.1')
        {startupFault('host-network')}
    })
    await page.setViewportSize({ width: 1440, height: 900 })
    await page.emulateMedia({ colorScheme: 'dark' })
    const header = page.locator('[data-asimov-global-header]')
    const nav = header.getByRole('navigation')
    const chat = nav.getByRole('button', { name: 'Chat', exact: true })

    try {
      // Only recover from observed dev-server/loopback startup faults. No
      // retries apply to the navigation, identity or appearance assertions.
      let handled = 0

      for (let check = 0; check < 3; check++) {
        const fault = new Promise<boolean>(resolve => { nextTransient = () => resolve(true) })

        const needsReload = reported.size > handled || await Promise.race([
          chat.waitFor({ state: 'visible', timeout: 70_000 }).then(() => false), fault
        ])

        nextTransient = undefined

        if (!needsReload) {break}
        handled = reported.size
        await page.reload({ waitUntil: 'commit', timeout: 25_000 })
      }

      await expect(chat).toBeVisible({ timeout: 30_000 })
    } catch (error) {
      throw new Error('Native renderer not ready: ' + rendererErrors.slice(-4).join('; '), { cause: error })
    }

    await page.evaluate(() => {
      localStorage.setItem('hermes-desktop-theme-v2', 'semantier')
      localStorage.setItem('hermes-desktop-mode-v1', 'dark')
      // Same event the shared theme provider handles for peer Desktop windows.
      window.dispatchEvent(new StorageEvent('storage', { key: 'hermes-desktop-theme-v2' }))
    })
    await expect(page.locator('html')).toHaveAttribute('data-hermes-theme', 'semantier', { timeout: 60_000 })
    await expect(page.locator('html')).toHaveAttribute('data-hermes-mode', 'dark')
    await expect(chat).toHaveAttribute('aria-current', 'page', { timeout: 60_000 })
    const initial = new URL(page.url())

    const readChrome = () => page.evaluate(() => {
      const header = document.querySelector<HTMLElement>('[data-asimov-global-header]')!
      const footer = document.querySelector<HTMLElement>('[data-slot="statusbar"]')!

      return { header: getComputedStyle(header).backgroundColor, footer: getComputedStyle(footer).backgroundColor,
        height: footer.getBoundingClientRect().height, page: getComputedStyle(document.documentElement).colorScheme }
    })

    const baseline = await readChrome()
    expect(baseline.height).toBeCloseTo(24, 1)
    const work = nav.getByRole('button', { name: /^Operations$/ })
    await work.press('Enter')
    await page.getByRole('menuitem', { name: /^Schedules$/ }).first().press('Enter')
    await expect(page).toHaveURL(/#\/operations\?destination=schedules(?:&|$)/)
    await expect(work).toHaveAttribute('aria-current', 'page')
    expect(await readChrome()).toEqual(baseline)
    await chat.press('Enter')
    await expect(page).toHaveURL(url => url.origin === initial.origin && url.pathname === initial.pathname &&
      url.search === initial.search && (url.hash || '#/') === (initial.hash || '#/'))
    await expect(chat).toHaveAttribute('aria-current', 'page')
    expect(await readChrome()).toEqual(baseline)
    await expect(page.locator('[data-slot="operations-preview-rail"]')).toHaveCount(0)
  } finally {
    await fixture.close()
  }
})

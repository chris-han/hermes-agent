/**
 * E2E boot-failure tests — verify the app shows an error overlay when the
 * backend can't start.
 *
 * Injects a fake boot error (HERMES_DESKTOP_BOOT_FAKE_ERROR) so the backend
 * resolution fails with a controlled error message. The app should show the
 * BootFailureOverlay with retry/repair actions.
 *
 * Prerequisite: `npm run build` must have been run so dist/ exists.
 */

import {
  type DeadBackendFixture,
  setupDeadBackend,
  waitForBootFailure,
} from './fixtures'
import { allowErrorBanners, expect, test } from './test'
import { expectVisualSnapshot } from './visual-snapshot'

let fixture: DeadBackendFixture | null = null

test.afterAll(async () => {
  await fixture?.cleanup()
  fixture = null
})

test.describe('boot failure with dead backend', () => {
  test.beforeEach(() => {
    // These tests deliberately trigger boot errors — error banners
    // (notifyError → [role="alert"]) are expected, not failures.
    allowErrorBanners()
  })

  test('app shows error state', async () => {
    // Inject a fake boot error so the backend resolution "fails" with a
    // controlled error message. This is the only reliable way to trigger
    // BootFailureOverlay in dev mode.
    fixture = await setupDeadBackend({ fakeError: true })

    await waitForBootFailure(fixture.page, 90_000)
  })

  test('screenshot of error state', async () => {
    if (!fixture) {
      test.skip(true, 'Previous test failed — no app running')

      return
    }

    const { page, app } = fixture!
    const dialog = page.getByRole('dialog')
    const retry = dialog.getByRole('button', { name: 'Retry', exact: true })

    for (const name of ['Repair install', 'Gateway settings', 'Open logs']) {
      await expect(dialog.getByRole('button', { name, exact: true })).toBeVisible()
    }

    const notice = dialog.getByText(/Failed to connect to Hermes backend: connection refused/)

    for (const colorScheme of ['light', 'dark'] as const) {
      await page.emulateMedia({ colorScheme })
      const root = page.locator('html')

      if (colorScheme === 'dark') {
        await expect(root).toHaveClass(/\bdark\b/)
      } else {
        await expect(root).not.toHaveClass(/\bdark\b/)
      }

      const palette = await notice.evaluate(element => {
        const style = getComputedStyle(element)
        const icon = element.closest('[role="dialog"]')?.querySelector('h2')?.parentElement?.previousElementSibling

        return {
          background: style.backgroundColor,
          foreground: style.color,
          icon: icon ? getComputedStyle(icon).color : null,
        }
      })

      expect(palette.icon).toBeTruthy()
      expect(palette.foreground).not.toBe(palette.icon)
      expect(palette.background).not.toBe(palette.icon)
      expect((await retry.boundingBox())!.width).toBeLessThan((await notice.boundingBox())!.width)
      await expectVisualSnapshot(page, { name: `boot-failure-error-state-${colorScheme}`, app })
    }
  })
})

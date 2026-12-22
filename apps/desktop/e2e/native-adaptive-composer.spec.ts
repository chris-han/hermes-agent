import { setupMockBackend, waitForAppReady } from './fixtures'
import { expect, test } from './test'

test('Main Chat adapts one mounted prompt and keeps voice settings separate from Send', async () => {
  test.setTimeout(180_000)
  const fixture = await setupMockBackend()
  const { page } = fixture

  try {
    await waitForAppReady(fixture, 100_000)
    const entry = page.locator('[data-slot="composer-entry"]:visible').first()
    const input = entry.locator('[data-slot="composer-rich-input"]')
    const prompt = entry.locator('[data-slot="composer-prompt"]')
    const controls = entry.locator('[data-slot="composer-actions"]')
    const primary = entry.locator('[data-slot="composer-primary-action"] button')
    const voiceSettings = entry.locator('button:has([data-slot="voice-settings-waveform"])')

    await expect(input).toBeVisible()
    // Readiness is intentionally separate from first render: drafting remains
    // possible while the local Gateway reconnects.
    await expect(input).toHaveAttribute('data-placeholder', /Shift\+Enter/, { timeout: 30_000 })
    await expect(primary).toHaveAccessibleName(/dictat/i)
    await expect(voiceSettings).toHaveCount(1)
    await expect(controls.getByRole('button', { name: /approval mode/i })).toBeVisible()
    await expect(page.locator('footer').getByRole('button', { name: /approval mode/i })).toHaveCount(0)

    await voiceSettings.click()
    await expect(page.getByRole('menu')).toBeVisible()
    await expect(entry.locator('[data-slot="composer-voice-activity"]')).toHaveCount(0)
    await page.keyboard.press('Escape')
    await input.click()
    await expect(prompt).toHaveAttribute('data-writing-guide', '')
    await expect.poll(() => prompt.evaluate(el => getComputedStyle(el, '::after').height)).toBe('1px')

    const original = await input.elementHandle()
    expect(original).not.toBeNull()
    await page.keyboard.insertText('Review the local draft.')
    await expect(primary).toHaveAccessibleName('Send')
    await expect(voiceSettings).toBeVisible()
    await page.keyboard.press('Shift+Enter')
    await page.keyboard.insertText('Do not submit it yet.')
    await expect(input).toContainText('Do not submit it yet.')
    await expect(entry).toHaveAttribute('data-multiline', '')
    await expect.poll(async () => {
      const [a, b] = await Promise.all([prompt.boundingBox(), controls.boundingBox()])

      return Boolean(a && b && a.y + a.height <= b.y + 1)
    }).toBe(true)
    expect(await input.evaluate((current, prior) => current === prior, original)).toBe(true)
    await expect(input).toBeFocused()
    await page.screenshot({ path: test.info().outputPath('main-adaptive-draft.png') })
  } finally {
    await fixture.cleanup()
  }
})

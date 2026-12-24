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
    const model = controls.locator('[data-composer-select="model"]')
    await expect(model).toBeVisible()

    // The painted guidance is functional UI, not a draft: it shares the
    // ordinary control typography even if the actual editor is larger.
    const measureTypography = () => entry.evaluate(node => {
      const editor = node.querySelector('[data-slot="composer-rich-input"]')!
      const a = node.querySelector('[data-composer-select="approval"]')!
      const m = node.querySelector('[data-composer-select="model"]')!
      const hint = getComputedStyle(editor, '::before')
      const ac = getComputedStyle(a)
      const mc = getComputedStyle(m)

      const verticalCenter = (element: Element) => {
        const rect = element.getBoundingClientRect()

        return rect.y + rect.height / 2
      }

      return {
        hintSize: hint.fontSize, approvalSize: ac.fontSize, modelSize: mc.fontSize,
        family: hint.fontFamily, controlFamily: ac.fontFamily,
        alignContent: hint.alignContent,
        centerError: Math.abs(verticalCenter(editor) - verticalCenter(a)),
        inline: !node.hasAttribute('data-multiline')
      }
    })

    const typography = await measureTypography()
    console.log('NATIVE_COMPOSER_TYPE_WITNESS', JSON.stringify(typography))
    expect(typography.hintSize).toBe(typography.approvalSize)
    expect(typography.hintSize).toBe(typography.modelSize)
    expect(typography.hintSize).toBe('12px')
    expect(typography.family).toBe(typography.controlFamily)
    expect(typography.alignContent).toBe('center')

    if (typography.inline) {expect(typography.centerError).toBeLessThanOrEqual(1)}

    // CSS negative control in the actual mounted native renderer, without
    // injecting a suggestion into the conversation owner or invoking a model.
    const ghostControl = await input.evaluate(editor => {
      const probe = editor.cloneNode(false) as HTMLElement
      probe.setAttribute('aria-hidden', 'true')
      probe.setAttribute('data-empty', '')
      probe.setAttribute('data-next-prompt-hint', 'visual-negative-control')
      probe.style.setProperty('--font-chat', '"Courier New", monospace')
      probe.style.setProperty('--chat-text-scale', '1.25')
      probe.style.visibility = 'hidden'
      probe.style.position = 'absolute'
      editor.parentElement!.append(probe)

      try {
        const draft = getComputedStyle(probe)
        const ghost = getComputedStyle(probe, '::before')
        const ghostResult = { size: ghost.fontSize, family: ghost.fontFamily }
        const draftResult = { size: draft.fontSize, family: draft.fontFamily }
        probe.removeAttribute('data-next-prompt-hint')
        const guide = getComputedStyle(probe, '::before')

        return { ghost: ghostResult, draft: draftResult, guide: { size: guide.fontSize, family: guide.fontFamily } }
      } finally {
        probe.remove()
      }
    })

    expect(ghostControl.ghost).toEqual(ghostControl.draft)
    expect(ghostControl.draft.family).toContain('Courier New')
    expect(ghostControl.guide).toEqual({ size: '12px', family: typography.controlFamily })
    console.log('NATIVE_GHOST_STYLE_NEGATIVE_CONTROL', JSON.stringify(ghostControl))

    const viewport = page.viewportSize()

    if (viewport && viewport.width > 1000) {
      await page.setViewportSize({ width: 820, height: viewport.height })
      await expect(input).toBeVisible()
      await expect(primary).toBeInViewport()
      expect(await input.evaluate(el => getComputedStyle(el, '::before').fontSize)).toBe('12px')
      await page.screenshot({ path: test.info().outputPath('composer-narrow-guidance.png') })
      await page.setViewportSize(viewport)
    }

    await page.screenshot({ path: test.info().outputPath('composer-wide-guidance.png') })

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

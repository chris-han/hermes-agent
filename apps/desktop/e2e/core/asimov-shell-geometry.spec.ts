import { expect, test } from '@playwright/test'

import { coreAppEnv, createCoreSandbox, launchCoreApp, waitForInteractive, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'

test('the Asimov left toggle follows rail geometry across renderer state changes', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('asimov-shell-geometry')
  writeProviderHome(sandbox.hermesHome, provider.url)
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))

  const pipeAndGap = async () => page.evaluate(() => {
    const toggle = document.querySelector<HTMLElement>('[data-titlebar-left-slot] button')
    const sessions = document.querySelector<HTMLElement>('[data-tree-group="grp-sessions"]')
    const workspace = document.querySelector<HTMLElement>('[data-tree-group="grp-main"]')

    if (!toggle || !sessions || !workspace) {
      throw new Error('Asimov shell geometry is not mounted')
    }

    const toggleRect = toggle.getBoundingClientRect()
    const sessionsRect = sessions.getBoundingClientRect()
    const workspaceRect = workspace.getBoundingClientRect()
    const bodyRoot = document.querySelector<HTMLElement>('[data-tree-split="spl-root"]')
    const layoutRoot = document.querySelector<HTMLElement>('[data-asimov-layout="true"]')
    const sessionsTrack = bodyRoot?.firstElementChild as HTMLElement | null

    return {
      bodyRootLeft: bodyRoot?.getBoundingClientRect().left,
      captionLeft: Number.parseFloat(getComputedStyle(document.querySelector('[data-asimov-global-header]')!).getPropertyValue('--titlebar-controls-left')),
      cardGapContract: Number.parseFloat(getComputedStyle(layoutRoot!).getPropertyValue('--asimov-default-rail-card-gap')),
      toggleRight: toggleRect.right,
      gapMidpoint: (sessionsRect.right + workspaceRect.left) / 2,
      headerTop: document.querySelector('[data-asimov-global-header]')?.getBoundingClientRect().top,
      gapWidth: workspaceRect.left - sessionsRect.right,
      sessionsMarginRight: Number.parseFloat(getComputedStyle(sessions).marginRight),
      workspaceMarginLeft: Number.parseFloat(getComputedStyle(workspace).marginLeft),
      sessionsTrackLeft: sessionsTrack?.getBoundingClientRect().left,
      sessionsTrackWidth: sessionsTrack?.getBoundingClientRect().width,
      sessions: { left: sessionsRect.left, right: sessionsRect.right, width: sessionsRect.width },
      workspace: { left: workspaceRect.left, right: workspaceRect.right }
    }
  })

  try {
    await waitForInteractive(app, page)
    await page.locator('[data-titlebar-left-slot] button').waitFor()

    const accountIcon = page.locator('[data-sidebar-account] svg')
    const themeIcon = page.locator('button[aria-label="Dark"] svg, button[aria-label="Light"] svg')
    await expect(accountIcon).toHaveAttribute('viewBox', '0 0 256 256')
    await expect(themeIcon).toBeVisible()

    const footerIconAlignment = await page.evaluate(() => {
      const account = document.querySelector('[data-sidebar-account] svg')
      const theme = document.querySelector('button[aria-label="Dark"] svg, button[aria-label="Light"] svg')

      if (!account || !theme) {
        throw new Error('Asimov footer account/theme icons are not mounted')
      }

      const accountRect = account.getBoundingClientRect()
      const themeRect = theme.getBoundingClientRect()

      return {
        accountColor: getComputedStyle(account).color,
        themeColor: getComputedStyle(theme).color,
        accountCenterY: accountRect.top + accountRect.height / 2,
        themeCenterY: themeRect.top + themeRect.height / 2,
        accountSize: { width: accountRect.width, height: accountRect.height },
        themeSize: { width: themeRect.width, height: themeRect.height }
      }
    })

    expect(footerIconAlignment.accountColor).toBe(footerIconAlignment.themeColor)
    expect(footerIconAlignment.accountSize).toEqual(footerIconAlignment.themeSize)
    expect(Math.abs(footerIconAlignment.accountCenterY - footerIconAlignment.themeCenterY)).toBeLessThanOrEqual(1)

    let fixedCenter: number | undefined

    for (const width of [1280, 1024, 900]) {
      await app.evaluate(({ BrowserWindow }, nextWidth) => BrowserWindow.getAllWindows()[0].setSize(nextWidth, 860), width)
      await expect.poll(async () => (await page.evaluate(() => innerWidth))).toBe(width)
      const geometry = await pipeAndGap()
      expect(geometry.cardGapContract).toBe(8)
      expect(geometry.gapWidth).toBe(geometry.cardGapContract)
      expect(geometry.sessionsMarginRight).toBe(geometry.cardGapContract / 2)
      expect(geometry.workspaceMarginLeft).toBe(geometry.cardGapContract / 2)
      expect(Math.abs(geometry.toggleRight - geometry.gapMidpoint), JSON.stringify({ width, ...geometry })).toBeLessThanOrEqual(1)
      expect(geometry.headerTop).toBe(0)
      fixedCenter = geometry.toggleRight
    }

    await page.evaluate(() => { window.location.hash = '/capabilities?tab=skills' })
    await expect(page).toHaveURL(/#\/capabilities\?tab=skills/)
    const routed = await pipeAndGap()
    expect(Math.abs(routed.toggleRight - routed.gapMidpoint)).toBeLessThanOrEqual(1)
    expect(routed.headerTop).toBe(0)

    const firstSeam = page.locator('[data-tree-split="spl-root"] [role="separator"]').first()
    const box = await firstSeam.boundingBox()

    if (!box) {
      throw new Error('The expanded Sessions seam is not rendered')
    }

    const start = { x: box.x + box.width / 2, y: box.y + 180 }
    await firstSeam.evaluate((element, point) => {
      element.dispatchEvent(new PointerEvent('pointerdown', {
        bubbles: true, button: 0, buttons: 1, clientX: point.x, clientY: point.y, pointerId: 1, pointerType: 'mouse'
      }))
    }, start)
    await expect(page.locator('[data-tree-split="spl-root"]')).toHaveAttribute('data-sash-dragging', 'true')
    await page.evaluate(point => {
      window.dispatchEvent(new PointerEvent('pointermove', {
        bubbles: true, button: -1, buttons: 1, clientX: point.x + 32, clientY: point.y, pointerId: 1, pointerType: 'mouse'
      }))
      window.dispatchEvent(new PointerEvent('pointerup', {
        bubbles: true, button: 0, buttons: 0, clientX: point.x + 32, clientY: point.y, pointerId: 1, pointerType: 'mouse'
      }))
    }, start)
    await expect.poll(async () => (await pipeAndGap()).gapMidpoint).toBeGreaterThan((fixedCenter ?? 0) + 10)
    await expect.poll(async () => { const g = await pipeAndGap(); return Math.abs(g.toggleRight - g.gapMidpoint) }).toBeLessThanOrEqual(1)

    const header = page.locator('[data-asimov-global-header]')
    const sidebar = header.getByRole('button', { name: 'Hide sidebar' })
    await sidebar.click()
    await expect(header.getByRole('button', { name: 'Show sidebar' })).toBeVisible()
    await header.getByRole('button', { name: 'Show sidebar' }).click()
    await expect(header.getByRole('button', { name: 'Hide sidebar' })).toBeVisible()
    await expect.poll(async () => { const g = await pipeAndGap(); return Math.abs(g.toggleRight - g.gapMidpoint) }).toBeLessThanOrEqual(1)

    await page.reload()
    await page.locator('[data-asimov-global-header]').waitFor()
    await page.locator('[data-tree-group="grp-sessions"]').waitFor()
    await expect.poll(async () => { const g = await pipeAndGap(); return Math.abs(g.toggleRight - g.gapMidpoint) }).toBeLessThanOrEqual(1)
  } finally {
    await app.close()
    await provider.close()
    sandbox.cleanup()
  }
})

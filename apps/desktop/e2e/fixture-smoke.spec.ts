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
      hermesDesktop?: { profile: { get: () => Promise<{ profile: string }> } }
    }).hermesDesktop

    if (!desktop) {
      throw new Error('Desktop preload bridge is unavailable in the smoke fixture.')
    }

    return desktop.profile.get()
  })

  expect(active.profile).toBe('default')
}

const ASIMOV_FOOTER_HEIGHT = 24

async function readShellGeometry(page: Page) {
  return page.evaluate(() => {
    const rect = (element: Element) => element.getBoundingClientRect().toJSON()
    const header = document.querySelector('[data-asimov-global-header]')!
    const toggle = header.querySelector<HTMLElement>('[data-titlebar-left-slot] button')!
    const status = document.querySelector('[data-slot="statusbar"]')!

    const groups = [...document.querySelectorAll('[data-tree-group]:not([data-pane-host])')]
      .filter(element => !element.parentElement?.closest('[data-tree-group]'))
      .map(element => ({ id: element.getAttribute('data-tree-group'), ...rect(element) }))
      .filter(group => group.width > 40 && group.height > 40)
      .sort((left, right) => left.x - right.x)

    return { header: rect(header), toggle: rect(toggle), status: rect(status), groups }
  })
}

async function expectBorderlessChrome(page: Page) {
  for (const colorScheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme })
    const root = page.locator('html')

    if (colorScheme === 'dark') {
      await expect(root).toHaveClass(/\bdark\b/)
    } else {
      await expect(root).not.toHaveClass(/\bdark\b/)
    }

    const edges = await page.evaluate(() =>
      [
        [document.querySelector('[data-asimov-global-header]')!, 'borderBottomWidth'],
        [document.querySelector('[data-slot="statusbar"]')!, 'borderTopWidth'],
      ].map(([element, edge]) => {
        const node = element as Element
        const style = getComputedStyle(node)

        return {
          border: style[edge as 'borderBottomWidth' | 'borderTopWidth'],
          shadow: style.boxShadow,
          before: getComputedStyle(node, '::before').content,
          after: getComputedStyle(node, '::after').content,
        }
      })
    )

    expect(edges).toEqual(Array(2).fill({ border: '0px', shadow: 'none', before: 'none', after: 'none' }))
  }

  await page.emulateMedia({ colorScheme: null })
}

function expectShellGeometry(geometry: Awaited<ReturnType<typeof readShellGeometry>>) {
  expect(geometry.groups).toHaveLength(3)
  const [left, center, right] = geometry.groups

  expect(Math.abs(center.top - geometry.header.bottom)).toBeLessThanOrEqual(1)
  expect(Math.abs(left.top - center.top)).toBeLessThanOrEqual(2)
  expect(Math.abs(right.top - center.top)).toBeLessThanOrEqual(2)
  expect(Math.abs(geometry.toggle.right - (left.right + center.left) / 2)).toBeLessThanOrEqual(2)
  expect(geometry.status.height).toBeCloseTo(ASIMOV_FOOTER_HEIGHT, 1)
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
    const { page, app } = await fixture.launch()
    await fixture.stage('desktop.ready', async () => {
      await expectReadyDefaultProfile(page)
      await expect(page.locator('[data-slot="connection-switcher"]').getByRole('button', {
        name: /This device · Connected · Inference not ready|本机 · 已连接 · 推理未就绪/
      })).toBeVisible()
    })
    await fixture.stage('desktop.shell-geometry', async () => {
      if (process.platform === 'win32') {
        const width = await app.evaluate(({ BrowserWindow }) => {
          const win = BrowserWindow.getAllWindows()[0]

          win.setContentSize(1440, 900)

          return win.getContentBounds().width
        })

        await expect.poll(() => page.evaluate(() => window.innerWidth)).toBeCloseTo(width, 0)
      } else {
        await page.setViewportSize({ width: 1440, height: 900 })
      }

      const geometry = await readShellGeometry(page)

      await info.attach('shell-geometry', { body: JSON.stringify(geometry), contentType: 'application/json' })
      await info.attach('native-shell', { body: await page.screenshot(), contentType: 'image/png' })
      expectShellGeometry(geometry)
      await expectBorderlessChrome(page)
      const footer = page.locator('[data-slot="statusbar"]')
      const account = footer.locator('[data-sidebar-account] button')

      const glyphs = await footer.evaluate(element => {
        const center = (node: Element) => {
          const { top, height } = node.getBoundingClientRect()

          return top + height / 2
        }

        const avatar = element.querySelector('[data-sidebar-account] button svg')!

        const theme = [...element.querySelectorAll('button svg')].find(svg =>
          !svg.closest('[data-sidebar-account]')
        )!

        const paintedCenter = (svg: SVGSVGElement) => {
          const box = svg.getBBox()

          return new DOMPoint(box.x + box.width / 2, box.y + box.height / 2)
            .matrixTransform(svg.getScreenCTM()!).y
        }

        return {
          footer: center(element),
          avatar: center(avatar),
          theme: center(theme),
          avatarGlyph: paintedCenter(avatar as SVGSVGElement),
          themeGlyph: paintedCenter(theme as SVGSVGElement),
        }
      })

      await expect(account).toBeVisible()
      await info.attach('footer-icon-alignment', { body: JSON.stringify(glyphs), contentType: 'application/json' })
      await info.attach('native-footer', { body: await footer.screenshot(), contentType: 'image/png' })
      expect(Math.abs(glyphs.avatar - glyphs.theme)).toBeLessThanOrEqual(0.5)
    })
    await fixture.stage('desktop.header-utilities', async () => {
      const list = page.getByRole('button', { name: 'Contextual tools' })
      const right = page.locator('[data-asimov-global-header] button').filter({
        has: page.locator('[data-asimov-lane-indicator="right"]')
      })

      if (process.platform === 'win32') {
        const header = page.locator('[data-asimov-global-header]')
        const applications = header.getByRole('button', { name: /^(Applications|应用|應用)$/ })
        const pipe = header.locator(':scope > span.bg-border')
        const [appBounds, pipeBounds, toggleBounds] = await Promise.all([
          applications.boundingBox(), pipe.boundingBox(), right.boundingBox()
        ])
        const captionLeft = await page.evaluate(() => (
          navigator as Navigator & { windowControlsOverlay?: { getTitlebarAreaRect(): DOMRect } }
        ).windowControlsOverlay?.getTitlebarAreaRect().right)

        if (!appBounds || !pipeBounds || !toggleBounds || captionLeft === undefined) {
          throw new Error('Applications, right pipe, right toggle and native captions must be visible')
        }

        const gaps = [pipeBounds.x - appBounds.x - appBounds.width,
          toggleBounds.x - pipeBounds.x - pipeBounds.width,
          captionLeft - toggleBounds.x - toggleBounds.width]

        await info.attach('right-utility-gaps', { body: JSON.stringify(gaps), contentType: 'application/json' })
        expect(gaps.every(gap => Math.abs(gap - 4) <= 1)).toBe(true)
      }

      try {
        for (const colorScheme of ['light', 'dark'] as const) {
          await page.emulateMedia({ colorScheme })
          const clearances = await list.evaluate(button => {
            const glyph = button.querySelector('svg path') as SVGGraphicsElement
            const panel = button.closest('[data-tree-group]')!
            const panelBounds = panel.getBoundingClientRect()
            const panelStyle = getComputedStyle(panel)
            const bounds = glyph.getBBox()
            const painted = new DOMPoint(bounds.x, bounds.y).matrixTransform(glyph.getScreenCTM()!)

            return {
              left: painted.x - panelBounds.left - parseFloat(panelStyle.borderLeftWidth),
              top: painted.y - panelBounds.top - parseFloat(panelStyle.borderTopWidth),
              viewBox: glyph.ownerSVGElement?.getAttribute('viewBox')
            }
          })

          expect(clearances.viewBox).toBe('0 0 256 256')
          expect(Math.abs(clearances.left - clearances.top)).toBeLessThanOrEqual(1)
          await right.hover()
          const hover = await right.evaluate(button => {
            const style = getComputedStyle(button)

            return { radius: style.borderRadius, background: style.backgroundColor }
          })

          expect(hover.radius).toBe('4px')
          expect(hover.background).not.toBe('rgba(0, 0, 0, 0)')
          await list.focus()
          await list.press('Enter')
          await expect(page.getByRole('menu')).toBeVisible()
          await page.keyboard.press('Escape')
          await expect(list).toBeFocused()
          await expect(list).toHaveAttribute('aria-expanded', 'false')
        }
      } finally {
        await page.emulateMedia({ colorScheme: null })
      }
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
        const motion = await target.evaluate(async button => {
          const lane = button.querySelector('[data-asimov-lane-indicator]')?.getAttribute('data-asimov-lane-indicator')
          const group = document.querySelector(lane === 'left' ? '[data-tree-group="grp-sessions"]' : '[data-tree-group="grp-files"]')
          const track = group?.closest('[data-asimov-side-track]')
          const center = document.querySelector('[data-tree-group="grp-main"]')

          if (!track || !center) { throw new Error('Side and center tracks are required') }

          const settled = () => Promise.all(track.getAnimations().map(animation => animation.finished))
          const transitionState = () => {
            const style = getComputedStyle(track)

            return {
              basis: style.flexBasis, grow: style.flexGrow, shrink: style.flexShrink,
              min: style.minWidth, max: style.maxWidth, visibility: style.visibility,
              transitions: track.getAnimations().map(animation => ({
                time: animation.currentTime,
                duration: animation.effect?.getComputedTiming().duration,
                keyframes: (animation.effect as KeyframeEffect | null)?.getKeyframes()
              }))
            }
          }
          const toggle = async (onRetarget?: () => void) => {
            const frames: { side: number; center: number }[] = []
            const trigger = button as HTMLButtonElement

            const observer = onRetarget ? new MutationObserver(() => {
              observer?.disconnect()
              onRetarget()
            }) : undefined

            observer?.observe(track, { attributes: true, attributeFilter: ['style'] })
            trigger.click()
            const start = performance.now()

            do {
              await new Promise(requestAnimationFrame)
              frames.push({ side: track.getBoundingClientRect().width, center: center.getBoundingClientRect().width })
            } while (performance.now() - start < 260)

            observer?.disconnect()
            await settled()
            await new Promise(requestAnimationFrame)
            frames.push({ side: track.getBoundingClientRect().width, center: center.getBoundingClientRect().width })

            return frames
          }

          await settled()
          const open = await toggle()
          const close = await toggle()
          const reopen = await toggle()

          const trigger = button as HTMLButtonElement

          trigger.click()
          const deadline = performance.now() + 200
          const fullWidth = reopen.at(-1)!.side
          let reversedAt = fullWidth

          do {
            await new Promise(requestAnimationFrame)
            reversedAt = track.getBoundingClientRect().width
          } while (performance.now() < deadline && reversedAt > fullWidth * 0.65)

          const beforeReversal = transitionState()
          let afterReversal: ReturnType<typeof transitionState> | undefined
          const reversed = await toggle(() => { afterReversal = transitionState() })

          return { open, close, reopen, reversedAt, reversed, beforeReversal, afterReversal }
        })

        await expect(target).toHaveAttribute('aria-pressed', 'true')
        const opened = motion.open.at(-1)!
        const closed = motion.close.at(-1)!

        for (const frames of [motion.open, motion.close, motion.reopen]) {
          expect(frames.some(frame => frame.side > 1 && frame.side < opened.side - 1 &&
            frame.center > opened.center + 1 && frame.center < closed.center - 1)).toBe(true)
        }

        expect(closed.side).toBe(0)
        expect(motion.reopen.at(-1)!.side).toBeCloseTo(opened.side, 1)
        await info.attach('panel-motion', { body: JSON.stringify(motion), contentType: 'application/json' })
        expect(motion.reversedAt).toBeGreaterThan(1)
        expect(motion.reversedAt).toBeLessThan(opened.side - 1)
        // Native frame delivery can resume late in a shortened CSS reversal.
        // The browser-created transition must still start at the sampled width.
        const reversal = motion.afterReversal?.transitions.find(transition =>
          transition.keyframes?.some(keyframe => 'minWidth' in keyframe)
        )

        expect(reversal).toBeDefined()
        expect(Number(reversal?.duration)).toBeGreaterThan(0)
        expect(Math.abs(parseFloat(String(reversal?.keyframes?.[0]?.minWidth)) - motion.reversedAt))
          .toBeLessThanOrEqual(1)
        expect(parseFloat(String(reversal?.keyframes?.at(-1)?.minWidth))).toBeCloseTo(opened.side, 1)
        expect(motion.reversed.at(-1)!.side).toBeCloseTo(opened.side, 1)
      }
    })

    await fixture.stage('desktop.reduced-motion', async () => {
      await page.emulateMedia({ reducedMotion: 'reduce' })

      try {
        for (const lane of ['left', 'right']) {
          const trigger = page.locator('[data-asimov-global-header] button').filter({
            has: page.locator(`[data-asimov-lane-indicator="${lane}"]`)
          })
          const selector = lane === 'left' ? '[data-tree-group="grp-sessions"]' : '[data-tree-group="grp-files"]'
          const track = page.locator('[data-asimov-side-track]').filter({ has: page.locator(selector) })
          const width = await track.evaluate(node => node.getBoundingClientRect().width)

          for (const expected of [0, width]) {
            await trigger.press('Enter')
            const state = await track.evaluate(async node => {
              await new Promise(requestAnimationFrame)

              return { width: node.getBoundingClientRect().width, animations: node.getAnimations().length }
            })

            expect(state.animations).toBe(0)
            expect(state.width).toBeCloseTo(expected, 1)
          }
        }
      } finally {
        await page.emulateMedia({ reducedMotion: null })
      }
    })

    await fixture.stage('desktop.keyboard-menu-and-draft', async () => {
      const header = page.locator('[data-asimov-global-header]')
      const nav = header.getByRole('navigation')
      const chat = nav.getByRole('button', { name: /^(Chat|对话|對話)$/ })
      const job = nav.getByRole('button', { name: /^(Operations|运营)$/ })

      await chat.focus()
      await page.keyboard.press('Tab')
      await expect(job).toBeFocused()
      await page.keyboard.press('Enter')

      const firstItem = page.getByRole('menu').getByRole('menuitem').first()

      await expect(firstItem).toBeFocused()
      await page.keyboard.press('ArrowDown')
      await expect(page.getByRole('menu').getByRole('menuitem').nth(1)).toBeFocused()
      await page.keyboard.press('Escape')
      await expect(job).toBeFocused()
      await expect(page.getByRole('menu')).toHaveCount(0)

      const draft = 'Unsent keyboard acceptance draft'
      const composer = page.getByRole('textbox', { name: /^(Message|消息|訊息)$/ })
      const left = header.getByRole('button').filter({ has: page.locator('[data-asimov-lane-indicator="left"]') })

      await composer.fill(draft)
      await expect(composer).toHaveText(draft)
      await left.press('Enter')
      await expect(left).toHaveAttribute('aria-pressed', 'false')
      await left.press('Enter')
      await expect(left).toHaveAttribute('aria-pressed', 'true')
      await expect(composer).toHaveText(draft)

      await job.press('Enter')
      await page.getByRole('menuitem', { name: /^(Schedules|排程)$/ }).press('Enter')
      await expect(page).toHaveURL(/\/operations\?destination=schedules(?:[&#]|$)/)
      await expect(job).toHaveAttribute('aria-current', 'page')

      const capabilities = nav.getByRole('button', { name: /^(Capabilities|能力)$/ })

      await capabilities.press('Enter')
      await page.getByRole('menuitem', { name: /^(Skills|技能)$/ }).press('Enter')
      await expect(page).toHaveURL(/\/capabilities\?tab=skills(?:[&#]|$)/)
      await expect(capabilities).toHaveAttribute('aria-current', 'page')

      await chat.press('Enter')
      await expect(chat).toHaveAttribute('aria-current', 'page')
      await expect(composer).toHaveText(draft)
      await composer.fill('')
    })

    if (process.platform === 'win32') {
      await fixture.stage('desktop.native-resize', async () => {
        const restored = await app.evaluate(({ BrowserWindow }) => {
          const win = BrowserWindow.getAllWindows()[0]

          win.setContentSize(1160, 760)

          return win.getContentBounds().width
        })

        await expect.poll(() => page.evaluate(() => window.innerWidth)).toBe(restored)
        const resized = await readShellGeometry(page)

        expectShellGeometry(resized)

        const sash = await page.locator('[data-sash-overlap="trailing"]').evaluateAll((elements, seam) =>
          elements.map(element => element.getBoundingClientRect())
            .filter(rect => rect.height > rect.width)
            .sort((first, second) => Math.abs(first.x - seam) - Math.abs(second.x - seam))
            .map(rect => ({ x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 }))[0],
          resized.groups[1].left
        )

        expect(sash).toBeDefined()
        await page.mouse.move(sash.x, sash.y)
        await page.mouse.down()
        await page.mouse.move(sash.x + 36, sash.y, { steps: 4 })
        await page.mouse.up()
        await expect.poll(async () => (await readShellGeometry(page)).groups[0].width)
          .toBeGreaterThan(resized.groups[0].width + 16)
        expectShellGeometry(await readShellGeometry(page))

        await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].maximize())
        await expect.poll(() => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].isMaximized())).toBe(true)
        await expect.poll(() => page.evaluate(() => window.innerWidth)).not.toBe(restored)
        expectShellGeometry(await readShellGeometry(page))

        await expectBorderlessChrome(page)
        await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].unmaximize())
        await expect.poll(() => page.evaluate(() => window.innerWidth)).toBe(restored)
        expectShellGeometry(await readShellGeometry(page))

        const deviceScale = await page.evaluate(() => window.devicePixelRatio)

        await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].webContents.setZoomFactor(1.25))
        await expect.poll(() => page.evaluate(() => window.devicePixelRatio)).toBeCloseTo(deviceScale * 1.25, 2)
        expectShellGeometry(await readShellGeometry(page))
        await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].webContents.setZoomFactor(1))
        await expect.poll(() => page.evaluate(() => window.innerWidth)).toBe(restored)
      })
    }

    if (process.platform === 'win32') {
      await fixture.stage('desktop.native-monitor-scale', async () => {
        const layout = await app.evaluate(({ BrowserWindow, screen }) => {
          const win = BrowserWindow.getAllWindows()[0]
          const bounds = win.getBounds()
          const source = screen.getDisplayMatching(bounds)
          const displays = screen.getAllDisplays()

          const target = displays.find(display => display.scaleFactor !== source.scaleFactor)
            ?? displays.find(display => display.id !== source.id)

          return { bounds, source, target }
        })

        await info.attach('native-monitor-scale', { body: JSON.stringify(layout), contentType: 'application/json' })
        const target = layout.target

        if (!target) {return}

        try {
          await app.evaluate(({ BrowserWindow }, area) => {
            BrowserWindow.getAllWindows()[0].setBounds({
              x: area.x + 10,
              y: area.y + 10,
              width: Math.min(1100, area.width - 20),
              height: Math.min(760, area.height - 20),
            })
          }, target.workArea)
          await expect.poll(() => app.evaluate(({ BrowserWindow, screen }) =>
            screen.getDisplayMatching(BrowserWindow.getAllWindows()[0].getBounds()).id
          )).toBe(target.id)
          await expect.poll(() => page.evaluate(() => window.devicePixelRatio)).toBeCloseTo(target.scaleFactor, 2)
          const shell = await readShellGeometry(page)

          expect(shell.groups.length).toBeGreaterThan(0)

          for (const lane of shell.groups) {
            expect(Math.abs(lane.top - shell.header.bottom)).toBeLessThanOrEqual(2)
          }

          expect(shell.status.height).toBeCloseTo(ASIMOV_FOOTER_HEIGHT, 1)
          await expectBorderlessChrome(page)
        } finally {
          await app.evaluate(({ BrowserWindow }, bounds) => {
            BrowserWindow.getAllWindows()[0].setBounds(bounds)
          }, layout.bounds)
        }

        await expect.poll(() => page.evaluate(() => window.devicePixelRatio)).toBeCloseTo(layout.source.scaleFactor, 2)
        expectShellGeometry(await readShellGeometry(page))
      })
    }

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

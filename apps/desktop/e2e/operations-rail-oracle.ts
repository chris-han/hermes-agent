import type { Page } from '@playwright/test'

import { expect } from './test'

export async function expectOperationsRailSelection(page: Page, displayName: string) {
  const rail = page.getByRole('tablist', { name: 'Operations', exact: true })
  const tabs = rail.getByRole('tab')
  const marker = rail.locator('[data-slot="tab-indicator"]')
  const selected = rail.getByRole('tab', { name: displayName, exact: true, selected: true })

  await expect(tabs).toHaveCount(3)
  await expect(selected).toBeVisible()
  await expect(marker).toHaveCount(1)
  await expect(marker).toHaveCSS('background-color', 'rgb(232, 201, 45)')
  await expect.poll(async () => {
    const [cells, active, line] = await Promise.all([
      tabs.evaluateAll(buttons => buttons.map(item => item.getBoundingClientRect().width)),
      selected.boundingBox(), marker.boundingBox(),
    ])

    if (!active || !line) {return Infinity}

    return Math.max(Math.max(...cells) - Math.min(...cells),
      Math.abs(active.x - line.x), Math.abs(active.width - line.width))
  }).toBeLessThanOrEqual(1)

  return rail
}

export function expectTaskRailSearch(page: Page) {
  return expectSharedOperationsSearch(page, 'Search tasks')
}

export async function expectSharedOperationsSearch(page: Page, label: string) {
  const search = page.getByRole('searchbox', { name: label, exact: true })
  const field = page.locator('[data-slot="asimov-rail-search"]').filter({ has: search })

  await expect(search).toHaveCount(1)
  await expect(search).toBeVisible()
  await expect(field).toHaveCSS('border-left-width', '1px')

  const clearance = await search.evaluate(input => {
    const field = input.closest('[data-slot="asimov-rail-search"]')
    const icon = field?.querySelector('svg')?.getBoundingClientRect()

    return icon ? input.getBoundingClientRect().left + Number.parseFloat(getComputedStyle(input).paddingInlineStart) - icon.right : -1
  })

  expect(clearance).toBeGreaterThanOrEqual(4)
}

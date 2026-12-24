import { describe, expect, it } from 'vitest'

import { requiresAsimovDockOverlay } from './layout-constants'

describe('shared Asimov dock fit', () => {
  it('keeps the single-rail layout at its existing floor, but both visible rails cannot starve the canvas', () => {
    expect(requiresAsimovDockOverlay(660, 237, 272)).toBe(true)
    expect(requiresAsimovDockOverlay(660, 237, 0)).toBe(false)
    expect(requiresAsimovDockOverlay(660, 0, 272)).toBe(false)
    expect(requiresAsimovDockOverlay(1100, 237, 272)).toBe(false)
  })
  it('reacts to actual requested width, not a hard coded breakpoint or inferred role', () => {
    expect(requiresAsimovDockOverlay(900, 237, 272)).toBe(true)
    expect(requiresAsimovDockOverlay(900, 237, 180)).toBe(false)
    expect(requiresAsimovDockOverlay(1100, 360, 340)).toBe(true)
    expect(requiresAsimovDockOverlay(1100, 360, 0)).toBe(false)
    expect(requiresAsimovDockOverlay(0, 237, 272)).toBe(false)
  })
})

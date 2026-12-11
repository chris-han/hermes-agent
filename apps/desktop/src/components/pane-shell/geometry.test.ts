// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { windowControlsRect } from './geometry'

describe('native window controls geometry', () => {
  afterEach(() => {
    delete (window as Window & { hermesDesktop?: unknown }).hermesDesktop
  })

  it('uses the measured Window Controls Overlay height instead of a fixed band', () => {
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: {} })

    expect(windowControlsRect({ nativeOverlayWidth: 72, nativeOverlayHeight: 24 }, 1000)).toEqual({
      height: 24,
      width: 72,
      x: 928,
      y: 0
    })
  })

  it('keeps the 36px baseline when overlay geometry is unavailable', () => {
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: {} })

    expect(windowControlsRect({ nativeOverlayWidth: 72 }, 1000)).toEqual({
      height: 36,
      width: 72,
      x: 928,
      y: 0
    })
  })
})

import { afterEach, expect, test, vi } from 'vitest'

afterEach(() => {
  vi.unstubAllEnvs()
})

test.each(['', 'light', 'bundled', 'store'])(
  'keeps the Semantier UI across Hermes package variant %s',
  async variant => {
    vi.resetModules()
    vi.stubEnv('HERMES_DESKTOP_VARIANT', variant)

    const { SEMANTIER_UI } = await import('./desktop-experience')

    expect(SEMANTIER_UI).toBe(true)
  }
)

// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { generationQualifiedModuleUrl, installModuleIntegrity } from './import-map-integrity'

afterEach(() => {
  document.head.querySelectorAll('script[type="importmap"]').forEach(script => script.remove())
  window.history.replaceState({}, '', '/')
})

describe('published plugin import-map integrity', () => {
  it('adds the exact SHA-256 integrity for a same-origin module URL', () => {
    const href = installModuleIntegrity('/system/plugins/tender/ui-module/a', 'ab'.repeat(32))
    const maps = [...document.head.querySelectorAll<HTMLScriptElement>('script[type="importmap"]')]

    expect(href).toBe(`${window.location.origin}/system/plugins/tender/ui-module/a`)
    expect(maps).toHaveLength(1)
    expect(JSON.parse(maps[0].textContent || '{}')).toEqual({
      integrity: { [href]: `sha256-${btoa(String.fromCharCode(...new Array(32).fill(0xab)))}` }
    })
  })

  it('rejects cross-origin URLs and malformed digests before installing a map', () => {
    expect(() => installModuleIntegrity('https://attacker.invalid/plugin.js', 'ab'.repeat(32))).toThrow(/current HTTP origin/)
    expect(() => installModuleIntegrity('/plugin.js', 'not-a-digest')).toThrow(/SHA-256/)
    expect(document.head.querySelector('script[type="importmap"]')).toBeNull()
  })

  it('does not let a URL be rebound to another release digest', () => {
    const url = '/system/plugins/tender/ui-module/abc'
    installModuleIntegrity(url, 'ab'.repeat(32))

    expect(() => installModuleIntegrity(url, 'cd'.repeat(32))).toThrow(/different digest/)
    expect(document.head.querySelectorAll('script[type="importmap"]')).toHaveLength(1)
  })

  it('qualifies the URL by an opaque generation to bypass a prior document-module result', () => {
    const base = '/system/plugins/tender/ui-module/abc'

    expect(generationQualifiedModuleUrl(base, 'generation_one')).toBe(
      `${window.location.origin}/system/plugins/tender/ui-module/abc?load_generation=generation_one`
    )
    expect(generationQualifiedModuleUrl(base, 'generation_two')).not.toBe(
      generationQualifiedModuleUrl(base, 'generation_one')
    )
    expect(() => generationQualifiedModuleUrl(base, 'user@example.com')).toThrow(/opaque URL-safe token/)
  })
})

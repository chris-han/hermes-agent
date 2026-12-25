import { describe, expect, it } from 'vitest'

import { canOpenPreviewPopup } from './preview-popup-policy'

const request = {
  url: 'https://identity.example/authorize',
  openerOrigin: 'https://app.example',
  referrer: 'https://app.example/form',
  inputAt: 1000,
  now: 1200
}

describe('preview popup policy', () => {
  it('allows web navigation and an initially blank OAuth window after input', () => {
    expect(canOpenPreviewPopup(request)).toBe(true)
    expect(canOpenPreviewPopup({ ...request, url: 'about:blank' })).toBe(true)
  })

  it('rejects missing or expired input and cross-origin frame requests', () => {
    expect(canOpenPreviewPopup({ ...request, inputAt: null })).toBe(false)
    expect(canOpenPreviewPopup({ ...request, now: 7000 })).toBe(false)
    expect(canOpenPreviewPopup({ ...request, referrer: 'https://frame.example/' })).toBe(false)
    expect(canOpenPreviewPopup({ ...request, openerOrigin: 'null' })).toBe(false)
  })

  it('rejects privileged schemes and restricts workspace popups to their origin', () => {
    for (const url of ['file:///secret', 'javascript:alert(1)', 'data:text/html,x', 'custom://x', 'https://user:pass@identity.example']) {
      expect(canOpenPreviewPopup({ ...request, url })).toBe(false)
    }

    expect(canOpenPreviewPopup({ ...request, workspaceOrigin: 'https://app.example' })).toBe(false)
    expect(canOpenPreviewPopup({ ...request, url: 'https://app.example/next', workspaceOrigin: 'https://app.example' })).toBe(true)
  })
})

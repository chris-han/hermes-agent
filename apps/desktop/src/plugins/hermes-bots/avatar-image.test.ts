import { describe, expect, it, vi } from 'vitest'

const { request } = vi.hoisted(() => ({ request: vi.fn() }))

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')

  return { atom, host: { request } }
})

vi.mock('./shared', () => ({ getPluginCtx: () => null, ID: 'hermes-bots' }))

import { generateAvatarImage, IMAGE_GENERATE_TIMEOUT_MS, rasterizeSvgAvatar, sanitizeAvatarSvg } from './avatar-image'

describe('generateAvatarImage (#86161)', () => {
  it('opts the image.generate RPC out of the socket generic 30 s deadline', async () => {
    request.mockResolvedValue({ success: true, image_data: 'data:image/png;base64,AA==' })

    await expect(generateAvatarImage('scout', 'Scout')).resolves.toBe('data:image/png;base64,AA==')

    const [method, , timeoutMs] = request.mock.calls[0] as [string, unknown, number]
    expect(method).toBe('image.generate')
    expect(timeoutMs).toBe(IMAGE_GENERATE_TIMEOUT_MS)
    expect(timeoutMs).toBeGreaterThan(30_000)
  })
})

describe('SVG avatar intake', () => {
  const wrap = (body: string) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 20">${body}</svg>`

  it('accepts local vector shapes and a same-document gradient, preserving a square raster viewport', () => {
    const result = sanitizeAvatarSvg(wrap('<defs><linearGradient id="paint"><stop offset="0" stop-color="#fc8"/></linearGradient></defs><rect width="40" height="20" fill="url(#paint)"/>'))
    expect(result).toContain('viewBox="0 0 40 20"')
    expect(result).toContain('width="256"')
    expect(result).toContain('height="256"')
    expect(result).toContain('url(#paint)')
  })

  it('creates a viewBox for plain numeric dimensions', () => {
    const result = sanitizeAvatarSvg('<svg xmlns="http://www.w3.org/2000/svg" width="60" height="30"><circle cx="15" cy="15" r="12"/></svg>')
    expect(result).toContain('viewBox="0 0 60 30"')
  })

  it.each([
    '<script>alert(1)</script>',
    '<rect onload="alert(1)" width="20" height="20"/>',
    '<foreignObject><iframe src="https://example.invalid"/></foreignObject>',
    '<image href="https://example.invalid/pixel.png" width="20" height="20"/>',
    '<image href="data:image/png;base64,AA==" width="20" height="20"/>',
    '<use href="https://example.invalid/vector.svg#x"/>',
    '<rect fill="url(https://example.invalid/pixel.svg#x)"/>',
    '<rect fill="url(data:image/svg+xml;base64,AA==)"/>',
    '<rect style="fill:url(https://example.invalid/pixel.svg)"/>',
    '<rect fill="u\\72l(https://example.invalid/pixel.svg)"/>'
  ])('rejects unsupported or externally referenced content before image decoding: %s', body => {
    expect(sanitizeAvatarSvg(wrap(body))).toBeNull()
  })

  it('does not return raw SVG when native image decoding fails', async () => {
    class FailedImage {
      onerror?: () => void
      set src(_value: string) {this.onerror?.()}
    }
    vi.stubGlobal('Image', FailedImage)

    try {
      await expect(rasterizeSvgAvatar(wrap('<circle cx="10" cy="10" r="8"/>'))).resolves.toBeNull()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('rejects a non-SVG document and a missing geometry', () => {
    expect(sanitizeAvatarSvg('<div>not an avatar</div>')).toBeNull()
    expect(sanitizeAvatarSvg('<svg xmlns="http://www.w3.org/2000/svg"/>')).toBeNull()
  })
})

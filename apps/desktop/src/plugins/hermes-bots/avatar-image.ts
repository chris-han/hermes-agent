/**
 * Image avatars: the device-upload path and the gateway's `image.generate`
 * backend (probe + generation). Kept apart from `avatar.tsx` so the roster's
 * render path doesn't drag the picker's network surface along with it.
 */

import { atom, host } from '@hermes/plugin-sdk'
import DOMPurify from 'dompurify'

import { getPluginCtx } from './shared'

// ── image avatars: upload from device + generate via image.generate ─────────

/** Interactive bound for one avatar render — room for provider variance
 *  without letting the dialog wait for minutes. */
export const IMAGE_GENERATE_TIMEOUT_MS = 90_000

/** Downscale to a small square so plugin storage stays light. */
export function normalizeAvatarImage(dataUrl: string, edge = 256): Promise<string> {
  return new Promise(resolve => {
    const img = new Image()

    img.onload = () => {
      try {
        const canvas = document.createElement('canvas')
        canvas.width = edge
        canvas.height = edge
        const ctx2d = canvas.getContext('2d')!
        const side = Math.min(img.width, img.height)
        ctx2d.drawImage(img, (img.width - side) / 2, (img.height - side) / 2, side, side, 0, 0, edge, edge)
        resolve(canvas.toDataURL('image/png'))
      } catch {
        resolve(dataUrl)
      }
    }

    img.onerror = () => resolve(dataUrl)
    img.src = dataUrl
  })
}

// Uploaded vector avatars are deliberately a bounded, standalone drawing:
// reuse the existing sanitizer and image canvas, never mount uploaded markup
// in the document, and never pass raw vectors to the profile asset owner.
const AVATAR_SVG_TAGS = [
  'body', // DOMPurify's inert HTML wrapper; only the SVG root is serialized.
  'svg', 'g', 'path', 'rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon',
  'defs', 'linearGradient', 'radialGradient', 'stop', 'clipPath', 'mask', 'title', 'desc'
]

const AVATAR_SVG_ATTRS = [
  'xmlns', 'viewBox', 'width', 'height', 'preserveAspectRatio', 'id', 'transform',
  'x', 'y', 'x1', 'x2', 'y1', 'y2', 'cx', 'cy', 'r', 'rx', 'ry', 'fx', 'fy', 'fr',
  'd', 'points', 'fill', 'fill-rule', 'fill-opacity', 'stroke', 'stroke-width',
  'stroke-opacity', 'stroke-linecap', 'stroke-linejoin', 'stroke-dasharray',
  'stroke-dashoffset', 'stroke-miterlimit', 'opacity', 'stop-color', 'stop-opacity',
  'offset', 'gradientUnits', 'gradientTransform', 'spreadMethod', 'clip-path',
  'clip-rule', 'clipPathUnits', 'mask', 'maskUnits', 'maskContentUnits'
]

const SAFE_PAINT = /^(?:[a-z]+|#[0-9a-f]{3,8}|(?:rgb|rgba|hsl|hsla)\([\d.% ,+-]+\))$/i
const LOCAL_REFERENCE = /^url\(#[A-Za-z_][A-Za-z0-9_.-]*\)$/
const SVG_NS = 'http://www.w3.org/2000/svg'

export function sanitizeAvatarSvg(source: string, edge = 256): null | string {
  const fragment = DOMPurify.sanitize(source, {
    ALLOWED_TAGS: AVATAR_SVG_TAGS,
    ALLOWED_ATTR: AVATAR_SVG_ATTRS,
    ALLOW_ARIA_ATTR: false,
    ALLOW_DATA_ATTR: false,
    RETURN_DOM_FRAGMENT: true
  })

  const root = fragment.firstElementChild

  if (DOMPurify.removed.length || fragment.childElementCount !== 1 ||
      root?.localName !== 'svg' || root.namespaceURI !== SVG_NS) {
    return null
  }

  // URI-bearing presentation attributes are CSS, not DOMPurify's href policy.
  // Permit simple paint and same-document fragments only, no URL escapes,
  // remote resources, embedded data, or stylesheet/script execution.
  for (const node of [root, ...root.querySelectorAll('*')]) {
    for (const name of ['fill', 'stroke', 'stop-color', 'clip-path', 'mask']) {
      const value = node.getAttribute(name)?.trim()

      if (value === undefined) {continue}
      const paint = name === 'fill' || name === 'stroke' || name === 'stop-color'

      if (!(value === 'none' || (paint && SAFE_PAINT.test(value)) || LOCAL_REFERENCE.test(value))) {
        return null
      }
    }
  }

  let viewBox = root.getAttribute('viewBox')

  if (!viewBox) {
    const width = root.getAttribute('width') ?? ''
    const height = root.getAttribute('height') ?? ''

    if (![width, height].every(value => /^\d+(?:\.\d+)?(?:px)?$/.test(value))) {
      return null
    }

    viewBox = '0 0 ' + parseFloat(width) + ' ' + parseFloat(height)
  }

  const geometry = viewBox.trim().split(/[\s,]+/).map(Number)

  if (geometry.length !== 4 || !geometry.every(Number.isFinite) || geometry[2] <= 0 || geometry[3] <= 0) {
    return null
  }

  root.setAttribute('viewBox', geometry.join(' '))
  root.setAttribute('xmlns', SVG_NS)
  root.setAttribute('width', String(edge))
  root.setAttribute('height', String(edge))
  root.setAttribute('preserveAspectRatio', 'xMidYMid meet')

  return new XMLSerializer().serializeToString(root)
}

export async function rasterizeSvgAvatar(source: string): Promise<null | string> {
  const markup = sanitizeAvatarSvg(source)

  if (!markup) {return null}
  const png = await normalizeAvatarImage('data:image/svg+xml;charset=utf-8,' + encodeURIComponent(markup))

  // normalizeAvatarImage's ordinary raster fallback is intentionally not
  // allowed to store or return an SVG data URL.
  return png.startsWith('data:image/png;base64,') ? png : null
}

export function pickImageFromDevice(): Promise<null | string> {
  return new Promise(resolve => {
    const input = document.createElement('input')
    input.type = 'file'
    input.accept = 'image/png,image/jpeg,image/webp,image/gif,image/svg+xml,.svg'

    input.onchange = () => {
      const file = input.files?.[0]

      if (!file) {
        return resolve(null)
      }

      if (file.size > 15_000_000) {
        host.notify({
          kind: 'error',
          message: getPluginCtx()?.i18n?.t('avatar.imageTooLarge') ?? 'Image too large (max 15MB).'
        })

        return resolve(null)
      }

      const reader = new FileReader()
      const svg = file.type === 'image/svg+xml' || /\.svg$/i.test(file.name)

      reader.onload = async () => {
        if (typeof reader.result !== 'string') {return resolve(null)}

        if (!svg) {return resolve(reader.result)}
        const png = await rasterizeSvgAvatar(reader.result).catch(() => null)

        if (!png) {
          host.notify({
            kind: 'error',
            message: getPluginCtx()?.i18n?.t('avatar.svgInvalid') ?? 'SVG avatar must be a self-contained static vector drawing.'
          })
        }

        resolve(png)
      }

      reader.onerror = () => resolve(null)

      if (svg) {reader.readAsText(file)}
      else {reader.readAsDataURL(file)}
    }

    input.click()
  })
}

/** Cached probe: does the gateway have an image backend? A `false` answer
 *  is re-checked on every dialog open — the gateway may have been restarted
 *  (picking up image.generate) or a backend enabled since the last probe.
 *  Only `true` is sticky. */
export const $imagenAvailable = atom<boolean | null>(null)
let imagenProbeInflight: Promise<void> | null = null

export function probeImagen() {
  if (imagenProbeInflight) {
    return imagenProbeInflight
  }

  imagenProbeInflight = host
    .request<{ available?: boolean }>('image.generate', {
      probe: true
    })
    .then(res => $imagenAvailable.set(Boolean(res?.available)))
    .catch(() => $imagenAvailable.set(false))
    .finally(() => {
      imagenProbeInflight = null
    })

  return imagenProbeInflight
}

/** `image.generate`'s reply. `image_data` is a data URL (works over remote
 *  gateways); `image` is the raw backend URL fallback. */
export interface GeneratedImage {
  error?: string
  image?: string
  image_data?: string
  success?: boolean
}

export async function generateAvatarImage(
  bot: string,
  title?: string,
  description?: string
): Promise<string | undefined> {
  const who = [title || bot, description].filter(Boolean).join(' — ')

  // Remote image backends routinely take 40–60 s; the socket's generic 30 s
  // deadline discarded renders the backend then completed (#86161).
  const res = await host.request<GeneratedImage>(
    'image.generate',
    {
      prompt:
        `Cute minimal robot avatar for an AI agent named "${who}". ` +
        'Friendly simple mascot face, bold flat vector style, solid color background, centered, no text.',
      aspect_ratio: 'square'
    },
    IMAGE_GENERATE_TIMEOUT_MS
  )

  if (!res?.success) {
    throw new Error(res?.error || 'generation failed')
  }

  // image_data (data URL) works over local AND remote gateways; the raw
  // backend URL is the fallback when the gateway couldn't inline it.
  return res.image_data || res.image
}

/** The roster backfill draws the live SVG at 160x160. Pets are 96x104
 *  and uploads are 256. Use that to tell a still face-copy from a real picture. */
export function isBackfilledFacePng(dataUrl: null | string | undefined) {
  if (!dataUrl || typeof dataUrl !== 'string' || !dataUrl.startsWith('data:image/png;base64,')) {
    return false
  }

  try {
    const bin = atob(dataUrl.slice('data:image/png;base64,'.length).slice(0, 48))

    if (bin.length < 24) {
      return false
    }

    const w = (bin.charCodeAt(16) << 24) | (bin.charCodeAt(17) << 16) | (bin.charCodeAt(18) << 8) | bin.charCodeAt(19)
    const h = (bin.charCodeAt(20) << 24) | (bin.charCodeAt(21) << 16) | (bin.charCodeAt(22) << 8) | bin.charCodeAt(23)

    return w === 160 && h === 160
  } catch {
    return false
  }
}

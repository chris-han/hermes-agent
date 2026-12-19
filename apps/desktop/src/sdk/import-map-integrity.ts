const installedIntegrity = new Map<string, string>()

/** Give a browser document's module cache a new exact URL after every host
 *  identity generation. The opaque nonce is not an identity or authority claim. */
export function generationQualifiedModuleUrl(moduleUrl: string, generation: string): string {
  if (!/^[a-zA-Z0-9_-]{8,128}$/.test(generation)) {
    throw new Error('Plugin module generation must be an opaque URL-safe token')
  }

  const url = new URL(moduleUrl, window.location.href)

  if (url.origin !== window.location.origin || !['http:', 'https:'].includes(url.protocol)) {
    throw new Error('Published plugin modules must use the current HTTP origin')
  }

  url.searchParams.set('load_generation', generation)

  return url.href
}

function sriSha256(digestHex: string): string {
  if (!/^[a-f0-9]{64}$/i.test(digestHex)) {
    throw new Error('Published plugin digest must be a SHA-256 hex string')
  }

  let bytes = ''

  for (let offset = 0; offset < digestHex.length; offset += 2) {
    bytes += String.fromCharCode(Number.parseInt(digestHex.slice(offset, offset + 2), 16))
  }

  return `sha256-${btoa(bytes)}`
}

/** Add the release-pinned integrity for a same-origin module before importing it.
 *  Chromium merges later import maps' integrity entries into the document map. */
export function installModuleIntegrity(moduleUrl: string, digestHex: string): string {
  const url = new URL(moduleUrl, window.location.href)

  if (url.origin !== window.location.origin || !['http:', 'https:'].includes(url.protocol)) {
    throw new Error('Published plugin modules must use the current HTTP origin')
  }

  const href = url.href
  const integrity = sriSha256(digestHex)
  const prior = installedIntegrity.get(href)

  if (prior && prior !== integrity) {
    throw new Error('Published plugin URL was already pinned to a different digest')
  }

  if (prior) {
    return href
  }

  const script = document.createElement('script')
  script.type = 'importmap'
  script.textContent = JSON.stringify({ integrity: { [href]: integrity } })
  document.head.append(script)
  installedIntegrity.set(href, integrity)

  return href
}

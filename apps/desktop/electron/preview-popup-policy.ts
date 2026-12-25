/** Popup navigation is limited to web pages and a recent native input. */
export function canOpenPreviewPopup(request: {
  url: string
  openerOrigin: string
  referrer: string
  inputAt: number | null
  now: number
  workspaceOrigin?: string
}): boolean {
  const { url, openerOrigin, referrer, inputAt, now, workspaceOrigin } = request

  if (inputAt === null || now < inputAt || now - inputAt > 5000 || !openerOrigin || openerOrigin === 'null') {
    return false
  }

  try {
    if (referrer && new URL(referrer).origin !== openerOrigin) {return false}

    if (url === 'about:blank') {return true}

    const target = new URL(url)

    return (target.protocol === 'https:' || target.protocol === 'http:') &&
      !target.username && !target.password && (!workspaceOrigin || target.origin === workspaceOrigin)
  } catch {
    return false
  }
}

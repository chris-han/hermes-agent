/** Hard assertions for the actual mounted thread. Usable during native playback
 * as well as the ordinary Chat smoke without simulating a message or status. */
export function checkChatGeometry(viewport: Element) {
  const rect = (element?: Element | null) => {
    if (!element) { throw new Error('Expected a mounted Chat element') }

    return element.getBoundingClientRect()
  }

  const content = viewport.querySelector('[data-slot="aui_thread-content"]')
  const first = content?.querySelector('[data-slot="aui_message-group"], [data-slot="native-voice-session"]')
  const top = rect(viewport).top
  const inset = first ? rect(first).top - top + viewport.scrollTop : null

  if (inset !== null && inset < 1) { throw new Error('First Chat turn touches the Canvas edge') }

  const live = content?.querySelector('[data-slot="native-voice-speaking"]')
  const owner = live?.closest('[data-slot="aui_assistant-message-root"]')
  const identity = owner?.closest('[data-slot="aui_response-group"]') ?? owner ?? live
  const liveAvatar = identity?.querySelectorAll('[data-slot="aui_assistant-avatar"]').length === 1

  if (Boolean(owner) !== Boolean(live?.hasAttribute('data-voice-linked'))) {
    throw new Error('Live playback must attach only to its marked reply')
  }

  if (Boolean(live?.hasAttribute('data-voice-reply')) !== liveAvatar) {
    throw new Error('Only an active voice reply should have a Live avatar')
  }

  const avatars = viewport.querySelectorAll('[data-slot="aui_assistant-avatar"]')

  for (const avatar of avatars) {
    const row = avatar.parentElement

    if (!row) { throw new Error('Unattached assistant avatar') }

    const label = row === live || row.matches('[data-slot="native-voice-playback"]')
      ? row.querySelector(':scope > span:not([data-slot])')
      : row.querySelector('[data-slot="aui_assistant-message-content"]')

    const icon = rect(avatar)
    const box = rect(row)
    const text = rect(label)

    if (Math.abs(icon.top - box.top) > 1 || Math.abs(icon.left - box.left) > 1 ||
        icon.bottom > box.bottom + 1 || icon.right > text.left || icon.bottom <= text.top ||
        icon.top >= text.bottom || text.right > box.right + 1) {
      throw new Error('Assistant avatar and text must share the current row')
    }
  }

  return { inset, avatars: avatars.length, liveAvatar }
}

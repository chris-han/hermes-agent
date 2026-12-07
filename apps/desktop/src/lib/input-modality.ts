/** Which input device drove the most recent interaction.
 *
 *  Chromium's `:focus-visible` is not enough to tell a mouse pick from a Tab.
 *  Radix menus autofocus their content on open and keyboard-navigate their
 *  items, so by the time a mouse click closes the menu and restores focus to
 *  the trigger, Chromium has decided the page is in keyboard modality and
 *  matches `:focus-visible` on that restore (verified in Chrome — the model
 *  pill's tooltip popped open after every mouse pick). Track the device
 *  ourselves and use it to qualify `:focus-visible`.
 */

export type InputModality = 'keyboard' | 'pointer'

let modality: InputModality = 'keyboard'

function setModality(next: InputModality): void {
  if (modality === next) {
    return
  }

  modality = next
  document.documentElement.dataset.inputModality = next
}

/** Capture-phase so a `stopPropagation` deeper in the tree can't blind us. */
if (typeof document !== 'undefined') {
  document.addEventListener('pointerdown', () => setModality('pointer'), { capture: true, passive: true })
  document.addEventListener('keydown', () => setModality('keyboard'), { capture: true, passive: true })
}

/** Radix moves focus to a different row on mouse hover. Keep the current row's keyboard focus on mere pointer movement. */
export function recordMenuPointerFocus(row: HTMLElement): void {
  if (row.ownerDocument.activeElement !== row && !row.matches('[data-disabled], [aria-disabled="true"]')) {
    setModality('pointer')
  }
}

/** The device behind the last pointerdown/keydown. Defaults to `keyboard` so a
 *  surface that has seen no input yet keeps the accessible behavior. */
export function lastInputModality(): InputModality {
  return modality
}

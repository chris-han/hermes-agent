import { setTerminalTakeover } from '@/app/right-sidebar/store'
import { supportsNativeRuntimeControl } from '@/renderer-host'
import { revealAsimovPaneOnNarrow, setFileBrowserOpen, setSidebarOpen } from '@/store/layout'
import { openPreview } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'

import { recordRightPaneChoice, rightPaneDeliveryIntent } from './outbox-intent'
import { $layoutTree, $narrowPaneReveal, $narrowViewport, revealTreePane, setNarrowPaneReveal } from './tree/store'

// Conservative layout token additionally fences reactive mode/host changes.
// The explicit intent revision catches same-tab clicks and close/reopen ABA.
export function captureDeliveryIntent() {
  const allowed = rightPaneDeliveryIntent.capture()
  const tree = $layoutTree.get()
  const narrow = $narrowPaneReveal.get()

  return () => allowed() && tree === $layoutTree.get() && narrow === $narrowPaneReveal.get()
}

export function revealTaskPane(side: 'inspector' | 'canvas' | 'sidebar' | 'files') {
  if (side === 'sidebar') {
    setSidebarOpen(true)
  } else if (side === 'files') {
    setFileBrowserOpen(true)
  } else if (side === 'inspector') {
    revealTreePane('inspector')
    revealAsimovPaneOnNarrow('inspector')
  } else if ($narrowViewport.get()) {
    setNarrowPaneReveal(null)
  }
}

/** Deliberate keyboard/palette navigation; unlike a background delivery,
 * this is allowed to reopen Files and must invalidate earlier reveal intent. */
export function showFiles() {
  recordRightPaneChoice('files')
  revealTaskPane('files')
  setTerminalTakeover(false)
}

export function openSource(event: MouseEvent) {
  if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) {return}
  const link = event.target instanceof Element ? event.target.closest<HTMLAnchorElement>('a[data-workspace-source-link]') : null

  if (!link || !/^https?:$/.test(link.protocol)) {return}
  const native = supportsNativeRuntimeControl()

  const id = openPreview({
    kind: 'url', label: link.textContent || 'Browser', url: link.href,
    ...(native ? { source: link.href } : { source: 'workspace-source', transient: true })
  })

  if (!id) {return}
  const pane = PREVIEW_TILE_PREFIX + ':' + id
  recordRightPaneChoice('other')
  event.preventDefault()
  event.stopPropagation()
  revealTreePane(pane)
  revealAsimovPaneOnNarrow(pane)
}

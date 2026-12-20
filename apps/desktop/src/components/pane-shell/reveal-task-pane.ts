import { supportsNativeRuntimeControl } from '@/renderer-host'
import { revealAsimovPaneOnNarrow, setSidebarOpen } from '@/store/layout'
import { openPreview } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'

import { $narrowViewport, revealTreePane, setNarrowPaneReveal } from './tree/store'

export function revealTaskPane(side: 'inspector' | 'canvas' | 'sidebar') {
  if (side === 'sidebar') {
    setSidebarOpen(true)
  } else if (side === 'inspector') {
    revealTreePane('inspector')
    revealAsimovPaneOnNarrow('inspector')
  } else if ($narrowViewport.get()) {
    setNarrowPaneReveal(null)
  }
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
  event.preventDefault()
  event.stopPropagation()
  revealTreePane(pane)
  revealAsimovPaneOnNarrow(pane)
}

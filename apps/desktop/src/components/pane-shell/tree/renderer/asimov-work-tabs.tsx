import { toggleTerminalPane } from '@/app/right-sidebar/terminal/reveal-focus'
import { PaneTab, PaneTabLabel } from '@/components/ui/pane-tab'
import { useI18n } from '@/i18n'
import { setFileBrowserOpen } from '@/store/layout'
import { openBrowserAddress } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'

/** A tab can be opened from its strip even when its pane is closed or lazy. */
export function asimovWorkTabOrder(shown: readonly string[]) {
  const order = [...shown]
  const browser = order.findIndex(id => id.startsWith(`${PREVIEW_TILE_PREFIX}:url:`))

  if (!order.includes('terminal')) {
    order.splice(browser < 0 ? order.length : browser, 0, 'open:terminal')
  }

  if (browser < 0) {
    const terminal = order.findIndex(id => id === 'terminal' || id === 'open:terminal')
    order.splice(terminal + 1, 0, 'open:browser')
  }

  if (!order.includes('files')) {
    order.unshift('open:files')
  }

  return order
}

export function AsimovWorkTab({ id }: { id: string }) {
  const { t } = useI18n()

  const tab = {
    'open:files': { id: 'files', label: t.sidebar.files, open: () => setFileBrowserOpen(true) },
    'open:terminal': { id: 'terminal', label: t.sidebar.terminal, open: toggleTerminalPane },
    'open:browser': { id: 'browser', label: 'Browser', open: openBrowserAddress }
  }[id]

  if (!tab) {
    return null
  }

  return (
    <PaneTab
      aria-selected={false}
      data-asimov-open-work-tab={tab.id}
      onClick={tab.open}
      onKeyDown={event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          tab.open()
        }
      }}
      onPointerDown={event => event.stopPropagation()}
      role="tab"
      tabIndex={0}
    >
      <PaneTabLabel>{tab.label}</PaneTabLabel>
    </PaneTab>
  )
}

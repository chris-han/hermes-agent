import { toggleTerminalPane } from '@/app/right-sidebar/terminal/reveal-focus'
import { PaneTab, PaneTabLabel } from '@/components/ui/pane-tab'
import { useI18n } from '@/i18n'
import { setFileBrowserOpen } from '@/store/layout'
import { openBrowserAddress } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'

/** A tab can be opened from its strip even when its pane is closed or lazy. */
export function AsimovWorkTabs({ shown }: { shown: readonly string[] }) {
  const { t } = useI18n()

  const closed = [
    { id: 'files', label: t.sidebar.files, open: () => setFileBrowserOpen(true), present: shown.includes('files') },
    {
      id: 'browser',
      label: t.assistant.tool.prefixes.browser,
      open: openBrowserAddress,
      present: shown.some(id => id.startsWith(`${PREVIEW_TILE_PREFIX}:url:`))
    },
    { id: 'terminal', label: t.sidebar.terminal, open: toggleTerminalPane, present: shown.includes('terminal') }
  ]

  return closed.filter(tab => !tab.present).map(tab => (
    <PaneTab
      aria-selected={false}
      data-asimov-open-work-tab={tab.id}
      key={tab.id}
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
  ))
}

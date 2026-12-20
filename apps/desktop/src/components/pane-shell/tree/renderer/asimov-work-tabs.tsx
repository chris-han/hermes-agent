import { useStore } from '@nanostores/react'

import { $operationsPreviewChatMenuAction } from '@/app/contrib/operations-preview-rail'
import { revealTerminalPane } from '@/app/right-sidebar/terminal/reveal-focus'
import { AsimovIconMenu } from '@/components/asimov/asimov-icon-menu'
import { Codicon } from '@/components/ui/codicon'
import { DropdownMenuItem, DropdownMenuSeparator } from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { revealAsimovPaneOnNarrow } from '@/store/layout'

import { ASIMOV_WORK_TOOLS, closeTreePane, isAsimovWorkTool, OPERATIONS_PREVIEW_CHAT_PANE, restoreTreePane } from '../store'

export function AsimovWorkMenu({ panes }: { panes: readonly string[] }) {
  const { t, locale } = useI18n()
  const openTaskChat = useStore($operationsPreviewChatMenuAction)
  const chatLabel = locale === 'zh' ? '聊天' : 'Chat'
  const labels = { files: t.sidebar.files, terminal: t.sidebar.terminal, review: 'Git Review', inspector: 'Inspector' }
  const tool = panes.find(isAsimovWorkTool)

  const hide = tool ? { id: tool, label: labels[tool] } :
    openTaskChat && panes.includes(OPERATIONS_PREVIEW_CHAT_PANE) ? { id: OPERATIONS_PREVIEW_CHAT_PANE, label: chatLabel } : undefined

  return (
    <div className="relative -left-[11px] flex shrink-0 [-webkit-app-region:no-drag]" onPointerDown={event => event.stopPropagation()}>
      <AsimovIconMenu align="start" compact icon={<Codicon name="list-unordered" size="0.875rem" />} label="Contextual tools">
        {ASIMOV_WORK_TOOLS.map(id => (
          <DropdownMenuItem key={id} onSelect={() => {
            if (id === 'terminal') {
              revealTerminalPane()
            } else {
              restoreTreePane(id)
              revealAsimovPaneOnNarrow(id)
            }
          }}>
            {labels[id]}
          </DropdownMenuItem>
        ))}
        {openTaskChat && <DropdownMenuItem onSelect={openTaskChat}>{chatLabel}</DropdownMenuItem>}
        {hide && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem onSelect={() => closeTreePane(hide.id)}>Hide {hide.label}</DropdownMenuItem>
          </>
        )}
      </AsimovIconMenu>
    </div>
  )
}

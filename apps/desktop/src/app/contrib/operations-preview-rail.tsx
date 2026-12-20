import { atom } from 'nanostores'
import { useLocation } from 'react-router'

import { useI18n } from '@/i18n'
import { getRendererHost } from '@/renderer-host'

// The opt-in browser preview contributes content to the existing collapsible
// sidebar. Its route still owns the task model, selection, and handlers.
export const $operationsPreviewRail = atom<HTMLDivElement | null>(null)
export const $operationsPreviewInspectorRail = atom<HTMLDivElement | null>(null)
export const $operationsPreviewChatRail = atom<HTMLDivElement | null>(null)
export const $operationsPreviewChatMenuAction = atom<(() => void) | null>(null)

export function bindOperationsPreviewChatMenu(open: () => void) {
  $operationsPreviewChatMenuAction.set(open)

  return () => {
    if ($operationsPreviewChatMenuAction.get() === open) {$operationsPreviewChatMenuAction.set(null)}
  }
}

export const setOperationsPreviewRail = (node: HTMLDivElement | null) => {
  $operationsPreviewRail.set(node)
}

const setOperationsPreviewInspectorRail = (node: HTMLDivElement | null) => {
  $operationsPreviewInspectorRail.set(node)
}

export function OperationsPreviewInspectorSlot() {
  return <div className="h-full min-h-0 min-w-0 overflow-hidden" data-slot="operations-preview-inspector" ref={setOperationsPreviewInspectorRail} />
}

const setOperationsPreviewChatRail = (node: HTMLDivElement | null) => {
  $operationsPreviewChatRail.set(node)
}

export function OperationsPreviewChatSlot() {
  return <div className="h-full min-h-0 min-w-0 overflow-hidden" data-slot="operations-preview-chat" ref={setOperationsPreviewChatRail} />
}

export function OperationsPreviewChatTitle() {
  return useI18n().locale === 'zh' ? '聊天' : 'Chat'
}

export function useOperationsPreviewLocation() {
  const location = useLocation()

  return location.pathname === getRendererHost()?.operationsPreview?.path ? location : null
}

export function OperationsPreviewOrSessionsTitle() {
  const location = useOperationsPreviewLocation()
  const { t, locale } = useI18n()

  if (!location) {
    const SidebarTitle = getRendererHost()?.workspaceNavigation?.sidebarTitle ?? getRendererHost()?.workspaceTaskPanes?.Title

    return SidebarTitle ? <SidebarTitle fallback={t.common.sessionsTab} /> : t.common.sessionsTab
  }

  const destination = new URLSearchParams(location.search).get('destination')

  switch (destination) {
    case 'schedules': return locale === 'zh' ? '排程' : 'Schedules'

    case 'execution-history': return locale === 'zh' ? '执行历史' : 'Execution History'

    default: return locale === 'zh' ? '任务面板' : 'Tasks Panel'
  }
}

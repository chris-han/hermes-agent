import { atom } from 'nanostores'
import { useCallback, useLayoutEffect, useRef } from 'react'
import { useLocation } from 'react-router'

import { $narrowPaneReveal, OPERATIONS_PREVIEW_CHAT_PANE, revealTreePane, setNarrowPaneReveal } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { useI18n } from '@/i18n'
import { getRendererHost } from '@/renderer-host'
import { revealAsimovPaneOnNarrow } from '@/store/layout'

import { operationsDestination, operationsLabel } from '../operations/navigation'

// Operations contributes content to the existing rails. The mounted route,
// never the rail, owns the task model, selection, and handlers.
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

  const destination = operationsDestination(location.search)

  return destination === 'tasks'
    ? locale.startsWith('zh') ? '任务面板' : 'Tasks Panel'
    : operationsLabel(destination, locale)
}

/** One global Operations Side Chat pane for both native and browser owners. */
export function useOperationsChatRail(enabled: boolean) {
  const removePreviewChat = useRef<(() => void) | null>(null)
  const stopChatFocusReturn = useRef<(() => void) | null>(null)

  const dismissOperationsPreviewChat = useCallback(() => {
    stopChatFocusReturn.current?.()
    stopChatFocusReturn.current = null
    setNarrowPaneReveal(current => current?.id === OPERATIONS_PREVIEW_CHAT_PANE ? null : current)
    removePreviewChat.current?.()
    removePreviewChat.current = null
  }, [])

  useLayoutEffect(() => dismissOperationsPreviewChat, [dismissOperationsPreviewChat, enabled])

  const revealOperationsPreviewChat = useCallback(() => {
    if (!enabled) {return}
    const opener = document.activeElement
    stopChatFocusReturn.current?.()
    stopChatFocusReturn.current = null

    if (!removePreviewChat.current) {
      // Adopt a tab in the same global stack as Inspector, never a right-hand split.
      revealTreePane('inspector')
      removePreviewChat.current = registry.register({
        id: OPERATIONS_PREVIEW_CHAT_PANE,
        area: 'panes',
        title: 'Chat',
        data: {
          placement: 'right', collapsible: true, dock: { pane: 'inspector', pos: 'center' },
          tabTitle: () => <OperationsPreviewChatTitle />
        },
        render: () => <OperationsPreviewChatSlot />
      })
    }

    revealTreePane(OPERATIONS_PREVIEW_CHAT_PANE)

    if (revealAsimovPaneOnNarrow(OPERATIONS_PREVIEW_CHAT_PANE) && opener instanceof HTMLElement) {
      stopChatFocusReturn.current = $narrowPaneReveal.listen(next => {
        if (next?.id === OPERATIONS_PREVIEW_CHAT_PANE) {return}
        stopChatFocusReturn.current?.()
        stopChatFocusReturn.current = null

        if (!next) {
          window.requestAnimationFrame(() => {
            const focused = document.activeElement

            if (!$narrowPaneReveal.get() && opener.isConnected &&
                (!focused || focused === document.body || focused.closest('[data-slot="operations-preview-chat"]'))) {
              opener.focus({ preventScroll: true })
            }
          })
        }
      })
    }
  }, [enabled])

  return { revealOperationsPreviewChat, dismissOperationsPreviewChat }
}

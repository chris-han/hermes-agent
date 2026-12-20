import './styles.css'

import { useStore } from '@nanostores/react'
import { type ComponentType, useCallback, useLayoutEffect, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, useLocation, useNavigate } from 'react-router'

import { forgetWorkspaceReadScope } from './api/client'
import App from './app'
import { OperationsPreviewChatComposer } from './app/contrib/operations-preview-chat-composer'
import { $operationsPreviewChatRail, $operationsPreviewInspectorRail, $operationsPreviewRail, bindOperationsPreviewChatMenu, OperationsPreviewChatSlot, OperationsPreviewChatTitle } from './app/contrib/operations-preview-rail'
import { ROUTES_AREA, SIDEBAR_NAV_AREA } from './app/routes'
import { createBrowserWorkspaceHost } from './browser-workspace-host'
import { RootErrorBoundary } from './components/error-boundary'
import { $narrowPaneReveal, OPERATIONS_PREVIEW_CHAT_PANE, revealTreePane, setNarrowPaneReveal } from './components/pane-shell/tree/store'
import { registry } from './contrib/registry'
import { getRendererHost, installRendererHost, type WorkspaceViews } from './renderer-host'
import { DesktopRendererProviders } from './renderer-root'
import { wipeSessionListsForGatewaySwitch } from './store/gateway-switch'
import { revealAsimovPaneOnNarrow } from './store/layout'
import { closeRightRailTab, openPreview } from './store/preview'
import { PREVIEW_TILE_PREFIX } from './store/preview-explicit'
import { $connection } from './store/session'

export { useContributions } from './contrib/react/use-contributions'

export interface BrowserWorkspaceRouteProps {
  search: string
  navigate: (to: string, replace?: boolean) => void
  onSearchChange: (search: string, replace: boolean) => void
  operationsPreviewInspectorRail?: HTMLElement | null
  operationsPreviewChatRail?: HTMLElement | null
  OperationsTaskComposer?: typeof OperationsPreviewChatComposer
  revealOperationsPreviewChat?: () => void
  dismissOperationsPreviewChat?: () => void
  bindOperationsPreviewChatMenu?: (open: () => void) => () => void
  operationsPreviewRail?: HTMLElement | null
  openOperationsPreviewFile?: (file: OperationsPreviewFile) => (() => void) | undefined
  revealOperationsPreviewInspector?: () => void
}

type OperationsPreviewFile = { ref: string; label: string; markdown: string }

interface BrowserWorkspaceRoute {
  path: string
  label: string
  codicon: string
  View: ComponentType<BrowserWorkspaceRouteProps>
}

/** Mount the canonical Desktop renderer inside the ordinary authenticated Workspace browser route. */
export function mountBrowserRenderer(
  target: HTMLElement,
  { routes = [], ...views }: WorkspaceViews & { routes?: readonly BrowserWorkspaceRoute[] } = {}
): () => void {
  let navigateFromPlugin: ((to: string) => void) | undefined

  const uninstallHost = installRendererHost({
    ...createBrowserWorkspaceHost(),
    ...views,
    navigate: to => navigateFromPlugin?.(to),
    workspaceRoutePaths: new Set(routes.map(route => route.path))
  })

  const removeRoutes = registry.registerMany(routes.flatMap(({ path, label, codicon, View }) => [
    {
      area: ROUTES_AREA,
      id: `workspace-host-page:${path}`,
      title: label,
      data: { path },
      render: () => <WorkspaceRoute View={View} />
    },
    {
      area: SIDEBAR_NAV_AREA,
      id: `workspace-host-nav:${path}`,
      data: { codicon, path, label }
    }
  ]))

  const root = createRoot(target)

  root.render(
    <DesktopRendererProviders>
      <BrowserRouter basename="/desktop">
        <RootErrorBoundary>
          <BrowserApp bindNavigation={navigate => { navigateFromPlugin = navigate }} />
        </RootErrorBoundary>
      </BrowserRouter>
    </DesktopRendererProviders>
  )

  return () => {
    root.unmount()
    // The next signed Workspace mounts here in the same document.
    const connectionId = $connection.get()?.connectionId

    if (connectionId) { forgetWorkspaceReadScope(connectionId) }

    $connection.set(null)
    wipeSessionListsForGatewaySwitch()
    removeRoutes()
    uninstallHost()
  }
}

function BrowserApp({ bindNavigation }: { bindNavigation: (navigate?: (to: string) => void) => void }) {
  const navigate = useNavigate()

  useLayoutEffect(() => {
    bindNavigation(to => navigate(to))

    return () => bindNavigation()
  }, [bindNavigation, navigate])

  return <App />
}

function revealOperationsPreviewInspector() {
  revealTreePane('inspector')
  revealAsimovPaneOnNarrow('inspector')
}

function openOperationsPreviewFile(file: OperationsPreviewFile) {
  // Only bounded synthetic text; no browser navigation, filesystem read/write or persistence.
  if (!/^preview:deliverable:[a-z0-9:-]+$/.test(file.ref) || file.markdown.length > 32_000) {return}

  const path = '/operations-preview-artifacts/' + encodeURIComponent(file.ref) + '.md'

  const id = openPreview({
    kind: 'file', label: file.label, source: 'operations-preview', inlineText: file.markdown, language: 'markdown',
    previewKind: 'text', mimeType: 'text/markdown', path, url: path, transient: true,
  })

  if (!id) {return}
  const pane = PREVIEW_TILE_PREFIX + ':' + id
  revealTreePane(pane)
  revealAsimovPaneOnNarrow(pane)

  return () => closeRightRailTab(id)
}

function WorkspaceRoute({ View }: { View: ComponentType<BrowserWorkspaceRouteProps> }) {
  const { pathname, search } = useLocation()
  const navigate = useNavigate()
  const operationsPreviewRail = useStore($operationsPreviewRail)
  const operationsPreviewInspectorRail = useStore($operationsPreviewInspectorRail)
  const operationsPreviewChatRail = useStore($operationsPreviewChatRail)
  const operationsPreview = getRendererHost()?.operationsPreview
  const isOperationsWorkbench = operationsPreview?.path === pathname
  const isOperationsPreview = isOperationsWorkbench && operationsPreview?.mode !== 'signed-read'
  const isCockpitPreview = operationsPreview?.cockpitChatPath === pathname
  const removePreviewChat = useRef<(() => void) | null>(null)
  const stopChatFocusReturn = useRef<(() => void) | null>(null)

  const dismissOperationsPreviewChat = useCallback(() => {
    stopChatFocusReturn.current?.()
    stopChatFocusReturn.current = null
    setNarrowPaneReveal(current => current?.id === OPERATIONS_PREVIEW_CHAT_PANE ? null : current)
    removePreviewChat.current?.()
    removePreviewChat.current = null
  }, [])

  useLayoutEffect(() => dismissOperationsPreviewChat, [dismissOperationsPreviewChat, isOperationsPreview])

  const revealOperationsPreviewChat = useCallback(() => {
    if (!isOperationsPreview) {return}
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
  }, [isOperationsPreview])

  return (
    <View
      bindOperationsPreviewChatMenu={isOperationsPreview ? bindOperationsPreviewChatMenu : undefined}
      dismissOperationsPreviewChat={isOperationsPreview ? dismissOperationsPreviewChat : undefined}
      navigate={(to, replace) => navigate(to, { replace })}
      onSearchChange={(next, replace) => navigate({ pathname, search: next }, { replace })}
      openOperationsPreviewFile={isOperationsPreview || isCockpitPreview ? openOperationsPreviewFile : undefined}
      operationsPreviewChatRail={isOperationsPreview ? operationsPreviewChatRail : null}
      operationsPreviewInspectorRail={isOperationsWorkbench ? operationsPreviewInspectorRail : null}
      operationsPreviewRail={isOperationsWorkbench ? operationsPreviewRail : null}
      OperationsTaskComposer={isOperationsPreview ? OperationsPreviewChatComposer : undefined}
      revealOperationsPreviewChat={isOperationsPreview ? revealOperationsPreviewChat : undefined}
      revealOperationsPreviewInspector={isOperationsWorkbench ? revealOperationsPreviewInspector : undefined}
      search={search}
    />
  )
}

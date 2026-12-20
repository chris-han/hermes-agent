import './styles.css'

import { useStore } from '@nanostores/react'
import { type ComponentType, useLayoutEffect } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, useLocation, useNavigate } from 'react-router'

import { forgetWorkspaceReadScope } from './api/client'
import App from './app'
import { $operationsPreviewInspectorRail, $operationsPreviewRail } from './app/contrib/operations-preview-rail'
import { ROUTES_AREA, SIDEBAR_NAV_AREA } from './app/routes'
import { createBrowserWorkspaceHost } from './browser-workspace-host'
import { RootErrorBoundary } from './components/error-boundary'
import { revealTreePane } from './components/pane-shell/tree/store'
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
  const operationsPreview = getRendererHost()?.operationsPreview
  const isOperationsPreview = operationsPreview?.path === pathname
  const isCockpitPreview = operationsPreview?.cockpitChatPath === pathname

  return (
    <View
      navigate={(to, replace) => navigate(to, { replace })}
      onSearchChange={(next, replace) => navigate({ pathname, search: next }, { replace })}
      openOperationsPreviewFile={isOperationsPreview || isCockpitPreview ? openOperationsPreviewFile : undefined}
      operationsPreviewInspectorRail={isOperationsPreview ? operationsPreviewInspectorRail : null}
      operationsPreviewRail={isOperationsPreview ? operationsPreviewRail : null}
      revealOperationsPreviewInspector={isOperationsPreview ? revealOperationsPreviewInspector : undefined}
      search={search}
    />
  )
}

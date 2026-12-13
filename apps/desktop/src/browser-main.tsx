import './styles.css'

import { createRoot } from 'react-dom/client'
import { BrowserRouter, useLocation, useNavigate } from 'react-router'

import App from './app'
import { ROUTES_AREA, SIDEBAR_NAV_AREA } from './app/routes'
import { createBrowserWorkspaceHost } from './browser-workspace-host'
import { RootErrorBoundary } from './components/error-boundary'
import { registry } from './contrib/registry'
import { installRendererHost, type WorkspaceViews } from './renderer-host'
import { DesktopRendererProviders } from './renderer-root'

/** Mount the canonical Desktop renderer inside the ordinary authenticated Workspace browser route. */
export function mountBrowserRenderer(target: HTMLElement, views: WorkspaceViews = {}): () => void {
  const uninstallHost = installRendererHost({ ...createBrowserWorkspaceHost(), ...views })
  const ContextGraph = views.contextGraphView
  const contextGraphPath = '/ontology-workbench2'

  const removeContextGraph = ContextGraph && registry.registerMany([
    {
      area: ROUTES_AREA,
      id: 'workspace-contextgraph-page',
      title: 'ContextGraph',
      data: { path: contextGraphPath },
      render: () => <ContextGraphRoute View={ContextGraph} />
    },
    {
      area: SIDEBAR_NAV_AREA,
      id: 'workspace-contextgraph-nav',
      data: { codicon: 'type-hierarchy', path: contextGraphPath, label: 'ContextGraph' }
    }
  ])

  const root = createRoot(target)

  root.render(
    <DesktopRendererProviders>
      <BrowserRouter basename="/desktop">
        <RootErrorBoundary>
          <App />
        </RootErrorBoundary>
      </BrowserRouter>
    </DesktopRendererProviders>
  )

  return () => {
    root.unmount()
    removeContextGraph?.()
    uninstallHost()
  }
}

function ContextGraphRoute({ View }: { View: NonNullable<WorkspaceViews['contextGraphView']> }) {
  const { pathname, search } = useLocation()
  const navigate = useNavigate()

  return <View onSearchChange={(next, replace) => navigate({ pathname, search: next }, { replace })} search={search} />
}

import './styles.css'

import { type ComponentType, useLayoutEffect } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, useLocation, useNavigate } from 'react-router'

import { forgetWorkspaceReadScope } from './api/client'
import App from './app'
import { ROUTES_AREA, SIDEBAR_NAV_AREA } from './app/routes'
import { createBrowserWorkspaceHost } from './browser-workspace-host'
import { RootErrorBoundary } from './components/error-boundary'
import { registry } from './contrib/registry'
import { installRendererHost, type WorkspaceViews } from './renderer-host'
import { DesktopRendererProviders } from './renderer-root'
import { bindBrowserFreshDraftScope } from './store/composer'
import { wipeSessionListsForGatewaySwitch } from './store/gateway-switch'
import { requestFreshSession } from './store/profile'
import { $connection } from './store/session'

export { useContributions } from './contrib/react/use-contributions'

export interface BrowserWorkspaceRouteProps {
  startChatDraft: (text: string) => void
  search: string
  navigate: (to: string, replace?: boolean) => void
  onSearchChange: (search: string, replace: boolean) => void
}

interface BrowserWorkspaceRoute {
  path: string
  label: string
  codicon: string
  View: ComponentType<BrowserWorkspaceRouteProps>
}

/** Mount the canonical Desktop renderer inside the ordinary authenticated Workspace browser route. */
export function mountBrowserRenderer(
  target: HTMLElement,
  { signedWorkspaceScope, routes = [], accountMenu: AccountMenu, ...views }: WorkspaceViews & {
    signedWorkspaceScope: string
    routes?: readonly BrowserWorkspaceRoute[]
    accountMenu?: ComponentType
  }
): () => void {
  bindBrowserFreshDraftScope(signedWorkspaceScope)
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
  const removeAccountMenu = AccountMenu && registry.register({
    area: 'statusBar.left',
    id: 'workspace-host:account-menu',
    render: () => <AccountMenu />
  })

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
    removeAccountMenu?.()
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

function WorkspaceRoute({ View }: { View: ComponentType<BrowserWorkspaceRouteProps> }) {
  const { pathname, search } = useLocation()
  const navigate = useNavigate()

  return (
    <View
      navigate={(to, replace) => navigate(to, { replace })}
      onSearchChange={(next, replace) => navigate({ pathname, search: next }, { replace })}
      search={search}
      startChatDraft={requestFreshSession}
    />
  )
}

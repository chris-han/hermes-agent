import './styles.css'

import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router'

import App from './app'
import { createBrowserWorkspaceHost } from './browser-workspace-host'
import { RootErrorBoundary } from './components/error-boundary'
import { installRendererHost, type WorkspaceViews } from './renderer-host'
import { DesktopRendererProviders } from './renderer-root'

/** Mount the canonical Desktop renderer inside the ordinary authenticated Workspace browser route. */
export function mountBrowserRenderer(target: HTMLElement, views: WorkspaceViews = {}): () => void {
  const uninstallHost = installRendererHost({ ...createBrowserWorkspaceHost(), ...views })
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
    uninstallHost()
  }
}

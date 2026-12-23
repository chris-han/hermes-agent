import './styles.css'

import { useStore } from '@nanostores/react'
import { type ComponentType, useCallback, useLayoutEffect, useMemo, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, HashRouter, useLocation, useNavigate } from 'react-router'

import type { WorkspaceHistory } from '../../shared/src/workspace-session'

import { forgetWorkspaceReadScope } from './api/client'
import App from './app'
import { OperationsPreviewChatComposer } from './app/contrib/operations-preview-chat-composer'
import { $operationsPreviewChatRail, $operationsPreviewInspectorRail, $operationsPreviewRail, bindOperationsPreviewChatMenu, OperationsPreviewChatSlot, OperationsPreviewChatTitle } from './app/contrib/operations-preview-rail'
import { NATIVE_OPERATIONS_ROUTE, ROUTES_AREA, SIDEBAR_NAV_AREA } from './app/routes'
import { $workbenchChrome, type WorkbenchChrome } from './app/shell/workbench-chrome'
import { createBrowserWorkspaceHost } from './browser-workspace-host'
import { RootErrorBoundary } from './components/error-boundary'
import { captureDeliveryIntent, openSource, revealTaskPane } from './components/pane-shell/reveal-task-pane'
import { createTaskPanes } from './components/pane-shell/task-panes'
import { $narrowPaneReveal, OPERATIONS_PREVIEW_CHAT_PANE, revealTreePane, setNarrowPaneReveal } from './components/pane-shell/tree/store'
import { registry } from './contrib/registry'
import { getRendererHost, installRendererHost, type RendererHost, type WorkspaceViews } from './renderer-host'
import { DesktopRendererProviders } from './renderer-root'
import { wipeSessionListsForGatewaySwitch } from './store/gateway-switch'
import { hostedProjectAccess } from './store/hosted-projects'
import { revealAsimovPaneOnNarrow } from './store/layout'
import { $previewTabs, closeRightRailTab, isWorkspaceSourceAddress, openPreview } from './store/preview'
import { PREVIEW_TILE_PREFIX } from './store/preview-explicit'
import { $connection } from './store/session'

export { useContributions } from './contrib/react/use-contributions'

export interface BrowserWorkspaceRouteProps {
  workbenchChrome?: WorkbenchChrome
  search: string
  navigate: (to: string, replace?: boolean) => void
  onSearchChange: (search: string, replace: boolean) => void
  operationsRead?: (target: 'tasks' | 'monitoring' | { workId: string }, signal?: AbortSignal) => Promise<unknown>
  operationsLocale?: string
  operationsPreviewInspectorRail?: HTMLElement | null
  operationsPreviewChatRail?: HTMLElement | null
  OperationsTaskComposer?: typeof OperationsPreviewChatComposer
  operationsTaskChat?: OperationsTaskChat
  revealOperationsPreviewChat?: () => void
  dismissOperationsPreviewChat?: () => void
  bindOperationsPreviewChatMenu?: (open: () => void) => () => void
  operationsPreviewRail?: HTMLElement | null
  openOperationsPreviewFile?: (file: OperationsPreviewFile) => (() => void) | undefined
  revealOperationsPreviewInspector?: () => void
}

export type NativeWorkspaceOperationsLoader = () => Promise<{
  NativeOperationsReadView: ComponentType<BrowserWorkspaceRouteProps>
}>

type OperationsTaskChat = {
  history: (sessionId: string, signal: AbortSignal) => Promise<WorkspaceHistory>
  send: (sessionId: string, text: string, requestIdentity: string, signal: AbortSignal) => Promise<WorkspaceHistory>
}

type OperationsPreviewFile = { ref: string; label: string; markdown: string }

interface BrowserWorkspaceRoute {
  path: string
  label: string
  codicon: string
  View: ComponentType<BrowserWorkspaceRouteProps>
}

type WorkspaceRendererOptions = WorkspaceViews & {
  routes?: readonly BrowserWorkspaceRoute[]
  signedWorkspaceScope?: string
}

/** Mount the canonical Desktop renderer inside the ordinary authenticated Workspace browser route. */
export function mountBrowserRenderer(
  target: HTMLElement,
  options: WorkspaceRendererOptions = {},
): () => void {
  return mountWorkspaceRenderer(target, options, createBrowserWorkspaceHost(), false)
}

/** The local UX preview runs the same shell with the genuine Electron preload. */
export function mountNativeOperationsPreview(
  target: HTMLElement,
  options: WorkspaceRendererOptions,
): () => void {
  if (!import.meta.env.DEV || !window.hermesDesktop) {
    throw new Error('The Operations preview requires Electron development mode.')
  }

  return mountWorkspaceRenderer(
    target,
    { ...options, workspaceTaskPanes: createTaskPanes() },
    window.hermesDesktop,
    true,
  )
}

function mountWorkspaceRenderer(
  target: HTMLElement,
  { routes = [], signedWorkspaceScope, ...views }: WorkspaceRendererOptions,
  host: RendererHost,
  nativePreview: boolean,
): () => void {
  let navigateFromPlugin: ((to: string) => void) | undefined
  const operations = routes.find((route) => route.path === NATIVE_OPERATIONS_ROUTE)

  const uninstallHost = installRendererHost({
    ...host,
    ...views,
    ...(operations && { workspaceOperationsView: () => <WorkspaceRoute signedWorkspaceScope={signedWorkspaceScope} View={operations.View} /> }),
    navigate: to => navigateFromPlugin?.(to),
    workspaceRoutePaths: new Set(routes.map(route => route.path))
  })

  const removeRoutes = registry.registerMany(routes.filter(route => route.path !== NATIVE_OPERATIONS_ROUTE).flatMap(({ path, label, codicon, View }) => [
    {
      area: ROUTES_AREA,
      id: `workspace-host-page:${path}`,
      title: label,
      data: { path },
      render: () => <WorkspaceRoute signedWorkspaceScope={signedWorkspaceScope} View={View} />
    },
    {
      area: SIDEBAR_NAV_AREA,
      id: `workspace-host-nav:${path}`,
      data: { codicon, path, label }
    }
  ]))

  views.workspaceTaskPanes?.bind(revealTaskPane, captureDeliveryIntent)
  const releaseHostedProject = views.workspaceTaskPanes?.bindHostedProjectAccess(hostedProjectAccess)

  target.addEventListener('click', openSource, true)
  const root = createRoot(target)

  const app = (
    <RootErrorBoundary>
      <BrowserApp bindNavigation={navigate => { navigateFromPlugin = navigate }} />
    </RootErrorBoundary>
  )

  root.render(
    <DesktopRendererProviders>
      {nativePreview
        ? <HashRouter useTransitions={false}>{app}</HashRouter>
        : <BrowserRouter basename="/desktop">{app}</BrowserRouter>}
    </DesktopRendererProviders>
  )

  return () => {
    target.removeEventListener('click', openSource, true)
    releaseHostedProject?.()
    views.workspaceTaskPanes?.bind(null)
    root.unmount()
    // The next signed Workspace mounts here in the same document.

    for (const tab of $previewTabs.get()) {
      if (isWorkspaceSourceAddress(tab.target)) {closeRightRailTab(tab.id)}
    }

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

function WorkspaceRoute({ View, signedWorkspaceScope }: {
  View: ComponentType<BrowserWorkspaceRouteProps>
  signedWorkspaceScope?: string
}) {
  const { pathname, search } = useLocation()
  const workbenchChrome = useStore($workbenchChrome)
  const navigate = useNavigate()
  const operationsPreviewRail = useStore($operationsPreviewRail)
  const operationsPreviewInspectorRail = useStore($operationsPreviewInspectorRail)
  const operationsPreviewChatRail = useStore($operationsPreviewChatRail)
  const operationsPreview = getRendererHost()?.operationsPreview
  const isOperationsWorkbench = operationsPreview?.path === pathname
  const isOperationsPreview = isOperationsWorkbench && operationsPreview?.mode === undefined

  const operationsTaskChat = useMemo<OperationsTaskChat | undefined>(() => {
    const host = getRendererHost()
    const port = host?.workspace
    const send = port?.send

    if (!isOperationsWorkbench || operationsPreview?.mode !== 'signed-read' ||
        !signedWorkspaceScope || !host || !port || !send) {return}

    const ensureActive = (sessionId: string, signal: AbortSignal) => {
      signal.throwIfAborted()

      if (host !== getRendererHost() || !/^[A-Za-z0-9_.:-]{1,128}$/.test(sessionId)) {
        throw new Error('The original signed Chat is no longer available.')
      }
    }

    const resolveOwner = async (sessionId: string, signal: AbortSignal) => {
      ensureActive(sessionId, signal)
      // Operations can be the first route opened. Resolve the same signed
      // Main transport without mounting or creating another Chat session.
      const connection = await host.getConnection()
      ensureActive(sessionId, signal)
      const scope = connection.workspaceScope

      if (connection.transport !== 'semantier-workspace-http' || connection.profile !== 'default' ||
          !scope || JSON.stringify([scope.userId, scope.workspaceId, scope.organizationId]) !== signedWorkspaceScope) {
        throw new Error('The signed Workspace changed.')
      }

      return { origin: connection.baseUrl, scope }
    }

    return {
      async history(sessionId, signal) {
        const { origin, scope } = await resolveOwner(sessionId, signal)
        const retained = await port.history(origin, scope, sessionId)
        ensureActive(sessionId, signal)

        if (retained.sessionId !== sessionId) {throw new Error('The signed Chat changed.')}

        return retained
      },
      async send(sessionId, text, requestIdentity, signal) {
        const { origin, scope } = await resolveOwner(sessionId, signal)
        // Share the ordinary Main history, send owner, and in-flight stream lock.
        // No session creation, profile override, or secondary provider route.
        const retained = await send(origin, scope, sessionId, text, requestIdentity)
        ensureActive(sessionId, signal)
        const rows = retained.messages.filter(row => row.role === 'user' && row.metadata?.durable_request_id === requestIdentity)

        if (retained.sessionId !== sessionId || rows.length !== 1) {
          throw new Error('The original Chat did not confirm this message.')
        }

        return retained
      }
    }
  }, [isOperationsWorkbench, operationsPreview?.mode, signedWorkspaceScope])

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

  useLayoutEffect(() => dismissOperationsPreviewChat, [dismissOperationsPreviewChat, isOperationsWorkbench])

  const revealOperationsPreviewChat = useCallback(() => {
    if (!isOperationsWorkbench) {return}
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
  }, [isOperationsWorkbench])

  return (
    <View
      bindOperationsPreviewChatMenu={isOperationsWorkbench ? bindOperationsPreviewChatMenu : undefined}
      dismissOperationsPreviewChat={isOperationsWorkbench ? dismissOperationsPreviewChat : undefined}
      navigate={(to, replace) => navigate(to, { replace })}
      onSearchChange={(next, replace) => navigate({ pathname, search: next }, { replace })}
      openOperationsPreviewFile={isOperationsPreview || isCockpitPreview ? openOperationsPreviewFile : undefined}
      operationsPreviewChatRail={isOperationsWorkbench ? operationsPreviewChatRail : null}
      operationsPreviewInspectorRail={isOperationsWorkbench ? operationsPreviewInspectorRail : null}
      operationsPreviewRail={isOperationsWorkbench ? operationsPreviewRail : null}
      operationsTaskChat={operationsTaskChat}
      OperationsTaskComposer={isOperationsWorkbench ? OperationsPreviewChatComposer : undefined}
      revealOperationsPreviewChat={isOperationsWorkbench ? revealOperationsPreviewChat : undefined}
      revealOperationsPreviewInspector={isOperationsWorkbench ? revealOperationsPreviewInspector : undefined}
      search={search}
      workbenchChrome={workbenchChrome}
    />
  )
}

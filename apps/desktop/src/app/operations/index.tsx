import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useLocation, useNavigate } from 'react-router'

import { AsimovLineTabs } from '@/components/asimov/asimov-line-tabs'
import { revealTaskPane } from '@/components/pane-shell/reveal-task-pane'
import { Button } from '@/components/ui/button'
import { ContribBoundary, ContribRender } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import { type SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { getRendererHost } from '@/renderer-host'
import { $profileScope } from '@/store/profile'
import { $connection } from '@/store/session'

import { $operationsPreviewInspectorRail, $operationsPreviewRail } from '../contrib/operations-preview-rail'
import { WorkspacePageRailSlotsContext } from '../contrib/workspace-page-header'
import { CronView } from '../cron'
import { ARTIFACTS_ROUTE, CAPABILITIES_ROUTE, contributedRoutes, NATIVE_OPERATIONS_ROUTE, navigateToWorkspacePage, ROUTES_AREA } from '../routes'

import { desktopOperationsOwner, desktopOperationsScope, OPERATIONS_DESTINATIONS, operationsDestination, operationsLabel, operationsSearch } from './navigation'
import { SignedWorkspaceOperations } from './workspace'

export function DesktopOperationsView({ onOpenSession }: {
  onOpenSession: (sessionId: string, session?: SessionInfo) => void
}) {
  const { locale, t } = useI18n()
  const zh = locale.startsWith('zh')
  const { search } = useLocation()
  const navigate = useNavigate()
  const connection = useStore($connection)
  const profile = useStore($profileScope)
  const rail = useStore($operationsPreviewRail)
  const inspector = useStore($operationsPreviewInspectorRail)
  const [taskControls, setTaskControls] = useState<HTMLDivElement | null>(null)
  const routeSnapshot = useContributions(ROUTES_AREA)
  const routes = contributedRoutes(routeSnapshot)
  const kanban = routes.find(route => route.path === '/kanban')
  const dashboard = routes.find(route => route.path === '/dashboard')
  const destination = operationsDestination(search)
  const owner = desktopOperationsOwner(connection, Boolean(getRendererHost()?.nativeWorkspaceOperations))
  const scope = desktopOperationsScope(connection, profile)
  const resetSearch = operationsSearch('', destination)

  const lastScope = useRef(scope)
  const changedScope = Boolean(scope && lastScope.current && lastScope.current !== scope)
  const jobId = changedScope ? null : new URLSearchParams(search).get('job')

  // eslint-disable-next-line no-restricted-syntax -- record the previous route owner; live requests read the connection directly
  useEffect(() => {
    if (!scope || owner === 'unsupported') {return}

    const changed = lastScope.current && lastScope.current !== scope

    lastScope.current = scope

    if (changed && search !== resetSearch) {
      navigate(NATIVE_OPERATIONS_ROUTE + resetSearch, { replace: true })
    }
  }, [navigate, owner, resetSearch, scope, search])

  const select = (next: typeof destination, nextJob?: string) => {
    navigate(NATIVE_OPERATIONS_ROUTE + operationsSearch(search, next, nextJob))
  }

  if (owner === 'unsupported') {
    return <section aria-label={operationsLabel(destination, locale)} className="p-4 text-sm">
      <p role="status">{zh
        ? '当前连接未提供已授权的运营数据。请选择本机或已登录的工作区。'
        : 'This connection does not provide authorized Operations data. Choose This device or a signed Workspace.'}</p>
    </section>
  }

  if (owner === 'workspace') {
    return <SignedWorkspaceOperations key={scope} scope={scope} search={changedScope ? resetSearch : search} />
  }

  return <>
    {rail && createPortal(
      <div className="flex h-full min-w-0 flex-col gap-3 overflow-auto px-3 py-2">
        <AsimovLineTabs
          activationMode="automatic"
          distribution="equal"
          label={zh ? '运营' : 'Operations'}
          onValueChange={value => {
            const next = OPERATIONS_DESTINATIONS.find(option => option === value)

            if (next) {select(next)}
          }}
          options={OPERATIONS_DESTINATIONS.map(value => ({
            value,
            label: value === 'execution-history' && !zh ? 'History' : operationsLabel(value, locale),
            accessibleLabel: operationsLabel(value, locale),
          }))}
          value={destination}
        />
        {destination === 'tasks' && <div ref={setTaskControls} />}
        <p className="px-1 text-xs text-muted-foreground">{zh ? '当前 Hermes 运行环境' : 'Current Hermes runtime'}</p>
        <div className="flex flex-col items-start gap-1">
          <Button onClick={() => navigateToWorkspacePage(navigate, ARTIFACTS_ROUTE)} size="xs" variant="ghost">
            {t.sidebar.nav.artifacts}
          </Button>
          {dashboard && <Button onClick={() => navigateToWorkspacePage(navigate, dashboard.path)} size="xs" variant="ghost">
            {dashboard.title || (zh ? '仪表盘' : 'Dashboard')}
          </Button>}
        </div>
      </div>, rail)}
    <section aria-label={operationsLabel(destination, locale)} className="flex h-full min-h-0 min-w-0 flex-col" data-operations-owner="native">
      {!connection ? <p className="p-4 text-sm text-muted-foreground" role="status">
        {zh ? '正在连接运行环境…' : 'Connecting to the runtime…'}
      </p> : destination === 'tasks' ? kanban ? (
        <ContribBoundary id={kanban.key} key={scope}>
          <WorkspacePageRailSlotsContext.Provider value={{ controls: taskControls, inspector, revealInspector: () => revealTaskPane('inspector') }}>
            <ContribRender render={kanban.render} />
          </WorkspacePageRailSlotsContext.Provider>
        </ContribBoundary>
      ) : <div className="flex flex-col items-start gap-3 p-4">
        <p className="text-sm text-muted-foreground" role="status">
          {zh ? '此桌面尚未启用看板。排程和执行历史仍然可用。'
            : 'Kanban is not enabled on this desktop. Schedules and execution history are still available.'}
        </p>
        <Button onClick={() => navigateToWorkspacePage(navigate, CAPABILITIES_ROUTE + '?tab=plugins')} size="sm" variant="outline">
          {zh ? '打开插件设置' : 'Open Plugins'}
        </Button>
      </div> : <CronView
        key={scope}
        onOpenSession={onOpenSession}
        onOperationsJobSelect={id => select(destination, id)}
        onOperationsShowHistory={id => select('execution-history', id)}
        operationsDestination={destination}
        operationsJobId={jobId}
      />}
    </section>
  </>
}

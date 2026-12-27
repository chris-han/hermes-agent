import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useLocation, useNavigate } from 'react-router'

import { AsimovOperationsRail, OperationsObjectTabs } from '@/components/asimov/asimov-allocated-rail'
import { AsimovSelect } from '@/components/asimov/asimov-select'
import { revealTaskPane } from '@/components/pane-shell/reveal-task-pane'
import { Button } from '@/components/ui/button'
import { ContribBoundary, ContribRender } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import { type SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { getRendererHost } from '@/renderer-host'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { $profileScope } from '@/store/profile'
import { $connection } from '@/store/session'

import { $operationsPreviewInspectorRail, $operationsPreviewRail } from '../contrib/operations-preview-rail'
import { WorkspacePageRailSlotsContext } from '../contrib/workspace-page-header'
import { CronView } from '../cron'
import { ARTIFACTS_ROUTE, CAPABILITIES_ROUTE, contributedRoutes, NATIVE_OPERATIONS_ROUTE, navigateToWorkspacePage, ROUTES_AREA } from '../routes'

import { LocalProfileOperations } from './local'
import { desktopOperationsOwner, desktopOperationsScope, OPERATIONS_DESTINATIONS, operationsDestination, operationsLabel, operationsSearch } from './navigation'
import { LocalSearchSlot } from './search-slot'
import { SignedWorkspaceOperations } from './workspace'

function operationsRailScope(owner: ReturnType<typeof desktopOperationsOwner>, switching: boolean, agentScope: boolean, zh: boolean) {
  if (switching || agentScope) {return undefined}

  if (owner === 'workspace') {return zh ? '已认证工作区' : 'Signed Workspace'}

  if (owner === 'native') {return zh ? '当前 Hermes 运行环境' : 'Current Hermes runtime'}

  return undefined
}

export function DesktopOperationsView({ onOpenSession }: {
  onOpenSession: (sessionId: string, session?: SessionInfo) => void
}) {
  const { locale, t } = useI18n()
  const zh = locale.startsWith('zh')
  const { search } = useLocation()
  const navigate = useNavigate()
  const connection = useStore($connection)
  const switching = useStore($gatewaySwitching)
  const profile = useStore($profileScope)
  const rail = useStore($operationsPreviewRail)
  const inspector = useStore($operationsPreviewInspectorRail)
  const [ownerControls, setOwnerControls] = useState<HTMLDivElement | null>(null)
  const routeSnapshot = useContributions(ROUTES_AREA)
  const routes = contributedRoutes(routeSnapshot)
  const kanban = routes.find(route => route.path === '/kanban')
  const dashboard = routes.find(route => route.path === '/dashboard')
  const destination = operationsDestination(search)
  const owner = desktopOperationsOwner(connection, Boolean(getRendererHost()?.nativeWorkspaceOperations))
  const scope = desktopOperationsScope(connection, profile)
  const agentScope = (owner === 'workspace' || owner === 'native') && new URLSearchParams(search).has('agent-scope')
  const agentRoster = agentScope && new URLSearchParams(search).get('agent-scope') === ''
  const [localSearch, setLocalSearch] = useState<HTMLDivElement | null>(null)
  const remembered = useRef<{ scope: string; query: string } | null>(null)
  const localMonitor = owner === 'native' && !agentRoster && destination !== 'tasks'
  const resetSearch = operationsSearch('', destination)

  const lastScope = useRef(scope)
  const changedScope = Boolean(scope && lastScope.current && lastScope.current !== scope)
  const jobId = changedScope ? null : new URLSearchParams(search).get('job')

  // eslint-disable-next-line no-restricted-syntax -- record the previous route owner; live requests read the connection directly
  useEffect(() => {
    if (switching) {
      if (search !== resetSearch) {navigate(NATIVE_OPERATIONS_ROUTE + resetSearch, { replace: true })}

      return
    }

    if (!scope || owner === 'unsupported') {return}

    const changed = lastScope.current && lastScope.current !== scope

    lastScope.current = scope

    if (changed && search !== resetSearch) {
      navigate(NATIVE_OPERATIONS_ROUTE + resetSearch, { replace: true })
    }
  }, [navigate, owner, resetSearch, scope, search, switching])

  const select = (next: typeof destination, nextJob?: string) => {
    navigate(NATIVE_OPERATIONS_ROUTE + operationsSearch(search, next, nextJob))
  }

  // Destination and keyboard interaction belong to this desktop shell, not
  // the connection being read. Replace only scoped content and controls.
  return <LocalSearchSlot.Provider value={localSearch}>
    {rail && createPortal(
      <AsimovOperationsRail
        controlsRef={setOwnerControls}
        scope={operationsRailScope(owner, switching, agentScope, zh)}
        tabs={<>
          <OperationsObjectTabs available={!switching && (owner === 'workspace' || Boolean(owner === 'native' && kanban && getRendererHost()?.nativeWorkspaceOperations))} onChange={org => {
              if (org) {remembered.current = { scope, query: search }}
              const previous = remembered.current
              navigate(NATIVE_OPERATIONS_ROUTE + (org ? '?agent-scope=' : previous?.scope === scope ? previous.query : ''))
            }}
            organization={agentScope}
            zh={zh} />
          {localMonitor && <div ref={setLocalSearch} />}
        </>}
      >
        {!switching && owner === 'native' && !agentScope && <>
        <Button onClick={() => navigateToWorkspacePage(navigate, ARTIFACTS_ROUTE)} size="xs" variant="ghost">
          {t.sidebar.nav.artifacts}
        </Button>
        {dashboard && <Button onClick={() => navigateToWorkspacePage(navigate, dashboard.path)} size="xs" variant="ghost">
          {dashboard.title || (zh ? '仪表盘' : 'Dashboard')}
        </Button>}</>}
      </AsimovOperationsRail>, rail)}
    {switching ? <section aria-label={operationsLabel(destination, locale)} className="p-4 text-sm">
      <p role="status">{zh ? '正在切换运营环境…' : 'Switching Operations environment…'}</p>
    </section> : owner === 'unsupported' ? <section aria-label={operationsLabel(destination, locale)} className="p-4 text-sm">
      <p role="status">{zh
        ? '当前连接未提供已授权的运营数据。请选择本机或已登录的工作区。'
        : 'This connection does not provide authorized Operations data. Choose This device or a signed Workspace.'}</p>
    </section> : owner === 'workspace'
      ? <SignedWorkspaceOperations controls={ownerControls} key={scope} scope={scope} search={changedScope ? resetSearch : search} />
      : <section aria-label={operationsLabel(destination, locale)} className="flex h-full min-h-0 min-w-0 flex-col" data-operations-owner="native">
      {!connection ? <p className="p-4 text-sm text-muted-foreground" role="status">
        {zh ? '正在连接运行环境…' : 'Connecting to the runtime…'}
      </p> : agentScope ? kanban && getRendererHost()?.nativeWorkspaceOperations ? <LocalProfileOperations controls={ownerControls} key={scope} search={changedScope ? resetSearch : search} />
      : <p className="p-4 text-sm" role="status">{zh ? '原生 Agent 范围不可用。' : 'Native agent scope is unavailable.'}</p>
      : destination === 'tasks' ? kanban ? (
        <ContribBoundary id={kanban.key} key={scope}>
          <WorkspacePageRailSlotsContext.Provider value={{ controls: ownerControls, inspector, revealInspector: () => revealTaskPane('inspector') }}>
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
      {(localMonitor || !agentScope) && <div className="flex shrink-0 items-center gap-2 border-t px-3 py-1 text-xs" data-slot="asimov-center-rail-footer">
        <span>VIEW</span>
        <AsimovSelect label={zh ? '运营视图' : 'Operations view'} onValueChange={value => select(value as typeof destination)}
          options={OPERATIONS_DESTINATIONS.map(value => ({ value, label: operationsLabel(value, locale) }))}
          value={destination} />
      </div>}
    </section>}
  </LocalSearchSlot.Provider>
}

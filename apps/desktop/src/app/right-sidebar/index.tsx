import { useStore } from '@nanostores/react'
import { type ComponentProps, useCallback, useContext, useEffect } from 'react'

import { useChangeWorkspaceItem } from '@/app/shell/hooks/use-change-workspace'
import { useFocusedSessionRow } from '@/app/shell/hooks/use-focused-session-row'
import type { StatusbarMenuItem } from '@/app/shell/statusbar-controls'
import { TreeSkeleton } from '@/components/chat/skeletons'
import { ErrorBoundary } from '@/components/error-boundary'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useDelayedTrue } from '@/hooks/use-delayed-true'
import { useI18n } from '@/i18n'
import { AsimovIconContext } from '@/lib/icons'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { refreshRepoStatus, registerRepoStatusCwd } from '@/store/coding-status'
import { $hostedProjectState, HOSTED_PROJECT_ALL, selectedHostedProject } from '@/store/hosted-projects'
import { $panesFlipped } from '@/store/layout'
import { notifyError } from '@/store/notifications'
import { openPreview } from '@/store/preview'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import { $projectTree, openFolderAsProject, projectRootCwd } from '@/store/projects'
import { $busy, $connection, $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $focusedRuntimeId, $focusedSessionState, $focusedWorkspaceCwd } from '@/store/session-states'

import { SidebarPanelLabel } from '../shell/sidebar-label'

import { hostedTreeContext } from './files/hosted-project-dir'
import { ProjectTree } from './files/tree'
import { useProjectTree } from './files/use-project-tree'

interface RightSidebarPaneProps {
  changeSessionCwd: (cwd: string, sessionId?: string) => Promise<void>
  onActivateFile: (path: string) => void
  onActivateFolder: (path: string) => void
}

export function RightSidebarPane({ changeSessionCwd, onActivateFile, onActivateFolder }: RightSidebarPaneProps) {
  const { t } = useI18n()
  const asimov = useContext(AsimovIconContext)
  const r = t.rightSidebar
  const panesFlipped = useStore($panesFlipped)
  const focusedCwd = useStore($focusedWorkspaceCwd)
  const projectScope = useStore($projectScope)
  const projects = useStore($projectTree)
  const connection = useStore($connection)
  const hostedState = useStore($hostedProjectState)
  const hosted = connection?.transport === 'semantier-workspace-http'
  const hostedSelected = hosted && (hostedState.status !== 'ready' || hostedState.selected !== HOSTED_PROJECT_ALL)
  const hostedScope = hostedSelected ? hostedTreeContext() : null
  const scoped = hosted ? hostedSelected : projectScope !== ALL_PROJECTS
  const project = projects.find(row => row.id === projectScope && !row.archived && !row.isAuto && !row.isNoProject)

  // The selected persisted project owns the root. Never reuse a previously
  // focused session's cwd or derive the selected identity from a host path.
  const targetCwd = hosted ? (hostedSelected ? hostedScope?.root || '' : focusedCwd) :
    scoped ? (projectScope.startsWith('p_') ? projectRootCwd(project) : '') : focusedCwd

  const hasWorkspace = Boolean(targetCwd)
  const focusedStoredSessionId = useStore($focusedStoredSessionId)
  const selectedStoredSessionId = useStore($selectedStoredSessionId)
  const focusedRuntimeId = useStore($focusedRuntimeId)
  const primaryFocused = !focusedStoredSessionId || focusedStoredSessionId === selectedStoredSessionId
  const primaryBusy = useStore($busy)
  const focusedBusy = useStoreSelector($focusedSessionState, state => Boolean(state?.busy))
  const { focusedRowConnectionId } = useFocusedSessionRow(focusedStoredSessionId)

  const changeWorkspace = useChangeWorkspaceItem(
    changeSessionCwd,
    hostedSelected ? '' : targetCwd,
    primaryFocused ? primaryBusy : focusedBusy,
    {
      focusedRowConnectionId,
      focusedRuntimeId,
      primaryFocused
    }
  )

  const {
    collapseAll,
    collapseNonce,
    data,
    effectiveCwd,
    loadChildren,
    openState,
    refreshRoot,
    rootError,
    rootLoading,
    setNodeOpen,
    setShowIgnored,
    showIgnored
  } = useProjectTree(hasWorkspace ? targetCwd : '', hostedSelected ? hostedScope?.scopeKey || 'hosted:unavailable' : scoped ? projectScope : '')

  useEffect(() => {
    const activeCwd = effectiveCwd || (hasWorkspace ? targetCwd : '')

    if (hostedSelected || !activeCwd) {
      return
    }

    return registerRepoStatusCwd(activeCwd)
  }, [effectiveCwd, hasWorkspace, targetCwd, hostedSelected])

  const handleRefresh = useCallback(() => {
    void refreshRoot()
    const activeCwd = effectiveCwd || (hasWorkspace ? targetCwd : '')

    if (activeCwd && !hostedSelected) {
      void refreshRepoStatus(activeCwd)
    }
  }, [effectiveCwd, hasWorkspace, refreshRoot, targetCwd,hostedSelected])

  const cwdName = hostedSelected ? selectedHostedProject(hostedState)?.name || 'Project unavailable' :
    effectiveCwd
      .split(/[\\/]+/)
      .filter(Boolean)
      .pop() ?? effectiveCwd

  const canCollapse = Object.values(openState).some(Boolean)

  const previewFile = async (path: string) => {
    if(hostedSelected) {return}

    try {
      const preview = await normalizeOrLocalPreviewTarget(path, effectiveCwd || undefined)

      if (!preview) {
        throw new Error(r.couldNotPreview(path))
      }

      openPreview(preview)
    } catch (error) {
      notifyError(error, r.previewUnavailable)
    }
  }

  return (
    <aside
      aria-label={asimov ? t.sidebar.files : r.aria}
      className={cn(
        'before:pointer-events-none relative flex h-full w-full min-w-0 flex-col overflow-hidden border-(--ui-stroke-secondary) bg-(--ui-sidebar-surface-background) pt-(--titlebar-height) text-(--ui-text-tertiary)',
        asimov
          ? 'border-0 bg-transparent pt-0 shadow-none'
          : panesFlipped
            ? 'border-r shadow-[inset_-0.0625rem_0_0_color-mix(in_srgb,white_18%,transparent)]'
            : 'border-l shadow-[inset_0.0625rem_0_0_color-mix(in_srgb,white_18%,transparent)]'
      )}
    >
      <FilesystemTab
        canCollapse={canCollapse}
        changeWorkspace={!scoped && asimov && window.hermesDesktop?.semantierUi ? changeWorkspace : undefined}
        collapseNonce={collapseNonce}
        cwd={effectiveCwd}
        cwdName={cwdName}
        data={data}
        error={rootError}
        hasWorkspace={hasWorkspace}
        hostedReadOnly={hostedSelected}
        loading={rootLoading}
        onActivateFile={hostedSelected ? () => {} : onActivateFile}
        onActivateFolder={hostedSelected ? () => {} : onActivateFolder}
        onCollapseAll={collapseAll}
        onLoadChildren={loadChildren}
        onNodeOpenChange={setNodeOpen}
        onPreviewFile={previewFile}
        onRefresh={handleRefresh}
        onToggleShowIgnored={() => setShowIgnored(!showIgnored)}
        openState={openState}
        scoped={scoped}
        showIgnored={showIgnored}
      />
    </aside>
  )
}

interface FilesystemTabProps extends FileTreeBodyProps {
  canCollapse: boolean
  scoped?: boolean
  changeWorkspace?: StatusbarMenuItem
  cwdName: string
  hasWorkspace: boolean
  onCollapseAll: () => void
  onRefresh: () => void
  onToggleShowIgnored: () => void
  showIgnored: boolean
}

// Sidebar palette + hover-reveal: header actions stay reachable while moving
// from the project label to the action buttons.
const HEADER_ACTION_CLASS =
  'text-sidebar-foreground/70 hover:bg-sidebar-accent! hover:text-sidebar-accent-foreground! focus-visible:bg-sidebar-accent! focus-visible:text-sidebar-accent-foreground! focus-visible:ring-sidebar-ring'

const HEADER_ACTION_LABEL_REVEAL = `${HEADER_ACTION_CLASS} pointer-events-none opacity-0 transition-opacity focus-visible:pointer-events-auto focus-visible:opacity-100 group-focus-within/project-header:pointer-events-auto group-focus-within/project-header:opacity-100 group-hover/project-header:pointer-events-auto group-hover/project-header:opacity-100`

function FilesystemTab({
  canCollapse,
  scoped,
  hostedReadOnly,
  changeWorkspace,
  collapseNonce,
  cwd,
  cwdName,
  data,
  error,
  hasWorkspace,
  loading,
  onActivateFile,
  onActivateFolder,
  onCollapseAll,
  onLoadChildren,
  onNodeOpenChange,
  onPreviewFile,
  onRefresh,
  onToggleShowIgnored,
  openState,
  showIgnored
}: FilesystemTabProps) {
  const { t } = useI18n()
  const r = t.rightSidebar
  const asimov = useContext(AsimovIconContext)

  // No working directory (a bare/detached chat) → no tree, but keep a way back
  // into a folder (#53004): the projects paradigm removed the old folder picker,
  // which stranded global sessions on a dead-end "No project open" pane. The
  // affordance is the project-shaped one — ⌘O's open-folder-as-project flow,
  // which upserts/enters the project and anchors a fresh session at the picked
  // folder — entirely decoupled from $currentCwd.
  const empty = !hasWorkspace ? (
    <div
      className={cn(
        'flex min-h-0 flex-1 flex-col items-center justify-center gap-2 px-4 text-center',
        asimov && 'py-3'
      )}
    >
      <SidebarPanelLabel className="pl-0 text-(--ui-text-quaternary)">
        {scoped ? r.projectRootUnavailable : r.noProjectOpen}
      </SidebarPanelLabel>
      {!scoped && (
        <Button className="h-7 gap-1.5 text-xs" onClick={() => void openFolderAsProject()} size="sm" variant="outline">
          <Codicon name="folder-opened" size="0.8125rem" />
          {r.openFolder}
        </Button>
      )}
    </div>
  ) : null

  if (empty && !asimov) {
    return empty
  }

  return (
    <section className="flex min-h-0 flex-1 flex-col" data-asimov-inspector-card={asimov || undefined}>
      {hasWorkspace && (
        <RightSidebarSectionHeader>
          <div className="flex min-w-0 flex-1 items-center gap-1">
            <SidebarPanelLabel>{cwdName}</SidebarPanelLabel>
            {changeWorkspace && !changeWorkspace.hidden && (
              <Tip label={changeWorkspace.label}>
                <Button
                  aria-label={changeWorkspace.label}
                  className={HEADER_ACTION_CLASS}
                  disabled={changeWorkspace.disabled}
                  onClick={changeWorkspace.onSelect}
                  size="icon-xs"
                  variant="ghost"
                >
                  <Codicon name="folder-opened" size="0.8125rem" />
                </Button>
              </Tip>
            )}
          </div>
          {!hostedReadOnly && <Tip label={showIgnored ? r.hideIgnored : r.showIgnored}>
            <Button
              aria-label={showIgnored ? r.hideIgnored : r.showIgnored}
              aria-pressed={showIgnored}
              // Stays visible while active: the tree is showing more than the
              // repo does, and that has to be legible without hovering.
              className={showIgnored ? HEADER_ACTION_CLASS : HEADER_ACTION_LABEL_REVEAL}
              onClick={onToggleShowIgnored}
              size="icon-xs"
              variant="ghost"
            >
              <Codicon name={showIgnored ? 'eye' : 'eye-closed'} size="0.8125rem" />
            </Button>
          </Tip>}
          <Tip label={r.refreshTree}>
            <Button
              aria-label={r.refreshTree}
              className={HEADER_ACTION_LABEL_REVEAL}
              disabled={loading}
              onClick={onRefresh}
              size="icon-xs"
              variant="ghost"
            >
              <Codicon name="refresh" size="0.8125rem" spinning={loading} />
            </Button>
          </Tip>
          <Tip label={r.collapseAll}>
            <Button
              aria-label={r.collapseAll}
              className={cn(HEADER_ACTION_CLASS, !canCollapse && 'pointer-events-none opacity-0')}
              disabled={!canCollapse}
              onClick={onCollapseAll}
              size="icon-xs"
              variant="ghost"
            >
              <Codicon name="collapse-all" size="0.8125rem" />
            </Button>
          </Tip>
        </RightSidebarSectionHeader>
      )}
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
        {empty ?? (
          <FileTreeBody
            collapseNonce={collapseNonce}
            cwd={cwd}
            data={data}
            error={error}
            hostedReadOnly={hostedReadOnly}
            loading={loading}
            onActivateFile={onActivateFile}
            onActivateFolder={onActivateFolder}
            onLoadChildren={onLoadChildren}
            onNodeOpenChange={onNodeOpenChange}
            onPreviewFile={onPreviewFile}
            onRetry={onRefresh}
            openState={openState}
          />
        )}
      </div>
    </section>
  )
}

export function RightSidebarSectionHeader({ children, className, ...props }: ComponentProps<'div'>) {
  return (
    <div className={cn('group/project-header flex h-7 shrink-0 items-center px-2.5', className)} {...props}>
      {children}
    </div>
  )
}

interface FileTreeBodyProps {
  hostedReadOnly?: boolean
  collapseNonce: number
  cwd: string
  data: ReturnType<typeof useProjectTree>['data']
  error: string | null
  loading: boolean
  onActivateFile: (path: string) => void
  onActivateFolder: (path: string) => void
  onLoadChildren: (id: string) => void | Promise<void>
  onNodeOpenChange: (id: string, open: boolean) => void
  onPreviewFile?: (path: string) => void
  /** Force-reload the root. The hook also auto-retries while errored, so this
   *  is the impatient-user path. */
  onRetry?: () => void
  openState: ReturnType<typeof useProjectTree>['openState']
}

function FileTreeBody({
  hostedReadOnly,
  collapseNonce,
  cwd,
  data,
  error,
  loading,
  onActivateFile,
  onActivateFolder,
  onLoadChildren,
  onNodeOpenChange,
  onPreviewFile,
  onRetry,
  openState
}: FileTreeBodyProps) {
  const { t } = useI18n()
  const r = t.rightSidebar
  // Stay blank for a beat, then skeleton — so a fast project switch doesn't
  // flash a jarring loading state.
  const showSkeleton = useDelayedTrue(loading && data.length === 0)

  if (!cwd) {
    return <EmptyState body={r.noProjectBody} title={r.noProjectTitle} />
  }

  if (error) {
    return (
      <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-2 px-4 text-center">
        <EmptyState body={r.unreadableBody(error)} title={r.unreadableTitle} />
        {onRetry && (
          <button
            className="text-[0.68rem] font-medium text-muted-foreground transition hover:text-foreground"
            onClick={onRetry}
            type="button"
          >
            {r.tryAgain}
          </button>
        )}
      </div>
    )
  }

  if (loading && data.length === 0) {
    return showSkeleton ? <FileTreeLoadingState /> : <div className="min-h-0 flex-1" />
  }

  if (data.length === 0) {
    return <EmptyState body={r.emptyBody} title={r.emptyTitle} />
  }

  return (
    <ErrorBoundary
      fallback={({ reset }) => (
        <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-2 px-4 text-center">
          <EmptyState body={r.treeErrorBody} title={r.treeErrorTitle} />
          <button
            className="text-[0.68rem] font-medium text-muted-foreground transition hover:text-foreground"
            onClick={reset}
            type="button"
          >
            {r.tryAgain}
          </button>
        </div>
      )}
      key={cwd}
      label="file-tree"
    >
      <ProjectTree
        collapseNonce={collapseNonce}
        cwd={cwd}
        data={data}
        hostedReadOnly={hostedReadOnly}
        onActivateFile={onActivateFile}
        onActivateFolder={onActivateFolder}
        onLoadChildren={onLoadChildren}
        onNodeOpenChange={onNodeOpenChange}
        onPreviewFile={onPreviewFile}
        openState={openState}
      />
    </ErrorBoundary>
  )
}

function FileTreeLoadingState() {
  const { t } = useI18n()

  return (
    <div aria-label={t.rightSidebar.loadingTree} className="min-h-0 flex-1" role="status">
      <TreeSkeleton />
    </div>
  )
}

// Terse pane empty state ("No files" / "No diffs"): the panel label itself —
// same uppercase/tracking + dither dot — just muted instead of theme-primary,
// centered. Shared by the file tree and review panes so both read identically.
export function PaneEmptyState({ label }: { label: string }) {
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center px-4">
      <SidebarPanelLabel className="pl-0 text-(--ui-text-quaternary)">{label}</SidebarPanelLabel>
    </div>
  )
}

// Richer empty/error state (title + body) for the file tree's read failures.
export function EmptyState({ body, title }: { body: string; title?: string }) {
  return (
    <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-1 px-4 text-center">
      {title && (
        <div className="text-[0.7rem] font-semibold uppercase tracking-[0.07em] text-muted-foreground/75">{title}</div>
      )}
      <div className="text-[0.68rem] leading-relaxed text-muted-foreground/65">{body}</div>
    </div>
  )
}

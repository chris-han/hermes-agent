import { compactNumber } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type ComponentProps, type CSSProperties, Fragment, type MouseEvent, type ReactNode, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { CONTEXT_SPLIT_KIT, SplitSubmenu } from '@/app/chat/sidebar/split-submenu'
import { useSidebarNavigation } from '@/app/chat/sidebar/use-sidebar-navigation'
import { hudTargetSessionId } from '@/app/hud/handoff'
import { AsimovIntrinsicRailIndicator } from '@/components/asimov/asimov-allocated-rail'
import { AsimovIconMenu } from '@/components/asimov/asimov-icon-menu'
import { useAsimovIntrinsicFit } from '@/components/asimov/asimov-responsive-option-switch'
import { AsimovSelect } from '@/components/asimov/asimov-select'
import { LanguageSwitcher } from '@/components/language-switcher'
import { OrganizationBrand } from '@/components/organization-brand'
import { toggleLayoutEditMode } from '@/components/pane-shell/edit-mode'
import { allPaneIds } from '@/components/pane-shell/tree/model'
import { fixedTrackSize, resolveCssPx } from '@/components/pane-shell/tree/renderer/track-model'
import { $hiddenTreePanes, $narrowPaneReveal, $narrowViewport, asimovPaneSide, resetLayoutTree, rootRow, setTreeGroupMinimized } from '@/components/pane-shell/tree/store'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ContextMenu, ContextMenuContent, ContextMenuTrigger } from '@/components/ui/context-menu'
import { DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuSub, DropdownMenuSubContent, DropdownMenuSubTrigger, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { Slot } from '@/contrib/react/slot'
import { useContributions } from '@/contrib/react/use-contributions'
import { useSemanticControl } from '@/contrib/semantic-controls'
import { useI18n } from '@/i18n'
import { useInventoryCopy } from '@/i18n/capability-inventory'
import { semantierWorkspaceCopy } from '@/i18n/semantier-workspace'
import { triggerHaptic } from '@/lib/haptics'
import { AsimovIconContext, Moon, Sun, Translate } from '@/lib/icons'
import { formatModifierToken } from '@/lib/keybinds/combo'
import { isWindowsPlatform } from '@/lib/platform'
import { cn } from '@/lib/utils'
import { getRendererHost, supportsNativeRuntimeControl } from '@/renderer-host'
import { recordAction } from '@/store/desktop-metrics'
import { toggleHud } from '@/store/hud'
import { $interfaceMode, setInterfaceMode, shownInMode, type Tiered } from '@/store/interface-mode'
import {
  $asimovRightLaneOpen,
  $fileBrowserOpen,
  $leftSideOpen,
  $panesFlipped,
  ASIMOV_DEFAULT_RAIL_GEOMETRY,
  toggleAsimovRightLane,
  toggleLeftSide,
  togglePanesFlipped,
  toggleRightSide
} from '@/store/layout'
import { $contextualBrowserRail, openBrowserAddress } from '@/store/preview'
import { openRouteTile } from '@/store/route-tiles'
import { $connection } from '@/store/session'
import { $unreadSessionCount } from '@/store/session-dot-state'
import { $titlebarAppActionsSide, TITLEBAR_FIXED_TOOLS } from '@/store/titlebar-app-actions'
import { useTheme } from '@/themes'

import { asimovTitlebarCssHeight } from '../../../electron/window-controls'
import { OPERATIONS_DESTINATIONS, operationsDestination, operationsLabel } from '../operations/navigation'
import { appViewForPath, CAPABILITIES_ROUTE, hidesFixedTitlebarClusters, isOverlayView, MESSAGING_ROUTE, NATIVE_OPERATIONS_ROUTE, navigateToWorkspacePage, NEW_CHAT_ROUTE, PROFILES_ROUTE, routePathname, SETTINGS_ROUTE, SIDEBAR_NAV_AREA, WEBHOOKS_ROUTE } from '../routes'

import { AsimovProjectSelector } from './asimov-project-selector'
import { HostedProjectSelector } from './hosted-project-selector'
import {
  TITLEBAR_CHROME_CHANGED_EVENT,
  TITLEBAR_ICON_BADGE_SCALE,
  titlebarButtonClass,
  titlebarIconSizeCss,
  titlebarToolClusterClass
} from './titlebar'
import { LaneToggleIcon, TitlebarIcon } from './titlebar-icon'

const sidebarState = Symbol('sidebar state')

export interface TitlebarTool extends Tiered {
  [sidebarState]?: { revision: string; help: string; terms: string[] }
  id: string
  label: string
  active?: boolean
  className?: string
  disabled?: boolean
  hidden?: boolean
  href?: string
  icon: ReactNode
  onSelect?: (event?: MouseEvent) => void
  /** Keybind action id — when set, the tooltip shows the label + keybind hint. */
  actionId?: string
  /** Overlay count on the glyph (unread sessions). Hidden when 0/undefined. */
  badge?: number
  title?: string
  to?: string
  /** Durable `data-tour` handle. Tools are addressed by icon and translated
   *  label otherwise, and neither survives a theme or a locale change. */
  tour?: string
}

export type TitlebarToolSide = 'left' | 'right'
export type SetTitlebarToolGroup = (id: string, tools: readonly TitlebarTool[], side?: TitlebarToolSide) => void

interface TitlebarControlsProps extends ComponentProps<'div'> {
  leftTools?: readonly TitlebarTool[]
  tools?: readonly TitlebarTool[]
  onOpenSettings: () => void
}

/**
 * The layout button's glyph. Morphs into its composite reset form — the
 * layout icon wearing a small counter-clockwise arrow badge ("layout, back
 * to how it was") — ONLY while the pointer is on the button AND ⌘/Ctrl is
 * held: hover gates via CSS (`group/tool` on the button), the modifier via
 * the window listener. Pressing the modifier elsewhere changes nothing.
 */
function LayoutGlyph({ modHeld }: { modHeld: boolean }) {
  return (
    <>
      <span className={cn('inline-flex', modHeld && 'group-hover/tool:hidden')}>
        <TitlebarIcon name="layout" />
      </span>
      <span className={cn('relative hidden', modHeld && 'group-hover/tool:inline-flex')}>
        <TitlebarIcon name="layout" />
        <span className="absolute -bottom-1 -right-1.5 grid place-items-center rounded-full bg-(--ui-bg-chrome) p-px">
          <TitlebarIcon className="-scale-x-100" name="refresh" size={titlebarIconSizeCss(TITLEBAR_ICON_BADGE_SCALE)} />
        </span>
      </span>
    </>
  )
}

/** Overlay count on a titlebar glyph. Hidden when count is 0/undefined. */
function withCountBadge(icon: ReactNode, count: number | undefined): ReactNode {
  if (!count) {
    return icon
  }

  return (
    <span className="relative inline-flex">
      {icon}
      <span className="pointer-events-none absolute -top-2.5 -right-1.5 z-1">
        <Badge aria-hidden size="overlay" variant="solid">
          {compactNumber(count)}
        </Badge>
      </span>
    </span>
  )
}

/** Live ⌘/Ctrl tracking — mod-click affordances telegraph themselves (the
 *  layout button morphs into its reset form while the modifier is down). */
function useModifierHeld(): boolean {
  const [held, setHeld] = useState(false)

  useEffect(() => {
    const sync = (event: KeyboardEvent) => setHeld(event.metaKey || event.ctrlKey)
    const clear = () => setHeld(false)

    window.addEventListener('keydown', sync)
    window.addEventListener('keyup', sync)
    window.addEventListener('blur', clear)

    return () => {
      window.removeEventListener('keydown', sync)
      window.removeEventListener('keyup', sync)
      window.removeEventListener('blur', clear)
    }
  }, [])

  return held
}

function useDefaultRailWidth() {
  const paneContributions = useContributions('panes')
  const hiddenTreePanes = useStore($hiddenTreePanes)

  return useMemo(() => {
    const row = rootRow()
    const workspaceIndex = row?.children.findIndex(child => allPaneIds(child).includes('workspace')) ?? -1
    const leftTrack = workspaceIndex > 0 ? row?.children[workspaceIndex - 1] : undefined
    const expandedTrack = leftTrack?.type === 'group' && leftTrack.minimized ? { ...leftTrack, minimized: false } : leftTrack

    if (!expandedTrack) {
      return ASIMOV_DEFAULT_RAIL_GEOMETRY.fallbackTrackWidth
    }

    const declaredWidth = fixedTrackSize(expandedTrack, 'row', {
      paneFor: id => paneContributions.find(pane => pane.id === id),
      paneGone: id => !paneContributions.some(pane => pane.id === id) || hiddenTreePanes.has(id),
      overrides: {}
    })

    const resolvedWidth = declaredWidth ? resolveCssPx(document.documentElement, declaredWidth, true) : null

    return resolvedWidth ?? ASIMOV_DEFAULT_RAIL_GEOMETRY.fallbackTrackWidth
  }, [hiddenTreePanes, paneContributions])
}

function isNarrowLeftRevealed(reveal: ReturnType<typeof $narrowPaneReveal.get>) {
  return !!reveal && asimovPaneSide(reveal.id) === 'left'
}

export function TitlebarControls({ leftTools = [], tools = [], onOpenSettings }: TitlebarControlsProps) {
  const { locale, t } = useI18n()
  const { resolvedMode, setMode } = useTheme()
  const nextMode = resolvedMode === 'light' ? 'dark' : 'light'
  const navigate = useNavigate()
  const location = useLocation()
  const chatPath = useRef(NEW_CHAT_ROUTE)
  const asimov = useContext(AsimovIconContext)
  const browserRail = useStore($contextualBrowserRail)
  const connection = useStore($connection)
  const modHeld = useModifierHeld()
  const contextualLaneOpen = useStore($asimovRightLaneOpen)
  const fileBrowserOpen = useStore($fileBrowserOpen)
  const leftSideOpen = useStore($leftSideOpen)
  const narrowViewport = useStore($narrowViewport)
  const narrowPaneReveal = useStore($narrowPaneReveal)
  const panesFlipped = useStore($panesFlipped)
  const unreadCount = useStore($unreadSessionCount)
  const appActionsSide = useStore($titlebarAppActionsSide)
  const interfaceMode = useStore($interfaceMode)
  const unreadBadge = unreadCount > 0 ? unreadCount : undefined
  const unreadHint = unreadBadge ? ` · ${t.titlebar.unreadSessions(unreadBadge)}` : ''
  // One filter for every cluster: a tool's own `hidden`, then the mode's tier.
  const shown = shownInMode(interfaceMode)
  const visibleTool = (tool: TitlebarTool) => !tool.hidden && shown(tool)

  // `titleBar.*` slot content is mount-scoped — a page's <Contribute> registers
  // only while that surface is up — so a non-empty area means a page is
  // actively projecting chrome into the band right now.
  const titleBarLeft = useContributions('titleBar.left')
  const titleBarRight = useContributions('titleBar.right')
  const pageOwnsTitlebar = titleBarLeft.length + titleBarRight.length > 0

  const defaultRailWidth = useDefaultRailWidth()

  // POSITIONAL toggles: each button shows/hides everything on its physical
  // side of the main zone (the layout tree collapses the whole side), so they
  // stay correct through flips and rearranges. Both edges resolve their column
  // from the live tree (see toggleLeftSide / toggleRightSide) — the browser
  // column, the sessions column, whatever is physically left / right. Open
  // state is shown inside each lane glyph, never as a button fill.
  const browserEdge = asimov && browserRail
    ? { open: browserRail.open, toggle: () => setTreeGroupMinimized(browserRail.groupId, browserRail.open) }
    : null

  const leftEdge = browserEdge && browserRail?.side === 'left'
    ? browserEdge
    : { open: asimov && narrowViewport ? isNarrowLeftRevealed(narrowPaneReveal) : leftSideOpen, toggle: toggleLeftSide }

  const rightEdge = asimov ? { open: contextualLaneOpen, toggle: toggleAsimovRightLane } : browserEdge && browserRail?.side === 'right'
    ? browserEdge
    : { open: fileBrowserOpen, toggle: toggleRightSide }

  const leftLabel = leftEdge.open ? t.titlebar.hideSidebar : t.titlebar.showSidebar
  const rightLabel = rightEdge.open ? t.titlebar.hideRightSidebar : t.titlebar.showRightSidebar
  const zh = locale.startsWith('zh')
  const revision = JSON.stringify([asimov, panesFlipped, narrowViewport, browserRail?.groupId, browserRail?.side])

  const sidebarTool: TitlebarTool = {
    ...TITLEBAR_FIXED_TOOLS.sidebar,
    [sidebarState]: {
      revision,
      help: zh ? '收起或展开左侧栏。再次按此按钮即可恢复，当前对话会保留。'
        : 'Collapse or expand the left pane. Press it again to return. Your conversation stays open.',
      terms: [leftLabel, leftEdge.open ? 'Hide sidebar' : 'Show sidebar', leftEdge.open ? '隐藏侧边栏' : '显示侧边栏']
    },
    active: leftEdge.open,
    actionId: 'view.toggleSidebar',
    badge: panesFlipped ? undefined : unreadBadge,
    icon: <LaneToggleIcon open={leftEdge.open} side="left" />,
    id: 'sidebar',
    label: `${leftLabel}${panesFlipped ? '' : unreadHint}`,
    tour: 'sidebar-toggle',
    onSelect: () => {
      triggerHaptic('tap')
      leftEdge.toggle()
    }
  }

  const flipTool: TitlebarTool = {
    ...TITLEBAR_FIXED_TOOLS['flip-panes'],
    actionId: 'view.flipPanes',
    icon: <TitlebarIcon name="arrow-swap" />,
    id: 'flip-panes',
    label: t.titlebar.swapSidebarSides,
    onSelect: () => {
      triggerHaptic('tap')
      togglePanesFlipped()
    }
  }

  const rightSidebarTool: TitlebarTool = {
    ...TITLEBAR_FIXED_TOOLS['right-sidebar'],
    [sidebarState]: {
      revision,
      help: zh ? '收起或展开右侧栏。再次按此按钮即可恢复，当前对话会保留。'
        : 'Collapse or expand the right pane. Press it again to return. Your conversation stays open.',
      terms: [rightLabel, rightEdge.open ? 'Hide right sidebar' : 'Show right sidebar', rightEdge.open ? '隐藏右侧栏' : '显示右侧栏']
    },
    active: rightEdge.open,
    actionId: 'view.toggleRightSidebar',
    badge: panesFlipped ? unreadBadge : undefined,
    icon: <LaneToggleIcon open={rightEdge.open} side="right" />,
    id: 'right-sidebar',
    label: `${rightLabel}${panesFlipped ? unreadHint : ''}`,
    onSelect: () => {
      triggerHaptic('tap')
      rightEdge.toggle()
    },
    tour: 'right-pane-toggle'
  }

  // Static system tools — always pinned to the screen's right edge so the
  // left titlebar stays free for tabs (#107351).
  const systemTools: TitlebarTool[] = [
    {
      ...TITLEBAR_FIXED_TOOLS.settings,
      actionId: 'nav.settings',
      icon: <TitlebarIcon name="settings-gear" />,
      id: 'settings',
      label: getRendererHost()?.semantierUi ? semantierWorkspaceCopy(locale).configurationCenter : t.titlebar.openSettings,
      onSelect: () => {
        triggerHaptic('open')
        onOpenSettings()
      }
    },
    {
      ...TITLEBAR_FIXED_TOOLS.layout,
      className: 'group/tool',
      // Hover + held ⌘/Ctrl morphs the glyph into its reset form (see
      // LayoutGlyph) — the mod-click telegraphs itself before it happens.
      icon: <LayoutGlyph modHeld={modHeld} />,
      id: 'layout',
      label: t.titlebar.layoutEditor,
      onSelect: event => {
        if (event?.metaKey || event?.ctrlKey) {
          triggerHaptic('warning')
          resetLayoutTree()

          return
        }

        triggerHaptic('open')
        toggleLayoutEditMode()
      },
      title: t.titlebar.layoutEditorTitle(formatModifierToken('mod'))
    },
    {
      ...TITLEBAR_FIXED_TOOLS.hud,
      // No `title`: TitlebarToolButton passes `title` to TipKeybindLabel as a
      // text OVERRIDE, so a long sentence there replaces the short label and
      // crowds the ⌘⇧H hint off the tooltip. Label only — the hint is appended
      // from the action registry, same as every other tool here.
      actionId: 'view.toggleHud',
      icon: <TitlebarIcon name="comment-discussion" />,
      id: 'hud',
      label: t.titlebar.enterHud,
      onSelect: () => {
        triggerHaptic('open')
        toggleHud(hudTargetSessionId())
      }
    }
  ]

  const view = appViewForPath(location.pathname)
  const semantierUi = getRendererHost()?.semantierUi === true
  const globalHeader = asimov && !isOverlayView(view)

  useEffect(() => {
    window.hermesDesktop?.windowControls?.setGlobalHeader?.(globalHeader)
  }, [globalHeader])

  // Route changes can replace measured clusters without resizing the panels.
  useEffect(() => {
    window.dispatchEvent(new CustomEvent(TITLEBAR_CHROME_CHANGED_EVENT))
  }, [location.pathname, pageOwnsTitlebar])

  // Overlays own the window. These clusters are `fixed` at a higher z-index
  // than the overlay card, so they'd otherwise bleed over it — hide them (and
  // the nested titleBar slots) and let the overlay's own chrome take over.
  if (isOverlayView(view)) {
    return null
  }

  const browserTool: TitlebarTool = {
    hidden: view !== 'chat' || !supportsNativeRuntimeControl(),
    icon: <TitlebarIcon name="globe" />,
    id: 'browser',
    label: t.titlebar.openBrowserPane,
    onSelect: openBrowserAddress,
    tour: 'open-browser-pane'
  }

  if (globalHeader) {
    const Journey = getRendererHost()?.workspaceNavigation?.Journey
    const preview = registeredOperationsWorkbench()
    const activePreview = getRendererHost()?.workspaceNavigation || preview?.path === location.pathname || preview?.cockpitChatPath === location.pathname ? preview : undefined

    const nativeWorkspace = activePreview?.mode === 'signed-read' || activePreview?.workspaces.length === 1 ? activePreview.workspaces[0] : undefined

    const simulated = activePreview?.mode === 'signed-read' ? undefined : activePreview?.workspaces.find(workspace =>
      workspace.id === new URLSearchParams(location.search).get('workspace')
    ) ?? activePreview?.workspaces[0]

    const resetLabel = locale === 'zh' ? '重置布局' : locale === 'zh-hant' ? '重設版面' : 'Reset layout'

    return (
      <header
        className="relative z-60 flex w-full shrink-0 cursor-grab select-none items-center pl-(--titlebar-controls-left) pr-(--titlebar-tools-right) [-webkit-app-region:drag]"
        data-asimov-global-header=""
        data-semantier-compact-header={semantierUi ? "" : undefined}
        style={{
          gap: ASIMOV_DEFAULT_RAIL_GEOMETRY.cardGap,
          height: 'var(--asimov-global-header-height)',
          '--asimov-global-header-height': asimovTitlebarCssHeight(isWindowsPlatform()),
          '--asimov-global-header-control-size': 'min(28px, calc(var(--asimov-global-header-height) * 7 / 11))',
          '--asimov-select-height': 'var(--asimov-global-header-control-size)'
        } as CSSProperties}
      >
        {/* Keep the app controls at the default rail's card edge. The native
            caption inset can change by route; the toggle ends at the
            body track seam. */}
        <div
          className="flex h-full shrink-0 items-center justify-between"
          data-titlebar-left-slot=""
          style={{
            width: `calc(var(--workspace-left-seam, calc(var(--titlebar-controls-left) + ${defaultRailWidth - ASIMOV_DEFAULT_RAIL_GEOMETRY.captionToContentOffset - ASIMOV_DEFAULT_RAIL_GEOMETRY.cardGap / 2}px)) - var(--titlebar-controls-left))`
          }}
        >
          <OrganizationBrand compact markClassName="size-6" wordmarkClassName="truncate text-xs [@media(max-width:850px)]:[[data-semantier-compact-header]_&]:sr-only" />
          <TitlebarToolButton navigate={navigate} tool={sidebarTool} />
        </div>
        <div className="flex shrink-0 items-center">
          {[...leftTools].filter(visibleTool).map(tool => (
            <TitlebarToolButton key={tool.id} navigate={navigate} tool={tool} />
          ))}
          <Slot area="titleBar.left" />
        </div>
        <span aria-hidden="true" className="h-3 w-px shrink-0" />
        {/* The flex allocation is drag chrome; only actual controls opt out. */}
        <div className="flex h-full min-w-0 flex-1 items-center gap-2">
          <div className={cn(
            "w-fit max-w-[min(260px,19vw)] min-w-0 shrink"
          )} data-slot="shell-default-workspace">
            {connection?.transport === 'semantier-workspace-http' || !supportsNativeRuntimeControl() ? (
              <HostedProjectSelector />
            ) : nativeWorkspace ? (
              <AsimovSelect
                className="w-fit"
                label={locale.startsWith('zh') ? '工作区' : 'Workspace'}
                onValueChange={() => {}}
                options={[{ value: nativeWorkspace.id, label: nativeWorkspace.title }]}
                placement="adjacent"
                value={nativeWorkspace.id}
              />
            ) : activePreview && simulated ? (
              <AsimovSelect
                className="w-fit"
                label={locale.startsWith('zh') ? '模拟工作区' : 'Simulated Workspace'}
                onValueChange={value => {
                  if (!activePreview.workspaces.some(workspace => workspace.id === value)) {
                    return
                  }

                  const search = new URLSearchParams(location.search)

                  for (const key of ['task', 'filter', 'q', 'project', 'scope']) {
                    search.delete(key)
                  }

                  search.set('workspace', value)
                  navigate({ pathname: location.pathname, search: '?' + search.toString() }, { replace: true })
                }}
                options={activePreview.workspaces.map(workspace => ({ value: workspace.id, label: workspace.title }))}
                placement="adjacent"
                value={simulated.id}
              />
            ) : <AsimovProjectSelector />}
          </div>
          <div className="flex h-full min-w-0 flex-1 items-center gap-2">
            {Journey && <Journey
              navigate={(path, replace) => navigate(path, { replace })}
              pathname={location.pathname}
              search={location.search}
            />}
            <Slot area="titleBar.center" />
            <AsimovFunctionalNavigation chatPath={chatPath} />
          </div>
        </div>
        <span aria-hidden="true" data-asimov-global-nav-divider="" />
        <div className={cn('flex shrink-0 items-center', semantierUi && 'mr-1')}>
          <Slot area="titleBar.right" />
          {tools.filter(visibleTool).map(tool => (
            <TitlebarToolButton key={tool.id} navigate={navigate} tool={tool} />
          ))}
          {!semantierUi && systemTools.filter(tool => tool.id === 'hud' && visibleTool(tool)).map(tool => (
            <TitlebarToolButton key={tool.id} navigate={navigate} tool={tool} />
          ))}
          {!semantierUi && <>
            <AsimovIconMenu icon={<TitlebarIcon name="layout" />} label={t.titlebar.layoutEditor}>
              <DropdownMenuItem onSelect={() => toggleLayoutEditMode()}>{t.titlebar.layoutEditor}</DropdownMenuItem>
              {visibleTool(flipTool) && (
                <DropdownMenuItem onSelect={() => flipTool.onSelect?.()}>{flipTool.label}</DropdownMenuItem>
              )}
              <DropdownMenuItem onSelect={() => resetLayoutTree()}>{resetLabel}</DropdownMenuItem>
              <DropdownMenuItem onSelect={() => navigate(`${SETTINGS_ROUTE}?tab=config:appearance`)}>
                {t.settings.sections.appearance}
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem onSelect={() => setInterfaceMode(interfaceMode === 'simple' ? 'advanced' : 'simple')}>
                {t.interfaceMode[interfaceMode === 'simple' ? 'advanced' : 'simple'].label}
              </DropdownMenuItem>
            </AsimovIconMenu>
            <LanguageSwitcher
              className="asimov-header-icon-utility size-6 justify-center border-transparent bg-transparent p-0"
              collapsed
              icon={<Translate aria-hidden className="size-3.5" />}
            />
            <TitlebarToolButton navigate={navigate} tool={{
              id: 'theme',
              icon: nextMode === 'dark' ? <Moon aria-hidden /> : <Sun aria-hidden />,
              label: t.settings.modeOptions[nextMode].label,
              onSelect: () => setMode(nextMode)
            }} />
          </>}
          <TitlebarToolButton navigate={navigate} tool={rightSidebarTool} />
          {!semantierUi && <span aria-hidden="true" className="mx-2 h-3 w-px shrink-0 bg-border" />}
        </div>
      </header>
    )
  }

  const leftClusterClass = cn(
    titlebarToolClusterClass,
    'left-(--titlebar-controls-left) top-(--titlebar-controls-top) translate-y-(--titlebar-controls-y-nudge)'
  )

  // A contributed full page (`extension`) yields the fixed clusters only while
  // it actually projects chrome into the band — page-mounted `titleBar.*` slots
  // like kanban's board switcher. A page that mounts no titlebar chrome keeps
  // the app's controls; an empty claim would leave a bare strip on every plugin
  // route. Contributed `titleBar.tools` items keep rendering here too, so a
  // chrome-owning page never silently drops a registered item.
  if (hidesFixedTitlebarClusters(view) && pageOwnsTitlebar) {
    const pageTools = [...leftTools, ...tools].filter(visibleTool)

    // Both markers are required even when a page contributes to only one side.
    return (
      <>
        <div className={leftClusterClass} data-titlebar-cluster="left">
          {pageTools.map(tool => (
            <TitlebarToolButton key={tool.id} navigate={navigate} tool={tool} />
          ))}
          <Slot area="titleBar.left" />
        </div>
        <div
          className={cn(titlebarToolClusterClass, 'right-(--titlebar-tools-right) top-(--titlebar-controls-top)')}
          data-titlebar-cluster="right"
        >
          <Slot area="titleBar.right" />
        </div>
      </>
    )
  }

  const visibleLeftTools = (
    appActionsSide === 'left' ? [sidebarTool, ...systemTools, ...leftTools] : [sidebarTool, ...leftTools]
  ).filter(visibleTool)

  const visibleSystemTools = appActionsSide === 'right' ? systemTools.filter(visibleTool) : []
  const visiblePaneTools = tools.filter(visibleTool)

  const visibleRightFixedTools = [flipTool, browserTool, rightSidebarTool].filter(visibleTool)

  return (
    <>
      <div aria-label={t.shell.windowControls} className={leftClusterClass} data-titlebar-cluster="left">
        {visibleLeftTools.map(tool => (
          <TitlebarToolButton key={tool.id} navigate={navigate} tool={tool} />
        ))}
        <Slot area="titleBar.left" />
        <Slot area="titleBar.center" />
      </div>

      {visiblePaneTools.length > 0 && (
        <div
          aria-label={t.shell.appControls}
          className={cn(
            titlebarToolClusterClass,
            'top-[calc(var(--titlebar-controls-top)+var(--right-rail-top-inset,0px))] right-[calc(var(--titlebar-tools-right)+var(--shell-preview-toolbar-gap,0))]'
          )}
        >
          {visiblePaneTools.map(tool => (
            <TitlebarToolButton key={tool.id} navigate={navigate} tool={tool} />
          ))}
        </div>
      )}

      <div
        aria-label={t.shell.appControls}
        className={cn(titlebarToolClusterClass, 'right-(--titlebar-tools-right) top-(--titlebar-controls-top)')}
        data-titlebar-cluster="right"
      >
        {visibleSystemTools.map(tool => (
          <TitlebarToolButton key={tool.id} navigate={navigate} tool={tool} />
        ))}
        {visibleRightFixedTools.map(tool => (
          <TitlebarToolButton key={tool.id} navigate={navigate} tool={tool} />
        ))}
        <Slot area="titleBar.right" />
      </div>
    </>
  )
}

function registeredOperationsWorkbench() {
  const host = getRendererHost()
  const operations = host?.operationsPreview

  // An offline fixture may choose another registered path; normal hosts use Operations.
  return operations && host?.workspaceRoutePaths?.has(operations.path) ? operations : undefined
}

function resolveOperationsNavigationTarget(
  next: string, previewPath: string, previewActive: boolean, search: string,
  previewSearch: string, cockpitChatPath: string | undefined
): string | undefined {
  if (routePathname(next) === previewPath) {
    const query = new URLSearchParams(previewActive ? search : previewSearch)
    const target = new URLSearchParams(next.split('?')[1]).get('destination')

    if (target !== 'schedules') {
      query.delete('schedule-view')
    }

    if (target) {
      query.set('destination', target)
    } else {
      query.delete('destination')
    }

    return previewPath + (query.size ? `?${query.toString()}` : '')
  }

  if (next === NEW_CHAT_ROUTE && previewActive && cockpitChatPath) {
    const query = new URLSearchParams(search)
    const originalChat = query.get('cockpit-preview')
    const workspace = query.get('workspace')

    if (originalChat && workspace && query.has('goal')) {
      return cockpitChatPath + '?' + new URLSearchParams({ 'cockpit-preview': originalChat, workspace })
    }
  }
  return undefined
}

function functionalNavigationSelection({
  compact, chat, activeGroup, groupCount, groupLabel, chatLabel, moreLabel
}: {
  compact: boolean
  chat: boolean
  activeGroup: number
  groupCount: number
  groupLabel: string | undefined
  chatLabel: string
  moreLabel: string
}) {
  const count = compact ? 1 : groupCount + 1
  const selected = compact ? (chat || activeGroup >= 0 ? 0 : -1) : chat ? 0 : activeGroup < 0 ? -1 : activeGroup + 1
  const compactLabel = chat ? chatLabel : groupLabel ?? moreLabel

  return { count, selected, compactLabel }
}

function operationsPreviewNavigation(
  operations: ReturnType<typeof registeredOperationsWorkbench>, previewPath: string, locale: string
) {
  const portableCommand = operations?.mode === 'signed-read' && operations.portableCommand === true
  const previewDestinations = (portableCommand
    ? ['overview', 'tasks', 'resources', 'schedules', 'execution-history'] as const
    : OPERATIONS_DESTINATIONS).map(key => ({
    value: previewPath + (key === 'tasks' ? '' : `?destination=${key}`),
    label: key === 'overview' ? (locale.startsWith('zh') ? '概览' : 'Overview')
      : key === 'resources' ? (locale.startsWith('zh') ? '资源' : 'Resources')
      : key === 'tasks' && portableCommand ? (locale.startsWith('zh') ? '运营' : 'Operations')
      : operationsLabel(key, locale),
    id: `operations-preview:${key}`,
  }))
  if (portableCommand && getRendererHost()?.workspaceRoutePaths?.has('/learning')) {
    previewDestinations.push({ value: '/learning', label: locale.startsWith('zh') ? '学习' : 'Learning', id: 'command-learning' })
  }

  return { portableCommand, previewDestinations }
}

function AsimovFunctionalNavigation({ chatPath }: { chatPath: { current: string } }) {
  const { locale, t } = useI18n()
  const inventoryCopy = useInventoryCopy()
  const { pathname, search } = useLocation()
  const navigate = useNavigate()
  const items = useSidebarNavigation(useStore($interfaceMode))
  const applicationNav = useContributions(SIDEBAR_NAV_AREA)
  const operations = registeredOperationsWorkbench()

  const cockpitChatPath = operations?.cockpitChatPath
  const cockpitChat = pathname === cockpitChatPath
  const chat = appViewForPath(pathname) === 'chat' || cockpitChat


  const destinations = items.flatMap(item => item.route ? [{ value: item.route, label: t.sidebar.nav[item.id] ?? item.label, id: item.id }] : [])

  const navigationCopy = semantierWorkspaceCopy(locale)
  const semantierUi = getRendererHost()?.semantierUi === true
  const restoreFocus = useRef(false)
  const beforePresentationChange = useCallback(() => {
    const focused = document.activeElement
    restoreFocus.current = Boolean(focused?.closest('[data-asimov-nav-allocation], [data-global-nav-popup]'))
  }, [])
  const fit = useAsimovIntrinsicFit(beforePresentationChange)
  const pathOf = (item: (typeof destinations)[number]) => routePathname(item.value)
  const previewPath = operations?.path ?? NATIVE_OPERATIONS_ROUTE
  const previewActive = previewPath === pathname
  const previewSearch = useRef('')

  const { portableCommand, previewDestinations } = operationsPreviewNavigation(operations, previewPath, locale)

  const previewSeparator = (items: readonly { id: string }[], index: number) =>
    items[0]?.id === 'operations-preview:tasks' && index === 1

  const hiddenPaths = new Set([NATIVE_OPERATIONS_ROUTE, '/cron', '/operations-dev'])
  const capabilityPaths = new Set([CAPABILITIES_ROUTE, WEBHOOKS_ROUTE])
  const knowledgePaths = new Set(['/knowledge-assets', '/knowledge-documents', '/knowledge-law-packs', '/knowledge-base', '/ontology-workbench2'])

  const capabilityDestinations = semantierUi
    ? [
        { value: `${CAPABILITIES_ROUTE}?tab=skills`, label: t.skills.tabSkills, id: 'capability-skills' },
        { value: `${CAPABILITIES_ROUTE}?tab=toolsets`, label: t.skills.tabToolsets, id: 'capability-tools' },
        { value: `${CAPABILITIES_ROUTE}?tab=plugins`, label: t.skills.tabPlugins, id: 'capability-plugins' },
        { value: `${CAPABILITIES_ROUTE}?tab=connectors`, label: locale.startsWith('zh') ? navigationCopy.navigationConnectors : t.connectorsPage.title, id: 'capability-connectors' },
        ...destinations.filter(item => pathOf(item) === WEBHOOKS_ROUTE),
        { value: `${CAPABILITIES_ROUTE}?tab=marketplace`, label: inventoryCopy.marketplace, id: 'capability-marketplace' }
      ]
    : destinations.filter(item => capabilityPaths.has(pathOf(item)))

  const isDestinationActive = (item: (typeof destinations)[number]) => {
    const path = pathOf(item)

    if (previewActive && item.id.startsWith('operations-preview:')) {
      const requested = new URLSearchParams(search).get('destination')
      const current = portableCommand && (requested === 'overview' || requested === 'resources')
        ? requested : operationsDestination(search)
      return item.id === `operations-preview:${current}`
    }

    if (semantierUi && path === CAPABILITIES_ROUTE) {
      const activeTab = new URLSearchParams(search).get('tab') || 'skills'
      const targetTab = new URLSearchParams(item.value.split('?')[1] ?? '').get('tab')

      return pathname === CAPABILITIES_ROUTE && activeTab === targetTab
    }

    return pathname === path || (path !== '/' && pathname.startsWith(`${path}/`))
  }

  const otherDestinations = destinations.filter(item =>
    pathOf(item) !== previewPath && pathOf(item) !== cockpitChatPath && !hiddenPaths.has(pathOf(item)) && !capabilityPaths.has(pathOf(item)) && ![MESSAGING_ROUTE, PROFILES_ROUTE].includes(pathOf(item))
  )

  const applications = getRendererHost()?.workspaceNavigation?.applicationPaths ?? []
  const installedApplicationIds = new Set(applicationNav.filter(item => Boolean(item.applicationRevision)).map(item => item.id))

  const groups = [
    {
      label: portableCommand ? (locale.startsWith('zh') ? '指挥' : 'Command')
        : (locale.startsWith('zh') ? '运营' : 'Operations'),
      items: previewDestinations,
    },
    { label: navigationCopy.navigationCapabilities, items: capabilityDestinations },
    ...(semantierUi
      ? [
          { label: navigationCopy.navigationKnowledge, items: otherDestinations.filter(item => knowledgePaths.has(pathOf(item))) },
          { label: navigationCopy.navigationApplications, items: otherDestinations.filter(item =>
              installedApplicationIds.has(item.id) || applications.includes(pathOf(item))
            ) }
        ]
      : [{ label: navigationCopy.navigationMore, items: otherDestinations }])
  ].filter(group => group.items.length)

  const navigateTo = (next: string) => {
    if (chat) {
      chatPath.current = pathname + search
    }

    // Header navigation keeps the preview's own query, never the Chat query.
    if (previewActive) {
      previewSearch.current = search
    }

    const action = items.find(item => item.route === next)?.keybindActionId

    if (action) {
      recordAction(action, 'click')
    }

    const operationsTarget = resolveOperationsNavigationTarget(next, previewPath, previewActive, search, previewSearch.current, cockpitChatPath)
    navigateToWorkspacePage(navigate, operationsTarget ?? (next === NEW_CHAT_ROUTE ? chatPath.current : next))
  }

  const compact = semantierUi && fit.compact && groups.length > 0
  const activeGroup = groups.findIndex(group => group.items.some(isDestinationActive))
  const { count, selected, compactLabel } = functionalNavigationSelection({
    compact, chat, activeGroup, groupCount: groups.length, groupLabel: groups[activeGroup]?.label,
    chatLabel: t.settings.sections.chat, moreLabel: navigationCopy.navigationMore
  })

  useLayoutEffect(() => {
    if (!restoreFocus.current) {return}
    restoreFocus.current = false
    const root = fit.rootRef.current
    const target = root?.querySelector<HTMLElement>('[data-asimov-rail-cell][aria-current="page"]') ??
      root?.querySelector<HTMLElement>('nav button[data-asimov-rail-cell]')
    target?.focus()
  }, [compact, fit.rootRef])

  const destinationItems = (group: (typeof groups)[number]) => group.items.map((option, index) => (
    <Fragment key={option.value}>
      {previewSeparator(group.items, index) && <DropdownMenuSeparator />}
      <DropdownMenuItem aria-current={isDestinationActive(option) ? 'page' : undefined}
        onSelect={() => navigateTo(option.value)}>{option.label}</DropdownMenuItem>
    </Fragment>
  ))

  return (
    <div className="relative flex h-full min-w-0 flex-1 items-center justify-end" data-asimov-nav-allocation="" ref={fit.rootRef}>
      {semantierUi && <div aria-hidden="true" className="pointer-events-none invisible absolute inset-0 overflow-hidden">
        <div data-asimov-allocated-rail="global" data-measure-full-navigation="" ref={fit.measureRef}
          style={{ maxInlineSize: 'none' }}>
          {[t.settings.sections.chat, ...groups.map(group => group.label)].map(label => (
            <span data-asimov-rail-cell="" key={label}><span data-slot="line-tab-label">{label}</span></span>
          ))}
        </div>
      </div>}
      <ContextMenu>
        <ContextMenuTrigger asChild>
          <nav aria-label={t.keybinds.categories.navigation}
            className="min-w-0" data-asimov-allocated-rail="global" data-presentation={semantierUi ? (compact ? 'dropdown' : 'tabs') : undefined}>
            {compact ? (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button aria-current={selected === 0 ? 'page' : undefined} className={titlebarButtonClass}
                    data-asimov-rail-cell="" size="sm" title={navigationCopy.navigationMore} variant="ghost">
                    <span data-slot="line-tab-label">{compactLabel}</span>
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" data-global-nav-popup="">
                  <DropdownMenuItem aria-current={chat ? 'page' : undefined} onSelect={() => navigateTo(NEW_CHAT_ROUTE)}>
                    {t.settings.sections.chat}
                  </DropdownMenuItem>
                  {groups.map((group, index) => portableCommand ? (
                    <DropdownMenuGroup aria-label={group.label} key={group.label}>
                      <DropdownMenuSeparator />
                      <DropdownMenuLabel>{group.label}</DropdownMenuLabel>
                      {destinationItems(group)}
                    </DropdownMenuGroup>
                  ) : (
                    <DropdownMenuSub key={group.label}>
                      <DropdownMenuSubTrigger aria-current={activeGroup === index ? 'page' : undefined}>{group.label}</DropdownMenuSubTrigger>
                      <DropdownMenuSubContent data-global-nav-popup="">
                        {destinationItems(group)}
                      </DropdownMenuSubContent>
                    </DropdownMenuSub>
                  ))}
                </DropdownMenuContent>
              </DropdownMenu>
            ) : <>
              <Button aria-current={chat ? 'page' : undefined} className={titlebarButtonClass} data-asimov-rail-cell=""
                onClick={() => navigateTo(NEW_CHAT_ROUTE)} size="sm" variant="ghost">
                <span data-slot="line-tab-label">{t.settings.sections.chat}</span>
              </Button>
              {groups.map((group, index) => (
                <DropdownMenu key={group.label}>
                  <DropdownMenuTrigger asChild>
                    <Button aria-current={activeGroup === index ? 'page' : undefined} className={titlebarButtonClass}
                      data-asimov-rail-cell="" size="sm" title={group.label} variant="ghost">
                      <span data-slot="line-tab-label">{group.label}</span>
                    </Button>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="start" data-global-nav-popup="">
                    {destinationItems(group)}
                  </DropdownMenuContent>
                </DropdownMenu>
              ))}
            </>}
            <AsimovIntrinsicRailIndicator count={count} selected={selected} />
          </nav>
        </ContextMenuTrigger>
        <ContextMenuContent aria-label={t.keybinds.categories.navigation}>
          {destinations.map(option => <SplitSubmenu key={option.value} kit={CONTEXT_SPLIT_KIT} label={`${option.label} · ${t.sidebar.row.openInSplit}`} onSplit={direction => openRouteTile(option.value, direction)} />)}
        </ContextMenuContent>
      </ContextMenu>
    </div>
  )
}

function TitlebarToolButton({ navigate, tool }: { navigate: ReturnType<typeof useNavigate>; tool: TitlebarTool }) {
  const sidebar = tool[sidebarState]
  const id = tool.actionId

  const ref = useSemanticControl(sidebar && id && tool.onSelect && tool.active !== undefined ? {
    ...sidebar, id, value: tool.active ? 'open' : 'closed', allowed: !tool.disabled,
    action: { id, run: tool.onSelect, effect: { id, value: tool.active ? 'closed' : 'open' } }
  } : undefined)

  // Titlebar actions never show an active background — state reads from the
  // icon itself (e.g. the mute/unmute glyph). aria-pressed still carries it
  // for a11y.
  const className = cn(titlebarButtonClass, 'bg-transparent select-none', tool.className)

  const tooltipLabel = tool.actionId ? (
    <TipKeybindLabel actionId={tool.actionId} text={tool.title ?? tool.label} />
  ) : (
    (tool.title ?? tool.label)
  )

  if (tool.href) {
    return (
      <Tip label={tooltipLabel} placement="toolbar">
        <Button asChild className={className} size="icon-titlebar" variant="utility">
          <a
            aria-label={tool.label}
            data-tour={tool.tour}
            href={tool.href}
            onPointerDown={event => event.stopPropagation()}
            rel="noreferrer"
            target="_blank"
          >
            {withCountBadge(tool.icon, tool.badge)}
          </a>
        </Button>
      </Tip>
    )
  }

  return (
    <Tip label={tooltipLabel} placement="toolbar">
      <Button
        aria-label={tool.label}
        aria-pressed={tool.active ?? undefined}
        className={className}
        data-tour={tool.tour}
        disabled={tool.disabled}
        onClick={event => {
          if (tool.actionId) {
            recordAction(tool.actionId, 'click')
          }

          if (tool.to) {
            navigate(tool.to)
          }

          tool.onSelect?.(event)
        }}
        onPointerDown={event => event.stopPropagation()}
        ref={ref}
        size="icon-titlebar"
        type="button"
        variant="utility"
      >
        {withCountBadge(tool.icon, tool.badge)}
      </Button>
    </Tip>
  )
}

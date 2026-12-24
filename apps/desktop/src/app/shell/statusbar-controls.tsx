import { useStore } from '@nanostores/react'
import { type ComponentProps, memo, type ReactNode, useContext, useMemo, useState } from 'react'
import { useNavigate } from 'react-router'

import { AsimovProgressRail } from '@/components/asimov/asimov-progress-rail'
import {
  ContextMenu,
  ContextMenuCheckboxItem,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuLabel,
  ContextMenuSeparator,
  ContextMenuTrigger
} from '@/components/ui/context-menu'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { Tip, TipKeybindLabel, Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip'
import { ContribRender } from '@/contrib/react/boundary'
import { useI18n } from '@/i18n'
import { AsimovIconContext, ChevronDown } from '@/lib/icons'
import { useKeybindHint } from '@/lib/keybinds/use-keybind-hint'
import { cn } from '@/lib/utils'
import { $rightRailActiveTabId } from '@/store/layout'
import { $previewNavigationStatus, $visiblePreviewTabs } from '@/store/preview'
import {
  $statusbarHiddenIds,
  isStatusbarLayoutDefault,
  resetStatusbarLayout,
  setStatusbarItemVisible,
  toggleStatusbarVisible
} from '@/store/statusbar-prefs'

import { $workbenchLoads, setWorkbenchStatus } from './workbench-chrome'

// Shared chrome styling for interactive statusbar items (button / link / menu
// trigger). The 'text' variant intentionally omits hover/transition/disabled.
const STATUSBAR_ACTION_CLASS =
  'inline-flex h-full items-center gap-1 rounded-none px-1.5 text-[0.6875rem] text-(--ui-text-tertiary) transition-colors hover:bg-(--ui-control-hover-background) hover:text-foreground disabled:cursor-default disabled:opacity-45'

export interface StatusbarMenuItem {
  id: string
  icon?: ReactNode
  label: string
  className?: string
  disabled?: boolean
  hidden?: boolean
  href?: string
  onSelect?: () => void
  title?: string
  to?: string
}

export interface StatusbarItem {
  id: string
  accessibleLabel?: string
  /** Escape hatch: render an arbitrary node into the bar (own state, tooltip,
   *  events). When set, it OWNS the slot — label/variant/onSelect are ignored.
   *  This is how a plugin drops a full stateful React component into the bar. */
  render?: () => ReactNode
  label?: ReactNode
  detail?: ReactNode
  icon?: ReactNode
  className?: string
  disabled?: boolean
  hidden?: boolean
  href?: string
  menuAlign?: 'center' | 'end' | 'start'
  menuClassName?: string
  // A render fn receives a `close()` to dismiss the popover from inside the content.
  menuContent?: ((close: () => void) => ReactNode) | ReactNode
  menuItems?: readonly StatusbarMenuItem[]
  onSelect?: (modifiers: StatusbarSelectModifiers) => void
  /** Keybind action id — when set, the tooltip shows the label + keybind hint. */
  actionId?: string
  title?: string
  to?: string
  variant?: 'action' | 'link' | 'menu' | 'text'
  /** Plain-text name for the bar's right-click show/hide menu. An item without
   *  one is never listed there and always shows — the safe default for plugin
   *  contributions that don't opt in. */
  toggleLabel?: string
  /** Listed in the menu but not switchable: the bar's own affordances (command
   *  center, update/version pills) would strand the user if they could be
   *  hidden from the surface that hides them. */
  lockedVisible?: boolean
}

export interface StatusbarSelectModifiers {
  shiftKey: boolean
}

export type StatusbarItemSide = 'left' | 'right'
export type SetStatusbarItemGroup = (id: string, items: readonly StatusbarItem[], side?: StatusbarItemSide) => void

interface StatusbarControlsProps extends ComponentProps<'footer'> {
  leftItems?: readonly StatusbarItem[]
  items?: readonly StatusbarItem[]
}

export function StatusbarControls({ className, leftItems = [], items = [], ...props }: StatusbarControlsProps) {
  const navigate = useNavigate()
  const asimov = useContext(AsimovIconContext)
  const clientVersion = asimov ? items.find(item => item.id === 'version-client' && !item.hidden) : undefined
  const hiddenIds = useStore($statusbarHiddenIds)

  const visible = (item: StatusbarItem) =>
    !item.hidden && (item.lockedVisible || !item.toggleLabel || !hiddenIds.includes(item.id))

  const visibleLeft = leftItems.filter(visible)

  const footerGroups = [
    { id: 'personal', ids: ['account-menu'] },
    { id: 'execution', ids: ['gateway-switcher', 'approval-mode'] },
    { id: 'interface', ids: ['theme', 'hud', 'layout-menu'] }
  ]

  const groupedIds = new Set(footerGroups.flatMap(group => group.ids))

  const groups = [
    ...footerGroups.map(group => ({ id: group.id, items: visibleLeft.filter(item => group.ids.includes(item.id)) })),
    { id: 'additional', items: visibleLeft.filter(item => !groupedIds.has(item.id)) }
  ].filter(group => group.items.length > 0)

  return (
    <ContextMenu>
      <ContextMenuTrigger asChild>
        <footer
          className={cn(
            'flex h-5 shrink-0 items-stretch justify-between gap-2 bg-(--ui-sidebar-surface-background) px-1 py-0 text-(--ui-text-tertiary) [-webkit-app-region:no-drag]',
            asimov && 'mb-1 h-6 bg-(--ui-bg-chrome) px-2',
            className
          )}
          data-slot="statusbar"
          {...props}
        >
          {/* `overflow-x-clip` (not `overflow-x-auto`) so a wide status item — for
              example "Connecting…" on a fresh/untitled session — can't paint a
              horizontal scrollbar across the bottom of the window. Items already
              `truncate` their labels, so clipping is the right behavior. */}
          <div className="flex min-w-0 items-stretch gap-0.5 overflow-x-clip">
            {asimov ? groups.map(group => (
              <div data-footer-group={group.id} key={group.id}>
                {group.items.map(item => <StatusbarItemView item={item} key={item.id} navigate={navigate} />)}
              </div>
            )) : visibleLeft.map(item => (
              <StatusbarItemView item={item} key={`left:${item.id}`} navigate={navigate} />
            ))}
          </div>
          <div className="flex min-w-0 items-stretch gap-0.5 overflow-x-clip">
            {items
              .filter(item => visible(item) && item !== clientVersion)
              .map(item => (
                <StatusbarItemView item={item} key={`right:${item.id}`} navigate={navigate} />
              ))}
          </div>
          <div
            className="asimov-minimalism semantica-showcase-reference"
            data-slot="shell-workbench-status"
            ref={setWorkbenchStatus}
          />
          {asimov && <AsimovBrowserStatus />}
          {clientVersion && (
            <div className="flex shrink-0 items-center gap-1">
              <span aria-hidden="true" className="h-3 w-px bg-border" />
              <StatusbarItemView item={clientVersion} navigate={navigate} />
            </div>
          )}
        </footer>
      </ContextMenuTrigger>
      <StatusbarVisibilityMenu hiddenIds={hiddenIds} items={items} leftItems={leftItems} />
    </ContextMenu>
  )
}

function AsimovBrowserStatus() {
  const { t } = useI18n()
  const activeId = useStore($rightRailActiveTabId)
  const tabs = useStore($visiblePreviewTabs)
  const navigation = useStore($previewNavigationStatus)

  const tab =
    tabs.find(item => item.id === activeId && item.target.kind === 'url') ??
    tabs.find(item => item.target.kind === 'url')

  const browser = tab ? navigation[tab.id] : undefined
  const status = browser?.state
  const workbenchLoading = useStore($workbenchLoads) > 0
  const loading = workbenchLoading || status === 'loading'

  const statusText =
    status === 'loading'
      ? t.preview.loading
      : status === 'failed'
        ? t.preview.web.failedToLoad
        : status === 'ready'
          ? browser?.host
          : undefined

  return (
    <div className="ml-auto grid min-w-min grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 font-mono text-[10px]" data-slot="browser-status">
      {statusText && (
        <span aria-live="polite" className="col-start-1 truncate" title={statusText}>
          {statusText}
        </span>
      )}
      {(status || workbenchLoading) && (
        <AsimovProgressRail
          className="col-start-2"
          label={t.preview.loading}
          state={loading ? 'active' : 'idle'}
        />
      )}
    </div>
  )
}

/** Right-click the bar to choose what it shows. Lists every item that named
 *  itself with `toggleLabel`, in bar order (left cluster then right), so the
 *  menu reads like the surface it edits. Hiding the whole bar lives at the
 *  bottom — VS Code puts it on the same context menu. */
function StatusbarVisibilityMenu({
  hiddenIds,
  items,
  leftItems
}: {
  hiddenIds: readonly string[]
  items: readonly StatusbarItem[]
  leftItems: readonly StatusbarItem[]
}) {
  const { t } = useI18n()
  const copy = t.shell.statusbar

  // Deduped by id: an item can legitimately appear in both clusters across
  // renders (contributions move sides), and a repeated checkbox would let one
  // row's toggle silently contradict the other's.
  const toggles = useMemo(() => {
    const seen = new Set<string>()

    return [...leftItems, ...items].filter(item => {
      if (!item.toggleLabel || seen.has(item.id)) {
        return false
      }

      seen.add(item.id)

      return true
    })
  }, [items, leftItems])

  return (
    <ContextMenuContent className="w-52">
      {toggles.length > 0 && (
        <>
          <ContextMenuLabel>{copy.customizeTitle}</ContextMenuLabel>
          <ContextMenuSeparator />
          {toggles.map(item => (
            <ContextMenuCheckboxItem
              checked={item.lockedVisible || !hiddenIds.includes(item.id)}
              disabled={item.lockedVisible}
              key={item.id}
              onCheckedChange={checked => setStatusbarItemVisible(item.id, checked)}
              // Radix closes the menu on select; keep it open so several items can
              // be toggled in one pass (this is a preferences surface, not a
              // command list).
              onSelect={event => event.preventDefault()}
            >
              <span className="truncate">{item.toggleLabel}</span>
            </ContextMenuCheckboxItem>
          ))}
          <ContextMenuSeparator />
          {/* Disabled rather than hidden when nothing is customized: the row is
              also how you find out there IS a shipped layout to get back to.
              Groups with the hide row below — both act on the bar, not an item. */}
          <ContextMenuItem
            disabled={isStatusbarLayoutDefault(hiddenIds)}
            onSelect={event => {
              event.preventDefault()
              resetStatusbarLayout()
            }}
          >
            <span className="truncate">{copy.resetStatusbar}</span>
          </ContextMenuItem>
        </>
      )}
      <ContextMenuItem onSelect={toggleStatusbarVisible}>
        <span className="truncate">{copy.hideStatusbar}</span>
        <StatusbarHideHint />
      </ContextMenuItem>
    </ContextMenuContent>
  )
}

/** The live ⌘⇧S hint on the hide row — the way back once the bar is gone. */
function StatusbarHideHint() {
  const hint = useKeybindHint('view.toggleStatusbar')

  return hint ? <span className="ml-auto pl-2 text-(--ui-text-quaternary)">{hint}</span> : null
}

/** Memoized: `useStatusbarItems` rebuilds the item array whenever ANY of its
 *  inputs change, but each individual item object is usually identical across
 *  those rebuilds. Without this, one changed item (the running timer, say)
 *  re-rendered every other item in the bar — measured at 1,446 wasted renders
 *  of 2,174 during a five-tab streaming run. `navigate` is stable for the
 *  router's lifetime, so item identity is the only real input. */
const StatusbarItemView = memo(function StatusbarItemView({
  item,
  navigate
}: {
  item: StatusbarItem
  navigate: ReturnType<typeof useNavigate>
}) {
  const [menuOpen, setMenuOpen] = useState(false)
  const asimov = useContext(AsimovIconContext)

  // Render escape hatch: the contribution owns its own chrome/state/tooltip.
  if (item.render) {
    return <ContribRender render={item.render} />
  }

  const tooltipLabel = item.actionId ? <TipKeybindLabel actionId={item.actionId} text={item.title} /> : item.title
  const iconFace = item.icon && !item.label && !item.detail ? 'utility' : undefined

  const detailTextClass = asimov
    ? 'text-(--ui-text-tertiary)'
    : 'text-muted-foreground/80'

  const content = (
    <>
      {item.icon && (asimov ? <span className="inline-grid size-3.5 shrink-0 place-items-center" data-slot="statusbar-glyph">{item.icon}</span> : item.icon)}
      {item.label && <span className="truncate leading-none" data-asimov-type={item.id.startsWith("version-") ? "footer-meta" : undefined} data-slot="statusbar-label">{item.label}</span>}
      {item.detail && <span className={cn('truncate leading-none', detailTextClass)} data-slot="statusbar-detail">{item.detail}</span>}
    </>
  )

  if (item.variant === 'menu' && (item.menuContent || !!item.menuItems?.length)) {
    // The `Tip` helper can't wrap a menu: its TooltipTrigger needs a DOM child,
    // but DropdownMenu's Root renders no element, so the hover listeners never
    // land on the button and the tooltip silently never shows. Compose the two
    // trigger Slots directly onto the same <button> instead (both asChild), the
    // way profile-switcher.tsx stacks Popover/ContextMenu/Tooltip triggers.
    const trigger = (
      <DropdownMenuTrigger asChild>
        <button
          aria-label={item.accessibleLabel}
          className={cn(STATUSBAR_ACTION_CLASS, item.className)}
          data-icon-face={iconFace}
          data-slot="statusbar-action"
          disabled={item.disabled}
          type="button"
        >
          {content}
          {asimov && item.label && <ChevronDown aria-hidden className="size-3 shrink-0" data-slot="statusbar-chevron" />}
        </button>
      </DropdownMenuTrigger>
    )

    return (
      <DropdownMenu onOpenChange={setMenuOpen} open={menuOpen}>
        {item.title ? (
          <TooltipProvider delayDuration={0}>
            <Tooltip>
              <TooltipTrigger asChild>{trigger}</TooltipTrigger>
              <TooltipContent boundary="viewport">{tooltipLabel}</TooltipContent>
            </Tooltip>
          </TooltipProvider>
        ) : (
          trigger
        )}
        <DropdownMenuContent
          align={item.menuAlign ?? 'start'}
          className={cn('w-56', item.menuContent && 'p-0', item.menuClassName)}
          side="top"
          sideOffset={8}
        >
          {item.menuContent
            ? typeof item.menuContent === 'function'
              ? item.menuContent(() => setMenuOpen(false))
              : item.menuContent
            : (item.menuItems ?? [])
                .filter(menuItem => !menuItem.hidden)
                .map(menuItem => (
                  <DropdownMenuItem
                    className={cn('gap-2 text-foreground focus:bg-accent [&_svg]:size-4', menuItem.className)}
                    disabled={menuItem.disabled}
                    key={menuItem.id}
                    onSelect={() => {
                      if (menuItem.to) {
                        navigate(menuItem.to)
                      }

                      menuItem.onSelect?.()
                    }}
                  >
                    {menuItem.href ? (
                      <a
                        className="inline-flex w-full items-center gap-2"
                        href={menuItem.href}
                        rel="noreferrer"
                        target="_blank"
                      >
                        {menuItem.icon}
                        <span className="truncate">{menuItem.label}</span>
                      </a>
                    ) : (
                      <>
                        {menuItem.icon}
                        <span className="truncate">{menuItem.label}</span>
                      </>
                    )}
                  </DropdownMenuItem>
                ))}
        </DropdownMenuContent>
      </DropdownMenu>
    )
  }

  if (item.variant === 'text' && !item.onSelect && !item.to && !item.href) {
    return (
      <Tip label={tooltipLabel}>
        <div
          className={cn(
            'inline-flex h-full items-center gap-1 px-1.5 text-[0.6875rem] text-(--ui-text-tertiary)',
            item.className
          )}
        >
          {content}
        </div>
      </Tip>
    )
  }

  if (item.href || item.variant === 'link') {
    return (
      <Tip label={tooltipLabel}>
        <a className={cn(STATUSBAR_ACTION_CLASS, item.className)} data-icon-face={iconFace} data-slot="statusbar-action" href={item.href} rel="noreferrer" target="_blank">
          {content}
        </a>
      </Tip>
    )
  }

  return (
    <Tip label={tooltipLabel}>
      <button
        aria-label={item.accessibleLabel ?? (!item.label && typeof item.title === 'string' ? item.title : undefined)}
        className={cn(STATUSBAR_ACTION_CLASS, item.className)}
        data-icon-face={iconFace}
        data-slot="statusbar-action"
        disabled={item.disabled}
        onClick={event => {
          if (item.to) {
            navigate(item.to)
          }

          item.onSelect?.({ shiftKey: event.shiftKey })
        }}
        type="button"
      >
        {content}
      </button>
    </Tip>
  )
})

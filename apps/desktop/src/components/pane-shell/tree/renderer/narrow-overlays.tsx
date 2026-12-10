/**
 * Narrow-viewport edge overlays — the tree's take on the app's hover-reveal
 * collapse. Collapsible panes leave the grid below the sidebar-collapse
 * breakpoint; an edge strip (hover) or PANE_TOGGLE_REVEAL_EVENT (⌘B / ⌘G /
 * titlebar toggles route here on narrow) slides the pane OVER the layout
 * instead of squeezing it. Event reveals pin; hover reveals follow the mouse.
 */

import { useStore } from '@nanostores/react'
import { type MouseEventHandler, useCallback, useEffect, useMemo, useRef } from 'react'

import { TITLEBAR_HEIGHT } from '@/app/shell/titlebar'
import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { OrganizationBrand } from '@/components/organization-brand'
import { Codicon } from '@/components/ui/codicon'
import { PaneStripGlyph, PaneTab, PaneTabLabel, PaneTabStrip } from '@/components/ui/pane-tab'
import { ContribBoundary, ContribRender } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import type { Contribution } from '@/contrib/types'
import { useI18n } from '@/i18n'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'
import { triggerHaptic } from '@/lib/haptics'
import { cn } from '@/lib/utils'
import { $chatOnboardingSolo } from '@/store/onboarding-intro'
import { $paneStates } from '@/store/panes'
import { newBrowserTab } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'

import { PANE_TOGGLE_REVEAL_EVENT } from '../..'
import { useWindowControlsOverlap } from '../../geometry'
import { NO_PANE_GROUP } from '../../pane-visibility'
import { allPaneIds, findGroupOfPane, type LayoutNode } from '../model'
import {
  $collapsedTreeSides,
  $hiddenTreePanes,
  $layoutTree,
  $narrowPaneReveal,
  $narrowViewport,
  activateTreePane,
  asimovPaneSide,
  asimovWorkTabOrder,
  closeTabPane,
  isDefaultAsimovWorkGroup,
  setNarrowPaneReveal as setReveal
} from '../store'

import { AsimovWorkMenu } from './asimov-work-tabs'
import { KeepAlivePaneSlot, useStablePaneHosts } from './keep-alive-panes'
import { fixedTrackSize, paneChrome, type TrackContext } from './track-model'

/** The width a revealed narrow overlay sizes itself to: the SAME resolution
 *  the pane's zone uses while docked — declared max() refined by the live
 *  widthOverride of the zone's shown panes (fixedTrackSize) — so the overlay
 *  and the docked zone can never disagree. Falls back to the pane's declared
 *  `data.width` (then 18rem) when no zone claims the pane. Pure, so the
 *  regression test asserts the resolution itself (jsdom's CSSOM drops the
 *  `min()` wrapper from style.width, hiding the rendered result). */
export function narrowOverlayWidth(ctx: TrackContext, tree: LayoutNode | null, revealed: Contribution): string {
  if (!tree) {
    return paneChrome(revealed).width ?? '18rem'
  }

  const zone = findGroupOfPane(tree, revealed.id)
  const track = zone ? fixedTrackSize(zone, 'row', ctx) : null

  return track ?? paneChrome(revealed).width ?? '18rem'
}

export function NarrowOverlays({ globalHeader = false }: { globalHeader?: boolean } = {}) {
  const { t } = useI18n()
  const narrow = useStore($narrowViewport)
  const solo = useStore($chatOnboardingSolo)
  const tree = useStore($layoutTree)
  const panes = useContributions('panes')
  const paneStates = useStore($paneStates)
  const stableHosts = useStablePaneHosts()
  const hiddenPanes = useStore($hiddenTreePanes)
  const reveal = useStore($narrowPaneReveal)
  const collapsedSides = useStore($collapsedTreeSides)

  useEffect(() => () => setReveal(null), [])

  // The revealed overlay spans the full viewport height (inset-y-0 below), so
  // its tab strip starts at the top edge — under the native window controls
  // (macOS traffic lights) when the sidebar is on the left. Reserve their rect
  // the same way a docked zone does (TreeGroup's wcOverlap -> paddingTop plus
  // an absolute drag-region spacer so the band stays a window-drag target).
  const overlayRef = useRef<HTMLDivElement>(null)
  const wcOverlap = useWindowControlsOverlap(overlayRef, !globalHeader && reveal !== null)

  const onMouseLeave = useCallback<MouseEventHandler<HTMLDivElement>>(event => {
    // The overlay's chrome and its stable guest are DOM siblings, but one
    // hover boundary. Crossing between them must not dismiss an unpinned pane.
    const next = event.relatedTarget

    if (next instanceof Element && next.closest('[data-narrow-overlay], [data-pane-overlay]')) {
      return
    }

    setReveal(current => (current?.pinned ? current : null))
  }, [])

  // Own an Escape layer only while something is revealed, so Escape closes the
  // overlay only when it's the top layer (never under a dialog / edit mode).
  const revealActive = reveal !== null
  useEffect(() => (revealActive ? pushEscapeLayer(ESCAPE_PRIORITY.narrowOverlay) : undefined), [revealActive])

  const inTree = useMemo(() => new Set(tree ? allPaneIds(tree) : []), [tree])

  const inspectorGroup = globalHeader && tree ? findGroupOfPane(tree, 'files') : null

  const browserOwnsInspectorTrack =
    !!inspectorGroup &&
    !inspectorGroup.minimized &&
    inspectorGroup.active.startsWith(`${PREVIEW_TILE_PREFIX}:url:`) &&
    !hiddenPanes.has(inspectorGroup.active)

  const collapsibles = useMemo(
    // Solo adopts sidebar panes without their surrounding sidebar chrome.
    // Suppress every reveal path while those panes are intentionally hidden.
    () =>
      solo
        ? []
        : panes.filter(
            p =>
              (paneChrome(p).collapsible || (globalHeader && asimovPaneSide(p.id) === 'right')) &&
              inTree.has(p.id) &&
              !hiddenPanes.has(p.id) &&
              (globalHeader || !(browserOwnsInspectorTrack && p.id === 'files'))
          ),
    [solo, panes, inTree, hiddenPanes, browserOwnsInspectorTrack, globalHeader]
  )

  const collapsiblesRef = useRef(collapsibles)
  collapsiblesRef.current = collapsibles

  // ⌘B / ⌘G's narrow branch dispatches the app's toggle-reveal event with the
  // REAL pane id — accept those via each contribution's revealAliases.
  useEffect(() => {
    if (!narrow || solo) {
      setReveal(null)

      return
    }

    const onToggle = (event: Event) => {
      const detail = (event as CustomEvent<{ id?: string; mode?: 'close' | 'open' | 'toggle' }>).detail
      const id = detail?.id

      if (!id) {
        return
      }

      const match = collapsiblesRef.current.find(p => p.id === id || paneChrome(p).revealAliases?.includes(id))

      if (!match) {
        return
      }

      // `open`/`close` are explicit intents (programmatic reveal, titlebar show);
      // `toggle` (default) is the ⌘B/⌘G flip.
      const mode = detail?.mode ?? 'toggle'
      setReveal(current => {
        if (mode === 'open') {
          return { id: match.id, pinned: true }
        }

        if (mode === 'close') {
          return current?.id === match.id ? null : current
        }

        return current?.id === match.id && current.pinned ? null : { id: match.id, pinned: true }
      })
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || !isTopEscapeLayer(ESCAPE_PRIORITY.narrowOverlay)) {
        return
      }

      event.preventDefault()
      setReveal(null)
    }

    window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, onToggle)
    window.addEventListener('keydown', onKeyDown)

    return () => {
      window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, onToggle)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [narrow, solo])

  if (!narrow || solo || collapsibles.length === 0) {
    return null
  }

  const sideOf = (c: Contribution) =>
    (globalHeader ? asimovPaneSide(c.id) : null) ?? (paneChrome(c).placement === 'left' ? 'left' : 'right')

  const revealed = reveal ? collapsibles.find(p => p.id === reveal.id) : undefined
  const sides = [...new Set(collapsibles.map(sideOf))].filter(
    side => !(globalHeader && side === 'right' && collapsedSides.has(side))
  )

  // Size the overlay the way the pane's zone is sized while docked: declared
  // width refined by the user's drag override (fixedTrackSize), so a pane the
  // user narrowed stays narrowed here too — reading only data.width would
  // reset the overlay to the declared size on every reveal.
  const overlayWidth = revealed
    ? narrowOverlayWidth(
        { paneFor: id => panes.find(p => p.id === id), paneGone: () => false, overrides: paneStates },
        tree,
        revealed
      )
    : null

  // The revealed pane's ZONE-mates that also left the grid (the sessions zone
  // stacks SESSIONS | BOTS): the overlay mirrors the zone's tab strip so a
  // pane docked into a collapsed zone stays reachable on narrow viewports —
  // without this, only the zone's first pane ever surfaces again.
  const zonePanes = (() => {
    if (!revealed || !tree) {
      return [revealed].filter((p): p is Contribution => Boolean(p))
    }

    const zone = findGroupOfPane(tree, revealed.id)
    const mates = zone ? zone.panes.map(id => collapsibles.find(p => p.id === id)) : []
    const shown = mates.filter((p): p is Contribution => Boolean(p))

    return shown.length > 0 ? shown : [revealed]
  })()

  const asimovWorkStrip = Boolean(
    isDefaultAsimovWorkGroup(inspectorGroup) &&
    inspectorGroup &&
    revealed &&
    inspectorGroup.panes.includes(revealed.id) &&
    asimovPaneSide(revealed.id) === 'right'
  )

  const zonePaneIds = zonePanes.map(pane => pane.id)
  const hasSessions = zonePanes.some(pane => pane.id === 'sessions')
  const asimovSessionsOverlay = hasSessions && globalHeader
  const showSessionsHeader = hasSessions && !globalHeader
  const sessions = globalHeader ? collapsibles.find(p => p.id === 'sessions') : undefined
  // The branded row must clear the fixed app controls even when the native
  // controls do not overlap the sidebar.
  const topInset = Math.max(wcOverlap ? wcOverlap.y + wcOverlap.height : 0, showSessionsHeader ? TITLEBAR_HEIGHT : 0)

  return (
    <>
      {/* Hover-intent strips on each edge that has a collapsed pane. */}
      {sides.map(side => (
        <div
          className={cn('absolute inset-y-0 z-30 w-1.5', side === 'left' ? 'left-0' : 'right-0')}
          key={side}
          onMouseEnter={() => {
            const first = collapsibles.find(p => sideOf(p) === side)

            if (first) {
              setReveal(current => (current?.pinned ? current : { id: first.id, pinned: false }))
            }
          }}
        />
      ))}

      {sessions && !hasSessions && (
        <div
          className={cn('absolute top-0 z-30 bg-(--ui-bg-sidebar)', sideOf(sessions) === 'left' ? 'left-0' : 'right-0')}
          data-sessions-rail-fallback=""
        >
          <PaneStripGlyph
            icon={<TitlebarIcon name="layout-sidebar-left" />}
            label={t.titlebar.showSidebar}
            onSelect={() => setReveal({ id: sessions.id, pinned: true })}
          />
        </div>
      )}
      {revealed && (
        <div
          className={cn(
            'absolute inset-y-0 z-40 flex flex-col overflow-hidden bg-(--ui-sidebar-surface-background) shadow-2xl',
            sideOf(revealed) === 'left'
              ? 'left-0 border-r border-(--ui-stroke-secondary)'
              : 'right-0 border-l border-(--ui-stroke-secondary)',
            // Align the overlay's fold cell with the docked rail's outer inset and frame.
            asimovSessionsOverlay && (sideOf(revealed) === 'left' ? 'left-2 border-l' : 'right-2 border-r'),
            asimovSessionsOverlay && 'top-2 bottom-0 border-t border-(--ui-stroke-secondary)',
            asimovWorkStrip &&
              'top-2 right-2 bottom-0 border border-(--ui-stroke-secondary) rounded-(--dt-radius-panel) shadow-none'
          )}
          data-asimov-sessions-overlay={asimovSessionsOverlay || undefined}
          data-asimov-work-card={asimovWorkStrip || undefined}
          // Floats OVER the layout, so under glass its surface must mask the
          // panes beneath it — a see-through overlay reads as text bleeding
          // through text. Contract: `[data-glass-opaque]` in styles.css.
          data-glass-opaque=""
          data-narrow-overlay={revealed.id}
          data-zone-header={asimovWorkStrip || undefined}
          onMouseLeave={onMouseLeave}
          ref={overlayRef}
          // Match the pane's docked width (sessions ~237px, files its rail
          // width) instead of a fat fixed 20rem — capped for tiny screens.
          style={{
            paddingTop: topInset || undefined,
            width: `min(${overlayWidth}, 85vw)`
          }}
        >
          {wcOverlap && (
            <div
              aria-hidden="true"
              className="pointer-events-none absolute z-10 [-webkit-app-region:drag]"
              style={{ height: wcOverlap.height, left: wcOverlap.x, top: wcOverlap.y, width: wcOverlap.width }}
            />
          )}
          {showSessionsHeader && (
            <div
              className="flex min-h-10 shrink-0 items-center justify-between gap-2 px-2 py-1 [-webkit-app-region:drag]"
              data-narrow-sessions-header=""
              data-window-drag-handle=""
            >
              <OrganizationBrand compact markClassName="size-8" />
              <PaneStripGlyph
                icon={<TitlebarIcon name="layout-sidebar-left" />}
                label={t.titlebar.hideSidebar}
                onSelect={() => {
                  triggerHaptic('tap')
                  setReveal(null)
                }}
              />
            </div>
          )}
          {/* Zone-mates share the overlay through the zone's own tab strip
              (SESSIONS | BOTS) — a lone pane keeps the stripless form. */}
          {(zonePanes.length > 1 || asimovWorkStrip || asimovSessionsOverlay) && (
            <PaneTabStrip
              data-sessions-rail-tabs={hasSessions || undefined}
              leading={asimovWorkStrip && <AsimovWorkMenu panes={zonePaneIds} />}
              trailing={
                asimovWorkStrip ? (
                  <PaneStripGlyph
                    icon={<Codicon name="add" size="0.8125rem" />}
                    label={t.zones.newTab}
                    onSelect={() => newBrowserTab()}
                  />
                ) : (
                  globalHeader &&
                  hasSessions && (
                    <div className="grid size-9 shrink-0 place-items-center">
                      <PaneStripGlyph
                        expanded
                        icon={<TitlebarIcon name="layout-sidebar-left" />}
                        label={t.titlebar.hideSidebar}
                        onSelect={() => {
                          setReveal(null)
                          requestAnimationFrame(() => {
                            document
                              .querySelector<HTMLElement>('[data-asimov-sessions-rail] button[aria-expanded="false"]')
                              ?.focus()
                          })
                        }}
                      />
                    </div>
                  )
                )
              }
            >
              {(asimovWorkStrip ? asimovWorkTabOrder(zonePaneIds) : zonePaneIds).map(id => {
                const pane = zonePanes.find(candidate => candidate.id === id)

                if (!pane) {
                  return null
                }

                const select = () => {
                  if (globalHeader && tree) {
                    const group = findGroupOfPane(tree, pane.id)

                    if (group) {
                      activateTreePane(group.id, pane.id)
                    }
                  }

                  setReveal(current => ({ id: pane.id, pinned: current?.pinned ?? false }))
                }

                return (
                  <PaneTab
                    active={pane.id === revealed.id}
                    aria-selected={pane.id === revealed.id}
                    data-narrow-overlay-tab={pane.id}
                    key={pane.id}
                    onClose={asimovWorkStrip ? () => closeTabPane(pane.id) : undefined}
                    onKeyDown={event => {
                      if (event.target === event.currentTarget && (event.key === 'Enter' || event.key === ' ')) {
                        event.preventDefault()
                        select()
                      }
                    }}
                    onPointerDown={event => {
                      if (event.button === 0) {
                        event.preventDefault()
                        select()
                      }
                    }}
                    role="tab"
                    tabIndex={0}
                  >
                    <PaneTabLabel>{paneChrome(pane).tabTitle?.() ?? pane.title ?? pane.id}</PaneTabLabel>
                  </PaneTab>
                )
              })}
            </PaneTabStrip>
          )}
          {stableHosts && paneChrome(revealed).lifecycleKeepAlive ? (
            <div className="relative min-h-0 min-w-0 flex-1">
              <KeepAlivePaneSlot
                groupId={(tree && findGroupOfPane(tree, revealed.id)?.id) || NO_PANE_GROUP}
                headerVisible={zonePanes.length > 1 || asimovWorkStrip}
                onMouseLeave={onMouseLeave}
                overlay
                paneId={revealed.id}
                visible
              />
            </div>
          ) : (
            <ContribBoundary id={revealed.id}>
              {revealed.render && <ContribRender render={revealed.render} />}
            </ContribBoundary>
          )}
        </div>
      )}
    </>
  )
}

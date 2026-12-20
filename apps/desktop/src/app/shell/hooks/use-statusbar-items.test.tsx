import { act, renderHook, waitFor } from '@testing-library/react'
import type { WritableAtom } from 'nanostores'
import { isValidElement, type ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { SIDEBAR_NAV_AREA } from '@/app/routes'
import type { StatusbarItem } from '@/app/shell/statusbar-controls'
import { createBrowserWorkspaceHost } from '@/browser-workspace-host'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import type * as DesktopFs from '@/lib/desktop-fs'
import { AsimovIconContext, Zap } from '@/lib/icons'
import { installRendererHost } from '@/renderer-host'
import { $approvalModes } from '@/store/approval-mode'
import { $freeTierStatus } from '@/store/free-tier'
import * as gateways from '@/store/gateway'
import { INTERFACE_MODES, setInterfaceMode } from '@/store/interface-mode'
import { markOnboardingDecided, setOnboardingSurfaceActive } from '@/store/onboarding-presence'
import {
  $connection,
  $currentCwd,
  $selectedStoredSessionId,
  $sessions,
  $sessionStartedAt,
  $tileSessionFocusStartedAt,
  setActiveSessionId
} from '@/store/session'
import { $focusedTreePaneId as $focusedTreePaneIdMock } from '@/store/session-focus'
import { $sessionStates, $sessionTiles } from '@/store/session-states'
import { $statusbarVisible } from '@/store/statusbar-prefs'
import { $desktopVersion, $updateStatus } from '@/store/updates'
import type { FreeTierStatus } from '@/types/hermes'

import { useStatusbarItems } from './use-statusbar-items'

// The mock above replaces the computed store with a writable atom.
const $focusedTreePaneId = $focusedTreePaneIdMock as unknown as WritableAtom<null | string>

const selectDesktopPaths = vi.hoisted(() => vi.fn<(options?: unknown) => Promise<string[]>>())

vi.mock('@/lib/desktop-fs', async importOriginal => ({
  ...(await importOriginal<typeof DesktopFs>()),
  selectDesktopPaths
}))

// The focused pane is derived from the layout tree; a settable atom stands in
// so a test can focus a tile without building a pane tree.
vi.mock('@/store/session-focus', async () => {
  const { atom, computed } = await import('nanostores')
  const { $selectedStoredSessionId } = await import('@/store/session')

  // The focused pane is derived from the layout tree; a settable atom stands
  // in so a test can focus a tile without building a pane tree.
  const $focusedTreePaneId = atom<null | string>(null)

  // The preview store (reached via session-states) derives $visiblePreviewTabs
  // from $focusedStoredSessionId at import time, and the timer tests depend on
  // the REAL derivation (tile focus overrides the primary selection), so the
  // mock mirrors session-focus's shape instead of stubbing a static atom.
  const TILE_PANE_PREFIX = 'session-tile:'

  return {
    $focusedTreePaneId,
    $focusedSessionIsTile: computed($focusedTreePaneId, active => Boolean(active?.startsWith(TILE_PANE_PREFIX))),
    $focusedStoredSessionId: computed([$focusedTreePaneId, $selectedStoredSessionId], (active, selected) =>
      active?.startsWith(TILE_PANE_PREFIX) ? active.slice(TILE_PANE_PREFIX.length) : selected
    )
  }
})

// $focusedStoredSessionId derives from the LAYOUT TREE ($activeTreeGroup +
// $layoutTree), not from session-focus's pane atom: focusing a tile means the
// main zone's active pane IS that tile. Drive the tree the same way.
const MAIN_GROUP_ID = 'statusbar-test-main'

function focusPane(storedId: null | string): void {
  const tilePane = storedId ? `session-tile:${storedId}` : null

  $layoutTree.set(
    tilePane
      ? group(['workspace', tilePane], { active: tilePane, id: MAIN_GROUP_ID })
      : group(['workspace'], { active: 'workspace', id: MAIN_GROUP_ID })
  )
  noteActiveTreeGroup(MAIN_GROUP_ID)
  $focusedTreePaneId.set(tilePane)
}

const wrapper = ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter>

function renderStatusbarItems(
  changeSessionCwd: (cwd: string, sessionId?: string) => Promise<void> = async () => {},
  asimov = false,
  extraLeftItems: StatusbarItem[] = []
) {
  const { result } = renderHook(
    () =>
      useStatusbarItems({
        agentsOpen: false,
        changeSessionCwd,
        chatOpen: true,
        commandCenterOpen: false,
        extraLeftItems,
        extraRightItems: [],
        freshDraftReady: false,
        gatewayState: 'ready',
        inferenceStatus: null,
        openAgents: () => {},
        openCommandCenterSection: () => {},
        requestGateway: async () => undefined as never,
        statusSnapshot: null,
        toggleCommandCenter: () => {}
      }),
    {
      wrapper: ({ children }: { children: ReactNode }) => (
        <MemoryRouter>
          <AsimovIconContext.Provider value={asimov}>{children}</AsimovIconContext.Provider>
        </MemoryRouter>
      )
    }
  )

  return result.current
}

function workspaceMenu(changeSessionCwd?: (cwd: string, sessionId?: string) => Promise<void>) {
  const workspace = renderStatusbarItems(changeSessionCwd).leftStatusbarItems.find(item => item.id === 'workspace-cwd')

  return (workspace?.menuItems ?? []).filter(item => !item.hidden)
}

function workspaceMenuIds(): string[] {
  return workspaceMenu().map(item => item.id)
}

afterEach(() => {
  $connection.set(null)
  $currentCwd.set('')
  $sessionTiles.set([])
  focusPane(null)
  $selectedStoredSessionId.set(null)
  $sessions.set([])
  $sessionStartedAt.set(null)
  $tileSessionFocusStartedAt.set(null)
  $desktopVersion.set(null)
  $updateStatus.set(null)
})

describe('statusbar update channel vocabulary', () => {
  it.each([
    { semantierUi: true, appVersion: '0.0.162' },
    { semantierUi: false, appVersion: 'git.3a5a3c8.dirty' }
  ])('shows the client version without a decorative hash icon ($appVersion)', ({ semantierUi, appVersion }) => {
    vi.stubGlobal('hermesDesktop', { semantierUi })

    try {
      $desktopVersion.set({
        appVersion,
        electronVersion: '37',
        hermesRoot: '/h',
        nodeVersion: '22',
        platform: 'win32'
      })
      const version = renderStatusbarItems().statusbarItems.find(item => item.id === 'version-client')
      expect(version?.label).toBe(`v${appVersion}`)
      expect(version?.icon).toBeUndefined()
      expect(version?.onSelect).toBeTypeOf('function')
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('names a stable release update without presenting its commit distance', () => {
    act(() => {
      $desktopVersion.set({
        appVersion: '0.21.6',
        electronVersion: '37',
        hermesRoot: '/h',
        nodeVersion: '22',
        platform: 'linux'
      })
      $updateStatus.set({
        behind: 4,
        channel: 'stable',
        latestTag: 'v0.21.7',
        supported: true,
        updateAvailable: true
      })
    })

    const version = renderStatusbarItems().statusbarItems.find(item => item.id === 'version-client')

    expect(version?.label).toBe('v0.21.6 (update)')
    expect(version?.title).toContain('v0.21.7 is available')
  })

  it('names a stable release older than the checkout as a rollback', () => {
    act(() => {
      $desktopVersion.set({
        appVersion: '0.21.7',
        electronVersion: '37',
        hermesRoot: '/h',
        nodeVersion: '22',
        platform: 'linux'
      })
      $updateStatus.set({
        behind: -1,
        channel: 'stable',
        rollback: true,
        sourceVersion: '0.21.7',
        supported: true,
        updateAvailable: true
      })
    })

    const version = renderStatusbarItems().statusbarItems.find(item => item.id === 'version-client')

    expect(version?.title).toContain(en.settings.about.channel.rollbackBody('v0.21.7'))
    expect(version?.title).not.toContain(en.shell.statusbar.update)
  })
})

it('places Settings and Agent configuration under the account popup and removes duplicate Semantier footer avatars', () => {
  vi.stubGlobal('hermesDesktop', { semantierUi: true })

  const dispose = registry.register({
    area: SIDEBAR_NAV_AREA,
    data: { codicon: 'person', label: 'Profiles', path: '/profiles' },
    id: 'test-settings-profiles'
  })

  try {
    const items = renderStatusbarItems(undefined, true, [{ id: 'hermes-bots:main-agent-profile', render: () => <span>Agent profile</span> }]).leftStatusbarItems
    const account = items.find(item => item.id === 'account-menu')
    const settings = items.find(item => item.id === 'settings')

    expect(account?.render).toBeTypeOf('function')
    const accountMenu = account?.render?.() as React.ReactElement<{ settingsItems: Array<{ id: string; to: string }> }>
    expect(accountMenu.props.settingsItems.map(item => [item.id, item.to])).toEqual([
      ['configuration-center', '/settings'],
      ['billing', '/settings?tab=billing'],
      ['agent-configuration', '/profiles'],
      ['messaging', '/messaging']
    ])
    expect(items.some(item => item.id === 'main-agent-profile')).toBe(false)
    expect(settings?.hidden).toBe(true)
    expect(items.find(item => item.id === 'gateway-health')?.hidden).toBe(true)
    expect(items.find(item => item.id === 'hud')).toBeDefined()
    expect(items.find(item => item.id === 'layout-menu')?.hidden).toBe(false)
  } finally {
    dispose()
    vi.unstubAllGlobals()
  }
})

describe('statusbar workspace menu — "Open containing folder"', () => {
  it('offers reveal for a local workspace and hides it when the connection is remote', () => {
    $currentCwd.set('/home/me/project')
    $connection.set({ mode: 'local' } as never)
    expect(workspaceMenuIds()).toContain('reveal-workspace-finder')

    $connection.set({ mode: 'remote' } as never)
    expect(workspaceMenuIds()).not.toContain('reveal-workspace-finder')
  })

  // The reporter's topology (#115167): the window's primary is local but the
  // focused tile is a Connections-tagged session on a remote gateway. The gate
  // follows the FOCUSED session's owner, not the window's primary.
  it('hides reveal for a focused remote tile inside a local-primary window', () => {
    $connection.set({ mode: 'local' } as never)
    $selectedStoredSessionId.set('primary-local')
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: 'conn-remote', mode: 'remote', profile: 'default' },
        storedSessionId: 'tile-remote'
      }
    ])
    focusPane('tile-remote')
    // A focused tile never inherits the primary's cwd; its stored row carries it.
    $sessions.set([{ cwd: '/srv/bot/workspace', id: 'tile-remote' }] as never)

    expect(workspaceMenuIds()).toContain('copy-workspace-path')
    expect(workspaceMenuIds()).not.toContain('reveal-workspace-finder')
  })
})

describe('statusbar workspace menu — change working directory', () => {
  it('re-homes the primary chat through the picker', async () => {
    const changeSessionCwd = vi.fn(async () => {})
    selectDesktopPaths.mockResolvedValueOnce(['/opt/data/profiles/austin'])
    $currentCwd.set('/opt/data')

    const item = workspaceMenu(changeSessionCwd).find(menuItem => menuItem.id === 'change-workspace-path')
    item?.onSelect?.()

    await vi.waitFor(() => expect(changeSessionCwd).toHaveBeenCalledWith('/opt/data/profiles/austin', undefined))
    expect(selectDesktopPaths).toHaveBeenCalledWith(
      expect.objectContaining({ defaultPath: '/opt/data', directories: true })
    )
  })

  it("targets a focused tile's own runtime, and is absent for a cold tile or another gateway's tile", async () => {
    const changeSessionCwd = vi.fn(async () => {})
    selectDesktopPaths.mockResolvedValueOnce(['/srv/bot'])
    $selectedStoredSessionId.set('primary')
    $sessions.set([{ cwd: '/opt/data', id: 'tile' }] as never)
    $sessionTiles.set([
      { ownerRoute: { connectionId: null, mode: 'local', profile: 'austin' }, storedSessionId: 'tile' }
    ] as never)
    focusPane('tile')

    expect(workspaceMenuIds()).not.toContain('change-workspace-path')

    $sessionTiles.set([
      {
        ownerRoute: { connectionId: null, mode: 'local', profile: 'austin' },
        runtimeId: 'tile-rt',
        storedSessionId: 'tile'
      }
    ] as never)
    workspaceMenu(changeSessionCwd)
      .find(menuItem => menuItem.id === 'change-workspace-path')
      ?.onSelect?.()
    await vi.waitFor(() => expect(changeSessionCwd).toHaveBeenCalledWith('/srv/bot', 'tile-rt'))

    $sessions.set([{ connection_id: 'conn-remote', cwd: '/opt/data', id: 'tile' }] as never)
    expect(workspaceMenuIds()).not.toContain('change-workspace-path')
  })
})

const statusbarOptions = {
  agentsOpen: false,
  changeSessionCwd: async () => {},
  chatOpen: true,
  commandCenterOpen: false,
  extraLeftItems: [],
  extraRightItems: [],
  freshDraftReady: false,
  gatewayState: 'ready' as const,
  inferenceStatus: null,
  openAgents: () => {},
  openCommandCenterSection: () => {},
  requestGateway: async () => undefined as never,
  statusSnapshot: null,
  toggleCommandCenter: () => {}
}

it('keeps shared controls together in the browser footer without native account or HUD actions', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const uninstall = installRendererHost(createBrowserWorkspaceHost())
  const previousModes = $approvalModes.get()
  const request = vi.spyOn(gateways, 'requestGatewayForProfile').mockResolvedValue({ value: 'off' })

  const { result, unmount } = renderHook(() => useStatusbarItems({ ...statusbarOptions, gatewayState: 'open' }), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <MemoryRouter>
        <AsimovIconContext.Provider value>{children}</AsimovIconContext.Provider>
      </MemoryRouter>
    )
  })

  try {
    const left = () => result.current.leftStatusbarItems.filter(item => !item.hidden)
    const approval = () => left().find(item => item.id === 'approval-mode')

    await waitFor(() => expect(approval()?.label).toBe('Full Auto'))
    const icon = approval()?.icon
    expect(isValidElement(icon) && icon.type).toBe(Zap)
    expect(approval()?.className).toBeUndefined()
    expect(left().map(item => item.id)).toEqual(expect.arrayContaining(['theme', 'layout-menu']))
    expect(left().some(item => item.id === 'account-menu' || item.id === 'hud')).toBe(false)
    expect(result.current.statusbarItems.some(item => item.id === 'approval-mode' && !item.hidden)).toBe(false)
  } finally {
    unmount()
    request.mockRestore()
    $approvalModes.set(previousModes)
    uninstall()
    vi.unstubAllGlobals()
  }
})

function sessionTimerItem() {
  const { result } = renderHook(() => useStatusbarItems(statusbarOptions), { wrapper })

  return result.current.statusbarItems.find(item => item.id === 'session-timer')
}

function timerSince(item: ReturnType<typeof sessionTimerItem>): number | null {
  return isValidElement<{ since: number | null }>(item?.detail) ? item.detail.props.since : null
}

describe('statusbar session timer — focused since (#103123)', () => {
  const dayOldRowSeconds = 1_700_000_000

  it('uses the primary focus stamp, not the row age, and labels it so a long value is not a turn', () => {
    $selectedStoredSessionId.set('primary')
    $sessionStartedAt.set(4_000)
    $sessions.set([{ id: 'primary', started_at: dayOldRowSeconds }] as never)
    focusPane(null)

    const item = sessionTimerItem()

    expect(timerSince(item)).toBe(4_000)
    expect(item?.label).toBe('Focused for')
    expect(item?.title).toMatch(/not how long a turn/)
  })

  it('stamps tile focus instead of the day-old row, on the same labeled item', () => {
    const before = Date.now()

    $selectedStoredSessionId.set('primary')
    $sessionStartedAt.set(4_000)
    $sessions.set([{ id: 'tile-old', started_at: dayOldRowSeconds }] as never)
    focusPane('tile-old')

    const item = sessionTimerItem()
    const since = timerSince(item)

    expect(since).toBeGreaterThanOrEqual(before)
    expect(since).toBeLessThanOrEqual(Date.now())
    expect(since).not.toBe(dayOldRowSeconds * 1000)
    expect(since).not.toBe(4_000)
    expect(item?.label).toBe('Focused for')
    expect(item?.hidden).toBeFalsy()
  })

  it('re-stamps when the same tile is focused again after primary', () => {
    const now = vi.spyOn(Date, 'now')

    $selectedStoredSessionId.set('primary')
    now.mockReturnValue(10_000)
    focusPane('tile-old')
    expect($tileSessionFocusStartedAt.get()).toEqual({ since: 10_000, storedId: 'tile-old' })

    now.mockReturnValue(20_000)
    focusPane(null)
    expect($tileSessionFocusStartedAt.get()?.since).toBe(10_000)

    now.mockReturnValue(30_000)
    focusPane('tile-old')
    expect($tileSessionFocusStartedAt.get()).toEqual({ since: 30_000, storedId: 'tile-old' })

    now.mockRestore()
  })

  it('hides the item when a focused tile has no focus stamp', () => {
    $selectedStoredSessionId.set('primary')
    $sessionStartedAt.set(4_000)
    $sessions.set([{ id: 'tile-old', started_at: dayOldRowSeconds }] as never)
    focusPane('tile-old')
    $tileSessionFocusStartedAt.set(null)

    const item = sessionTimerItem()

    expect(timerSince(item)).toBeNull()
    expect(item?.hidden).toBe(true)
  })
})

describe('useStatusbarItems session timer — runtime cache anchor', () => {
  it("anchors a focused branch tile to its runtime cache instead of the parent's stored age", () => {
    const parentRowStartedAt = 1_600_000_000
    const branchRuntimeStartedAt = 1_800_000_000_000

    // The branch is a live runtime on the focused tile; its slice carries the
    // runtime's own start, which must win over the parent row's stored age.
    setActiveSessionId('branch-runtime')
    $selectedStoredSessionId.set('parent-stored')
    $sessionStartedAt.set(1_700_000_000_000)
    $sessions.set([
      { id: 'parent-stored', started_at: parentRowStartedAt },
      { id: 'branch-stored', parent_session_id: 'parent-stored', started_at: parentRowStartedAt }
    ] as never)
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: null, mode: 'local', profile: 'default' },
        runtimeId: 'branch-runtime',
        storedSessionId: 'branch-stored'
      }
    ] as never)
    $sessionStates.set({
      'branch-runtime': { ...createClientSessionState('branch-stored'), runtimeStartedAt: branchRuntimeStartedAt }
    } as never)
    focusPane('branch-stored')

    const item = sessionTimerItem()
    const since = timerSince(item)

    expect(since).toBe(branchRuntimeStartedAt)
    expect(since).not.toBe(parentRowStartedAt * 1000)
  })
})

// The statusbar chip is a free-tier user's standing way in to a sign-in, and
// an interface mode decides whether the bar is mounted at all. Whatever a mode
// rests, a signed-out free-tier user keeps one visible Sign in.
describe('free-tier Sign in in every interface mode', () => {
  const freeTier = (available: boolean): FreeTierStatus => ({
    available,
    enabled: true,
    has_guest: available,
    label: 'Nous · free tier',
    model: 'nous/welcome',
    notice_pending: false
  })

  function signInChipVisible(): boolean {
    const { leftStatusbarItems, statusbarItems } = renderStatusbarItems()
    const chip = [...leftStatusbarItems, ...statusbarItems].find(item => item.id === 'free-tier')

    return $statusbarVisible.get() && chip !== undefined && !chip.hidden
  }

  beforeEach(() => markOnboardingDecided())

  afterEach(() => {
    $freeTierStatus.set(null)
    setOnboardingSurfaceActive('onboarding', false)
    setInterfaceMode('advanced')
  })

  it.each(INTERFACE_MODES)('shows the Sign in chip to a signed-out free-tier user in %s mode', mode => {
    setInterfaceMode(mode)
    $freeTierStatus.set(freeTier(true))

    expect(signInChipVisible()).toBe(true)
  })

  it('lets Simple rest the bar again once the user has signed in', () => {
    setInterfaceMode('simple')
    $freeTierStatus.set(freeTier(true))
    expect($statusbarVisible.get()).toBe(true)

    $freeTierStatus.set(freeTier(false))
    expect($statusbarVisible.get()).toBe(false)
  })

  it('holds the chip while onboarding is open and brings it back after', () => {
    $freeTierStatus.set(freeTier(true))
    setOnboardingSurfaceActive('onboarding', true)
    expect(signInChipVisible()).toBe(false)

    setOnboardingSurfaceActive('onboarding', false)
    expect(signInChipVisible()).toBe(true)
  })
})

it('derives the environment treatment from connection and inference separately', () => {
  vi.stubGlobal('hermesDesktop', { semantierUi: true })

  const asimovWrapper = ({ children }: { children: ReactNode }) => (
    <MemoryRouter>
      <AsimovIconContext.Provider value>{children}</AsimovIconContext.Provider>
    </MemoryRouter>
  )

  const initialProps: Pick<Parameters<typeof useStatusbarItems>[0], 'gatewayState' | 'inferenceStatus'> = {
    gatewayState: 'connecting',
    inferenceStatus: null
  }

  const { result, rerender, unmount } = renderHook(input => useStatusbarItems({ ...statusbarOptions, ...input }), {
    initialProps,
    wrapper: asimovWrapper
  })

  const environment = () => {
    const trigger = result.current.leftStatusbarItems.find(item => item.id === 'gateway-switcher')?.render?.()

    if (!isValidElement<{ environmentTone: string; readiness: string }>(trigger)) {
      throw new Error('Missing environment switcher')
    }

    return trigger.props
  }

  try {
    expect(environment().environmentTone).toBe('connecting')
    rerender({ gatewayState: 'open', inferenceStatus: null })
    expect(environment().environmentTone).toBe('neutral')
    expect(environment().readiness).toBe('Connected · Checking inference')
    rerender({ gatewayState: 'open', inferenceStatus: { ready: false, reason: 'Provider unavailable', source: 'runtime_check', checksDisagree: true } })
    expect(environment().environmentTone).toBe('warning')
    rerender({ gatewayState: 'disconnected', inferenceStatus: null })
    expect(environment().environmentTone).toBe('error')
    rerender({ gatewayState: 'open', inferenceStatus: { ready: true, reason: null, source: 'runtime_check', checksDisagree: false } })
    expect(environment().environmentTone).toBe('neutral')
  } finally {
    unmount()
    vi.unstubAllGlobals()
  }
})

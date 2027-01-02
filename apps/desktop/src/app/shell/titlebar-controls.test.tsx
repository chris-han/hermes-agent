// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, renderHook, screen, within } from '@testing-library/react'
import { useEffect } from 'react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useSidebarNavigation } from '@/app/chat/sidebar/use-sidebar-navigation'
import { PALETTE_AREA, usePaletteContributions } from '@/app/command-palette/contrib'
import { createBrowserWorkspaceHost } from '@/browser-workspace-host'
import { createPluginContext } from '@/contrib/plugin'
import { registry } from '@/contrib/registry'
import { discoverControls, observeControl, resolveControl } from '@/contrib/semantic-controls'
import { I18nProvider } from '@/i18n'
import { AsimovIconContext } from '@/lib/icons'
import { installRendererHost } from '@/renderer-host'
import { $connection } from '@/store/session'
import { setTitlebarAppActionsSide } from '@/store/titlebar-app-actions'

import { ROUTES_AREA, SIDEBAR_NAV_AREA } from '../routes'

import { TITLEBAR_CHROME_CHANGED_EVENT } from './titlebar'
import { TitlebarControls, type TitlebarTool } from './titlebar-controls'
import { LaneToggleIcon } from './titlebar-icon'

const PLUGIN_TOOL: TitlebarTool = { icon: <span />, id: 'plugin-tool', label: 'plugin tool' }

let navigateTo: (to: string) => void = () => {}

function NavigateProbe() {
  navigateTo = useNavigate()

  return null
}

function renderControls(pathname: string, props?: { asimov?: boolean; leftTools?: TitlebarTool[]; tools?: TitlebarTool[] }, locale = 'en') {
  return render(
    <MemoryRouter initialEntries={[pathname]}>
      <I18nProvider configClient={null} initialLocale={locale}>
        <AsimovIconContext.Provider value={props?.asimov ?? false}>
          <NavigateProbe />
          <TitlebarControls leftTools={props?.leftTools} onOpenSettings={() => {}} tools={props?.tools} />
        </AsimovIconContext.Provider>
      </I18nProvider>
    </MemoryRouter>
  )
}

const windowControls = () => screen.queryByLabelText('Window controls')
const appControls = () => screen.queryByLabelText('App controls')
const pluginChrome = () => screen.queryByText('plugin-chrome')
const pluginTool = () => screen.queryByLabelText('plugin tool')

describe('TitlebarControls fixed clusters', () => {
  let dispose: () => void

  beforeEach(() => {
    dispose = registry.registerMany([
      {
        area: ROUTES_AREA,
        data: { path: '/kanban' },
        id: 'test-kanban-route',
        render: () => null
      },
      {
        area: ROUTES_AREA,
        data: { path: '/plain' },
        id: 'test-plain-route',
        render: () => null
      }
    ])
  })

  afterEach(() => {
    dispose()
    cleanup()
  })

  it('keeps the app clusters on a contributed page that mounts no titlebar chrome', () => {
    renderControls('/plain')

    expect(windowControls()).not.toBeNull()
    expect(appControls()).not.toBeNull()
  })

  it('exposes the mounted sidebar action and observes the same state change as a manual click', () => {
    renderControls('/demo', { asimov: true })
    const button = screen.getByRole('button', { name: 'Hide sidebar' })
    const rect = vi.spyOn(button, 'getBoundingClientRect').mockReturnValue(new DOMRect(200, 4, 30, 30))
    Object.defineProperty(globalThis.document, 'elementFromPoint', { configurable: true, value: () => button })

    try {
      const [before] = discoverControls()
      expect(before).toMatchObject({ name: 'Hide sidebar', value: 'open' })
      expect(before.help).toBeTruthy()
      act(() => { resolveControl(before)?.run?.() })
      expect(button.getAttribute('aria-pressed')).toBe('false')
      const closed = observeControl(before.id)!
      expect(closed).toMatchObject({ value: 'closed', ref: before.ref, name: 'Show sidebar' })
      expect(resolveControl(before)).toBeUndefined()
      rect.mockReturnValue(new DOMRect(500, 18, 30, 30))
      fireEvent.click(button)
      expect(observeControl(before.id)).toMatchObject({ value: 'open', ref: before.ref })
      expect(resolveControl(before)).toBeUndefined()
      expect(button.getAttribute('aria-pressed')).toBe('true')
    } finally {
      rect.mockRestore()
      Reflect.deleteProperty(globalThis.document, 'elementFromPoint')
    }
  })

  it('keeps the positional left toggle in the fixed application header slot', () => {
    renderControls('/', { asimov: true })

    const slot = globalThis.document.querySelector<HTMLElement>('[data-titlebar-left-slot]')

    expect(slot).not.toBeNull()
    expect(slot?.style.width).toBe('calc(var(--workspace-left-seam, calc(var(--titlebar-controls-left) + 225px)) - var(--titlebar-controls-left))')
    const leftToggle = within(slot!).getByLabelText('Hide sidebar')
    expect(leftToggle.getAttribute('aria-pressed')).toBe('true')
    expect(leftToggle.querySelector('[data-asimov-lane-fill="left"]')?.getAttribute('data-open')).toBe('true')

    expect(document.querySelector('[data-titlebar-lane-divider]')).toBeNull()

    const rightIndicator = document.querySelector<HTMLElement>('[data-asimov-lane-indicator="right"]')
    expect(rightIndicator?.parentElement?.getAttribute('aria-pressed')).toBe(rightIndicator?.dataset.open)
    expect(rightIndicator?.querySelector('[data-asimov-lane-fill="right"]')?.getAttribute('data-open')).toBe(rightIndicator?.dataset.open)
  })

  it('moves supported capability destinations into the Semantier Capabilities menu in canonical order', async () => {
    const originalBridge = window.hermesDesktop
    window.hermesDesktop = { ...originalBridge, semantierUi: true }

    try {
      renderControls('/capabilities?tab=toolsets', { asimov: true })
      fireEvent.pointerDown(screen.getByRole('button', { name: 'Capabilities' }), { button: 0, pointerType: 'mouse' })

      const menu = await screen.findByRole('menu')
      const items = within(menu).getAllByRole('menuitem').map(item => item.textContent)
      expect(items).toEqual(['Skills', 'Tools', 'Plugins', 'Connectors', 'Skill Marketplace'])
      expect(within(menu).getByRole('menuitem', { name: 'Tools' }).getAttribute('aria-current')).toBe('page')

      fireEvent.click(within(menu).getByRole('menuitem', { name: 'Skills' }))
      fireEvent.pointerDown(screen.getByRole('button', { name: 'Capabilities' }), { button: 0, pointerType: 'mouse' })
      const reopenedMenu = await screen.findByRole('menu')
      expect(within(reopenedMenu).getByRole('menuitem', { name: 'Skills' }).getAttribute('aria-current')).toBe('page')
    } finally {
      window.hermesDesktop = originalBridge
    }
  })

  it.each(['native', 'workspace'])('shows exactly one canonical Tender entry in the %s host', async (host) => {
    const uninstallHost = installRendererHost({
      ...createBrowserWorkspaceHost(),
      ...(host === 'workspace' ? { workspaceNavigation: { applicationPaths: ['/tender-case-review'], sidebarTitle: ({ fallback }) => <>{fallback}</> } } : {})
    })
    const disposeNav = registry.registerMany([
      { area: SIDEBAR_NAV_AREA, id: 'asset-nav', data: { path: '/knowledge-assets', label: 'My Assets' } },
    ])

    const application = createPluginContext('tender-example', undefined, {
      scope: { userId: 'u', organizationId: 'o', workspaceId: 'w' }, authorize: async () => true,
      application: { routes: ['/tender-case-review'], revision: 'fixture-generation', operations: [] }
    })
    const disposeApp = application.register({ area: SIDEBAR_NAV_AREA, id: 'canonical-tender-nav', data: { path: '/tender-case-review', label: 'Tender Law' } })
    try {
      const nav = renderHook(() => useSidebarNavigation('advanced'))
      expect(nav.result.current.map(item => item.route)).not.toContain('/tender-law-review')
      expect(nav.result.current.filter(item => item.route === '/tender-case-review')).toHaveLength(1)
      expect(registry.getArea(ROUTES_AREA).some(entry => entry.id === 'historical-tender-route')).toBe(false)
      renderControls('/tender-case-review', { asimov: true })
      expect(screen.getByRole('button', { name: 'Applications' }).getAttribute('aria-current')).toBe('page')
      fireEvent.pointerDown(screen.getByRole('button', { name: 'Knowledge' }), { button: 0, pointerType: 'mouse' })
      let menu = await screen.findByRole('menu')
      expect(within(menu).getByRole('menuitem', { name: 'My Assets' })).toBeTruthy()
      expect(within(menu).queryByRole('menuitem', { name: 'Tender Law' })).toBeNull()
      fireEvent.keyDown(menu, { key: 'Escape' })
      fireEvent.pointerDown(screen.getByRole('button', { name: 'Applications' }), { button: 0, pointerType: 'mouse' })
      menu = await screen.findByRole('menu')
      expect(within(menu).getAllByRole('menuitem').map(item => item.textContent)).toEqual(['Tender Law'])
    } finally {
      disposeApp()
      disposeNav()
      uninstallHost()
    }
  })

  it('shows an installed arbitrary application only while its exact contribution is registered', async () => {
    const uninstallHost = installRendererHost(createBrowserWorkspaceHost())
    const exact = createPluginContext('fixture-application', undefined, {
      scope: { userId: 'u', organizationId: 'o', workspaceId: 'w' }, authorize: async () => true,
      application: { routes: ['/fixture-tool'], revision: 'fixture-generation', operations: [] }
    })
    let dispose = () => {}
    try {
      renderControls('/fixture-tool', { asimov: true })
      expect(screen.queryByRole('button', { name: 'Applications' })).toBeNull()
      act(() => {
        dispose = exact.register({ area: SIDEBAR_NAV_AREA, id: 'tool', data: { path: '/fixture-tool', label: 'Fixture tool' } })
      })
      fireEvent.pointerDown(screen.getByRole('button', { name: 'Applications' }), { button: 0, pointerType: 'mouse' })
      const menu = await screen.findByRole('menu')
      expect(within(menu).getByRole('menuitem', { name: 'Fixture tool' })).toBeTruthy()
      fireEvent.keyDown(menu, { key: 'Escape' })
      act(() => dispose())
      expect(screen.queryByRole('button', { name: 'Applications' })).toBeNull()
    } finally {
      dispose()
      uninstallHost()
    }
  })

  it('rejects undeclared command contributions for every exact application', () => {
    const exact = createPluginContext('fixture-application', undefined, {
      scope: { userId: 'u', organizationId: 'o', workspaceId: 'w' }, authorize: async () => true,
      application: { routes: ['/fixture-tool'], revision: 'fixture-generation', operations: [] }
    })
    const run = vi.fn()
    const dispose = registry.register({ area: PALETTE_AREA, id: 'knowledge-open', data: { id: 'knowledge.open', label: 'Open Knowledge', run } })
    try {
      expect(() => exact.register({ area: PALETTE_AREA, id: 'undeclared', data: { id: 'fixture.open', label: 'Open Fixture', run } })).toThrow(/Undeclared/)
      const { result } = renderHook(() => usePaletteContributions())
      expect(result.current.map(item => item.id)).not.toContain('fixture.open')
      expect(result.current.map(item => item.id)).toContain('knowledge.open')
      expect(run).not.toHaveBeenCalled()
    } finally {
      dispose()
    }
  })

  it('labels the project-scope selector with its actual project meaning', () => {
    renderControls('/', { asimov: true })

    expect(screen.getByRole('combobox', { name: 'Projects' }).textContent).toBe(
      'All projects',
    )
  })

  it('localizes the project-scope selector for Chinese', () => {
    renderControls('/', { asimov: true }, 'zh')

    expect(screen.getByRole('combobox', { name: '项目' }).textContent).toBe(
      '所有项目',
    )
  })

  it('marks the current functional navigation domain from the active route', () => {
    renderControls('/operations?destination=schedules', { asimov: true })

    const work = screen.getByRole('button', { name: 'Operations' })
    const chat = screen.getByRole('button', { name: 'Chat' })
    expect(work.getAttribute('aria-current')).toBe('page')
    expect(work.className).toContain('text-foreground')
    expect(work.hasAttribute('data-asimov-rail-cell')).toBe(true)
    expect(work.querySelector('[data-slot="line-tab-label"]')?.textContent).toBe('Operations')
    expect(chat.getAttribute('aria-current')).toBeNull()
    expect(work.className).not.toContain('border-[var(--asimov-action)]')
  })

  it('shows Command on a signed portable host and keeps the exact destination', async () => {
    const uninstallHost = installRendererHost({
      ...createBrowserWorkspaceHost(),
      operationsPreview: { path: '/operations', mode: 'signed-read', portableCommand: true, workspaces: [] },
      workspaceRoutePaths: new Set(['/operations', '/learning']),
    })
    try {
      renderControls('/operations?destination=overview', { asimov: true })
      const command = screen.getByRole('button', { name: 'Command' })
      expect(command.getAttribute('aria-current')).toBe('page')
      fireEvent.pointerDown(command, { button: 0, pointerType: 'mouse' })
      const menu = await screen.findByRole('menu')
      expect(within(menu).getByRole('menuitem', { name: 'Overview' }).getAttribute('aria-current')).toBe('page')
      expect(within(menu).getByRole('menuitem', { name: 'Resources' })).toBeTruthy()
      expect(within(menu).getByRole('menuitem', { name: 'Learning' })).toBeTruthy()
    } finally { uninstallHost() }
  })

  it('uses canonical Operations when no optional fixture route has been registered', () => {
    const uninstallHost = installRendererHost({
      ...createBrowserWorkspaceHost(),
      operationsPreview: { path: '/operations-preview', workspaces: [] },
      workspaceRoutePaths: new Set(),
    })

    try {
      renderControls('/operations?destination=schedules', { asimov: true })
      expect(screen.getByRole('button', { name: 'Operations' }).getAttribute('aria-current')).toBe('page')
      expect(screen.queryByRole('button', { name: 'Job' })).toBeNull()
    } finally {
      uninstallHost()
    }
  })

  it.each([
    { path: '/operations', mode: 'native-local' as const },
    { path: '/operations', mode: 'signed-read' as const },
    { path: '/operations-preview', mode: undefined },
  ])('uses the exact host-registered Operations route at $path', async ({ path, mode }) => {
    const uninstallHost = installRendererHost({
      ...createBrowserWorkspaceHost(),
      operationsPreview: { path, mode, workspaces: [] },
      workspaceRoutePaths: new Set([path]),
    })

    const originalConnection = $connection.get()

    if (mode === 'native-local') {
      $connection.set({ baseUrl: 'http://localhost', mode: 'local' } as NonNullable<typeof originalConnection>)
    }

    try {
      renderControls(path + '?destination=execution-history', { asimov: true })
      const operations = screen.getByRole('button', { name: 'Operations' })
      expect(operations.getAttribute('aria-current')).toBe('page')
      expect(screen.queryByRole('button', { name: 'Job' })).toBeNull()
      fireEvent.pointerDown(operations, { button: 0, pointerType: 'mouse' })
      const menu = await screen.findByRole('menu')
      expect(within(menu).getByRole('menuitem', { name: 'Execution History' }).getAttribute('aria-current')).toBe('page')
      expect(within(menu).getByRole('menuitem', { name: 'Tasks' })).toBeTruthy()
      expect(within(menu).getByRole('menuitem', { name: 'Schedules' })).toBeTruthy()
    } finally {
      $connection.set(originalConnection)
      uninstallHost()
    }
  })

  it('labels the native local navigation 运营 in Chinese', () => {
    const uninstallHost = installRendererHost({
      ...createBrowserWorkspaceHost(),
      operationsPreview: { path: '/operations', mode: 'native-local', workspaces: [] },
      workspaceRoutePaths: new Set(['/operations']),
    })

    const originalConnection = $connection.get()

    $connection.set({ baseUrl: 'http://localhost', mode: 'local' } as NonNullable<typeof originalConnection>)

    try {
      renderControls('/operations', { asimov: true }, 'zh')
      expect(screen.getByRole('button', { name: '运营' }).getAttribute('aria-current')).toBe('page')
      expect(screen.queryByRole('button', { name: '作业' })).toBeNull()
    } finally {
      cleanup()
      $connection.set(originalConnection)
      uninstallHost()
    }
  })

  it('uses native Operations only for a real renderer and exact signed Workspace owner', () => {
    const uninstallHost = installRendererHost({
      ...createBrowserWorkspaceHost(),
      nativeWorkspaceOperations: vi.fn(),
      operationsPreview: { path: '/operations', mode: 'native-local', workspaces: [] },
      workspaceRoutePaths: new Set(['/operations']),
    })

    const originalConnection = $connection.get()

    $connection.set({
      baseUrl: 'https://example.test', connectionId: 'signed-example', mode: 'remote',
      transport: 'semantier-workspace-http',
      workspaceScope: { userId: 'user-a', workspaceId: 'workspace-a', organizationId: 'organization-a' }
    } as NonNullable<typeof originalConnection>)

    try {
      renderControls('/operations', { asimov: true }, 'zh')
      expect(screen.getByRole('button', { name: '运营' }).getAttribute('aria-current')).toBe('page')
      expect(screen.queryByRole('button', { name: '作业' })).toBeNull()
    } finally {
      cleanup()
      $connection.set(originalConnection)
      uninstallHost()
    }
  })

  it.each(['semantier-workspace-http', undefined])('keeps canonical Operations navigation on unqualified remote connections (%s)', transport => {
    const uninstallHost = installRendererHost({
      ...createBrowserWorkspaceHost(),
      operationsPreview: { path: '/operations', mode: 'native-local', workspaces: [] },
      workspaceRoutePaths: new Set(['/operations']),
    })

    const originalConnection = $connection.get()
    $connection.set({ baseUrl: 'https://example.test', mode: 'remote', transport } as NonNullable<typeof originalConnection>)

    try {
      renderControls('/operations?destination=schedules', { asimov: true })
      expect(screen.getByRole('button', { name: 'Operations' }).getAttribute('aria-current')).toBe('page')
      expect(screen.queryByRole('button', { name: 'Job' })).toBeNull()
    } finally {
      $connection.set(originalConnection)
      uninstallHost()
    }
  })

  it('shows active Chat with the same underline-only treatment as peer navigation tabs', () => {
    renderControls('/', { asimov: true })

    const chat = screen.getByRole('button', { name: 'Chat' })

    expect(chat.getAttribute('aria-current')).toBe('page')
    expect(chat.hasAttribute('data-asimov-rail-cell')).toBe(true)
    expect(chat.querySelector('[data-slot="line-tab-label"]')?.textContent).toBe('Chat')
    expect(chat.className).not.toContain('border-[var(--asimov-action)]')
  })

  it('anchors the intrinsic functional navigation at the divider before right utilities', () => {
    renderControls('/', { asimov: true })

    const nav = screen.getByRole('button', { name: 'Operations' }).closest('nav')

    expect(nav?.classList.contains('mx-auto')).toBe(false)
    expect(nav?.getAttribute('data-asimov-allocated-rail')).toBe('global')
    expect(nav?.closest('[data-asimov-nav-allocation]')?.parentElement?.parentElement?.nextElementSibling?.hasAttribute('data-asimov-global-nav-divider')).toBe(true)
    expect(nav?.getAttribute('style') ?? '').not.toContain('--asimov-global-rail-preferred')
    expect(nav?.querySelector('[data-intrinsic-rail-indicator]')).not.toBeNull()
    expect(nav?.parentElement?.classList.contains('flex')).toBe(true)
  })

  it('changes the same global navigation from full labels to a cascade when the allocated container shrinks, then restores it', async () => {
    const originalBridge = window.hermesDesktop
    window.hermesDesktop = { ...originalBridge, semantierUi: true }
    let available = 800
    const allocationResize: ResizeObserverCallback[] = []
    const clientWidth = vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) {
      return this.hasAttribute('data-asimov-nav-allocation') ? available : 0
    })
    const scrollWidth = vi.spyOn(HTMLElement.prototype, 'scrollWidth', 'get').mockImplementation(function (this: HTMLElement) {
      return this.hasAttribute('data-measure-full-navigation') ? 400 : 0
    })
    const priorObserver = globalThis.ResizeObserver
    vi.stubGlobal('ResizeObserver', class {
      constructor(private callback: ResizeObserverCallback) {}
      observe(target: Element) {
        if (target.hasAttribute('data-asimov-nav-allocation')) {
          allocationResize.push(this.callback)
        }
      }
      unobserve() {}
      disconnect() {}
    })
    try {
      renderControls('/capabilities?tab=toolsets', { asimov: true })
      const nav = screen.getByRole('navigation')
      const active = within(nav).getByRole('button', { name: 'Capabilities' })
      expect(nav.getAttribute('data-presentation')).toBe('tabs')
      active.focus()
      const resize = (width: number) => act(() => {
        available = width
        allocationResize.forEach(callback => callback([], {} as ResizeObserver))
      })
      resize(250)
      expect(nav.getAttribute('data-presentation')).toBe('dropdown')
      const trigger = within(nav).getByRole('button', { name: 'Capabilities' })
      expect(within(nav).getAllByRole('button')).toHaveLength(1)
      expect(document.activeElement).toBe(trigger)
      fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
      const menu = await screen.findByRole('menu')
      const group = within(menu).getByRole('menuitem', { name: 'Capabilities' })
      expect(group.getAttribute('aria-haspopup')).toBe('menu')
      group.focus()
      fireEvent.keyDown(group, { key: 'ArrowRight' })
      const tools = await screen.findByRole('menuitem', { name: 'Tools' })
      expect(tools.getAttribute('aria-current')).toBe('page')
      fireEvent.keyDown(tools, { key: 'Escape' })
      resize(800)
      expect(nav.getAttribute('data-presentation')).toBe('tabs')
      expect(within(nav).getByRole('button', { name: 'Capabilities' }).getAttribute('aria-current')).toBe('page')
    } finally {
      cleanup()
      clientWidth.mockRestore()
      scrollWidth.mockRestore()
      vi.stubGlobal('ResizeObserver', priorObserver)
      window.hermesDesktop = originalBridge
    }
  })

  it('keeps Settings in the footer instead of the global product navigation', () => {
    renderControls('/', { asimov: true })

    expect(screen.queryByRole('button', { name: 'Settings' })).toBeNull()
  })

  it('keeps HUD, Layout, theme and language out of the unified global header', () => {
    const originalBridge = window.hermesDesktop
    window.hermesDesktop = { ...originalBridge, semantierUi: true }

    try {
      renderControls('/', { asimov: true })
      const header = document.querySelector('[data-asimov-global-header]')
      expect(header).not.toBeNull()
      expect(within(header as HTMLElement).queryByRole('button', { name: /HUD mode|Layout editor|Switch to|Language/ })).toBeNull()
      expect(within(header as HTMLElement).getByRole('button', { name: /Inspector|Browser|right/i })).toBeTruthy()
    } finally {
      window.hermesDesktop = originalBridge
    }
  })

  it('hides the app clusters on an overlay', () => {
    renderControls('/settings')

    expect(windowControls()).toBeNull()
    expect(appControls()).toBeNull()
  })

  it('a titleBar.tools item alone does not claim the band', () => {
    renderControls('/plain', { leftTools: [PLUGIN_TOOL] })

    expect(windowControls()).not.toBeNull()
    expect(pluginTool()).not.toBeNull()
  })

  it('keeps a titleBar.center component mounted across a chat -> page -> chat round trip', () => {
    // Plugins tear down global side effects (style tags, observers) in their
    // effect cleanup; a remount on navigation ran the OLD cleanup after the
    // NEW setup and left the plugin dead until reload (#114290).
    const life = { cleanups: 0, mounts: 0 }

    function PluginCenter() {
      useEffect(() => {
        life.mounts += 1

        return () => {
          life.cleanups += 1
        }
      }, [])

      return <span>plugin-center</span>
    }

    const disposeTitle = registry.register({
      area: 'titleBar.center',
      id: 'test-plugin-center',
      render: () => <PluginCenter />
    })

    try {
      renderControls('/')
      expect(life).toEqual({ cleanups: 0, mounts: 1 })

      act(() => navigateTo('/skills'))
      expect(screen.getByText('plugin-center')).not.toBeNull()
      expect(windowControls()).not.toBeNull()
      expect(appControls()).not.toBeNull()

      act(() => navigateTo('/'))
      expect(life).toEqual({ cleanups: 0, mounts: 1 })
    } finally {
      act(disposeTitle)
    }
  })

  describe('when the page projects titlebar chrome', () => {
    let disposeChrome: () => void

    beforeEach(() => {
      disposeChrome = registry.register({
        area: 'titleBar.left',
        id: 'test-plugin-chrome',
        render: () => <span>plugin-chrome</span>
      })
    })

    afterEach(() => {
      // The mounted controls subscribe to titleBar.* areas — dispose inside
      // act so the unmount-time registry update doesn't warn.
      act(() => disposeChrome())
    })

    it('keeps plugin titlebar contributions on a contributed full-page route', () => {
      renderControls('/kanban')

      expect(pluginChrome()).not.toBeNull()
      expect(windowControls()).toBeNull()
      expect(appControls()).toBeNull()
    })

    it('keeps contributed titlebar tools on a chrome-owning page', () => {
      renderControls('/kanban', { leftTools: [PLUGIN_TOOL] })

      expect(pluginTool()).not.toBeNull()
    })

    it('hides plugin titlebar contributions on an overlay', () => {
      renderControls('/settings')

      expect(pluginChrome()).toBeNull()
    })

    it('keeps measurable titlebar clusters on a chrome-owning contributed page', () => {
      // usePanelTitlebar positions the sessions tab strip from these hooks;
      // without them the tabs keep their stale chat-view offset and slide
      // under the page's switcher (kanban's board switcher).
      const { container } = renderControls('/kanban')

      expect(container.querySelector('[data-titlebar-cluster="left"]')).not.toBeNull()
      expect(container.querySelector('[data-titlebar-cluster="right"]')).not.toBeNull()
    })

    it('announces its chrome so the sessions tab reservation re-measures', () => {
      const listener = vi.fn()
      window.addEventListener(TITLEBAR_CHROME_CHANGED_EVENT, listener)

      try {
        renderControls('/kanban')

        expect(listener).toHaveBeenCalled()
      } finally {
        window.removeEventListener(TITLEBAR_CHROME_CHANGED_EVENT, listener)
      }
    })
  })
})

describe('titlebar app-action cluster', () => {
  afterEach(() => {
    setTitlebarAppActionsSide('right')
    cleanup()
  })

  it('moves settings, layout, and HUD to the left when the appearance setting says left', () => {
    setTitlebarAppActionsSide('left')
    renderControls('/')

    const left = screen.getByLabelText('Window controls')
    const right = screen.getByLabelText('App controls')

    expect(within(left).getByLabelText('Open settings')).toBeTruthy()
    expect(within(left).getByLabelText('Layout editor')).toBeTruthy()
    expect(within(left).getByLabelText('HUD mode')).toBeTruthy()
    expect(within(right).queryByLabelText('Open settings')).toBeNull()
  })
})

describe('LaneToggleIcon', () => {
  it.each(['left', 'right'] as const)('renders a single vector with a %s-side fill that follows open state', side => {
    const { container, rerender } = render(<LaneToggleIcon open side={side} />)
    const glyph = container.querySelector('svg')
    const fill = glyph?.querySelector('[data-asimov-lane-fill]')

    expect(container.querySelectorAll('svg')).toHaveLength(1)
    expect(glyph?.getAttribute('aria-hidden')).toBe('true')
    expect(glyph?.getAttribute('data-asimov-lane-indicator')).toBe(side)
    expect(fill?.getAttribute('data-asimov-lane-fill')).toBe(side)
    expect(fill?.getAttribute('fill')).toBe('var(--theme-primary)')
    expect(fill?.getAttribute('opacity')).toBe('1')

    rerender(<LaneToggleIcon open={false} side={side} />)
    expect(glyph?.getAttribute('data-open')).toBe('false')
    expect(fill?.getAttribute('opacity')).toBe('0')
  })
})

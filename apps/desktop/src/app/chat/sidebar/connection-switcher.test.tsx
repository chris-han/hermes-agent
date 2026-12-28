import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $findInPage } from '@/store/find-in-page'

import { ConnectionSwitcher } from './connection-switcher'

// Radix menus use pointer capture; jsdom does not implement it.
Element.prototype.hasPointerCapture ??= () => false
Element.prototype.setPointerCapture ??= () => undefined
Element.prototype.releasePointerCapture ??= () => undefined
Element.prototype.scrollIntoView ??= () => undefined
globalThis.ResizeObserver ??= class ResizeObserver {
  disconnect() {}
  observe() {}
  unobserve() {}
}

vi.mock('@/store/connections', () => ({
  $activeConnectionId: atom<null | string>('local'),
  $connectionsRegistry: atom<DesktopConnectionsRegistry | null>(null),
  $pendingConnectionId: atom<null | string>(null),
  refreshConnectionsRegistry: vi.fn(async () => undefined),
  selectConnection: vi.fn(async () => undefined)
}))

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    locale: 'en',
    t: {
      common: { close: 'Close' },
      profiles: {
        switchConnectionFailed: (name: string) => `Could not connect to ${name}`,
        switchToConnection: (name: string) => `Switch to ${name}`,
        connectGateway: 'Manage gateways…'
      },
      settings: {
        connections: {
          noSearchResults: 'No gateways match your search.',
          searchPlaceholder: 'Search gateways…',
          kindCloud: 'Hermes Cloud',
          kindLocal: 'Local',
          kindRemote: 'Remote gateway',
          kindSsh: 'SSH',
          title: 'Registered gateways'
        }
      }
    }
  })
}))

const connectionStore = await import('@/store/connections')
const $activeConnectionId = connectionStore.$activeConnectionId as ReturnType<typeof atom<null | string>>
const $connectionsRegistry = connectionStore.$connectionsRegistry
const $pendingConnectionId = connectionStore.$pendingConnectionId
const selectConnection = vi.mocked(connectionStore.selectConnection)
const onConnect = vi.fn()

const connection = (id: string, label: string, kind: 'local' | 'remote' = 'remote') => ({
  id,
  kind,
  label,
  tokenPreview: null,
  tokenSet: false
})

const registry = (connections: ReturnType<typeof connection>[]): DesktopConnectionsRegistry => ({
  connections,
  primary: connections[0]?.id ?? 'local',
  secureTokenStorage: true,
  version: 2
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  $connectionsRegistry.set(null)
  $activeConnectionId.set('local')
  $pendingConnectionId.set(null)
  $findInPage.set({ active: false, query: '', matchOrdinal: 0, matchCount: 0, focusRequest: 0 })
})

describe('ConnectionSwitcher', () => {
  it('adds no source chrome for a local-only setup', () => {
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local')]))
    render(<ConnectionSwitcher onConnect={onConnect} />)

    expect(screen.queryByRole('group', { name: 'Registered gateways' })).toBeNull()
  })

  it('shows a named source selector instead of profile-like gateway glyphs', () => {
    $connectionsRegistry.set(
      registry([
        connection('local', 'This device', 'local'),
        connection('homelab', 'Homelab'),
        connection('work-vps', 'Work VPS')
      ])
    )
    render(<ConnectionSwitcher onConnect={onConnect} />)

    const trigger = screen.getByRole('button', { name: 'Registered gateways: This device' })

    expect(trigger.textContent).toContain('This device')

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Homelab' }))
    expect(selectConnection).toHaveBeenCalledWith('homelab')

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(screen.getByRole('menuitem', { name: 'Manage gateways…' }))
    expect(onConnect).toHaveBeenCalledTimes(1)
    expect(selectConnection).toHaveBeenCalledTimes(1)
  })

  it('keeps readiness and recovery content inside the selected-environment popup', async () => {
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local')]))
    render(
      <ConnectionSwitcher
        extraContent={() => <div data-testid="gateway-readiness-panel">Gateway readiness and recovery</div>}
        onConnect={onConnect}
        readiness="Ready"
      />
    )

    const trigger = screen.getByRole('button', { name: /Execution environment: This device/ })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    expect(await screen.findByTestId('gateway-readiness-panel')).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Manage gateways…' })).toBeTruthy()
  })

  it('shows the selected Workspace origin even when both saved labels are generic', () => {
    const first = { ...connection('local-docker', 'Workspace'), transport: 'semantier-workspace-http' as const, url: 'https://127.0.0.1:9443' }
    const second = { ...connection('cloud', 'Workspace'), transport: 'semantier-workspace-http' as const, url: 'https://cloud.semantier.cn' }
    $connectionsRegistry.set(registry([first, second]))
    $activeConnectionId.set(first.id)
    render(<ConnectionSwitcher onConnect={onConnect} showOrigin />)

    expect(screen.getByRole('button', { name: /127\.0\.0\.1:9443/ })).toBeTruthy()
    act(() => $activeConnectionId.set(second.id))
    expect(screen.getByRole('button', { name: /cloud\.semantier\.cn/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /127\.0\.0\.1:9443/ })).toBeNull()
  })

  it('keeps source controls stable while a remote is opening', () => {
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')]))
    $pendingConnectionId.set('homelab')
    render(<ConnectionSwitcher onConnect={onConnect} />)

    expect(screen.getByRole('group', { name: 'Registered gateways' }).getAttribute('aria-busy')).toBe('true')
  })

  it('keeps small gateway lists simple and naturally sorted', () => {
    $connectionsRegistry.set(
      registry([
        connection('zulu', 'Zulu'),
        connection('local', 'This device', 'local'),
        connection('studio-10', 'Studio 10'),
        connection('alpha', 'alpha'),
        connection('studio-2', 'Studio 2')
      ])
    )
    render(<ConnectionSwitcher onConnect={onConnect} />)

    const trigger = screen.getByRole('button', { name: 'Registered gateways: This device' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })

    expect(screen.queryByPlaceholderText('Search gateways…')).toBeNull()
    expect(screen.getAllByRole('menuitemradio').map(item => item.textContent)).toEqual([
      'This device',
      'alpha',
      'Studio 2',
      'Studio 10',
      'Zulu'
    ])
  })

  it('adds search at eight gateways and filters stable results without moving the connect action', async () => {
    $connectionsRegistry.set(
      registry([
        connection('zulu', 'Zulu'),
        connection('local', 'This device', 'local'),
        connection('studio-10', 'Studio 10'),
        connection('alpha', 'Alpha'),
        connection('studio-2', 'Studio 2'),
        connection('work', 'Work VPS'),
        connection('homelab', 'Homelab'),
        connection('cloud', 'Cloud lab')
      ])
    )
    render(<ConnectionSwitcher onConnect={onConnect} />)

    const trigger = screen.getByRole('button', { name: 'Registered gateways: This device' })
    fireEvent.pointerDown(trigger, {
      button: 0,
      pointerType: 'mouse'
    })

    const search = screen.getByPlaceholderText('Search gateways…')
    expect(screen.getByRole('menuitem', { name: 'Manage gateways…' })).toBeTruthy()
    expect(screen.getAllByRole('menuitemradio').map(item => item.textContent)).toEqual([
      'This device',
      'Alpha',
      'Cloud lab',
      'Homelab',
      'Studio 2',
      'Studio 10',
      'Work VPS',
      'Zulu'
    ])

    fireEvent.change(search, { target: { value: 'studio 10' } })
    expect(screen.getAllByRole('menuitemradio').map(item => item.textContent)).toEqual(['Studio 10'])

    const result = screen.getByRole('menuitemradio', { name: 'Studio 10' })
    fireEvent.keyDown(search, { key: 'ArrowDown' })
    expect(globalThis.document.activeElement).toBe(result)

    $findInPage.set({ active: true, query: '', matchOrdinal: 0, matchCount: 0, focusRequest: 0 })
    result.focus()
    fireEvent.keyDown(result, { key: 'f', metaKey: true })
    expect(globalThis.document.activeElement).toBe(search)
    expect($findInPage.get().active).toBe(false)

    fireEvent.keyDown(search, { key: 'Escape' })
    expect(screen.queryByPlaceholderText('Search gateways…')).toBeNull()
    await waitFor(() => expect(globalThis.document.activeElement).toBe(trigger))

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    expect((screen.getByPlaceholderText('Search gateways…') as HTMLInputElement).value).toBe('')

    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Studio 10' }))
    expect(selectConnection).toHaveBeenCalledWith('studio-10')

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    expect((screen.getByPlaceholderText('Search gateways…') as HTMLInputElement).value).toBe('')
  })

  it('explains an empty large-list search', () => {
    $connectionsRegistry.set(
      registry([
        connection('local', 'This device', 'local'),
        ...Array.from({ length: 7 }, (_, index) => connection(`remote-${index}`, `Remote ${index}`))
      ])
    )
    render(<ConnectionSwitcher onConnect={onConnect} />)

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Registered gateways: This device' }), {
      button: 0,
      pointerType: 'mouse'
    })
    fireEvent.change(screen.getByPlaceholderText('Search gateways…'), { target: { value: 'missing' } })

    expect(screen.getByText('No gateways match your search.')).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Manage gateways…' })).toBeTruthy()
  })

  // The window lifecycle owns IPC; this consumer paints its published cache.
  it('repaints the menu after the registry changes without reload', () => {
    const before = registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')])

    const after = registry([
      connection('local', 'This device', 'local'),
      connection('homelab', 'Homelab'),
      connection('w2-probe', 'W2Probe')
    ])

    $connectionsRegistry.set(before)
    render(<ConnectionSwitcher onConnect={onConnect} />)

    const trigger = screen.getByRole('button', { name: 'Registered gateways: This device' })

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    expect(screen.queryByRole('menuitemradio', { name: 'W2Probe' })).toBeNull()
    fireEvent.keyDown(document, { key: 'Escape' })

    act(() => $connectionsRegistry.set(after))

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    expect(screen.getByRole('menuitemradio', { name: 'W2Probe' })).toBeTruthy()
  })
})


describe('Semantier execution environment', () => {
  it('keeps the footer label stable and colors only abnormal environment states', () => {
    $connectionsRegistry.set(registry([connection('local', 'Local', 'local')]))
    const view = render(<ConnectionSwitcher compact environmentTone="neutral" footer onConnect={onConnect} readiness="Ready" />)
    const healthy = screen.getByRole('button', { name: 'Execution environment: This device · Ready' })
    const glyphMarkup = healthy.querySelector('[data-slot="connection-glyph"]')?.outerHTML
    expect(healthy.querySelector('[data-slot="statusbar-chevron"]')).toBeNull()

    for (const [tone, status] of [
      ['neutral', 'Ready'],
      ['neutral', 'Checking inference'],
      ['connecting', 'Connecting'],
      ['warning', 'Needs setup'],
      ['error', 'Offline']
    ] as const) {
      view.rerender(<ConnectionSwitcher compact environmentTone={tone} footer onConnect={onConnect} readiness={status} />)
      const trigger = screen.getByRole('button', { name: `Execution environment: This device · ${status}` })
      const label = screen.getByText('This device', { exact: true })

      expect(trigger.getAttribute('data-footer-action')).toBe('true')
      expect(trigger.textContent).toBe('This device')
      expect(trigger.hasAttribute('title')).toBe(false)
      expect(label.classList.contains('text-(--ui-warning)')).toBe(tone === 'warning')
      expect(label.classList.contains('text-destructive')).toBe(tone === 'error')
      expect(label.classList.contains('semantier-environment-connecting')).toBe(false)
      expect(trigger.querySelector('[data-slot="connection-glyph"]')?.outerHTML).toBe(glyphMarkup)
      expect(trigger.querySelector('[data-slot="statusbar-chevron"]')).toBeNull()
    }
  })

  it('paints only the target text across native environment states', () => {
    $connectionsRegistry.set(registry([connection('local', 'Local', 'local')]))
    const view = render(<ConnectionSwitcher compact environmentTone="neutral" onConnect={onConnect} readiness="Ready" />)
    const healthy = screen.getByRole('button', { name: 'Execution environment: This device · Ready' })
    expect(healthy.querySelector('[data-slot="statusbar-chevron"]')).not.toBeNull()
    const glyph = healthy.querySelector('[data-slot="connection-glyph"]')!
    const glyphMarkup = glyph.outerHTML

    for (const [tone, status, treatment] of [
      ['connecting', 'Connecting', 'semantier-environment-connecting'],
      ['warning', 'Needs setup', 'text-(--ui-warning)'],
      ['error', 'Offline', 'text-destructive'],
      ['neutral', 'Checking inference', 'truncate'],
      ['neutral', 'Ready', 'truncate'],
    ] as const) {
      view.rerender(<ConnectionSwitcher compact environmentTone={tone} onConnect={onConnect} readiness={status} />)
      const trigger = screen.getByRole('button', { name: `Execution environment: This device · ${status}` })
      const text = screen.getByText('This device', { exact: true })
      expect(trigger.textContent).toBe('This device')
      expect(trigger.title).toBe(`This device · ${status}`)
      expect(text.classList.contains(treatment)).toBe(true)
      expect(text.classList.contains('semantier-environment-connecting')).toBe(tone === 'connecting')
      expect(trigger.querySelector('[data-slot="connection-glyph"]')?.outerHTML).toBe(glyphMarkup)
    }
  })

  const signedIdentity = {
    authenticated: true,
    organization_id: 'org',
    user: { user_id: 'user', workspace_id: 'work' },
    workspace: { id: 'work' }
  }

  it('keeps a saved regional Workspace in its own partition and abandons a selection when the owner changes', async () => {
    const url = 'https://region.example.invalid'
    const regional = { ...connection('region', 'Regional Cloud'), url, transport: 'semantier-workspace-http' as const }
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), regional]))
    const identity = vi.fn().mockResolvedValue({ authenticated: false, password_login_enabled: true })
    const save = vi.fn()
    const oauthLoginConnectionConfig = vi.fn()
    vi.stubGlobal('hermesDesktop', { connections: { save }, workspace: { identity }, oauthLoginConnectionConfig })

    try {
      render(<ConnectionSwitcher onConnect={onConnect} />)
      fireEvent.pointerDown(screen.getByRole('button', { name: 'Registered gateways: This device' }), {
        button: 0, pointerType: 'mouse'
      })
      fireEvent.click(screen.getByRole('menuitemradio', { name: 'Regional Cloud' }))
      const dialog = await screen.findByRole('dialog', { name: 'Sign in to Semantier Cloud' })
      expect(dialog.textContent).toContain(url)
      await waitFor(() => expect(globalThis.document.activeElement === screen.getByLabelText('Login')).toBe(true))
      expect(identity.mock.calls.every(([origin]) => origin === url)).toBe(true)
      act(() => $activeConnectionId.set('changed'))
      await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
      expect(selectConnection).not.toHaveBeenCalled()
      expect(save).not.toHaveBeenCalled()
      expect(oauthLoginConnectionConfig).not.toHaveBeenCalled()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it.each([
    { alreadySignedIn: false, cancel: false },
    { alreadySignedIn: true, cancel: false },
    { alreadySignedIn: false, cancel: true }
  ])('continues only a verified Cloud selection ($alreadySignedIn, $cancel)', async ({ alreadySignedIn, cancel }) => {
    $connectionsRegistry.set(registry([connection('local', 'Local', 'local')]))
    const passwordLogin = vi.fn().mockResolvedValue(signedIdentity)
    const save = vi.fn().mockResolvedValue({ connection: { id: 'cloud' } })
    vi.stubGlobal('hermesDesktop', {
      connections: { save },
      workspace: { identity: vi.fn().mockResolvedValue(alreadySignedIn ? signedIdentity : { authenticated: false, password_login_enabled: true }), passwordLogin }
    })

    try {
      render(<ConnectionSwitcher onConnect={onConnect} readiness="Ready" />)
      fireEvent.pointerDown(screen.getByRole('button', { name: 'Execution environment: This device · Ready' }), {
        button: 0, pointerType: 'mouse'
      })
      fireEvent.click(screen.getByRole('menuitem', { name: 'Semantier Cloud' }))

      if (!alreadySignedIn) {
        const dialog = await screen.findByRole('dialog', { name: 'Sign in to Semantier Cloud' })
        expect(selectConnection).not.toHaveBeenCalled()

        if (cancel) {
          fireEvent.keyDown(dialog, { key: 'Escape' })
        } else {
          fireEvent.change(await screen.findByLabelText('Login'), { target: { value: 'account' } })
          fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'example' } })
          fireEvent.click(screen.getByRole('button', { name: 'Sign in with password' }))
        }
      }

      await waitFor(() => expect(screen.getByRole('group', { name: 'Execution environment' }).getAttribute('aria-busy')).toBe('false'))
      expect(passwordLogin).toHaveBeenCalledTimes(alreadySignedIn || cancel ? 0 : 1)
      expect(save).toHaveBeenCalledTimes(cancel ? 0 : 1)
      expect(selectConnection).toHaveBeenCalledTimes(cancel ? 0 : 1)

      if (!cancel) {expect(selectConnection).toHaveBeenCalledWith('cloud')}
      expect($activeConnectionId.get()).toBe('local')
    } finally {
      vi.unstubAllGlobals()
    }
  })
})

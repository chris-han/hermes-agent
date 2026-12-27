import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { I18nProvider } from '@/i18n'
import { $hostedProjectState, resetHostedProjects, selectHostedProject } from '@/store/hosted-projects'
import { $connection } from '@/store/session'
import { $settingsScopeOverride } from '@/store/settings-scope'
import { stubResizeObserver } from '@/test/jsdom'

import { VaultSettings } from './vault-settings'

const gateway = vi.hoisted(() => vi.fn(async () => ({ items: [] })))

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: gateway
}))
stubResizeObserver()

const scope = { userId: 'actor', organizationId: 'org', workspaceId: 'workspace' }
const project = 'p_12345678'
const origin = 'https://cloud.example'
const key = JSON.stringify(['cloud', origin, 'actor', 'org', 'workspace'])

function mount(check: () => Promise<boolean>, locale = 'en') {
  const listeners = new Set<(site: string) => void>()

  vi.stubGlobal('hermesDesktop', {
    semantierUi: true,
    api: async () => ({ profiles: [] }),
    workspace: {
      checkWechatSetup: check,
      onIdentityChanged(cb: (site: string) => void) {
        listeners.add(cb)

        return () => listeners.delete(cb)
      }
    }
  })
  $connection.set({
    baseUrl: origin,
    registryScoped: true,
    transport: 'semantier-workspace-http',
    profile: 'default',
    connectionId: 'cloud',
    workspaceScope: scope
  } as HermesConnection)
  $hostedProjectState.set({
    ...$hostedProjectState.get(),
    status: 'ready',
    key,
    selected: project,
    epoch: 5,
    projects: [
      { logical_project_id: project, binding_revision: 2, binding_state: 'BOUND', name: 'First' },
      { logical_project_id: 'p_aaaaaaaa', binding_revision: 1, binding_state: 'BOUND', name: 'Second' }
    ]
  })
  render(
    <MemoryRouter initialEntries={['/settings?tab=vault&page=credentials']}>
      <I18nProvider configClient={null} initialLocale={locale}>
        <QueryClientProvider client={new QueryClient()}>
          <VaultSettings subpage="credentials" />
        </QueryClientProvider>
      </I18nProvider>
    </MemoryRouter>
  )

  return () => listeners.forEach(listener => listener(origin))
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  $settingsScopeOverride.set(null)
  $connection.set(null)
  resetHostedProjects()
  vi.clearAllMocks()
})

it.each([
  ['en', 'WeChat Official Account API', 'Check connector', 'Connector verified for this project.'],
  ['zh', '微信公众号 API', '核验连接器', '已核验当前项目的连接器。'],
  ['zh-hant', '微信公眾號 API', '核驗連接器', '已核驗目前專案的連接器。']
])(
  'checks only on deliberate user action in %s and never opens a credential form',
  async (locale, title, action, message) => {
    const check = vi.fn(async () => true)
    const changed = mount(check, locale)
    const region = screen.getByRole('region', { name: title })
    const button = within(region).getByRole('button', { name: action })

    expect(check).not.toHaveBeenCalled()
    expect(button.getAttribute('type')).toBe('button')
    button.focus()
    expect(button.ownerDocument.activeElement).toBe(button)
    fireEvent.click(button)
    fireEvent.click(button)
    expect(check).toHaveBeenCalledExactlyOnceWith('cloud', scope, project, 2)
    expect(await within(region).findByText(message)).toBeTruthy()
    expect(region.querySelector('input,form,a')).toBeNull()
    expect(gateway.mock.calls.flat().some(method => /vault\.(add|remove)/.test(String(method)))).toBe(false)
    act(changed)
    expect(screen.queryByText(message)).toBeNull()
  }
)

it('drops a late result after a different project is selected', async () => {
  let finish!: (result: boolean) => void

  const check = vi.fn(
    () =>
      new Promise<boolean>(resolve => {
        finish = resolve
      })
  )

  mount(check)
  fireEvent.click(screen.getByRole('button', { name: 'Check connector' }))
  act(() => selectHostedProject('p_aaaaaaaa'))
  await act(async () => finish(true))
  expect(screen.queryByText('Connector verified for this project.')).toBeNull()
  expect(check).toHaveBeenCalledTimes(1)
})

it('drops an earlier identity read even when a new check has already failed', async () => {
  let finish!: (result: boolean) => void

  const first = new Promise<boolean>(resolve => {
    finish = resolve
  })

  const read = vi.fn(async () => false).mockReturnValueOnce(first)
  const changed = mount(read)
  const button = screen.getByRole('button', { name: 'Check connector' })

  fireEvent.click(button)
  act(changed)
  fireEvent.click(button)
  expect(await screen.findByText('Could not verify this connector.')).toBeTruthy()
  await act(async () => finish(true))
  expect(screen.queryByText('Connector verified for this project.')).toBeNull()
  expect(read).toHaveBeenCalledTimes(2)
})

it('does not show a success or any upstream message on error', async () => {
  mount(async () => {
    throw Error('synthetic detail')
  })
  fireEvent.click(screen.getByRole('button', { name: 'Check connector' }))
  expect(await screen.findByText('Could not verify this connector.')).toBeTruthy()
  expect(screen.queryByText(/synthetic detail|Stored locally|Connector verified/)).toBeNull()
})

it('cannot check a different profile or an unbound project', async () => {
  const check = vi.fn(async () => true)

  mount(check)
  await act(async () => $settingsScopeOverride.set('another'))
  expect(screen.queryByRole('button', { name: 'Check connector' })).toBeNull()
  act(() => {
    resetHostedProjects()
    $settingsScopeOverride.set(null)
  })
  expect(screen.queryByRole('button', { name: 'Check connector' })).toBeNull()
  expect(check).not.toHaveBeenCalled()
})

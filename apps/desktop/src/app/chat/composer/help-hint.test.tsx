import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { resolveSettingsSubpage } from '@/app/settings/subpages'
import { VaultSettings } from '@/app/settings/vault-settings'
import { I18nProvider } from '@/i18n'
import { installRendererHost, type RendererHost } from '@/renderer-host'
import { stubResizeObserver } from '@/test/jsdom'

import { HelpHint } from './help-hint'

stubResizeObserver()

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

function Destination() {
  const { pathname, search } = useLocation()
  const params = new URLSearchParams(search)

  return (
    <>
      <output data-testid="location">{pathname + search}</output>
      {pathname === '/settings' && params.get('tab') === 'vault' && (
        <VaultSettings subpage={resolveSettingsSubpage('vault', params)} />
      )}
    </>
  )
}

function chat(locale: string) {
  const send = vi.fn(e => e.preventDefault())

  render(
    <MemoryRouter initialEntries={['/']}>
      <I18nProvider configClient={null} initialLocale={locale}>
        <QueryClientProvider client={new QueryClient()}>
          <form onSubmit={send}>
            <HelpHint />
          </form>
          <Destination />
        </QueryClientProvider>
      </I18nProvider>
    </MemoryRouter>
  )

  return send
}

it.each([
  ['en', 'Open Vault settings', 'Cannot verify setup', /never paste.*chat/i],
  ['zh', '查看保险库设置', '无法核验配置', /请勿.*聊天/],
  ['zh-hant', '查看保險庫設定', '無法核驗設定', /請勿.*聊天/]
] as const)('opens only the local credentials page on explicit action in %s', (locale, action, status, warning) => {
  vi.stubGlobal('hermesDesktop', { semantierUi: true })
  const send = chat(locale)
  const button = screen.getByRole('button', { name: action })

  expect(screen.getByTestId('location').textContent).toBe('/')
  expect(screen.getByText(warning).textContent).toMatch(/AppID.*AppSecret/)
  expect(button.getAttribute('type')).toBe('button')
  button.focus()
  expect(button.ownerDocument.activeElement).toBe(button)
  fireEvent.click(button)
  expect(send).not.toHaveBeenCalled()
  expect(screen.getByTestId('location').textContent).toBe('/settings?tab=vault&page=credentials')
  expect(screen.getByText(status)).toBeTruthy()
  expect(button.ownerDocument.querySelector('input, a[href^="http"]')).toBeNull()
})

it.each(['web', 'upstream', 'hosted'])('does not offer a private local action to %s', host => {
  vi.stubGlobal('hermesDesktop', host === 'web' ? undefined : { semantierUi: host === 'hosted' })

  const restore = host === 'hosted'
    ? installRendererHost({ nativeRuntimeControl: false, semantierUi: true } as RendererHost)
    : undefined

  try {
    chat('en')
    expect(screen.getByText('/clear')).toBeTruthy()
    expect(screen.queryByText(/AppSecret/)).toBeNull()
    expect(screen.queryByRole('button')).toBeNull()
  } finally {
    restore?.()
  }
})

it('keeps the composer help available without a Settings router', () => {
  vi.stubGlobal('hermesDesktop', { semantierUi: true })
  render(<HelpHint />)
  expect(screen.getByText('/clear')).toBeTruthy()
  expect(screen.queryByRole('button')).toBeNull()
})

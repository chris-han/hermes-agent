import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import type { HermesConfigRecord } from '@/hermes'
import { I18nProvider, TRANSLATIONS, useI18n } from '@/i18n'
import { browseBackward, isBrowsingHistory, resetBrowseState } from '@/store/composer-input-history'

import { useComposerPlaceholder } from './use-composer-placeholder'

afterEach(cleanup)

it('localizes a reconnecting state when the saved Chinese locale loads', async () => {
  let resolveConfig!: (config: HermesConfigRecord) => void

  const configClient = {
    getConfig: () => new Promise<HermesConfigRecord>(resolve => { resolveConfig = resolve }),
    saveConfig: async () => ({ ok: true })
  }

  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <I18nProvider configClient={configClient} initialLocale="en">{children}</I18nProvider>
  )

  const { result } = renderHook(() => ({
    locale: useI18n().locale,
    placeholder: useComposerPlaceholder({ disabled: true, reconnecting: true, sessionId: null })
  }), { wrapper })

  expect(result.current.placeholder).toBe(TRANSLATIONS.en.composer.placeholderReconnecting)

  await act(async () => { resolveConfig({ display: { language: 'zh' } } as HermesConfigRecord) })
  await waitFor(() => expect(result.current.locale).toBe('zh'))
  await waitFor(() => expect(result.current.placeholder).toBe(TRANSLATIONS.zh.composer.placeholderReconnecting))
})

it('shows the newline shortcut across session persistence and locale changes', async () => {
  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <I18nProvider configClient={null} initialLocale="en">{children}</I18nProvider>
  )

  const { result, rerender } = renderHook(({ sessionId }: { sessionId: string | null }) => ({
    i18n: useI18n(),
    placeholder: useComposerPlaceholder({ disabled: false, reconnecting: false, sessionId })
  }), { initialProps: { sessionId: null as string | null }, wrapper })

  expect(result.current.placeholder).toBe(result.current.i18n.t.composer.hotkeyDescs['composer.newlineHint'])
  rerender({ sessionId: 'persisted-session' })
  expect(result.current.placeholder).toBe(result.current.i18n.t.composer.hotkeyDescs['composer.newlineHint'])

  await act(async () => { await result.current.i18n.setLocale('zh') })
  expect(result.current.placeholder).toBe(result.current.i18n.t.composer.hotkeyDescs['composer.newlineHint'])
})

it('clears the previous history cursor when locale and conversation change together', async () => {
  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <I18nProvider configClient={null} initialLocale="en">{children}</I18nProvider>
  )

  const { result, rerender } = renderHook(({ sessionId }: { sessionId: string }) => ({
    i18n: useI18n(),
    placeholder: useComposerPlaceholder({ disabled: false, reconnecting: false, sessionId })
  }), { initialProps: { sessionId: 'previous-session' }, wrapper })

  browseBackward('previous-session', 'draft', ['older message'])
  expect(isBrowsingHistory('previous-session')).toBe(true)

  await act(async () => {
    rerender({ sessionId: 'next-session' })
    await result.current.i18n.setLocale('zh')
  })

  expect(isBrowsingHistory('previous-session')).toBe(false)
  expect(result.current.placeholder).toBe(result.current.i18n.t.composer.hotkeyDescs['composer.newlineHint'])
  resetBrowseState('next-session')
})

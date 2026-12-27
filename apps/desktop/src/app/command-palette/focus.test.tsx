import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { onComposerFocusRequest } from '@/app/chat/composer/focus'
import { useKeybinds } from '@/app/hooks/use-keybinds'
import { $commandPaletteOpen, closeCommandPalette } from '@/store/command-palette'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { CommandPalette } from './index'

stubResizeObserver()
stubMenuDomApis()

afterEach(() => closeCommandPalette())

function Shell() {
  useKeybinds({
    archiveSelectedSession: vi.fn(),
    openNewSessionTab: vi.fn(),
    requestGateway: vi.fn(),
    startFreshSession: vi.fn(),
    toggleCommandCenter: vi.fn(),
    toggleSelectedPin: vi.fn()
  })

  return (
    <>
      <button>Search sessions</button>
      <span><button>Keyboard Shortcuts</button></span>
      <button>Next setting</button>
      <textarea aria-label="Composer" />
      <CommandPalette />
    </>
  )
}

async function open(path = '/settings') {
  const client = new QueryClient({ defaultOptions: { queries: { enabled: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}><Shell /></MemoryRouter>
    </QueryClientProvider>
  )

  const origin = screen.getByText('Keyboard Shortcuts')
  origin.focus()
  fireEvent.keyDown(origin, { code: 'KeyK', key: 'k', ctrlKey: true })
  const input = await screen.findByRole('combobox')
  await waitFor(() => expect(window.document.activeElement).toBe(input))
  fireEvent.wheel(input, { deltaY: 100 })

  return { origin, input }
}

async function settleClose() {
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  // Radix releases its focus scope after unmount. Allow the composer frame too.
  await act(async () => { await new Promise(resolve => window.setTimeout(resolve, 50)) })
}

it('returns focus once to the Settings control on dismiss after Ctrl+K and wheel', async () => {
  const { origin, input } = await open()
  const focus = vi.spyOn(origin, 'focus')
  fireEvent.keyDown(input, { key: 'Escape' })
  expect($commandPaletteOpen.get()).toBe(false)
  await settleClose()
  expect(window.document.activeElement?.tagName).toBe('BUTTON')
  expect(window.document.activeElement).toBe(origin)
  expect(focus).toHaveBeenCalledTimes(1)
  expect(fireEvent.keyDown(origin, { key: 'Tab', code: 'Tab' })).toBe(true)
})

it.each(['detached', 'disabled', 'hidden'])('ignores a %s origin', async state => {
  const { origin, input } = await open()
  const focus = vi.spyOn(origin, 'focus')

  if (state === 'detached') { origin.remove() }

  if (state === 'disabled') { origin.setAttribute('disabled', '') }

  if (state === 'hidden') { origin.hidden = true }
  fireEvent.keyDown(input, { key: 'Escape' })
  await settleClose()
  expect(focus).not.toHaveBeenCalled()
})

it('leaves focus to the selected Settings navigation action', async () => {
  const { origin } = await open()
  const focus = vi.spyOn(origin, 'focus')
  const items = await screen.findAllByRole('option')
  fireEvent.click(items[0])
  await settleClose()
  expect(focus).not.toHaveBeenCalled()
})

it('keeps focus claimed by a different surface during dismissal', async () => {
  const { origin, input } = await open()
  const focus = vi.spyOn(origin, 'focus')
  const next = screen.getByText('Next setting')
  fireEvent.keyDown(input, { key: 'Escape' })
  next.focus()
  await settleClose()
  expect(window.document.activeElement).toBe(next)
  expect(focus).not.toHaveBeenCalled()
})

it('preserves the active chat composer handoff on hotkey dismissal', async () => {
  const { input } = await open('/')
  const composer = screen.getByLabelText('Composer')
  const unsubscribe = onComposerFocusRequest(() => composer.focus())

  try {
    fireEvent.keyDown(input, { code: 'KeyK', key: 'k', ctrlKey: true })
    await settleClose()
    expect(window.document.activeElement).toBe(composer)
  } finally {
    unsubscribe()
  }
})

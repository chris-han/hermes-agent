// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { TitlebarControls } from '@/app/shell/titlebar-controls'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { AsimovIconContext } from '@/lib/icons'
import { $asimovRightLaneOpen, $leftSideOpen } from '@/store/layout'
import { stubResizeObserver } from '@/test/jsdom'

import { group, split } from '../model'
import {
  $collapsedTreeSides, $hiddenTreePanes, $layoutTree, $narrowPaneReveal, $narrowViewport,
  refreshAsimovDockFit, setAsimovDockFitContainer
} from '../store'

import { NarrowOverlays } from './narrow-overlays'

const viewport = vi.hoisted(() => {
  const state = { width: 1000 }
  vi.stubGlobal('matchMedia', (media: string) => {
    const maximum = /max-width:\s*([\d.]+)px/.exec(media)

    return {
      media,
      get matches() { return maximum !== null && state.width <= Number(maximum[1]) },
      addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {},
      dispatchEvent() { return true }, onchange: null,
    }
  })

  return state
})

beforeAll(() => stubResizeObserver())

const disposers: (() => void)[] = []
let width = 900

function mount(available: number, closed: 'left' | 'right', browser = false) {
  width = available
  viewport.width = available
  window.document.documentElement.dataset.hermesDesign = 'asimov'

  const pane = (id: string, placement: string, px?: number) => registry.register({
    id, area: 'panes', title: id,
    data: { placement, ...(px ? { width: `${px}px`, collapsible: true } : {}), revealAliases: id === 'sessions' ? ['chat-sidebar'] : [] },
    render: () => <div data-testid={`${id}-body`}>{id}</div>,
  })

  disposers.push(pane('sessions', 'left', 237), pane('workspace', 'main'), pane('files', 'right', 272), pane('review', 'right', 272))
  $hiddenTreePanes.set(new Set(['review']))
  const right = ['files', 'review']

  if (browser) {
    const id = 'preview-tile:url:handoff'

    disposers.push(registry.register({
      id, area: 'panes', title: 'Browser', data: { placement: 'main', minWidth: '352px' },
      render: () => <div data-testid="browser-body" />,
    }))
    right.unshift(id)
  }

  $layoutTree.set(split('row', [group(['sessions'], { id: 'grp-sessions' }), group(['workspace'], { id: 'grp-main' }), group(right, { id: 'grp-files', tabStrip: 'always' })]))
  $collapsedTreeSides.set(new Set([closed]))
  const container = window.document.createElement('div')
  vi.spyOn(container, 'getBoundingClientRect').mockImplementation(() => DOMRect.fromRect({ width, height: 800 }))
  setAsimovDockFitContainer(container)

  return render(
    <MemoryRouter initialEntries={['/']}>
      <I18nProvider configClient={null} initialLocale="en">
        <AsimovIconContext.Provider value>
          <TitlebarControls onOpenSettings={() => {}} />
          <NarrowOverlays globalHeader />
        </AsimovIconContext.Provider>
      </I18nProvider>
    </MemoryRouter>
  )
}

function click(side: 'left' | 'right') {
  const labels = side === 'left' ? /^(Show|Hide) sidebar$/i : /^(Show|Hide) right sidebar$/i
  const header = window.document.querySelector<HTMLElement>('[data-asimov-global-header]')!
  fireEvent.click(within(header).getByLabelText(labels))
}

function visible() {
  const narrow = $narrowViewport.get()
  const reveal = $narrowPaneReveal.get()

  return {
    left: narrow ? reveal?.id === 'sessions' : $leftSideOpen.get(),
    right: $asimovRightLaneOpen.get()
  }
}

afterEach(() => {
  cleanup()
  setAsimovDockFitContainer(null)
  $narrowViewport.set(false)
  $narrowPaneReveal.set(null)
  $layoutTree.set(null)
  $collapsedTreeSides.set(new Set())
  $hiddenTreePanes.set(new Set())
  delete window.document.documentElement.dataset.hermesDesign
  disposers.splice(0).forEach(dispose => dispose())
  vi.restoreAllMocks()
})

describe('Asimov global panel toggles', () => {
  it('keeps a wide Browser overlay after closing the opposite rail until the canvas fits', () => {
    mount(660, 'right', true)
    click('right')
    expect(visible()).toEqual({ left: false, right: true })
    expect(screen.getByTestId('browser-body').closest('[data-narrow-overlay]')).toBeTruthy()
    click('right')
    expect(visible()).toEqual({ left: false, right: false })
    click('right')
    expect(screen.getByTestId('browser-body').closest('[data-narrow-overlay]')).toBeTruthy()
    act(() => { width = 1200; viewport.width = width; refreshAsimovDockFit() })
    expect($narrowViewport.get()).toBe(false)
    expect(visible()).toEqual({ left: false, right: true })
  })

  it('at an actual two-lane fit constraint opens right in one click, then switches back and closes', () => {
    mount(900, 'right')
    expect(visible()).toEqual({ left: true, right: false })
    click('right')
    expect(visible()).toEqual({ left: false, right: true })

    if ($narrowViewport.get()) {expect(screen.getByTestId('files-body')).toBeTruthy()}
    click('left')
    expect(visible()).toEqual({ left: true, right: false })

    if ($narrowViewport.get()) {expect(screen.getByTestId('sessions-body')).toBeTruthy()}
    click('left')
    expect(visible()).toEqual({ left: false, right: false })
  })

  it('opens left from a docked right when the second rail cannot fit', () => {
    mount(900, 'left')
    expect(visible()).toEqual({ left: false, right: true })
    click('left')
    expect(visible()).toEqual({ left: true, right: false })

    if ($narrowViewport.get()) {expect(screen.getByTestId('sessions-body')).toBeTruthy()}
    click('right')
    expect(visible()).toEqual({ left: false, right: true })
  })

  it('closes the selected right side without bringing the previous left side back', () => {
    mount(900, 'right')
    click('right')
    expect(visible()).toEqual({ left: false, right: true })
    click('right')
    expect(visible()).toEqual({ left: false, right: false })
    act(() => { width = 1200; viewport.width = width; refreshAsimovDockFit() })
    expect(visible()).toEqual({ left: false, right: false })
  })

  it('keeps the existing media-floor overlay reachable by either header and closes repeated clicks', () => {
    mount(600, 'right')
    expect($narrowViewport.get()).toBe(true)
    click('left')
    expect(visible()).toEqual({ left: true, right: false })
    expect(screen.getByTestId('sessions-body')).toBeTruthy()
    click('right')
    expect(visible()).toEqual({ left: false, right: true })
    expect(screen.getByTestId('files-body')).toBeTruthy()
    expect(screen.queryByTestId('sessions-body')).toBeNull()
    click('right')
    expect(visible()).toEqual({ left: false, right: false })
    act(() => { width = 1200; viewport.width = width; refreshAsimovDockFit() })
    expect(visible()).toEqual({ left: false, right: false })
  })

  it('at and above the measured boundary both lanes remain independent', () => {
    mount(931, 'right')
    expect(visible()).toEqual({ left: true, right: false })
    click('right')
    expect(visible()).toEqual({ left: true, right: true })
    click('left')
    expect(visible()).toEqual({ left: false, right: true })
    click('left')
    expect(visible()).toEqual({ left: true, right: true })
    click('right')
    expect(visible()).toEqual({ left: true, right: false })
    act(() => { width = 1200; viewport.width = width; refreshAsimovDockFit() })
    expect(visible()).toEqual({ left: true, right: false })
  })
})

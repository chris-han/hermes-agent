import { readFileSync } from 'node:fs'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const html = readFileSync('index.html', 'utf8')

function start(reducedMotion = false) {
  const fixture = new DOMParser().parseFromString(html, 'text/html')
  document.body.append(...Array.from(fixture.body.children).filter(element => element.tagName !== 'SCRIPT'))
  vi.stubGlobal('matchMedia', () => ({ matches: reducedMotion }))

  const script = fixture.querySelector<HTMLScriptElement>('script[data-startup-prepaint]')
  expect(script).not.toBeNull()
  new Function(script!.textContent!)()

  return {
    mark: document.querySelector<HTMLElement>('#startup-mark')!,
    mountShell: async () => {
      document.getElementById('root')!.append(document.createElement('main'))
      await Promise.resolve()
    }
  }
}

beforeEach(() => vi.useFakeTimers())

afterEach(() => {
  document.body.replaceChildren()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

it('skips the mark when the shell commits before the reveal threshold', async () => {
  const { mark, mountShell } = start()
  expect(mark.hidden).toBe(true)
  await mountShell()
  vi.advanceTimersByTime(300)
  expect(mark.isConnected).toBe(false)
  expect(vi.getTimerCount()).toBe(0)
})

it('decodes during renderer preparation and stops on the shell commit', async () => {
  const { mark, mountShell } = start()
  vi.advanceTimersByTime(150)
  expect(mark.hidden).toBe(false)
  expect(mark.textContent).toMatch(/^SĒMA/)
  const firstFrame = mark.textContent
  vi.advanceTimersByTime(600)
  expect(mark.textContent).toBe('SĒMANTIKÓS')
  expect(firstFrame).not.toBe(mark.textContent)
  await mountShell()
  expect(mark.isConnected).toBe(false)
  expect(vi.getTimerCount()).toBe(0)
})

it('shows the resolved wordmark during a slow start with reduced motion', async () => {
  const { mark, mountShell } = start(true)
  vi.advanceTimersByTime(150)
  expect(mark.hidden).toBe(false)
  expect(mark.textContent).toBe('SEMANTIER')
  expect(vi.getTimerCount()).toBe(0)
  await mountShell()
  expect(mark.isConnected).toBe(false)
})

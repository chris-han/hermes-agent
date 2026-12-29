import { EventEmitter } from 'node:events'

import { BrowserWindow, dialog } from 'electron'
import { beforeEach, expect, test, vi } from 'vitest'

import { bindOriginalNativeWindow, type NativeOperationObservation } from './native-protected-window'

vi.mock('electron', () => ({
  BrowserWindow: { fromWebContents: vi.fn() },
  dialog: { showMessageBox: vi.fn() }
}))

const selection: NativeOperationObservation = {
  operation: 'native.effect', selectionDigest: 'a'.repeat(64), summary: 'Allow one approved change', detail: 'Exact fixture'
}

function original() {
  let visible = true
  let closed = false
  let route: object | null = {}
  let current = true
  let viewer = true
  const frame = { url: 'app://desktop/chat', detached: false, isDestroyed: () => false }
  const sender = Object.assign(new EventEmitter(), { id: 1, mainFrame: frame, isDestroyed: () => false })
  const parent = Object.assign(new EventEmitter(), {
    webContents: sender, isVisible: () => visible, isMinimized: () => false, isDestroyed: () => closed
  })
  const event = { sender, senderFrame: frame }
  let parentNow = parent
  const signal = new AbortController()
  vi.mocked(BrowserWindow.fromWebContents).mockImplementation(value => value === sender as never ? parentNow as never : null)
  const owner = bindOriginalNativeWindow(event as never, signal.signal,
    () => { if (!viewer) { throw Error('wrong viewer') } }, () => route, () => current)
  if (!owner) { throw Error('fixture original unavailable') }
  return { owner, parent, sender, event, signal,
    hide: () => { visible = false; parent.emit('hide'); visible = true },
    close: () => { closed = true; parent.emit('closed') },
    navigate: () => { sender.emit('did-start-navigation', { isMainFrame: true }) },
    replaceRoute: () => { route = {} },
    loseViewer: () => { viewer = false },
    endTurn: () => { current = false },
    replaceWindow: () => { parentNow = Object.assign(new EventEmitter(), { ...parent }) }
  }
}

beforeEach(() => { vi.resetAllMocks() })

test('one real native-modal outcome, exact independent observation, one last-send', async () => {
  const { owner, parent } = original()
  vi.mocked(dialog.showMessageBox).mockResolvedValueOnce({ response: 1, checkboxChecked: false })
  let effects = 0
  const dispatch = async (_: Readonly<NativeOperationObservation>, _signal: AbortSignal, last: () => Promise<void>) => {
    await last()
    effects++
    await expect(last()).rejects.toThrow()
    return 'fixture-result'
  }
  expect(await owner.runOnce(selection, async () => selection, dispatch)).toEqual({ status: 'RETURNED', value: 'fixture-result' })
  expect(await owner.runOnce(selection, async () => selection, dispatch)).toEqual({ status: 'DENIED' })
  expect(dialog.showMessageBox).toHaveBeenCalledTimes(1)
  expect(vi.mocked(dialog.showMessageBox).mock.calls[0][0]).toBe(parent)
  expect(dialog.showMessageBox).toHaveBeenCalledWith(parent, expect.objectContaining({
    buttons: ['Cancel', 'Allow once'], cancelId: 0, defaultId: 0, noLink: true
  }))
  expect(effects).toBe(1)
  owner.dispose()
})

test.each(['hide', 'close', 'navigate', 'replaceRoute', 'loseViewer', 'endTurn', 'replaceWindow'] as const)(
  'revocation after the modal does not grant a physical effect: %s', async cut => {
    const fixture = original()
    vi.mocked(dialog.showMessageBox).mockImplementation(async () => {
      fixture[cut]()
      return { response: 1, checkboxChecked: false }
    })
    const dispatch = vi.fn(async () => 'not sent')
    expect(await fixture.owner.runOnce(selection, async () => selection, dispatch)).toEqual({ status: 'DENIED' })
    expect(dispatch).not.toHaveBeenCalled()
    fixture.owner.dispose()
    expect(fixture.parent.listenerCount('hide')).toBe(0)
    expect(fixture.sender.listenerCount('did-start-navigation')).toBe(0)
  }
)

test('cancel-default, mismatch before modal and late last-send revocation', async () => {
  const fixture = original()
  vi.mocked(dialog.showMessageBox).mockResolvedValueOnce({ response: 0, checkboxChecked: false })
  const denied = vi.fn(async () => 'not sent')
  expect(await fixture.owner.runOnce(selection, async () => selection, denied)).toEqual({ status: 'DENIED' })
  expect(denied).not.toHaveBeenCalled()
  const changed = { ...selection, selectionDigest: 'b'.repeat(64) }
  expect(await fixture.owner.runOnce(changed, async () => selection, denied)).toEqual({ status: 'DENIED' })
  const third = { ...selection, selectionDigest: 'c'.repeat(64) }
  vi.mocked(dialog.showMessageBox).mockResolvedValueOnce({ response: 1, checkboxChecked: false })
  const sent = vi.fn()
  const result = await fixture.owner.runOnce(third, async () => third, async (_, __, last) => {
    fixture.hide()
    await last()
    sent()
  })
  expect(result).toEqual({ status: 'UNKNOWN' })
  expect(sent).not.toHaveBeenCalled()
  fixture.owner.dispose()
})

test.each(['window', 'frame', 'route'] as const)(
  'unavailable %s during synchronous capture leaves no approval or listeners', lost => {
    const fixture = original()
    fixture.owner.dispose()
    const unavailable = () => { throw new Error('source is no longer available') }

    if (lost === 'window') {vi.mocked(BrowserWindow.fromWebContents).mockImplementationOnce(unavailable)}
    if (lost === 'frame') {Object.defineProperty(fixture.event.senderFrame, 'url', { get: unavailable })}
    const route = lost === 'route' ? unavailable : () => ({})

    expect(bindOriginalNativeWindow(fixture.event as never, fixture.signal.signal, vi.fn(), route, () => true)).toBeNull()
    expect(dialog.showMessageBox).not.toHaveBeenCalled()
    expect(fixture.parent.listenerCount('hide')).toBe(0)
    expect(fixture.sender.listenerCount('did-start-navigation')).toBe(0)
  }
)

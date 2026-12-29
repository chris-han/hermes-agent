import { BrowserWindow, dialog, type IpcMainInvokeEvent } from 'electron'

import type { HostedTurnReceipt } from './native-hosted-turn'

/** A trusted native operation owner independently observes this exact selection.
 *  A renderer or worker proposal, a preview, or a dialog answer alone is not a grant. */
export interface NativeOperationObservation {
  operation: string
  selectionDigest: string
  summary: string
  detail: string
}

type NativeOperationResult<T> = { status: 'DENIED' | 'UNKNOWN' } | { status: 'RETURNED'; value: T }

type Observe = () => Promise<NativeOperationObservation>
type Dispatch<T> = (selection: Readonly<NativeOperationObservation>, signal: AbortSignal,
  revalidate: () => Promise<void>) => Promise<T>

export interface NativeForegroundApproval {
  runOnce<T>(expected: NativeOperationObservation, observe: Observe, dispatch: Dispatch<T>): Promise<NativeOperationResult<T>>
  dispose(): void
}

export interface NativeTurnBinding {
  origin: string
  scope: Readonly<{ userId: string; workspaceId: string; organizationId: string }>
  canonicalSessionId: string
  renderedSessionId: string
  senderId: number
  streamId: string
  hostedReceipt?: HostedTurnReceipt
}

/** Startup owner only. No renderer/worker-callable registration path. */
export type BindProtectedNativeOperation = (turn: Readonly<NativeTurnBinding>, signal: AbortSignal,
  foreground: NativeForegroundApproval, refreshHostedTurn?: () => Promise<HostedTurnReceipt>) => void | Promise<void>

const digestPattern = /^[a-f0-9]{64}$/
const operationPattern = /^[A-Za-z0-9_.:/-]{1,200}$/

function validDisplayText(text: string, multiline: boolean): boolean {
  for (const character of text) {
    const unit = character.charCodeAt(0)
    if ((unit < 32 && !(multiline && unit === 10)) || unit === 127) { return false }
  }

  return true
}

function valid(value: NativeOperationObservation): boolean {
  return Boolean(value && Object.keys(value).sort().join(',') === 'detail,operation,selectionDigest,summary' && operationPattern.test(value.operation) && digestPattern.test(value.selectionDigest) &&
    typeof value.summary === 'string' && value.summary.trim() === value.summary && value.summary.length > 0 &&
    value.summary.length <= 200 && validDisplayText(value.summary, false) &&
    typeof value.detail === 'string' && value.detail.length <= 1500 && validDisplayText(value.detail, true))
}

function same(left: NativeOperationObservation, right: NativeOperationObservation): boolean {
  return valid(left) && valid(right) && left.operation === right.operation &&
    left.selectionDigest === right.selectionDigest && left.summary === right.summary && left.detail === right.detail
}

function unavailable(): never { throw new Error('Protected native original window unavailable.') }

function originalSource(event: IpcMainInvokeEvent, currentRoute: () => object | null) {
  // Navigation can invalidate Electron getters before the first live check.
  try {
    const sender = event.sender
    const frame = event.senderFrame
    const parent = BrowserWindow.fromWebContents(sender)
    const route = currentRoute()
    const document = frame?.url

    if (!parent || !frame || !route || !document) {return null}

    return { sender, frame, parent, route, document }
  } catch {
    return null
  }
}

/** Reuses the genuine native modal, guarded by the original foreground window,
 *  exact main-frame/document identity and incumbent origin/viewer/turn owner. */
export function bindOriginalNativeWindow(event: IpcMainInvokeEvent, externalSignal: AbortSignal,
  assertViewer: () => void, currentRoute: () => object | null, currentTurn: () => boolean): NativeForegroundApproval | null {
  const source = originalSource(event, currentRoute)

  if (!source || externalSignal.aborted) {return null}
  const { sender, frame, parent, route, document } = source
  const owner = new AbortController()
  const signal = AbortSignal.any([externalSignal, owner.signal])
  const seen = new Set<string>()
  let busy = false
  const revoke = () => owner.abort()
  function live(): void {
    signal.throwIfAborted()
    try {
      if (parent.isDestroyed() || !parent.isVisible() || parent.isMinimized() || sender.isDestroyed() ||
          parent.webContents !== sender || BrowserWindow.fromWebContents(sender) !== parent ||
          frame.detached || frame.isDestroyed() || event.senderFrame !== frame || sender.mainFrame !== frame ||
          frame.url !== document || currentRoute() !== route || !currentTurn()) { unavailable() }
      assertViewer()
    } catch { revoke(); unavailable() }
  }
  try { live() } catch { return null }

  const navigation = (details: { isMainFrame: boolean }) => { if (details.isMainFrame) { revoke() } }
  const inPage = (_event: Electron.Event, _url: string, isMainFrame: boolean) => { if (isMainFrame) { revoke() } }
  parent.on('hide', revoke).on('minimize', revoke).on('closed', revoke)
  sender.on('destroyed', revoke).on('render-process-gone', revoke)
    .on('did-start-navigation', navigation).on('did-navigate-in-page', inPage)
  const cleanup = () => {
    parent.off('hide', revoke).off('minimize', revoke).off('closed', revoke)
    sender.off('destroyed', revoke).off('render-process-gone', revoke)
      .off('did-start-navigation', navigation).off('did-navigate-in-page', inPage)
    signal.removeEventListener('abort', cleanup)
  }
  signal.addEventListener('abort', cleanup, { once: true })

  return {
    dispose: () => { revoke(); cleanup() },
    async runOnce<T>(expected: NativeOperationObservation, observe: Observe, dispatch: Dispatch<T>): Promise<NativeOperationResult<T>> {
      if (!valid(expected) || seen.has(expected.selectionDigest) || busy) { return { status: 'DENIED' } }
      const selected = Object.freeze({ operation: expected.operation, selectionDigest: expected.selectionDigest,
        summary: expected.summary, detail: expected.detail })
      let dispatchStarted = false
      let lastSendChecked = false
      busy = true
      seen.add(selected.selectionDigest)
      async function revalidate(): Promise<void> {
        live()
        if (!same(await observe(), selected)) { unavailable() }
        live()
      }
      try {
        await revalidate()
        const choice = await dialog.showMessageBox(parent, {
          type: 'question', message: selected.summary,
          detail: `${selected.detail}\n\nOperation: ${selected.operation}\nSelection: ${selected.selectionDigest}`,
          buttons: ['Cancel', 'Allow once'], cancelId: 0, defaultId: 0, noLink: true, signal
        })
        if (choice.response !== 1 || signal.aborted) { return { status: 'DENIED' } }
        await revalidate()
        dispatchStarted = true
        const result = await dispatch(selected, signal, async () => {
          if (lastSendChecked) { unavailable() }
          await revalidate()
          lastSendChecked = true
        })
        // A result without a last-send live check is never an accepted effect.
        if (!lastSendChecked) { unavailable() }
        await revalidate()
        return { status: 'RETURNED', value: result }
      } catch {
        return { status: dispatchStarted ? 'UNKNOWN' : 'DENIED' }
      } finally {
        busy = false
      }
    }
  }
}

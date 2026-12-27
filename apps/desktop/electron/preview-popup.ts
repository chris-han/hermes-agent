import { randomUUID } from 'node:crypto'

import { app, BrowserWindow, type IpcMain, session, type WebContents, webContents, WebContentsView } from 'electron'

import { canOpenPreviewPopup } from './preview-popup-policy'
import type { PreviewPopupBounds, PreviewPopupCommand, PreviewPopupState } from './preview-popup-types'

interface Source {
  owner: WebContents
  tabId: string
  workspaceOrigin?: string
  inputAt: number | null
}

interface Popup {
  owner: WebContents
  view: WebContentsView
  source: Source
  claimed: boolean
  timeout: ReturnType<typeof setTimeout>
}

/** Native popup WebContents must retain Electron's supplied options, including
 * the pre-created webContents. Reopening the URL loses the opener and POST. */
export class PreviewPopupManager {
  private readonly sources = new Map<number, Source>()
  private readonly popups = new Map<string, Popup>()

  register(owner: WebContents, guest: WebContents, tabId: string, workspace?: { origin: string; partition: string }): boolean {
    if (guest.isDestroyed() || guest.getType() !== 'webview' || guest.hostWebContents !== owner ||
        !tabId.startsWith('url:') || tabId.length > 1024) {return false}

    if (workspace && (workspace.origin !== 'https://cloud.semantier.cn' ||
        !/^persist:semantier-workspace-[a-zA-Z0-9_-]+$/.test(workspace.partition))) {return false}

    const partition = workspace?.partition ?? 'persist:hermes-preview'

    if (guest.session !== session.fromPartition(partition)) {return false}

    const prior = this.sources.get(guest.id)

    if (prior) {return prior.owner === owner && prior.tabId === tabId}

    const source: Source = { owner, tabId, workspaceOrigin: workspace?.origin, inputAt: null }
    this.track(guest, source)

    return true
  }

  private track(contents: WebContents, source: Source) {
    this.sources.set(contents.id, source)

    const mouse = (_event: Electron.Event, input: Electron.MouseInputEvent) => {
      if (input.type === 'mouseDown' && (input.button === 'left' || input.button === 'middle')) {
        source.inputAt = Date.now()
      }
    }

    const key = (_event: Electron.Event, input: Electron.Input) => {
      if (input.type === 'keyDown' && !input.isAutoRepeat) {source.inputAt = Date.now()}
    }

    contents.on('before-mouse-event', mouse)
    contents.on('before-input-event', key)
    contents.setWindowOpenHandler(details => {
      let origin = 'null'

      try { origin = contents.mainFrame.origin } catch { /* destroyed frame */ }

      const allowed = canOpenPreviewPopup({
        url: details.url,
        openerOrigin: origin,
        referrer: details.referrer?.url ?? '',
        inputAt: source.inputAt,
        now: Date.now(),
        workspaceOrigin: source.workspaceOrigin
      })

      if (!allowed || source.owner.isDestroyed() || !BrowserWindow.fromWebContents(source.owner)) {
        return { action: 'deny' }
      }

      source.inputAt = null

      return {
        action: 'allow',
        outlivesOpener: true,
        overrideBrowserWindowOptions: {
          webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true, webviewTag: false }
        },
        createWindow: options => {
          const window = BrowserWindow.fromWebContents(source.owner)

          if (!window || window.isDestroyed()) {throw new Error('Popup owner is closed')}
          const popupId = randomUUID()
          const view = new WebContentsView(options)
          const child = view.webContents
          view.setVisible(false)
          window.contentView.addChildView(view)
          const timeout = setTimeout(() => this.close(popupId), 15000)
          this.popups.set(popupId, { owner: source.owner, view, source, claimed: false, timeout })
          this.track(child, { owner: source.owner, tabId: 'url:browser-popup-' + popupId,
            workspaceOrigin: source.workspaceOrigin, inputAt: null })

          const guard = (event: Electron.Event, url: string) => {
            if (!this.allowedNavigation(url, source.workspaceOrigin)) {event.preventDefault()}
          }

          child.on('will-navigate', guard)
          child.on('will-redirect', guard)
          const notify = () => this.sendState(popupId)
          child.on('did-navigate', notify)
          child.on('did-navigate-in-page', notify)
          child.on('did-start-loading', notify)
          child.on('did-stop-loading', notify)
          child.on('page-title-updated', notify)
          child.once('destroyed', () => this.remove(popupId))
          setImmediate(() => {
            if (!source.owner.isDestroyed() && this.popups.has(popupId)) {
              source.owner.send('hermes:preview-popup:created', { parentTabId: source.tabId, popupId, url: details.url })
            }
          })

          return child
        }
      }
    })
    contents.once('destroyed', () => this.sources.delete(contents.id))
  }

  private allowedNavigation(url: string, workspaceOrigin?: string): boolean {
    if (url === 'about:blank') {return true}

    try {
      const target = new URL(url)

      return (target.protocol === 'http:' || target.protocol === 'https:') && !target.username && !target.password &&
        (!workspaceOrigin || target.origin === workspaceOrigin)
    } catch {return false}
  }

  private sendState(popupId: string) {
    const popup = this.popups.get(popupId)

    if (!popup || popup.owner.isDestroyed()) {return}
    const contents = popup.view.webContents

    if (contents.isDestroyed()) {return}

    const state: PreviewPopupState = {
      popupId, url: contents.getURL(), title: contents.getTitle(), loading: contents.isLoading(),
      back: contents.navigationHistory.canGoBack(), forward: contents.navigationHistory.canGoForward()
    }

    popup.owner.send('hermes:preview-popup:state', state)
  }

  private remove(popupId: string) {
    const popup = this.popups.get(popupId)

    if (!popup) {return}
    this.popups.delete(popupId)
    clearTimeout(popup.timeout)
    const window = BrowserWindow.fromWebContents(popup.owner)

    if (window && !window.isDestroyed()) {window.contentView.removeChildView(popup.view)}

    if (!popup.owner.isDestroyed()) {popup.owner.send('hermes:preview-popup:closed', popupId)}
  }

  private close(popupId: string) {
    const popup = this.popups.get(popupId)

    if (!popup) {return}
    const contents = popup.view.webContents
    this.remove(popupId)

    if (!contents.isDestroyed()) {contents.close({ waitForBeforeUnload: false })}
  }

  unregister(owner: WebContents, guestId: number) {
    const source = this.sources.get(guestId)

    if (!source || source.owner !== owner) {return}
    this.sources.delete(guestId)
    const guest = webContents.fromId(guestId)

    if (guest && !guest.isDestroyed()) {guest.setWindowOpenHandler(() => ({ action: 'deny' }))}
  }

  command(owner: WebContents, command: PreviewPopupCommand) {
    const popup = this.popups.get(command?.popupId)

    if (!popup || popup.owner !== owner) {return}
    const contents = popup.view.webContents

    if (contents.isDestroyed()) {return}

    switch (command.action) {
      case 'claim':
        popup.claimed = true
        clearTimeout(popup.timeout)
        this.sendState(command.popupId)

        break

      case 'close': this.close(command.popupId);

 break

      case 'back': if (contents.navigationHistory.canGoBack()) {contents.navigationHistory.goBack()}

 break

      case 'forward': if (contents.navigationHistory.canGoForward()) {contents.navigationHistory.goForward()}

 break

      case 'reload': contents.reload();

 break

      case 'devtools': if (contents.isDevToolsOpened()) {contents.closeDevTools()} else {contents.openDevTools({ mode: 'detach' })}

 break

      case 'navigate':
        if (this.allowedNavigation(command.url, popup.source.workspaceOrigin)) {
          void contents.loadURL(command.url).catch(() => {})
        }

        break
    }
  }

  bounds(owner: WebContents, popupId: string, bounds: PreviewPopupBounds) {
    const popup = this.popups.get(popupId)

    if (!popup || popup.owner !== owner || !popup.claimed || !bounds) {return}
    const window = BrowserWindow.fromWebContents(owner)

    if (!window || window.isDestroyed()) {return}
    const scale = owner.getZoomFactor()
    const area = window.getContentBounds()
    const x = Math.max(0, Math.round(bounds.x * scale))
    const y = Math.max(0, Math.round(bounds.y * scale))
    const width = Math.min(area.width - x, Math.round(bounds.width * scale))
    const height = Math.min(area.height - y, Math.round(bounds.height * scale))
    const visible = bounds.visible === true && [x, y, width, height].every(Number.isFinite) && width > 0 && height > 0
    popup.view.setVisible(visible)

    if (visible) {popup.view.setBounds({ x, y, width, height })}
  }

  disposeOwner(owner: WebContents) {
    for (const [id, popup] of this.popups) {if (popup.owner === owner) {this.close(id)}}

    for (const [id, source] of this.sources) {if (source.owner === owner) {this.sources.delete(id)}}
  }
}

export function registerPreviewPopupIpc(ipc: IpcMain) {
  const manager = new PreviewPopupManager()
  // An enabled webview must deny popups until its owning tab registers.
  app.on('web-contents-created', (_event, contents) => {
    if (contents.getType() === 'webview') {contents.setWindowOpenHandler(() => ({ action: 'deny' }))}
  })
  ipc.handle('hermes:preview-popup:register', (event, guestId: number, tabId: string, workspace?: { origin: string; partition: string }) => {
    const guest = Number.isSafeInteger(guestId) ? webContents.fromId(guestId) : undefined

    if (!guest || typeof tabId !== 'string') {return false}
    const registered = manager.register(event.sender, guest, tabId, workspace)

    if (registered) {event.sender.once('destroyed', () => manager.disposeOwner(event.sender))}

    return registered
  })
  ipc.handle('hermes:preview-popup:unregister', (event, guestId: number) => manager.unregister(event.sender, guestId))
  ipc.handle('hermes:preview-popup:command', (event, command: PreviewPopupCommand) => manager.command(event.sender, command))
  ipc.on('hermes:preview-popup:bounds', (event, popupId: string, bounds: PreviewPopupBounds) => manager.bounds(event.sender, popupId, bounds))
}

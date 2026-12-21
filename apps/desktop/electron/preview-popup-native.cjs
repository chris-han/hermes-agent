// Run through scripts/test-preview-popup-native.mjs with the bundled manager.
const { app, BrowserWindow } = require('electron')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const http = require('node:http')
const os = require('node:os')
const path = require('node:path')
const { PreviewPopupManager } = require(process.argv[2])

const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'semantier-popup-test-'))
app.setPath('userData', profile)
app.commandLine.appendSwitch('disable-gpu')
app.commandLine.appendSwitch('no-proxy-server')
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))
async function waitFor(check, message) {
  for (let i = 0; i < 60; i++) {
    const value = check()
    if (value) return value
    await sleep(100)
  }
  throw Error(message)
}

const server = http.createServer((req, res) => {
  if (req.url === '/authorize') {
    res.writeHead(302, { location: '/callback' })
    res.end()
    return
  }
  res.writeHead(200, { 'content-type': 'text/html', 'content-security-policy': "default-src 'self'; script-src 'unsafe-inline'" })
  res.end(req.url === '/source'
    ? '<script>window.draft="kept";window.messages=[];addEventListener("message",e=>messages.push(e.data))</script>' +
      '<button style="position:absolute;left:0;top:0;width:200px;height:80px" onclick="window.auth=window.open(\'about:blank\',\'_blank\');window.auth.location=\'/authorize\'">Sign in</button>'
    : '<script>window.callbackReady=!!window.opener</script>OAuth callback')
})

let win, manager
app.whenReady().then(async () => {
  try {
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
    const origin = 'http://127.0.0.1:' + server.address().port
    win = new BrowserWindow({ show: false, width: 800, height: 600,
      webPreferences: { webviewTag: true, contextIsolation: true, nodeIntegration: false, sandbox: true } })
    let guest
    app.on('web-contents-created', (_event, contents) => {
      if (contents.getType() === 'webview') guest = contents
    })
    await win.loadURL('data:text/html,' + encodeURIComponent(
      '<webview allowpopups partition="persist:hermes-preview" src="' + origin + '/source" style="width:700px;height:500px"></webview>'))
    await waitFor(() => guest && !guest.isLoading() && guest.getURL().endsWith('/source'), 'source not loaded')
    manager = new PreviewPopupManager()
    assert.equal(manager.register(win.webContents, guest, 'url:browser-source'), true)
    assert.equal(manager.register(win.webContents, guest, 'file:invalid'), false)

    // A script without recent native input cannot open a tab.
    await guest.executeJavaScript('window.open(' + JSON.stringify(origin + '/unauthorized') + ', "_blank")')
    await sleep(300)
    assert.equal(Reflect.get(manager, 'popups').size, 0)

    // Send real Chromium input through the Electron guest.
    guest.sendInputEvent({ type: 'mouseDown', x: 30, y: 30, button: 'left', clickCount: 1 })
    guest.sendInputEvent({ type: 'mouseUp', x: 30, y: 30, button: 'left', clickCount: 1 })
    // Hidden windows do not receive DOM clicks on all Windows hosts.
    // Execute the button with Chromium user activation after native input.
    await guest.executeJavaScript('document.querySelector("button").click()', true)
    const entry = await waitFor(() => [...Reflect.get(manager, 'popups').entries()][0], 'native click did not create a tab')
    const [popupId, popup] = entry
    manager.command(win.webContents, { action: 'claim', popupId })
    manager.bounds(win.webContents, popupId, { x: 0, y: 0, width: 500, height: 350, visible: true })
    const child = popup.view.webContents
    await waitFor(() => child.getURL().endsWith('/callback') && !child.isLoading(), 'OAuth redirect did not finish')
    assert.equal(await child.executeJavaScript('window.callbackReady'), true)
    assert.equal(child.session, guest.session)
    await child.executeJavaScript('window.opener.postMessage("oauth-ok", "*")')
    await waitFor(() => !guest.isDestroyed(), 'source was destroyed')
    await sleep(200)
    assert.deepEqual(await guest.executeJavaScript('({draft:window.draft, messages:window.messages, url:location.href})'),
      { draft: 'kept', messages: ['oauth-ok'], url: origin + '/source' })

    await child.executeJavaScript('window.close()')
    await waitFor(() => !Reflect.get(manager, 'popups').has(popupId), 'OAuth window.close did not close the tab')
    console.log('DESKTOP_BROWSER_POPUP_NEW_TAB_VERIFIED', JSON.stringify({
      platform: process.platform, electron: process.versions.electron,
      nativeInput: true, redirect: true, opener: true, sameSession: true, originalState: true, close: true
    }))
  } finally {
    if (win && !win.isDestroyed()) {
      manager?.disposeOwner(win.webContents)
      win.destroy()
    }
    server.close()
  }
}).then(() => app.exit(0), error => { console.error(error); app.exit(1) })
app.on('quit', () => { try { fs.rmSync(profile, { recursive: true, force: true, maxRetries: 3 }) } catch {} })
setTimeout(() => { console.error('Native popup test timed out'); app.exit(2) }, 20000).unref()

import { readFileSync, writeFileSync } from 'node:fs'

import { setupMockBackend } from './fixtures'
import { expect, test } from './test'
const origin = 'https://localhost:31443'
const accountFile = process.env.VV_TENDER_ACCOUNT_FILE
const reviewFile = process.env.VV_TENDER_REVIEW_FILE
const spki = process.env.VV_TENDER_TLS_SPKI
test.skip(!accountFile || !reviewFile || !spki, 'Requires authorized existing isolated signed fixture')
test.use({ screenshot: 'off', trace: 'off', video: 'off' })
test('canonical native Tender entry reads the existing signed owner', async () => {
  const info = test.info()
  test.setTimeout(180_000)
  const account = JSON.parse(readFileSync(accountFile!, 'utf8'))
  const review = JSON.parse(readFileSync(reviewFile!, 'utf8'))
  const fixture = await setupMockBackend({prepareSandbox: () => ({HERMES_FIXTURE_TRUSTED_TLS_SPKI:spki!})})
  const page = fixture.page
  const errors: string[] = []
  const localFailures: string[]=[]
  const localPath = (value:string) => {
    const url=new URL(value)
    return url.hostname==='127.0.0.1' && url.protocol==='http:' && url.pathname.match(/\.(?:js|mjs|ts|tsx|css|json)$/) ? url.pathname.split('/').slice(-2).join('/') : null
  }
  page.on('pageerror', error => errors.push(error.name))
  page.on('response',response => {
    const resource=localPath(response.url())
    if(resource&&response.status()>=400&&localFailures.length<30) {localFailures.push(response.status()+':'+resource)}
  })
  page.on('requestfailed',request => {
    const resource=localPath(request.url())
    if(resource&&localFailures.length<30) {localFailures.push('failed:'+resource)}
  })
  const probe = async (stage:string) => {
    const snapshot=await page.evaluate(() => ({
      mainWindow: !new URLSearchParams(location.search).get('win'),
      nativeBridge: Boolean(window.hermesDesktop?.workspace),
      semantierUi: window.hermesDesktop?.semantierUi === true,
      mountedRoot: Boolean(document.getElementById('root')?.childElementCount),
      viewport:{width:window.innerWidth,height:window.innerHeight},
      navVisible: Boolean(document.querySelector('nav[aria-label]')),
      navButtons: Array.from(document.querySelectorAll('nav[aria-label] button'))
        .map(button=>button.getAttribute('title')||button.getAttribute('aria-label')||'')
        .filter(value=>/^(Applications|应用|More|更多|Operations|运营|Knowledge|知识|Chat|聊天)$/i.test(value)),
    }))
    writeFileSync(info.outputPath('startup-'+stage+'.json'),JSON.stringify({...snapshot,pageErrorTypes:errors,localFailures},null,2),{mode:0o600})
  }
  try {
    await page.waitForFunction(() => Boolean(window.hermesDesktop?.workspace?.passwordLogin && window.hermesDesktop?.connections), { timeout: 45000 })
    await page.setViewportSize({width:1500,height:860})
    await probe('before-auth')
    await expect(page.getByRole('navigation',{name:/Navigation|导航/})).toBeVisible({timeout:90000})
    await probe('initial-render')
    const authorized = await page.evaluate(async ({origin, login, password}) => {
      const native = window.hermesDesktop!
      const identity = await native.workspace!.passwordLogin(origin, login, password)
      if (!identity.authenticated) {return false}
      const result = await native.connections.save({ kind:'cloud', label:'Isolated Tender Workspace',transport:'semantier-workspace-http',url:origin })
      if (!result.ok) {return false}
      await native.connections.setPrimary(result.connection.id)
      return true
    }, {origin,login:account.login,password:account.password})
    expect(authorized).toBe(true)
    await probe('after-auth')
    const nav=page.getByRole('navigation',{name:/Navigation|导航/})
    await expect(nav).toBeVisible({timeout:45000})
    await probe('navigation')
    const applicationMenu=nav.getByRole('button',{name:/Applications|应用/})
    const compactMenu=nav.getByRole('button',{name:/More|更多/})
    if (await applicationMenu.isVisible()) {await applicationMenu.click()}
    else if (await compactMenu.isVisible()) {await compactMenu.click()}
    else {throw Error('Actual navigation has neither Applications nor compact More')}

    await page.getByRole('menuitem',{name:'Tender Law',exact:true}).click()
    await expect(page.getByRole('region',{name:/Recent reviews|最近审阅/})).toBeVisible({timeout:45000})
    await expect(page.getByRole('button',{name:/New review|新建审阅/})).toBeVisible()
    await page.screenshot({path:info.outputPath('actual-native-canonical-entry.png')})
    const search = new URL(review.route,origin).search
    await page.evaluate(search => {location.hash='/tender-case-review'+search},search)
    await expect(page.getByTestId('tender-review-stage')).toBeVisible({timeout:30000})
    await page.screenshot({path:info.outputPath('actual-native-existing-review.png')})
  } finally { await probe('final').catch(()=>undefined); await fixture.cleanup() }
})

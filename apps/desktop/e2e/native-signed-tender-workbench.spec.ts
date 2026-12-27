import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { basename } from 'node:path'

import { setupMockBackend } from './fixtures'
import { expect, test } from './test'

// Playwright evaluates these callbacks in the native page. Keep the preload
// subset local to this spec: the E2E project excludes the renderer graph.
interface SignedWorkspaceIdentity {
  authenticated: boolean
  dataset_type?: string | null
  organization_id?: string | null
  user?: { user_id: string } | null
  workspace?: { id: string } | null
}

declare const window: Window & {
  hermesDesktop?: {
    semantierUi?: boolean
    connections: {
      save(input: { kind: 'cloud'; label: string; transport: 'semantier-workspace-http'; url: string }):
        Promise<{ ok: boolean; connection: { id: string } }>
      setPrimary(id: string): Promise<{ ok: boolean }>
    }
    workspace?: {
      passwordLogin(origin: string, login: string, password: string): Promise<SignedWorkspaceIdentity>
      identity(origin: string): Promise<SignedWorkspaceIdentity>
      tenderWorkbenchOperation(
        origin: string,
        scope: { userId: string; workspaceId: string; organizationId: string },
        path: string, method: 'GET', requestId: string, session?: string
      ): Promise<{ status: number; body: unknown } | { status: number; bytes: Uint8Array }>
    }
  }
}

const origin = process.env.VV_TENDER_TARGET === '4473' ? 'https://localhost:4473' : 'https://localhost:31443'
const accountFile = process.env.VV_TENDER_ACCOUNT_FILE
const reviewFile = process.env.VV_TENDER_REVIEW_FILE
const retainedHistory = process.env.VV_TENDER_RETAINED_HISTORY === '1'
const customCaseSha = process.env.VV_TENDER_CUSTOM_CASE_SHA
const standardSource = process.env.VV_TENDER_STANDARD_SOURCE_FILE
const spki = process.env.VV_TENDER_TLS_SPKI
test.skip(!accountFile || (!retainedHistory && !customCaseSha && !reviewFile) || !spki, 'Requires authorized existing isolated signed fixture')
test.use({ screenshot: 'off', trace: 'off', video: 'off' })
test('canonical native Tender entry reads the existing signed owner', async () => {
  const info = test.info()
  test.setTimeout(180_000)
  const account = JSON.parse(readFileSync(accountFile!, 'utf8'))
  const review = retainedHistory || customCaseSha ? null : JSON.parse(readFileSync(reviewFile!, 'utf8'))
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
      customCaseVisible:Boolean(document.querySelector('[data-testid=custom-tender]')),
      graphNodes:document.querySelector('.tp-graph')?.getAttribute('data-nodes'),
      graphEdges:document.querySelector('.tp-graph')?.getAttribute('data-edges'),
      caseStatus:['open...','REQUEST_FAILED','ACCESS_DENIED','No law','Awaiting policy','Loading graph'].filter(value=>document.body.innerText.includes(value)),
      browserCaseReads: performance.getEntriesByType('resource').map(entry=>new URL(entry.name)).filter(url=>url.pathname.startsWith('/api/semantier-proxy/api/tender-review/custom-review')).map(url=>url.pathname.endsWith('/catalogue')?'catalogue':'case'),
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
    if (customCaseSha) {
      const chosen=await page.evaluate(async ({origin,expectedHash})=>{
        const api=window.hermesDesktop!.workspace!
        const identity=await api.identity(origin)
        if(!identity.authenticated||!identity.user?.user_id||!identity.workspace?.id||!identity.organization_id) {throw Error('Missing signed owner')}
        const scope={userId:identity.user.user_id,workspaceId:identity.workspace.id,organizationId:identity.organization_id}
        const result=await api.tenderWorkbenchOperation(origin,scope,'/api/semantier-proxy/api/tender-review/custom-review/catalogue','GET',crypto.randomUUID())
        if(result.status!==200||!('body' in result)) {throw Error('Signed catalogue unavailable')}
        const rows=(result.body as {cases:Array<{name:string;detail:string;session:string;caseId:string}>}).cases
        const hash=async (value:string)=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(value)))).map(b=>b.toString(16).padStart(2,'0')).join('')
        for(const row of rows){
          if(await hash(row.caseId)!==expectedHash) {continue}
          const persisted=await api.tenderWorkbenchOperation(origin,scope,'/api/semantier-proxy/api/tender-review/custom-review?case='+encodeURIComponent(row.caseId),'GET',crypto.randomUUID(),row.session)
          if(persisted.status!==200||!('body' in persisted)) {throw Error('Exact signed case read unavailable')}
          const body=persisted.body as {current:string;revisions:Array<{id:string;clauses:unknown[];reviews:unknown[]}>;deliveries:unknown[]}
          const revision=body.revisions.find(r=>r.id===body.current)
          if(!revision?.reviews.length||!body.deliveries.length) {throw Error('Required retained case proof unavailable')}
          return {name:row.name,detail:row.detail,caseHash:expectedHash,revisionCount:body.revisions.length,reviewCount:revision.reviews.length,clauses:revision.clauses.length,deliveries:body.deliveries.length}
        }
        throw Error('Exact case absent from current signed owner catalogue')
      },{origin,expectedHash:customCaseSha})
      const saved=page.locator('details').filter({has:page.getByText(/Saved custom reviews|已保存的自定义审查/)})
      // The native shell may surface a persistent diagnostic notification over
      // the entry. Preserve it and use the actual keyboard-accessible path.
      await saved.locator('summary').press('Enter')
      const target=saved.getByRole('button').filter({hasText:chosen.name+' · '+chosen.detail})
      await expect(target).toHaveCount(1)
      await target.press('Enter')
      await expect(page.getByTestId('custom-tender')).toBeVisible({timeout:45000})
      await page.screenshot({path:info.outputPath('actual-native-existing-custom-case.png')})
      await probe('custom-case-open')
      const view=page.getByTestId('tender-view-select')
      await view.click()
      await page.getByRole('menuitemradio',{name:/Knowledge graph|知识图谱/}).click()
      const wrapper=page.locator('.tp-graph[data-nodes][data-edges]')
      await expect(wrapper).toBeVisible({timeout:30000})
      await page.screenshot({path:info.outputPath('actual-native-custom-graph-default.png')})
      await probe('custom-graph-visible')
      await expect.poll(async()=>Number(await wrapper.getAttribute('data-edges')),{timeout:30000}).toBeGreaterThan(0)
      const graph=page.getByTestId('signed-tender-focal-graph')
      const fallback=page.getByText(/Node-link graph is unavailable|节点连线图不可用/)
      if(!await graph.isVisible()){
        const projection=page.getByRole('button',{name:/Graph presentation|图谱呈现/})
        await expect(projection).toBeVisible()
        await projection.click()
        await page.getByRole('menuitemradio',{name:/^Relationships$|^关系表$/}).click()
      }
      await expect(graph).toBeVisible({timeout:30000})
      const graphEdges=Number(await graph.getAttribute('data-edges'))
      const graphNodes=Number(await graph.getAttribute('data-nodes'))
      expect(graphEdges).toBeGreaterThan(0)
      expect(await graph.locator('[data-relationship]').count()).toBe(graphEdges)
      const graphFallback=await fallback.isVisible()
      await page.screenshot({path:info.outputPath('actual-native-custom-case-graph.png')})
      writeFileSync(info.outputPath('custom-graph-proof.json'),JSON.stringify({caseHash:chosen.caseHash,graphNodes,graphEdges,graphFallback,projection:'relationships'},null,2),{mode:0o600})
      await view.click()
      const sourceOption=page.getByRole('menuitemradio',{name:/^Source$|^原文$/})
      await expect(sourceOption).toBeVisible()
      const portal=await sourceOption.evaluate(option=>{
        const popup=option.closest('.asimov-select-floating-menu')!
        const positioner=option.closest('.asimov-select-floating-positioner')!
        const rect=option.getBoundingClientRect()
        const hit=document.elementFromPoint(rect.x+rect.width/2,rect.y+rect.height/2)
        return {pointerOwnsOption:!!hit&&option.contains(hit),background:getComputedStyle(popup).backgroundColor,
          zIndex:getComputedStyle(positioner).zIndex,borderRadius:getComputedStyle(popup).borderRadius}
      })
      expect(portal.pointerOwnsOption).toBe(true)
      expect(portal.background).not.toBe('rgba(0, 0, 0, 0)')
      expect(Number(portal.zIndex)).toBeGreaterThan(0)
      writeFileSync(info.outputPath('custom-source-menu-proof.json'),JSON.stringify(portal,null,2),{mode:0o600})
      await sourceOption.click()
      const source=page.getByRole('region',{name:/Open-source unified document canvas|开源统一文档画布/})
      await expect(source).toHaveAttribute('data-document-state','ready',{timeout:30000})
      await expect(source).toHaveAttribute('data-flyfish-module-state','ready',{timeout:30000})
      await expect(source.locator('[data-flyfish-mount-point]')).toBeVisible({timeout:30000})
      await page.screenshot({path:info.outputPath('actual-native-custom-case-source.png')})
      await view.press('Enter')
      await page.getByRole('menuitemradio',{name:/Knowledge graph|知识图谱/}).press('Enter')
      await expect(page.locator('.tp-graph[data-nodes][data-edges]')).toHaveAttribute('data-edges',String(graphEdges))
      writeFileSync(info.outputPath('custom-retained-proof.json'),JSON.stringify({caseHash:chosen.caseHash,revisionCount:chosen.revisionCount,reviewCount:chosen.reviewCount,clauses:chosen.clauses,deliveries:chosen.deliveries,normalCatalogue:true,graphNodes,graphEdges,graphFallback,sourceBytesReady:true,flyfishMounted:true,sourcePointerAccepted:true,keyboardGraphReturn:true},null,2),{mode:0o600})
      return
    }
    if (retainedHistory) {
      // The exact prior report comes from the signed owner's *actual* history;
      // no guessed IDs, copied historic artifact or new review generation.
      const saved=await page.evaluate(async origin=>{
        const api=window.hermesDesktop!.workspace!
        const identity=await api.identity(origin)
        if(!identity.authenticated||!identity.user?.user_id||!identity.workspace?.id||!identity.organization_id) {throw Error('Missing signed owner')}
        const scope={userId:identity.user.user_id,workspaceId:identity.workspace.id,organizationId:identity.organization_id}
        const result=await api.tenderWorkbenchOperation(origin,scope,'/api/semantier-proxy/api/tender-review/history','GET',crypto.randomUUID())
        if(result.status!==200||!('body' in result)) {throw Error('Signed retained history unavailable')}
        const items=(result.body as {items:Array<{document:string;label:string;session:string;reports:Array<{ref:string;hash:string;subject:string}>}>}).items
        const row=items.find(row=>row.reports.length&&items.filter(candidate=>(candidate.document||candidate.label)===(row.document||row.label)).length===1)
        if(!row) {throw Error('No unique authorized saved-report history row in this actual owner')}
        return {title:row.document||row.label,session:row.session,report:row.reports[0]}
      },origin)
      const history=page.getByRole('region',{name:/Recent reviews|最近审阅/})
      const row=history.locator('li').filter({has:page.getByText(saved.title,{exact:true})})
      await expect(row).toHaveCount(1)
      await row.getByRole('button',{expanded:false}).click()
      const report=row.getByRole('button',{name:/Open report|打开报告/}).first()
      await report.click()
      await expect(page.getByText(/Review report \(frozen\)|审阅报告（已冻结）/)).toBeVisible({timeout:45000})
      const route=await page.evaluate(()=>location.hash)
      const params=new URLSearchParams(route.split('?')[1])
      expect(params.get('tenderReviewSessionRef')).toBe(saved.session)
      expect(params.get('tenderReviewReportRef')).toBe(saved.report.ref)
      expect(params.get('tenderReviewReportHash')).toBe(saved.report.hash)
      await page.screenshot({path:info.outputPath('actual-native-retained-frozen-report.png')})
      writeFileSync(info.outputPath('retained-report-proof.json'),JSON.stringify({normalHistory:true,scopePinned:true,reportHash:saved.report.hash},null,2),{mode:0o600})
      return
    }
    const search = new URL(review.route,origin).search
    await page.evaluate(search => {location.hash='/tender-case-review'+search},search)
    await expect(page.getByTestId('tender-review-stage')).toBeVisible({timeout:30000})
    await page.screenshot({path:info.outputPath('actual-native-existing-review.png')})
    if(standardSource){
      const sourceName=basename(standardSource)
      const sourceHash='sha256:'+createHash('sha256').update(readFileSync(standardSource)).digest('hex')
      const materialState=()=>page.evaluate(async ({origin,session,sourceName,sourceHash})=>{
        const api=window.hermesDesktop!.workspace!
        const identity=await api.identity(origin)
        if(!identity.authenticated||identity.dataset_type!=='DEVELOPMENT'||!identity.user?.user_id||!identity.workspace?.id||!identity.organization_id||!session.startsWith(identity.workspace.id+':')){throw Error('Existing native DEVELOPMENT review owner is required')}
        const scope={userId:identity.user.user_id,workspaceId:identity.workspace.id,organizationId:identity.organization_id}
        const result=await api.tenderWorkbenchOperation(origin,scope,'/api/semantier-proxy/api/workbench/artifacts','GET',crypto.randomUUID(),session)
        if(result.status!==200||!('body' in result)){throw Error('Signed review material projection unavailable')}
        const p=result.body as {organization_id:string;workspace_id:string;artifacts:Array<{artifact:{original_name:string;content_hash:string;artifact_ref:string;artifact_hash:string};access_state:string}>;preparations:Array<{artifact_pin:{artifact_ref:string;artifact_hash:string};preparation_ref:string;preparation_hash:string;purpose:string;outcome:string}>;runtime_target:{entries:Array<{artifact_pin:{artifact_ref:string;artifact_hash:string};preparation_pin:{artifact_ref:string;artifact_hash:string}}>};workspace_runtime_target_head?:{binding_set_hash:string}}
        if(p.organization_id!==scope.organizationId||p.workspace_id!==scope.workspaceId){throw Error('Material projection scope mismatch')}
        const sameName=p.artifacts.filter(item=>item.artifact.original_name===sourceName)
        const matched=sameName.filter(item=>item.artifact.content_hash===sourceHash&&item.access_state==='AVAILABLE')
        const artifact=matched[0]?.artifact,target=p.runtime_target.entries[0]
        const exactTarget=!!artifact&&target?.artifact_pin.artifact_ref===artifact.artifact_ref&&target.artifact_pin.artifact_hash===artifact.artifact_hash
        const preparation=exactTarget&&target?.preparation_pin&&p.preparations.find(item=>item.preparation_ref===target.preparation_pin.artifact_ref&&item.preparation_hash===target.preparation_pin.artifact_hash&&item.purpose==='RUNTIME_TARGET'&&item.outcome==='READY')
        return {matched:matched.length,sameName:sameName.length,targets:p.runtime_target.entries.length,exactTarget,preparationReady:!!preparation,workspaceHead:p.workspace_runtime_target_head?.binding_set_hash??null}
      },{origin,session:review.session_ref,sourceName,sourceHash})
      const before=await materialState()
      if(before.sameName!==before.matched||before.matched>1||before.targets>1||(before.targets&&!before.exactTarget)){throw Error('Existing review scope contains unrelated source; refuse replacement')}
      const rail=page.locator('[data-workspace-artifacts]').filter({has:page.getByLabel(/Upload tender PDF|上传招标 PDF/)})
      await expect(rail).toHaveCount(1,{timeout:30000})
      const disclosure=page.locator('details[data-slot=disclosure]').filter({has:rail})
      await expect(disclosure).toHaveCount(1)
      const summary=disclosure.locator('summary[data-slot=disclosure-summary]')
      await expect(summary).toBeVisible()
      await expect(summary).toHaveText(/Tender materials|招标材料/)
      const marker=()=>summary.evaluate(element=>{const style=getComputedStyle(element,'::before');return {content:style.content,display:style.display,mask:style.maskImage,rotation:style.transform,color:style.backgroundColor,summaryColor:getComputedStyle(element).color}})
      const closed=await marker();expect(closed.content).not.toBe('none');expect(closed.display).toBe('inline-block');expect(closed.mask).toContain('data:image/svg+xml')
      if(!await disclosure.evaluate((element:HTMLDetailsElement)=>element.open)){
        await summary.focus();await summary.press('Enter')
      }
      await expect.poll(()=>disclosure.evaluate((element:HTMLDetailsElement)=>element.open)).toBe(true)
      await expect.poll(async()=>(await marker()).rotation).not.toBe('none')
      await expect(rail).toBeVisible()
      await summary.click();await expect.poll(()=>disclosure.evaluate((element:HTMLDetailsElement)=>element.open)).toBe(false)
      await expect(rail).not.toBeVisible();await summary.click();await expect.poll(()=>disclosure.evaluate((element:HTMLDetailsElement)=>element.open)).toBe(true)
      const theme=page.locator('[data-slot=statusbar]').getByRole('button',{name:/^(Dark|Light|深色|浅色|淺色)$/})
      await expect(theme).toHaveCount(1)
      const currentTheme=await theme.getAttribute('aria-label')
      const originalMarker=await marker();expect(originalMarker.color).toBe(originalMarker.summaryColor)
      await theme.click()
      await expect.poll(()=>theme.getAttribute('aria-label')).not.toBe(currentTheme)
      await expect.poll(async()=>(await marker()).summaryColor).not.toBe(originalMarker.summaryColor)
      const alternateMarker=await marker();expect(alternateMarker.mask).toBe(originalMarker.mask);expect(alternateMarker.color).toBe(alternateMarker.summaryColor)
      await page.screenshot({path:info.outputPath('actual-native-disclosure-alternate-theme.png')})
      await theme.click();await expect.poll(()=>theme.getAttribute('aria-label')).toBe(currentTheme)
      await expect.poll(async()=>(await marker()).summaryColor).toBe(originalMarker.summaryColor)
      if(!await disclosure.evaluate((element:HTMLDetailsElement)=>element.open)){await summary.press('Enter')}
      await expect(rail).toBeVisible()
      if(!before.matched){
        if(process.env.VV_TENDER_STANDARD_REUSE_ONLY==='1'){throw Error('Previously admitted exact source is absent; refuse duplicate upload')}
        await rail.locator('input[type=file]').setInputFiles(standardSource)
      }
      await expect(rail.getByText(sourceName,{exact:true})).toBeVisible({timeout:45000})
      await expect.poll(async()=>(await materialState()).matched,{timeout:30000}).toBe(1)
      const afterUpload=await materialState()
      if(!afterUpload.exactTarget){
        const row=rail.locator('li').filter({has:page.getByText(sourceName,{exact:true})})
        await expect(row).toHaveCount(1)
        await row.getByRole('button',{name:/Review this document|审阅此文件/}).press('Enter')
      }
      await expect.poll(async()=>(await materialState()).preparationReady,{timeout:45000}).toBe(true)
      const after=await materialState()
      expect(after.matched).toBe(1)
      expect(after.targets).toBe(1)
      expect(after.exactTarget).toBe(true)
      expect(after.workspaceHead).toBe(before.workspaceHead)
      await page.screenshot({path:info.outputPath('actual-native-standard-source-bound.png')})
      writeFileSync(info.outputPath('standard-source-proof.json'),JSON.stringify({sourceHash,exactTarget:true,preparationReady:true,oneArtifact:true,workspaceHeadUnchanged:true,reused:before.matched===1},null,2),{mode:0o600})
    }
  } finally { await probe('final').catch(()=>undefined); if(customCaseSha||standardSource) {await page.screenshot({path:info.outputPath('actual-native-final-diagnostic.png')}).catch(()=>undefined);} await fixture.cleanup() }
})

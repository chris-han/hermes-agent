/** Real owned canonical Gateway + actual installed API/renderer. Provider-free
 * continuation control uses the prior genuine synthetic model result as input;
 * no replacement/fake inference server, no fabricated provider output.
 */
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { promisify } from 'node:util'

import { expect, test } from '@playwright/test'

import { DesktopFixtureSession } from './fixture-session'
import { buildAppEnv,createSandbox } from './fixtures'
const run=promisify(execFile)

test('actual canonical Native dashboard hint is read and adopted without send',async({browserName},info)=>{
  test.skip(browserName !== 'chromium', 'Native Chromium fixture only')
  test.skip(!process.env.NP_REAL_NATIVE_PROOF,'Prior genuine native result required for zero-send control')
  test.setTimeout(180_000)
  const sandbox=createSandbox('np-canonical-route')
  const root=process.env.NP_CANDIDATE_ROOT!;const stage=process.env.NP_STAGE_HOME!
  const helpers=process.env.NP_NATIVE_HELPERS ?? path.join(root,'tests/fixtures/next_prompt_native');const python=process.env.HERMES_DESKTOP_PYTHON!

  const env=buildAppEnv(sandbox,{
    HERMES_DESKTOP_PYTHON:python,HERMES_DESKTOP_DEV_SERVER:process.env.HERMES_DESKTOP_DEV_SERVER!,
    HERMES_RUNTIME_DIR:path.join(stage,'tools'),SEMANTIER_WORKSPACES_ROOT:sandbox.root,
    SEMANTIER_LOCAL_STATE_DIR:path.join(sandbox.root,'shared'),SEMANTIER_HOME:path.join(sandbox.root,'shared'),
    PYTHONPATH:[path.join(root,'src'),path.join(root,'hermes-agent'),path.join(root,'semantier-skills/plugins')].join(path.delimiter),
    NP_CANDIDATE_ROOT:root,NP_STAGE_HOME:stage,NP_REAL_NATIVE_PROOF:process.env.NP_REAL_NATIVE_PROOF!,
  })

  const fixture=new DesktopFixtureSession(sandbox,env,info)
  let seeded:{session:string,generation:string,suggestion:{text:string,kind:string}}|undefined

  try{
    await fixture.stage('actual-native-marketplace-install',async()=>{
      const r=await run(python,[path.join(helpers,'native-gui-prep.py')],{env,cwd:root,timeout:35_000})
      expect(r.stdout).toContain('actual_native_marketplace_install_and_exact_dependency_base_PASS')
      // No actual provider credentials or live provider in this read-only
      // fixture; an unreachable loopback config permits local session creation.
      fs.writeFileSync(path.join(sandbox.hermesHome,'.env'),'DASHSCOPE_API_KEY=np-synthetic-no-supplier\nDASHSCOPE_BASE_URL=http://127.0.0.1:9/compatible-mode/v1\n',{mode:0o600})
      await run(python,['-c',"import yaml,os;from pathlib import Path;p=Path(os.environ['HERMES_HOME'])/'config.yaml';o=yaml.safe_load(p.read_text());o['model']['base_url']='http://127.0.0.1:9/compatible-mode/v1';p.write_text(yaml.safe_dump(o,sort_keys=False))"],{env,cwd:root,timeout:10_000})
    })
    const {page}=await fixture.launch()
    const errors:string[]=[];page.on('pageerror',err=>errors.push(err.message))
    await fixture.stage('native-actual-ui-enable-and-create-canonical-session',async()=>{
      await expect(page.locator('[data-asimov-global-header]')).toBeVisible({timeout:70_000})
      await page.getByRole('button',{name:/^(Capabilities|能力)$/}).click()
      await page.getByRole('menuitem',{name:/^(Plugins|插件)$/}).click()
      const toggle=page.getByRole('switch',{name:/^(Desktop|桌面).*Context.aware Next Prompt/i})
      await expect(toggle).toBeVisible()

      if(await toggle.getAttribute('aria-checked')==='false'){await toggle.click()}
      await expect(toggle).toBeChecked()
      await page.getByRole('button',{name:/^(Chat|对话)$/}).click()

      const sid=await page.evaluate(async(cwd)=>{
        const rpc=await import('/src/store/'+'gateway.ts')

        const response=await rpc.requestGatewayForAgent('local','default','session.create',
          {source:'desktop',title:'Next-Prompt native readback control',cwd,request_id:crypto.randomUUID()})

        return response.stored_session_id||response.session_id
      },sandbox.root)

      expect(sid).toMatch(/^local-/)

      const result=await run(python,[path.join(helpers,'native-canonical-route-control.py')],{
        env:{...env,NP_CONTROL_SESSION:sid,NP_CONTROL_MODE:'seed'},cwd:root,timeout:12_000})

      seeded=JSON.parse(result.stdout.trim().split('\n').at(-1)!)
      expect(seeded?.session).toBe(sid)
    })
    await fixture.stage('actual-native-scoped-rest-and-ghost',async()=>{
      await page.reload({waitUntil:'domcontentloaded'})
      await expect(page.locator('[data-asimov-global-header]')).toBeVisible({timeout:60_000})
      await page.getByRole('button',{name:/^(Chat|对话)$/}).click()
      await page.getByRole('button',{name:'Next-Prompt native readback control',exact:true}).click({timeout:20_000})
      // Session.open starts an asynchronous canonical resume. Do not sample
      // $focusedRuntimeId until actual native authority attaches the session.
      await expect.poll(async()=>page.evaluate(async()=>{
        const sdk=await import('/src/sdk/'+'index.ts')

        return sdk.host.state.focusedSessionId.get()
      }),{timeout:25_000}).toBeTruthy()

      const result=await page.evaluate(async()=>{
        const sdk=await import('/src/sdk/'+'index.ts')
        const api=await import('/src/api/'+'plugins.ts')
        const owner=sdk.host.state.focusedSessionOwner.get()
        const stored=sdk.host.state.focusedStoredSessionId.get()
        const live=sdk.host.state.focusedSessionId.get()
        const value=await api.pluginRest('context_aware_next_prompt','/v1',{method:'POST',owner,body:{operation:'read',session_id:stored}})

        return {owner,stored,live,value}
      })

      fs.writeFileSync(info.outputPath('actual-native-rest-receipt.json'),JSON.stringify(result,null,2))
      expect(result.stored).toBe(seeded!.session);expect(result.live).toBeTruthy()
      expect(result.value.suggestion.id).toBe(seeded!.generation)
      const ghost=page.locator('[contenteditable="true"][data-next-prompt-hint]').first()
      await expect(ghost).toHaveAttribute('data-next-prompt-hint',seeded!.generation,{timeout:20_000})
      await expect(ghost).toHaveAttribute('data-placeholder',seeded!.suggestion.text)
      await expect(ghost).toHaveText('')

      const ghostType=await ghost.evaluate(el=>{
        const hint=getComputedStyle(el,'::before'),draft=getComputedStyle(el)

        return {ghost:{fontSize:hint.fontSize,fontFamily:hint.fontFamily},draft:{fontSize:draft.fontSize,fontFamily:draft.fontFamily}}
      })

      expect(ghostType.ghost).toEqual(ghostType.draft)

      await page.screenshot({path:info.outputPath('actual-native-route-ghost.png')})
      await ghost.focus();await page.keyboard.press('Tab')
      const editor=page.locator('[contenteditable="true"]').first()
      await expect(editor).toHaveText(seeded!.suggestion.text)
      expect(await editor.evaluate(el=>{
        const type=getComputedStyle(el)

        return {fontSize:type.fontSize,fontFamily:type.fontFamily}
      })).toEqual(ghostType.draft)

      await expect(editor).not.toHaveAttribute('data-next-prompt-hint',seeded!.generation)
      await page.screenshot({path:info.outputPath('actual-native-route-draft.png')})

      const readback=await run(python,[path.join(helpers,'native-canonical-route-control.py')],{
        env:{...env,NP_CONTROL_SESSION:seeded!.session,NP_CONTROL_MODE:'verify'},cwd:root,timeout:12_000})

      expect(readback.stdout).toContain('actual_canonical_route_control_draft_no_send_PASS')
      expect(errors).toEqual([])
    })
  }finally{await fixture.close()}
})

/** Actual source desktop canonical gateway + Marketplace native hook.
 * An explicitly authorized loopback forwarding guard sends actual supplier requests;
 * no seeded result, fake response, duplicate model dispatch, or legacy chat adoption.
 */
import { type ChildProcess, execFile, spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { promisify } from 'node:util'

import { expect, test } from '@playwright/test'

import { DesktopFixtureSession } from './fixture-session'
import { buildAppEnv, createSandbox } from './fixtures'

const run = promisify(execFile)

test('real canonical native UI Send to ghost and editable draft only', async ({browserName},info) => {
  test.skip(browserName !== 'chromium', 'Native Chromium fixture only')
  test.skip(process.env.NP_ALLOW_PROVIDER_WITNESS !== '1' || !process.env.NP_NATIVE_EVIDENCE_DIR || !process.env.NP_APPROVED_SUPPLIER_ENV_FILE,
    'Explicit final independent native UI provider witness must be authorized')
  test.setTimeout(240_000)
  const sandbox=createSandbox('native-next-prompt-canonical')
  const candidate=process.env.NP_CANDIDATE_ROOT!
  const stage=process.env.NP_STAGE_HOME!
  const evidence=process.env.NP_NATIVE_EVIDENCE_DIR!
  const helpers=process.env.NP_NATIVE_HELPERS ?? path.join(candidate,'tests/fixtures/next_prompt_native')
  const python=process.env.HERMES_DESKTOP_PYTHON!
  const marker='NP-CANONICAL-UI-'+Date.now().toString(36)

  const env=buildAppEnv(sandbox,{
    HERMES_DESKTOP_PYTHON:python,
    HERMES_DESKTOP_DEV_SERVER:process.env.HERMES_DESKTOP_DEV_SERVER!,
    HERMES_RUNTIME_DIR:path.join(stage,'tools'),
    SEMANTIER_WORKSPACES_ROOT:sandbox.root,
    SEMANTIER_LOCAL_STATE_DIR:path.join(sandbox.root,'semantier-shared'),
    SEMANTIER_HOME:path.join(sandbox.root,'semantier-shared'),
    PYTHONPATH:[path.join(candidate,'src'),path.join(candidate,'hermes-agent'),path.join(candidate,'semantier-skills/plugins')].join(path.delimiter),
    NP_CANDIDATE_ROOT:candidate,NP_STAGE_HOME:stage,NP_NATIVE_EVIDENCE_DIR:evidence,
    NP_APPROVED_SUPPLIER_ENV_FILE:process.env.NP_APPROVED_SUPPLIER_ENV_FILE!,
    NP_NATIVE_MARKER:marker,
  })

  const fixture=new DesktopFixtureSession(sandbox,env,info)
  let proxy:ChildProcess|undefined

  try {
    await fixture.stage('actual-marketplace-native-admission',async()=>{
      const result=await run(python,[path.join(helpers,'native-gui-prep.py')],{env,cwd:candidate,timeout:40_000})
      expect(result.stdout).toContain('actual_native_marketplace_install_and_exact_dependency_base_PASS')
    })
    await fixture.stage('actual-authorized-provider-forwarder-no-sends',async()=>{
      proxy=spawn(python,[path.join(helpers,'native-provider-forwarder.py')],{env,cwd:candidate,stdio:'ignore'})
      const ready=path.join(evidence,'proxy-ready.json')
      await expect.poll(()=>fs.existsSync(ready),{timeout:10_000}).toBe(true)
      const result=JSON.parse(fs.readFileSync(ready,'utf8'))
      expect(result.base_url).toMatch(/^http:\/\/127\.0\.0\.1:/)
      // Only the per-fixture credential is present in the UI process. The approved
      // actual supplier key is owned by the forwarder and is never exported here.
      fs.writeFileSync(path.join(sandbox.hermesHome,'.env'),
        'DASHSCOPE_API_KEY='+result.fixture_key+'\nDASHSCOPE_BASE_URL='+result.base_url+'\n',{mode:0o600})
      await run(python,['-c',
        "import os,json,yaml;from pathlib import Path;p=Path(os.environ['HERMES_HOME'])/'config.yaml';o=yaml.safe_load(p.read_text());r=json.loads((Path(os.environ['NP_NATIVE_EVIDENCE_DIR'])/'proxy-ready.json').read_text());o['model']['base_url']=r['base_url'];o.setdefault('auxiliary',{}).setdefault('context_aware_next_prompt',{}).update({'provider':'alibaba','model':'qwen3.8-max','base_url':r['base_url']});p.write_text(yaml.safe_dump(o,sort_keys=False))"],
        {env,cwd:candidate,timeout:10_000})
      const proof=JSON.parse(fs.readFileSync(path.join(evidence,'native-canonical-provider.json'),'utf8'))
      expect(proof.counts).toEqual({human:0,auxiliary:0})
    })
    const {page}=await fixture.launch()
    const errors:string[]=[]
    page.on('pageerror',err=>errors.push(err.message))
    await fixture.stage('actual-native-shell-and-plugin-opt-in',async()=>{
      await expect(page.locator('[data-asimov-global-header]')).toBeVisible({timeout:90_000})
      await page.getByRole('button',{name:/^(Capabilities|能力)$/}).click()
      await page.getByRole('menuitem',{name:/^(Plugins|插件)$/}).click()
      const desktop=page.getByRole('switch',{name:/^(Desktop|桌面).*Context.aware Next Prompt/i})
      await expect(desktop).toBeVisible({timeout:20_000})

      if (await desktop.getAttribute('aria-checked')==='false') {await desktop.click()}
      await expect(desktop).toBeChecked({timeout:20_000})
      await page.screenshot({path:info.outputPath('actual-native-plugin-opt-in.png')})
    })
    await fixture.stage('actual-live-gateway-callback-registration-no-sends',async()=>{
      const diagnostics=path.join(sandbox.hermesHome,'logs','gateway-exit-diag.log')
      const agentLog=path.join(sandbox.hermesHome,'logs','agent.log')
      await expect.poll(()=>{
        if(!fs.existsSync(diagnostics)||!fs.existsSync(agentLog)){return false}

        const starts=fs.readFileSync(diagnostics,'utf8').split('\n').flatMap(line=>{
          try {const value=JSON.parse(line);

return value.tag==='gateway.start'?[value]:[]}catch{return []}
        })

        const pid=starts.at(-1)?.pid
        const log=fs.readFileSync(agentLog,'utf8')

        return Boolean(pid&&log.includes('Next-Prompt native post_llm_call registered pid='+pid)&&
          !log.includes("Failed to load plugin 'context_aware_next_prompt'"))
      },{timeout:30_000}).toBe(true)
      const proof=JSON.parse(fs.readFileSync(path.join(evidence,'native-canonical-provider.json'),'utf8'))
      expect(proof.counts).toEqual({human:0,auxiliary:0})
    })
    await fixture.stage('actual-canonical-new-chat-send',async()=>{
      await page.getByRole('button',{name:/^(Chat|对话)$/}).click()
      await page.getByRole('button',{name:/^(New session|新建会话|新对话)$/}).first().click()
      const composer=page.locator('[contenteditable="true"]').first()
      await expect(composer).toBeEditable({timeout:30_000})
      // UI, not a bare SQLite row, mints and uses the real canonical session.
      const message=marker+'：虚构供应商续签需要核对资质与历史履约。只用两句文字列出两个可能的证据检查方向，问我先查哪项；不要调用任何工具，不执行操作。'
      await composer.fill(message)
      await composer.press('Enter')
      await expect(page.getByText(message,{exact:true}).first()).toBeVisible({timeout:20_000})
    })
    const input=page.locator('[contenteditable="true"][data-next-prompt-hint]').first()
    let generation='';let suggestion=''
    await fixture.stage('actual-canonical-model-and-ghost',async()=>{
      await expect(input).toBeVisible({timeout:65_000})
      generation=(await input.getAttribute('data-next-prompt-hint'))!
      suggestion=(await input.getAttribute('data-placeholder'))!
      expect(generation).toMatch(/^turn:[a-f0-9]{64}$/)
      expect(suggestion.length).toBeGreaterThan(0)
      await expect(input).toHaveText('')
      const proof=JSON.parse(fs.readFileSync(path.join(evidence,'native-canonical-provider.json'),'utf8'))
      expect(proof.counts).toEqual({human:1,auxiliary:1})
      expect(proof.receipts.map((r:{status:number,state:string})=>[r.status,r.state])).toEqual([[200,'completed'],[200,'completed']])
      expect(proof.denied).toEqual([])
      await page.screenshot({path:info.outputPath('actual-native-ghost.png')})
    })
    await fixture.stage('actual-tab-editable-draft-no-send',async()=>{
      await input.focus();await page.keyboard.press('Tab')
      const editor=page.locator('[contenteditable="true"]').first()
      await expect(editor).toHaveText(suggestion)
      await expect(editor).not.toHaveAttribute('data-next-prompt-hint',generation)
      await page.screenshot({path:info.outputPath('actual-native-editable-draft.png')})
      const result=await run(python,[path.join(helpers,'native-canonical-verify.py')],{env,cwd:candidate,timeout:15_000})
      expect(result.stdout).toContain('native_canonical_actual_draft_no_send_PASS')
      expect(errors).toEqual([])
    })
  } finally {
    try{await fixture.close()}finally{
      proxy?.kill('SIGTERM')
      const ready=path.join(evidence,'proxy-ready.json')

      if(fs.existsSync(ready)){fs.unlinkSync(ready)}
    }
  }
})

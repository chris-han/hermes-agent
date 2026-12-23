import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

import { expect, test } from '@playwright/test'

import { DesktopFixtureSession } from './fixture-session'
import { buildAppEnv, createSandbox } from './fixtures'

const target = process.env.VV_PROJECT_FIXTURE_FILE
test.skip(!target || !process.env.HERMES_DESKTOP_DEV_SERVER, 'Requires isolated signed project fixture and source Electron runner')
test.use({ screenshot: 'off', trace: 'off', video: 'off' })

// Only native temporary owner and real signed hosted owner. No inference.
test('explicit native project link is scoped correlation, not file relocation or grant', async ({ browserName: _browserName }, info) => {
  test.setTimeout(300_000)
  const cfg = JSON.parse(fs.readFileSync(target!, 'utf8')) as {
    origin: string; login: string; password: string; actor: string; org: string; workspace: string
    projects: { id: string; name: string; marker: string; revision: number }[]
  }
  expect(new URL(cfg.origin).hostname).toBe('127.0.0.1')
  expect(cfg.projects).toHaveLength(2)
  const [cloudA,cloudB] = cfg.projects
  expect(cloudA.id).not.toBe(cloudB.id)
  const sandbox = createSandbox('native-project-link')
  const a = path.join(sandbox.root, 'local-root-a'), b = path.join(sandbox.root, 'local-root-b')
  for (const [root, marker] of [[a,'Local-A-only.txt'],[b,'Local-B-only.txt']]) {
    fs.mkdirSync(root)
    fs.writeFileSync(path.join(root,'shared.txt'),marker)
    fs.writeFileSync(path.join(root,marker),marker)
  }
  fs.writeFileSync(path.join(sandbox.hermesHome,'config.yaml'),'language: en\n')
  const env = buildAppEnv(sandbox, {
    HERMES_PYTHON: process.env.HERMES_PYTHON!,
    HERMES_DESKTOP_DEV_SERVER: process.env.HERMES_DESKTOP_DEV_SERVER!,
    HERMES_DESKTOP_CDP_PORT: 'off',
  })
  delete env.VV_PROJECT_FIXTURE_FILE
  const source = path.resolve(import.meta.dirname,'../../..')
  const invoke = (code:string,...args:string[]) => {
    const result=spawnSync(env.HERMES_DESKTOP_PYTHON || env.HERMES_PYTHON,
      ['-c',code,...args],{cwd:source,env,encoding:'utf8'})
    if(result.status!==0) {throw new Error('Isolated native owner fixture failed')}
    return JSON.parse(result.stdout)
  }
  const local = invoke([
    'import sys,json',
    'from pathlib import Path',
    'from hermes_cli import projects_db',
    'from hermes_state import SessionDB',
    'assert Path(projects_db.__file__).is_relative_to(Path.cwd())',
    'a,b=sys.argv[1:]',
    'with projects_db.connect_closing() as conn:',
    '    pa=projects_db.create_project(conn,name="VV Local A",folders=[a])',
    '    pb=projects_db.create_project(conn,name="VV Local B",folders=[b])',
    '    projects_db.set_active(conn,pa)',
    'db=SessionDB()',
    'for sid,cwd,title in [("session_vvlinka",a,"VV Local A session"),("session_vvlinkb",b,"VV Local B session")]:',
    '    db.create_session(sid,"cli",cwd=cwd,profile_name="default")',
    '    db.append_message(sid,"user","Retained local fixture only")',
    '    db.set_session_title(sid,title)',
    'db.close()',
    'print(json.dumps([pa,pb]))',
  ].join('\n'),a,b) as string[]
  const readLink=(id:string)=>invoke([
    'import json,sys',
    'from hermes_cli import projects_db',
    'with projects_db.connect_closing() as conn:',
    '    print(json.dumps(projects_db.get_host_link(conn,sys.argv[1])))',
  ].join('\n'),id)
  expect(local[0]).not.toBe(cloudA.id)
  const fixture = new DesktopFixtureSession(sandbox,env,info)
  try {
    const { page }=await fixture.launch()
    let outdatedOptimizer=false
    page.on('console',m=>{if(m.type()==='error'&&m.text().includes('Outdated Optimize Dep')){outdatedOptimizer=true}})
    const picker=page.getByRole('combobox',{name:'Projects',exact:true})
    try { await expect(picker).toBeVisible({timeout:40000}) }
    catch(error) {
      if(!outdatedOptimizer) {throw error}
      // Same exact source fixture recovery already proven in project-root-scope-real.
      console.log('RECOVERY_DEV_OPTIMIZER_RELOAD')
      await page.reload({waitUntil:'commit',timeout:30000})
      await expect(picker).toBeVisible({timeout:90000})
    }
    const environment=page.getByRole('group',{name:'Execution environment',exact:true}).getByRole('button')
    await expect(environment).toHaveAccessibleName(/This device.*Connected/,{timeout:90000})
    // Same authenticated native bridge as native-signed-workspace-operations;
    // selection and linking themselves always use the UI.
    expect(await page.evaluate(async c=>{
      const native=(window as Window & { hermesDesktop?: {
        workspace?: { passwordLogin:(origin:string,login:string,password:string)=>Promise<{authenticated:boolean}> }
        connections:{save:(source:{kind:'cloud';label:string;transport:'semantier-workspace-http';url:string})=>Promise<{ok:boolean}>}
      }}).hermesDesktop
      if(!native?.workspace){return false}
      if(!(await native.workspace.passwordLogin(c.origin,c.login,c.password)).authenticated){return false}
      return (await native.connections.save({kind:'cloud',label:'VV Project Workspace',
        transport:'semantier-workspace-http',url:c.origin})).ok
    },{origin:cfg.origin,login:cfg.login,password:cfg.password})).toBe(true)
    // Fixture registration used the native bridge, not the normal renderer
    // settings workflow which refreshes its own registry. Reopen normally so
    // the persisted registered signed owner is actually loaded by the renderer.
    await page.reload({waitUntil:'commit',timeout:30000})
    await expect(environment).toHaveAccessibleName(/This device.*Connected/,{timeout:90000})
    await environment.click()
    await expect(page.getByRole('menuitemradio',{name:'VV Project Workspace',exact:true})).toBeVisible({timeout:15000})
    await page.keyboard.press('Escape')
    const choose=async(label:string, option:string)=>{
      await page.getByRole('combobox',{name:label,exact:true}).click()
      await page.getByRole('option',{name:option,exact:true}).click()
    }
    const files=page.locator('aside[aria-label="Files"], aside[aria-label="Right sidebar"]')
    const openFiles=async()=>{
      const show=page.getByRole('button',{name:'Show right sidebar',exact:true})
      if(await show.isVisible()){await show.click()}
      await page.getByRole('button',{name:'Contextual tools',exact:true}).click()
      await page.getByRole('menuitem',{name:'Files',exact:true}).click()
      const tab=page.getByRole('tab',{name:'Files',exact:true})
      if(await tab.isVisible()){await tab.click()}
    }
    await choose('Projects','VV Local A')
    await page.getByRole('button',{name:'VV Local A session',exact:true}).click()
    await openFiles()
    const exactLocal=files.locator('[title='+JSON.stringify(path.join(a,'shared.txt'))+']')
    await expect(exactLocal).toBeVisible()
    const link=async(project:typeof cloudA)=>{
      await choose('Projects','Link to Cloud project')
      const dialog=page.getByRole('dialog',{name:'Link to Cloud project'})
      await dialog.getByRole('combobox',{name:'Cloud Workspace',exact:true}).click()
      await page.getByRole('option',{name:'VV Project Workspace',exact:true}).click()
      await expect(dialog.getByRole('combobox',{name:'Cloud project',exact:true})).toBeEnabled()
      await dialog.getByRole('combobox',{name:'Cloud project',exact:true}).click()
      await page.getByRole('option',{name:project.name+' ('+project.id+')',exact:true}).click()
      await dialog.getByRole('button',{name:'Confirm link',exact:true}).click()
      await expect(dialog).toHaveCount(0)
    }
    const expected=(p:typeof cloudA)=>({issuer:cfg.origin,actor_id:cfg.actor,organization_id:cfg.org,
      workspace_id:cfg.workspace,remote_project_id:p.id,remote_binding_revision:String(p.revision)})
    await fixture.stage('native.explicit-link',async()=>{
      expect(readLink(local[0])).toEqual({revision:0,link:null})
      await link(cloudA)
      expect(readLink(local[0])).toEqual({revision:1,link:expected(cloudA)})
      expect(readLink(local[1])).toEqual({revision:0,link:null})
      await expect(exactLocal).toBeVisible()
      await expect(files.getByText(cloudA.marker,{exact:true})).toHaveCount(0)
    })
    await fixture.stage('native.signed-project-owner',async()=>{
      await environment.click()
      await page.getByRole('menuitemradio',{name:'VV Project Workspace',exact:true}).click()
      await expect(environment).toHaveAccessibleName(/VV Project Workspace.*Connected/,{timeout:90000})
      await choose('Project',cloudA.name)
      await openFiles()
      await expect(files.getByText(cloudA.marker,{exact:true})).toBeVisible({timeout:20000})
      await expect(files.getByText(cloudB.marker,{exact:true})).toHaveCount(0)
      await expect(exactLocal).toHaveCount(0)
      // Rebind hosted A through its own authorized UI. The local correlation
      // remains at revision 1 until another explicit signed selection.
      await choose('Project','Bind project folder')
      const bind=page.getByRole('dialog',{name:'Bind project folder'})
      await bind.getByLabel('Existing relative workspace folder').fill('cloud-root-A-rebound')
      await bind.getByRole('button',{name:'Confirm',exact:true}).click()
      await expect(bind).toHaveCount(0)
      await expect(files.getByText('Cloud-A-rebound-only.txt',{exact:true})).toBeVisible({timeout:20000})
      await expect(files.getByText(cloudA.marker,{exact:true})).toHaveCount(0)
      expect(readLink(local[0])).toEqual({revision:1,link:expected(cloudA)})
      await choose('Project',cloudB.name)
      await expect(files.getByText(cloudB.marker,{exact:true})).toBeVisible({timeout:20000})
      await expect(files.getByText(cloudA.marker,{exact:true})).toHaveCount(0)
      await environment.click()
      await page.getByRole('menuitemradio',{name:'This device',exact:true}).click()
      await page.getByRole('dialog',{name:'Switch to This device?'}).getByRole('button',{name:'Switch',exact:true}).click()
      await expect(environment).toHaveAccessibleName(/This device.*Connected/,{timeout:90000})
      await choose('Projects','VV Local A')
      await page.getByRole('button',{name:'VV Local A session',exact:true}).click()
      await openFiles()
      await expect(exactLocal).toBeVisible()
      await expect(files.getByText(cloudA.marker,{exact:true})).toHaveCount(0)
      expect(readLink(local[0])).toEqual({revision:1,link:expected(cloudA)})
    })
    await fixture.stage('native.relink-and-unlink',async()=>{
      await choose('Projects','Link to Cloud project')
      const stale=page.getByRole('dialog',{name:'Link to Cloud project'})
      await expect(stale.getByText(/Current link \(availability not assumed\)/)).toContainText(cloudA.id)
      await stale.getByRole('button',{name:'Close',exact:true}).click()
      // Only a freshly retrieved binding may be written by the native CAS.
      const rebound={...cloudA,revision:2}
      await link(rebound)
      expect(readLink(local[0])).toEqual({revision:2,link:expected(rebound)})
      await link(cloudB)
      expect(readLink(local[0])).toEqual({revision:3,link:expected(cloudB)})
      await choose('Projects','Link to Cloud project')
      const dialog=page.getByRole('dialog',{name:'Link to Cloud project'})
      await expect(dialog.getByText(/Current link/)).toContainText(cloudB.id)
      await dialog.getByRole('button',{name:'Remove link',exact:true}).click()
      await expect(dialog).toHaveCount(0)
      expect(readLink(local[0])).toEqual({revision:4,link:null})
      expect(readLink(local[1])).toEqual({revision:0,link:null})
      await expect(exactLocal).toBeVisible()
      expect(fs.readFileSync(path.join(a,'shared.txt'),'utf8')).toBe('Local-A-only.txt')
      expect(fs.readFileSync(path.join(b,'shared.txt'),'utf8')).toBe('Local-B-only.txt')
    })
  } finally {
    await fixture.close()
  }
})

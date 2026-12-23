// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from 'vitest'

import { hostedTreeContext, readHostedProjectDirectory, relativeHostedNode } from './hosted-project-dir'
const mocks=vi.hoisted(()=>({api:vi.fn(),capture:vi.fn()}))
vi.mock('@/api/client',()=>({hermesApiAs:mocks.api}))
vi.mock('@/store/hosted-projects',()=>({captureHostedProject:mocks.capture}))
const project={logical_project_id:'p_1234abcd',binding_revision:2,binding_state:'BOUND'}
const scope={userId:'actor',organizationId:'org',workspaceId:'ws'}
const owner={connectionId:'workspace',profile:'default'}
let live=true
const captured={key:'owner:epoch:project:2',project,scope,owner,isCurrent:()=>live}
beforeEach(()=>{mocks.api.mockReset();mocks.capture.mockReturnValue(captured);live=true})
it('lists exact project relative entries through the existing BFF and validates nested directory root',async()=>{
  const ctx=hostedTreeContext()!
  mocks.api.mockResolvedValue({root:'inputs',base:'project',workspaceId:'ws',projectId:project.logical_project_id,
     bindingRevision:2,entries:[{name:'same.docx',path:'inputs/same.docx',type:'file'}]})
  const result=await readHostedProjectDirectory(ctx.root+'/inputs',ctx.root,ctx.scopeKey)
  expect(result.entries).toEqual([{name:'same.docx',path:ctx.root+'/inputs/same.docx',isDirectory:false}])
  expect(mocks.api).toHaveBeenCalledWith(owner,{path:'/api/files?action=list&path=inputs&project=p_1234abcd&bindingRevision=2',workspaceScope:scope})
})
it('refuses cross-project root, path escape, stale scope and mismatched owner response',async()=>{
  const ctx=hostedTreeContext()!
  expect(relativeHostedNode(ctx.root,ctx.root+'2/secret')).toBeNull()
  expect(relativeHostedNode(ctx.root,ctx.root+'/../secret')).toBeNull()
  expect(await readHostedProjectDirectory(ctx.root+'/a',ctx.root,'hosted:other')).toMatchObject({entries:[]})
  expect(mocks.api).not.toHaveBeenCalled()
  mocks.api.mockResolvedValue({root:'',base:'project',workspaceId:'other',projectId:project.logical_project_id,bindingRevision:2,entries:[]})
  expect(await readHostedProjectDirectory(ctx.root,ctx.root,ctx.scopeKey)).toMatchObject({entries:[],error:'PROJECT_LISTING_MISMATCH'})
  let resolve!:(value:unknown)=>void
  mocks.api.mockImplementationOnce(()=>new Promise(r=>{resolve=r}))
  const pending=readHostedProjectDirectory(ctx.root,ctx.root,ctx.scopeKey)
  live=false
  resolve({root:'',base:'project',workspaceId:'ws',projectId:project.logical_project_id,bindingRevision:2,entries:[{name:'a',path:'a',type:'file'}]})
  expect(await pending).toMatchObject({entries:[],error:'PROJECT_SCOPE_CHANGED'})
})

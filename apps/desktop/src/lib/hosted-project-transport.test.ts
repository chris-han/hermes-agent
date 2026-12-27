import { describe, expect, it } from 'vitest'

import { decodeHostedProjectFileResponse, hostedProjectOwnerPath, isHostedProjectEndpoint, isHostedProjectFileSelection } from '../../../shared/src/hosted-project-transport'

const root='/api/workspace/projects', project='p_1234abcd'
describe('hosted logical project owner transport',()=>{
  it('allows only catalog, exact project binding and exact task requests',()=>{
    expect(hostedProjectOwnerPath(root,'GET')).toBe('/api/semantier-proxy'+root)
    expect(hostedProjectOwnerPath(root,'POST',{name:'Tender'})).toBe('/api/semantier-proxy'+root)
    expect(hostedProjectOwnerPath(root+'/'+project+'/binding','POST',{expected_revision:0,relative_root:'tender/inputs'}))
      .toBe('/api/semantier-proxy'+root+'/'+project+'/binding')
    expect(hostedProjectOwnerPath(root+'/'+project+'/tasks/ws%3Areview?revision=2','GET')).toContain('revision=2')
    expect(hostedProjectOwnerPath(root+'/'+project+'/tasks/ws%3Areview','POST',{expected_revision:0,project_binding_revision:2}))
      .toContain('/tasks/ws%3Areview')
  })
  it('maps direct BFF listing but does not authorize arbitrary paths, file writes or downloads',()=>{
    const list='/api/files?action=list&path=&project='+project+'&bindingRevision=2'
    expect(hostedProjectOwnerPath(list,'GET')).toBe(list)
    expect(isHostedProjectEndpoint(list)).toBe(true)

    for(const bad of [list+'&bindingRevision=3',list.replace('path=','path=..%2Fother'),
      list.replace('action=list','action=download'),list.replace('bindingRevision=2','bindingRevision=0'),
      list.replace('project='+project,'project=p_malformed')]) {expect(hostedProjectOwnerPath(bad,'GET')).toBeNull()}

    expect(hostedProjectOwnerPath(list,'POST',{})).toBeNull()
    expect(hostedProjectOwnerPath(root+'/'+project+'/binding','POST',{expected_revision:0,relative_root:'/etc'})).toBeNull()
    expect(hostedProjectOwnerPath(root+'/'+project+'/binding','POST',{expected_revision:0,relative_root:'a',actor_id:'fake'})).toBeNull()
    expect(hostedProjectOwnerPath(root+'/../projects','GET')).toBeNull()
    expect(hostedProjectOwnerPath(root+'/'+project+'/tasks/%2Fetc','GET')).toBeNull()
  })
})

it('pins a read-only project file HEAD and verifies download bytes, never raw arbitrary GET', async()=>{
  const path='/api/files?action=download&path=inputs%2Fnote.docx&project=p_1234abcd&bindingRevision=2'
  const bytes=new TextEncoder().encode('exact')

  const hash='sha256:'+Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
    x=>x.toString(16).padStart(2,'0')).join('')

  expect(hostedProjectOwnerPath(path,'HEAD')).toBe(path)
  expect(hostedProjectOwnerPath(path,'GET')).toBeNull()
  const pinned=path+'&expectedSha256='+hash.slice(7)
  expect(hostedProjectOwnerPath(pinned,'GET')).toBe(pinned)
  expect(await decodeHostedProjectFileResponse(path,'HEAD',new Response(null,{headers:{'x-source-hash':hash}}))).toEqual({hash})
  const response=new Response(bytes,{headers:{'x-source-hash':hash,'content-type':'application/octet-stream'}})
  expect(await decodeHostedProjectFileResponse(pinned,'GET',response)).toMatchObject({hash,bytes:bytes.buffer})
  await expect(decodeHostedProjectFileResponse(pinned,'GET',new Response('changed',{headers:{'x-source-hash':hash}}))).rejects.toThrow('bytes mismatch')
  expect(isHostedProjectFileSelection({kind:'file',projectId:'p_1234abcd',bindingRevision:2,scopeEpoch:7,
    relativePath:'inputs/note.docx',name:'note.docx'})).toBe(true)
  expect(isHostedProjectFileSelection({kind:'file',projectId:'p_1234abcd',bindingRevision:2,scopeEpoch:7,
    relativePath:'../secret.docx',name:'secret.docx'})).toBe(false)
})

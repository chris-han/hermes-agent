import { describe, expect, it } from 'vitest'

import { normalizeTenderWorkbenchOperation } from './semantier-tender-workbench-transport'

const normalizeTenderWorkbenchRead=(path:string,session?:string)=>{const selected=normalizeTenderWorkbenchOperation(path,'GET',session);

return selected.session?{path:selected.path,session:selected.session}:{path:selected.path}}

describe('canonical Tender native scoped read transport', () => {
  it('allows only current canonical U1 read routes and exact session binding', () => {
    expect(normalizeTenderWorkbenchRead('/api/semantier-proxy/api/tender-review/history?q=fixture&cursor=abc',undefined)).toEqual({path:'/api/semantier-proxy/api/tender-review/history?q=fixture&cursor=abc'})
    expect(normalizeTenderWorkbenchRead('/api/semantier-proxy/api/tender-review/custom-review/catalogue',undefined)).toEqual({path:'/api/semantier-proxy/api/tender-review/custom-review/catalogue'})
    expect(normalizeTenderWorkbenchRead('/api/semantier-proxy/api/tender-review/context?include_prior_reports=1','ws:session')).toEqual({path:'/api/semantier-proxy/api/tender-review/context?include_prior_reports=1',session:'ws:session'})
  })
  it.each(['https://foreign.invalid/api/semantier-proxy/api/tender-review/history','//foreign.invalid/api/semantier-proxy/api/tender-review/history','/api/semantier-proxy/api/tender-review/../files','/api/semantier-proxy/api/tender-review/history?scope=foreign','/api/semantier-proxy/api/tender-review/history?q=a&q=b','/api/semantier-proxy/api/tender-review/history#fragment','/api/semantier-proxy/api/tender-review/custom-review/export','/api/semantier-proxy/api/tender-review/context','/api/files?action=list','/api/semantier-proxy/api/tender-review/%68istory'])('refuses out of scope URI %s',path => expect(()=>normalizeTenderWorkbenchRead(path,undefined)).toThrow())
  it('refuses missing or unexpected workbench session',()=>{
    expect(()=>normalizeTenderWorkbenchRead('/api/semantier-proxy/api/tender-review/context',undefined)).toThrow()
    expect(()=>normalizeTenderWorkbenchRead('/api/semantier-proxy/api/tender-review/history','ws:session')).toThrow()
    expect(()=>normalizeTenderWorkbenchRead('/api/semantier-proxy/api/tender-review/context','https://foreign.invalid')).toThrow()
  })
})

import { normalizeTenderWorkbenchCreate, readTenderWorkbenchResult } from './semantier-tender-workbench-transport'
it('validates only explicit new Tender review tasks with stable idempotency identity',()=>{
  const id='00000000-0000-4000-8000-000000000001'
  expect(normalizeTenderWorkbenchCreate('Tender document review',id)).toEqual({label:'Tender document review',purpose:'tender-review',requestIdentity:id})
  expect(()=>normalizeTenderWorkbenchCreate('Unrelated task',id)).toThrow()
  expect(()=>normalizeTenderWorkbenchCreate('Tender document review','arbitrary')).toThrow()
})
it('preserves bounded canonical JSON refusal status instead of fabricating a successful native response',async()=>{
  expect(await readTenderWorkbenchResult(new Response(JSON.stringify({detail:'ACCESS_DENIED'}),{status:403,headers:{'content-type':'application/json'}}))).toEqual({status:403,body:{detail:'ACCESS_DENIED'}})
  expect(await readTenderWorkbenchResult(new Response('<html>denied</html>',{status:403,headers:{'content-type':'text/html'}}))).toEqual({status:403,body:{detail:'DOCUMENTARY_HTTP_ERROR'}})
})

it('names explicit canonical review operations without admitting a generic proxy',()=>{
  expect(normalizeTenderWorkbenchOperation('/api/semantier-proxy/api/tender-review/reports','POST','ws:session').binary).toBe(false)
  expect(normalizeTenderWorkbenchOperation('/api/semantier-proxy/api/tender-review/reports/tender-review-report%3Aabc/export?hash=abc&format=docx','GET','ws:session').binary).toBe(true)
  expect(normalizeTenderWorkbenchOperation('/api/contextgraph/source-documents/source%3Aabc/content','HEAD').binary).toBe(false)

  for(const [path,method] of [['/api/semantier-proxy/api/tender-review/arbitrary','POST'],['/api/semantier-proxy/api/tender-review/reports','DELETE'],['/api/semantier-proxy/api/tender-review/reports/%2fadmin/export','GET'],['/api/send-stream?owner=sessiondb','POST'],['/api/semantier-proxy/api/settings','GET']]){expect(()=>normalizeTenderWorkbenchOperation(path,method,'ws:session')).toThrow()}
})

import {readTenderWorkbenchOperationResult} from './semantier-tender-workbench-transport'
it('retains only exact pinned byte/hash response, never credentials or arbitrary headers',async()=>{
  const bytes=Uint8Array.from([1,2,3]);const wire=new Response(bytes,{headers:{'content-type':'application/pdf','x-source-hash':'sha256:fixture','set-cookie':'test-not-shared'}})
  expect(await readTenderWorkbenchOperationResult(wire,true,'GET')).toEqual({status:200,headers:{'content-type':'application/pdf','x-source-hash':'sha256:fixture'},bytes})
})


it('names only the standard review material owner operations and exact current session',()=>{
  const scope='ws:session'
  const base='/api/semantier-proxy/api/workbench'
  expect(normalizeTenderWorkbenchOperation(base+'/artifacts?cursor_ref=cursor%3Aone','GET',scope).binary).toBe(false)
  expect(normalizeTenderWorkbenchOperation(base+'/artifacts','POST',scope).artifactUpload).toBe(true)
  expect(normalizeTenderWorkbenchOperation(base+'/artifacts/prepare','POST',scope).binary).toBe(false)
  expect(normalizeTenderWorkbenchOperation(base+'/artifact-bindings/RUNTIME/TARGET','PUT',scope).binary).toBe(false)
  expect(normalizeTenderWorkbenchOperation(base+'/artifact-bindings/RUNTIME/TARGET','DELETE',scope).binary).toBe(false)

  for(const [path,method,session] of [[base+'/artifacts','GET',undefined],[base+'/artifacts?cursor_ref=a&cursor_ref=b','GET',scope],[base+'/artifacts?organization=foreign','POST',scope],[base+'/artifacts/select','POST',scope],[base+'/artifacts/text','POST',scope],[base+'/artifact-bindings/DESIGN/SOURCE','PUT',scope],[base+'/artifact-bindings/RUNTIME/TARGET','POST',scope]]) {
    expect(()=>normalizeTenderWorkbenchOperation(path!,method!,session)).toThrow()
  }
})


import {createHash} from 'node:crypto'

import {normalizeTenderWorkbenchBody} from './semantier-tender-workbench-transport'
it('validates exact synthetic upload command, bounded bytes and one safe DOCX/PDF form in Main',async()=>{
  const selected=normalizeTenderWorkbenchOperation('/api/semantier-proxy/api/workbench/artifacts','POST','ws:session')
  const bytes=Uint8Array.from([1,2,3])
  const name='synthetic.docx'
  const mime='application/vnd.openxmlformats-officedocument.wordprocessingml.document'
  const command={schema_version:'upload_workspace_artifact_command.v1',request_id:'request_1',idempotency_key:'request_1',ingress:'DIRECT',expected_collection_revision:0,original_name:name,declared_media_type:mime,byte_length:bytes.length,byte_hash:'sha256:'+createHash('sha256').update(bytes).digest('hex')}
  const body={command,file:{name,mime,bytes}}
  const form=normalizeTenderWorkbenchBody(selected,body).multipart!
  expect(JSON.parse(String(form.get('command')))).toEqual(command)
  const file=form.get('file') as File
  expect(file.name).toBe(name)
  expect(new Uint8Array(await file.arrayBuffer())).toEqual(bytes)

  const invalid=[
    {...body,command:{...command,byte_hash:'sha256:'+'a'.repeat(64)}},
    {...body,command:{...command,byte_length:4}},
    {...body,command:{...command,idempotency_key:'other'}},
    {...body,file:{...body.file,name:'../outside.docx'}},
    {...body,file:{...body.file,mime:'text/plain'}},
    {...body,file:{...body.file,bytes:Uint8Array.from([])}},
    {...body,unrelated:'raw path'},
  ]

  for(const candidate of invalid){expect(()=>normalizeTenderWorkbenchBody(selected,candidate)).toThrow()}
})
it('keeps preparation and target binding scoped to this runtime session, never workspace/design mutation',()=>{
  const base='/api/semantier-proxy/api/workbench'
  const prepare=normalizeTenderWorkbenchOperation(base+'/artifacts/prepare','POST','ws:session')
  expect(()=>normalizeTenderWorkbenchBody(prepare,{schema_version:'prepare_workspace_artifact_command.v1',purpose:'DESIGN_SOURCE'})).toThrow()
  expect(normalizeTenderWorkbenchBody(prepare,{schema_version:'prepare_workspace_artifact_command.v1',purpose:'RUNTIME_TARGET'}).json?.purpose).toBe('RUNTIME_TARGET')
  const bind=normalizeTenderWorkbenchOperation(base+'/artifact-bindings/RUNTIME/TARGET','PUT','ws:session')
  const command={schema_version:'bind_lifecycle_artifact_command.v1',lifecycle:'RUNTIME',role:'TARGET',binding_scope:'SESSION',select_after_bind:false,expected_selection_pin:null,expected_selection_revision:null}
  expect(normalizeTenderWorkbenchBody(bind,command).json).toEqual(command)

  for(const bad of [{...command,binding_scope:'WORKSPACE'},{...command,select_after_bind:true},{...command,lifecycle:'DESIGN'},{...command,expected_selection_pin:'other'}]){expect(()=>normalizeTenderWorkbenchBody(bind,bad)).toThrow()}
})

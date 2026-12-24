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

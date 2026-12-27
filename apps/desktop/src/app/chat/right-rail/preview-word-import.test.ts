import { File as NodeFile } from 'node:buffer'

// @ts-expect-error jsdom is the existing test runtime; the workspace does not ship its declarations.
import { JSDOM } from 'jsdom'
// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import { nativeWordInput, preparePinnedWordInput, resolveWordInputPin, validWordInputRequest } from './preview-word-import'

const hash='sha256:8dcc7e601606217f3b754766511182a916b17e9a26a94c9d887104eba92e9bb2'

const request={accountName:'系统之美',artifactSha256:hash,byteLength:4,taskRevision:3,selection:{
 kind:'file' as const,projectId:'p_1234abcd',bindingRevision:2,scopeEpoch:5,relativePath:'outbox/article.docx',name:'article.docx'}}

const binding={logical_project_id:'p_1234abcd',session_ref:'ws:task',revision:3,project_binding_revision:2}
const file=new NodeFile([new Uint8Array([80,75,3,4])],'article.docx',{type:'application/vnd.openxmlformats-officedocument.wordprocessingml.document'}) as unknown as File
const url='https://mp.weixin.qq.com/cgi-bin/appmsg?action=edit&isNew=1'
const modal='<section><h2>文档导入</h2><label>点击上传或将文档拖拽至此处</label><p>支持doc、docx和markdown格式</p><input type="file" accept=".docx"></section>'
const page=(content=modal,account='系统之美',location=url)=>new JSDOM('<header><span>'+account+'</span></header>'+content,{url:location}).window.document

describe('selected native Word input',()=>{
 it('recognizes only the exact visible new-draft portal and unique input',()=>{
  expect(nativeWordInput(page(),request.accountName).code).toBe('NATIVE_WORD_INPUT_READY')
  expect(nativeWordInput(page(modal,'另一账号'),request.accountName).success).toBe(false)
  expect(nativeWordInput(page(modal,'系统之美','https://example.com/cgi-bin/appmsg?action=edit&isNew=1'),request.accountName).success).toBe(false)
  expect(nativeWordInput(page(modal,'系统之美','https://mp.weixin.qq.com/cgi-bin/appmsg?action=edit&isNew=0'),request.accountName).success).toBe(false)
  expect(nativeWordInput(page(modal+modal),request.accountName).success).toBe(false)
  expect(nativeWordInput(page(modal.replace('<section>','<section hidden>')),request.accountName).success).toBe(false)
  expect(nativeWordInput(page(modal.replace('type="file"','type="file" multiple')),request.accountName).success).toBe(false)
  expect(nativeWordInput(page(modal.replace('.docx','.jpg')),request.accountName).success).toBe(false)
 })
 it('rejects path, revision and exact-schema substitutions',()=>{
  expect(validWordInputRequest(request)).toBe(true)

  for(const pin of [{...request,artifactSha256:'bad'}, {...request,taskRevision:0},
    {...request,selection:{...request.selection,relativePath:'../article.docx'}},
    {...request,selection:{...request.selection,relativePath:'C:/article.docx'}},
    {...request,selection:{...request.selection,name:'a.pdf'}},
    {...request,arbitraryPath:'C:/article.docx'}]) {expect(validWordInputRequest(pin)).toBe(false)}
 })
 it('calls the real selection owner only for the exact session and current project',async()=>{
  const read=vi.fn(async()=>({file,hash,binding}))
  const assertCurrent=vi.fn()
  const result=await preparePinnedWordInput(request,'ws:task',read,assertCurrent)
  expect(result.bytes).toEqual(new Uint8Array([80,75,3,4]))
  expect(read).toHaveBeenCalledWith(request.selection,'ws:task',undefined)
  expect(assertCurrent.mock.calls.length).toBeGreaterThanOrEqual(2)
  await expect(preparePinnedWordInput({...request,artifactSha256:'sha256:'+'b'.repeat(64)},'ws:task',read,assertCurrent)).rejects.toThrow()
  await expect(preparePinnedWordInput({...request,taskRevision:2},'ws:task',read,assertCurrent)).rejects.toThrow()
  await expect(preparePinnedWordInput(request,'ws:another',read,assertCurrent)).rejects.toThrow()
  await expect(preparePinnedWordInput({...request,byteLength:5},'ws:task',read,assertCurrent)).rejects.toThrow()
  await expect(preparePinnedWordInput(request,'ws:task',read,()=>{throw new Error('STALE_TARGET')})).rejects.toThrow('STALE_TARGET')
 })
})


it('derives the missing project revision/epoch from the current File Explorer owner, not a model guess',async()=>{
  const source={accountName:request.accountName,artifactSha256:hash,byteLength:4,relativePath:request.selection.relativePath}
  const select=vi.fn(()=>request.selection)
  const read=vi.fn(async()=>({file,hash,binding}))
  expect(await resolveWordInputPin(source,'ws:task',select,read,()=>{})).toEqual(request)
  expect(select).toHaveBeenCalledWith(request.selection.relativePath,request.selection.name)
  await expect(resolveWordInputPin({...source,relativePath:'../article.docx'},'ws:task',select,read,()=>{})).rejects.toThrow()
  await expect(resolveWordInputPin(source,'ws:other',select,read,()=>{})).rejects.toThrow()
})

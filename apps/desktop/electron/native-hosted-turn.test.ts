import { expect, test } from 'vitest'

import { nativeHostedRequestHash, observeHostedTurn, readHostedTurnReceipt, requireSameHostedTurn } from './native-hosted-turn'
import type { WorkspaceHistory, WorkspaceIdentity } from './semantier-workspace-client'

const scope = {userId:'fixture',workspaceId:'workspace',organizationId:'org'}
const hash = nativeHostedRequestHash('Synthetic user request')
const identity: WorkspaceIdentity = {authenticated:true,organization_id:'org',membership_status:'active',
  user:{user_id:'fixture',workspace_id:'workspace',membership_status:'active'},workspace:{id:'workspace'}}
const history: WorkspaceHistory = {sessionId:'session_exact',messages:[
  {messageId:'1',role:'user',metadata:{durable_request_id:'request-one',durable_request_hash:hash}},
  {messageId:'2',role:'assistant',text:'Synthetic result'}
]}

test('fresh signed host projection has no permit and retains exact canonical source', async () => {
  let identityReads=0, historyReads=0
  const client = {identity:async()=>{identityReads++;return identity},history:async()=>{historyReads++;return history}}
  const result = await observeHostedTurn(client,scope,'session_exact','request-one',hash,new AbortController().signal,()=>true)
  expect(result).toEqual({canonicalSessionId:'workspace:session_exact',renderedSessionId:'session_exact',
    requestId:'request-one',requestHash:hash,userMessageId:'1',assistantMessageId:'2'})
  expect(identityReads).toBe(2)
  expect(historyReads).toBe(1)
  expect(Object.isFrozen(result)).toBe(true)
  expect(() => requireSameHostedTurn({...result,assistantMessageId:'3'},result)).toThrow()
})

test.each([
  {kind:'duplicate request',fix:(h:WorkspaceHistory)=>({...h,messages:[h.messages[0],...h.messages]})},
  {kind:'newer user',fix:(h:WorkspaceHistory)=>({...h,messages:[...h.messages,{messageId:'3',role:'user'}]})},
  {kind:'wrong digest',fix:(h:WorkspaceHistory)=>({...h,messages:[{...h.messages[0],metadata:{durable_request_id:'request-one',durable_request_hash:'a'.repeat(64)}},h.messages[1]]})},
  {kind:'no assistant',fix:(h:WorkspaceHistory)=>({...h,messages:[h.messages[0]]})},
  {kind:'wrong session',fix:(h:WorkspaceHistory)=>({...h,sessionId:'other:session_exact'})},
])('refuses $kind',({fix})=>{
  expect(()=>readHostedTurnReceipt(fix(history),scope,'session_exact','request-one',hash)).toThrow()
})

test.each([
  {kind:'foreign user',identity:{...identity,user:{...identity.user!,user_id:'other'}}},
  {kind:'foreign scope',identity:{...identity,workspace:{id:'other'}}},
  {kind:'revoked membership',identity:{...identity,membership_status:'revoked'}},
  {kind:'anonymous',identity:{...identity,authenticated:false}},
])('refuses $kind after first owner check',async ({identity:changed})=>{
  let calls=0
  await expect(observeHostedTurn({identity:async()=>++calls===1?identity:changed,history:async()=>history},
    scope,'session_exact','request-one',hash,new AbortController().signal,()=>true)).rejects.toThrow()
  expect(calls).toBe(2)
})

test('identity cookie or active original stream changes during read',async()=>{
  const controller=new AbortController()
  const client={identity:async()=>identity,history:async()=>{controller.abort();return history}}
  await expect(observeHostedTurn(client,scope,'session_exact','request-one',hash,controller.signal,()=>true)).rejects.toThrow()
  await expect(observeHostedTurn({identity:async()=>identity,history:async()=>history},scope,
    'session_exact','request-one',hash,new AbortController().signal,()=>false)).rejects.toThrow()
})

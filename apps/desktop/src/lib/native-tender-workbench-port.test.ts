import {expect,it,vi} from 'vitest'

import {createNativeTenderWorkbenchPort} from './native-tender-workbench-port'
const scope={userId:'owner',workspaceId:'workspace',organizationId:'org'}
it('sends exact captured scope, never headers as authority, and preserves pinned native bytes',async()=>{
 const operation=vi.fn(async()=>({status:200,headers:{'x-content-sha256':'sha256:fixture'},bytes:Uint8Array.from([1,2,3])}))
 const port=createNativeTenderWorkbenchPort({tenderWorkbenchOperation:operation,cancelTenderWorkbenchOperation:vi.fn(async()=>{}),tenderWorkbenchCreate:vi.fn()},'https://example.invalid',scope,()=>true)
 const r=await port.request('/api/semantier-proxy/api/tender-review/context',{headers:{'X-Workbench-Session-Ref':'workspace:session','X-Semantier-User-Id':'foreign'}})
 expect(operation).toHaveBeenCalledWith('https://example.invalid',scope,'/api/semantier-proxy/api/tender-review/context','GET',expect.any(String),'workspace:session',undefined)
 expect(r.headers.get('x-content-sha256')).toBe('sha256:fixture');expect([...(new Uint8Array(await r.arrayBuffer()))]).toEqual([1,2,3])
})
it('discards a delayed old-scope response and refuses future calls',async()=>{
 let current=true;

let release:(value:any)=>void=()=>{}
 const operation=vi.fn(()=>new Promise<any>(resolve=>{release=resolve}))
 const port=createNativeTenderWorkbenchPort({tenderWorkbenchOperation:operation,cancelTenderWorkbenchOperation:vi.fn(async()=>{}),tenderWorkbenchCreate:vi.fn()},'https://example.invalid',scope,()=>current)
 const pending=port.request('/api/semantier-proxy/api/tender-review/history');current=false;release({status:200,body:{items:[1]}})
 await expect(pending).rejects.toThrow('changed');await expect(port.request('/api/semantier-proxy/api/tender-review/history')).rejects.toThrow('changed');expect(operation).toHaveBeenCalledTimes(1)
})

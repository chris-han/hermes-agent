import type { WorkspaceScope } from '../../electron/semantier-workspace-client'
import type { DesktopWorkspaceApi } from '../../electron/semantier-workspace-ipc'

type Port=Pick<DesktopWorkspaceApi,'tenderWorkbenchOperation'|'cancelTenderWorkbenchOperation'|'tenderWorkbenchCreate'>

/** Native renderer's explicit domain port. Scope is captured once per mounted
 * canonical view, never selected from a request's path or headers. */
export function createNativeTenderWorkbenchPort(port:Port,origin:string,scope:WorkspaceScope,isCurrent:()=>boolean){
  const assertCurrent=()=>{if(!isCurrent()){throw Error('The signed Tender Workspace changed.')}}

  return {
    async request(path:string,init:RequestInit={}):Promise<Response>{
      assertCurrent();init.signal?.throwIfAborted()
      const method=(init.method??'GET').toUpperCase()
      const headers=new Headers(init.headers)
      const session=headers.get('X-Workbench-Session-Ref')??undefined
      let body:Record<string,unknown>|undefined

      if(init.body!==undefined&&init.body!==null){
        if(init.body instanceof FormData){
          // A single canonical material upload only. Never serialize arbitrary
          // FormData, local paths, authority headers or unrelated file input.
          if(path!=='/api/semantier-proxy/api/workbench/artifacts'||method!=='POST'||
              [...init.body.keys()].sort().join(',')!=='command,file'){throw Error('Unsupported native Tender material body.')}

          const commandText=init.body.get('command'),file=init.body.get('file')

          if(typeof commandText!=='string'||!(file instanceof File)||file.size<1||file.size>20*1024*1024){
            throw Error('Expected bounded Tender source file.')
          }

          const command=JSON.parse(commandText)
          const bytes=new Uint8Array(await file.arrayBuffer())
          assertCurrent();init.signal?.throwIfAborted()
          body={command,file:{name:file.name,mime:file.type||command.declared_media_type,bytes}}
        }else{
          if(typeof init.body!=='string'){throw Error('Unsupported native Tender body.')}
          body=JSON.parse(init.body)
        }
      }

      const requestId=crypto.randomUUID()

      const cancel=()=>{void port.cancelTenderWorkbenchOperation(requestId).catch(()=>{})}
      init.signal?.addEventListener('abort',cancel,{once:true})

      try{
        const result=await port.tenderWorkbenchOperation(origin,scope,path,method,requestId,session,body)
        assertCurrent();init.signal?.throwIfAborted()

        if('bytes' in result){const exact=Uint8Array.from(result.bytes);

return new Response(method==='HEAD'?null:exact.buffer,{status:result.status,headers:result.headers})}

        return new Response([204,205,304].includes(result.status)?null:JSON.stringify(result.body),{status:result.status,headers:{'Content-Type':'application/json'}})
      }finally{init.signal?.removeEventListener('abort',cancel)}
    },
    async create(label:string,requestIdentity:string):Promise<Response>{
      assertCurrent()
      const result=await port.tenderWorkbenchCreate(origin,scope,label,requestIdentity)
      assertCurrent()

      return new Response([204,205,304].includes(result.status)?null:JSON.stringify(result.body),{status:result.status,headers:{'Content-Type':'application/json'}})
    },
  }
}

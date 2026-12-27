import { useStore } from '@nanostores/react'
import { type ComponentType,lazy,Suspense,useEffect,useMemo,useRef,useState } from 'react'
import { useLocation,useNavigate } from 'react-router'
import { loadWorkspaceTender } from 'virtual:semantier-workspace-tender'

import { $workbenchChrome } from '@/app/shell/workbench-chrome'
import type { BrowserWorkspaceRouteProps } from '@/browser-main'
import type { createTaskPanes } from '@/components/pane-shell/task-panes'
import { useI18n } from '@/i18n'
import { createNativeTenderWorkbenchPort } from '@/lib/native-tender-workbench-port'
import { workspaceAccountScope } from '@/lib/semantier-workspace-connection'
import { getRendererHost } from '@/renderer-host'
import { $connection } from '@/store/session'

import type { WorkspaceIdentity,WorkspaceScope } from '../../../electron/semantier-workspace-client'

type NativeViewProps = BrowserWorkspaceRouteProps & {
  auth:unknown
  panes:ReturnType<typeof createTaskPanes>
  request:(path:string,init?:RequestInit)=>Promise<Response>
  entryCreate:(label:string,requestIdentity:string)=>Promise<Response>
}
export type NativeTenderWorkspaceLoader=()=>Promise<{NativeTenderWorkbenchView:ComponentType<NativeViewProps>}>
type Owner={origin:string;scope:WorkspaceScope;identity:WorkspaceIdentity;generation:number}

/** Actual native host adapter for the shared canonical Workspace component.
 * The old plugin is not copied and a Local execution mode never fabricates a
 * local Tender storage authority. A real saved signed Cloud owner is required. */
export function NativeTenderWorkspaceRoute(){
  const {locale}=useI18n(),zh=locale.startsWith('zh');const {pathname,search}=useLocation();const navigate=useNavigate()
  const connection=useStore($connection);const workbenchChrome=useStore($workbenchChrome)
  const [owner,setOwner]=useState<Owner|null>(null),[error,setError]=useState(false),[identityEpoch,setIdentityEpoch]=useState(0)
  const generation=useRef(0)
  const host=getRendererHost(),panes=host?.workspaceTaskPanes
  useEffect(()=>window.hermesDesktop?.workspace?.onIdentityChanged?.(()=>setIdentityEpoch(x=>x+1)),[])
  useEffect(()=>{
    const current=++generation.current;setOwner(null);setError(false)
    const live=()=>generation.current===current

    void(async()=>{
      try{
        const api=window.hermesDesktop?.workspace,connections=window.hermesDesktop?.connections

        if(!api||!connections){throw Error('Workspace unavailable')}
        const registry=await connections.list();const cloud=(registry.connections||[]).filter(source=>source.transport==='semantier-workspace-http')
        const selected=cloud.find(source=>source.id===connection?.connectionId)||cloud.find(source=>source.id===registry.primary)||cloud.find(source=>source.id===registry.lastUsed)||(cloud.length===1?cloud[0]:null)

        if(!selected?.url){throw Error('Select a saved Workspace')}
        const origin=new URL(selected.url).origin,identity=await api.identity(origin),scope=workspaceAccountScope(identity)

        if(!scope||identity.user?.workspace_id!==scope.workspaceId){throw Error('Signed Workspace unavailable')}

        if(live()){setOwner({origin,scope,identity,generation:current})}
      }catch{if(live()){setError(true)}}
    })()

    return()=>{++generation.current}
  },[connection?.connectionId,identityEpoch])
  const loader=loadWorkspaceTender
  const Shared=useMemo(()=>loader?lazy(async()=>({default:(await loader()).NativeTenderWorkbenchView})):null,[loader])

  const port=useMemo(()=>{
    const api=window.hermesDesktop?.workspace

    return owner&&api&&typeof api.tenderWorkbenchOperation==='function'&&typeof api.cancelTenderWorkbenchOperation==='function'&&typeof api.tenderWorkbenchCreate==='function'?createNativeTenderWorkbenchPort(api,owner.origin,owner.scope,()=>generation.current===owner.generation):null
  },[owner])

  if(error||!Shared||!panes){return <p className="p-4" role="alert">{zh?'请在账号菜单中连接已获授权的司序云工作区。':'Connect the authorized Semantier Cloud Workspace from the account menu.'}</p>}

  if(!owner||!port){return <p className="p-4" role="status">{zh?'正在核对当前工作区…':'Checking the current Workspace…'}</p>}

  return <Suspense fallback={<p className="p-4" role="status">{zh?'正在打开招标审查…':'Opening Tender review…'}</p>}>
    <Shared auth={owner.identity} entryCreate={port.create} key={JSON.stringify([owner.origin,owner.scope,owner.generation])}
      navigate={(to,replace)=>navigate(to,{replace})} onSearchChange={(next,replace)=>navigate({pathname,search:next},{replace})} panes={panes} request={port.request}
      search={search} workbenchChrome={workbenchChrome}/>
  </Suspense>
}

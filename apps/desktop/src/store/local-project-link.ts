import { hermesApiAs } from '@/api/client'
import { getRendererHost } from '@/renderer-host'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { activeGateway, gatewayActivationEpoch } from '@/store/gateway'
import { $projectScope } from '@/store/project-scope'
import { $projectTree, projectRootCwd } from '@/store/projects'
import { $connection } from '@/store/session'

import type { ProjectHostLink, ProjectHostLinkResult } from '../../../shared/src/gateway-contract.generated'
import { type HostedProject, type HostedProjectCatalog, isHostedProjectId } from '../../../shared/src/hosted-project-transport'

let localSelectionEpoch=0
$projectScope.listen(()=>{localSelectionEpoch+=1})

export function captureLocalProjectLinkContext(){
  const connection=$connection.get(), id=$projectScope.get(), gateway=activeGateway()
  const selected=$projectTree.get().find(p=>p.id===id&&!p.archived&&!p.isAuto&&!p.isNoProject)

  if(connection?.mode!=='local'||connection.transport==='semantier-workspace-http'||!gateway||
      gateway.connectionState!=='open'||!selected||!isHostedProjectId(id)||!projectRootCwd(selected)){return null}

  const root=projectRootCwd(selected), epoch=gatewayActivationEpoch(), selectionEpoch=localSelectionEpoch

  const isCurrent=()=> {
    const current=$connection.get(), project=$projectTree.get().find(p=>p.id===id&&!p.archived&&!p.isAuto&&!p.isNoProject)

    return current?.mode==='local' && current.connectionId===connection.connectionId &&
      current.profile===connection.profile && current.baseUrl===connection.baseUrl &&
      $projectScope.get()===id && localSelectionEpoch===selectionEpoch &&
      gatewayActivationEpoch()===epoch && activeGateway()===gateway && gateway.connectionState==='open' &&
      !!project && projectRootCwd(project)===root
  }

  return {id,gateway,isCurrent}
}

type LocalContext=NonNullable<ReturnType<typeof captureLocalProjectLinkContext>>

function requireLocal(context:LocalContext){
  if(!context.isCurrent()){throw new Error('Local project changed')}
}

export async function readLocalProjectLink(context:LocalContext):Promise<ProjectHostLinkResult>{
  requireLocal(context)
  const result=await context.gateway.request<ProjectHostLinkResult>('projects.host_link.get',{id:context.id})
  requireLocal(context)

  return result
}

const validProject=(p:HostedProject)=>!!p&&isHostedProjectId(p.logical_project_id)&&
  typeof p.name==='string'&&p.name.trim().length>0&&p.binding_state==='BOUND'&&
  Number.isSafeInteger(p.binding_revision)&&p.binding_revision>0

/** The user selects one existing registered signed Workspace; this never switches the local connection. */
export async function readLinkableHostedProjects(context:LocalContext,connectionId:string){
  requireLocal(context)
  const registry=$connectionsRegistry.get()?.connections.find(c=>c.id===connectionId&&c.transport==='semantier-workspace-http')
  const host=getRendererHost()

  if(!registry?.url||!host?.getConnectionFor){throw new Error('Signed Workspace connection unavailable')}
  const descriptor=await host.getConnectionFor({connectionId,profile:'default'})
  requireLocal(context)
  const issuer=new URL(descriptor.baseUrl).origin

  if(descriptor.connectionId!==connectionId||descriptor.transport!=='semantier-workspace-http'||
    descriptor.profile!=='default'||!descriptor.workspaceScope||issuer!==new URL(registry.url).origin)
    {throw new Error('Signed Workspace scope unavailable')}

  const scope=descriptor.workspaceScope

  const value=await hermesApiAs<HostedProjectCatalog>({connectionId,profile:'default'},
    {path:'/api/workspace/projects',workspaceScope:scope})

  requireLocal(context)
  const current=$connectionsRegistry.get()?.connections.find(c=>c.id===connectionId&&c.transport==='semantier-workspace-http')

  if(!current?.url||new URL(current.url).origin!==issuer||value?.scope?.actor_id!==scope.userId||
    value.scope?.organization_id!==scope.organizationId||value.scope?.workspace_id!==scope.workspaceId||
    !Array.isArray(value.projects)||new Set(value.projects.map(p=>p.logical_project_id)).size!==value.projects.length)
    {throw new Error('Signed Workspace scope changed')}

  return {connectionId,issuer,scope,projects:value.projects.filter(validProject)}
}

type RemoteCatalog=Awaited<ReturnType<typeof readLinkableHostedProjects>>

const sameLink=(a:ProjectHostLink|null|undefined,b:ProjectHostLink|null)=> b===null?!a:!!a&&
  (Object.keys(b) as (keyof ProjectHostLink)[]).every(k=>a[k]===b[k])

export async function saveLocalProjectLink(context:LocalContext,expectedRevision:number,remote:RemoteCatalog,
                                           selected:HostedProject):Promise<ProjectHostLinkResult> {
  requireLocal(context)

  if(!remote.projects.some(p=>p.logical_project_id===selected.logical_project_id&&p.binding_revision===selected.binding_revision))
    {throw new Error('Remote project was not selected from this catalog')}

  // Re-fetch the signed identity/catalog immediately before the local CAS.
  const fresh=await readLinkableHostedProjects(context,remote.connectionId)

  if(fresh.issuer!==remote.issuer||fresh.scope.userId!==remote.scope.userId||
     fresh.scope.workspaceId!==remote.scope.workspaceId||fresh.scope.organizationId!==remote.scope.organizationId||
     !fresh.projects.some(p=>p.logical_project_id===selected.logical_project_id&&p.binding_revision===selected.binding_revision))
    {throw new Error('Remote project binding changed')}

  const link:ProjectHostLink={issuer:fresh.issuer,actor_id:fresh.scope.userId,organization_id:fresh.scope.organizationId,
    workspace_id:fresh.scope.workspaceId,remote_project_id:selected.logical_project_id,
    remote_binding_revision:String(selected.binding_revision)}

  requireLocal(context)
  const result=await context.gateway.request<ProjectHostLinkResult>('projects.host_link.set',{id:context.id,expected_revision:expectedRevision,link})
  requireLocal(context)

  if(!sameLink(result.link,link)){throw new Error('Local project link not confirmed')}

  return result
}

export async function removeLocalProjectLink(context:LocalContext,expectedRevision:number):Promise<ProjectHostLinkResult>{
  requireLocal(context)
  const result=await context.gateway.request<ProjectHostLinkResult>('projects.host_link.set',{id:context.id,expected_revision:expectedRevision,link:null})
  requireLocal(context)

  if(!sameLink(result.link,null)){throw new Error('Local project unlink not confirmed')}

  return result
}

import { atom } from 'nanostores'

import { hermesApiAs } from '@/api/client'
import type { HermesConnection } from '@/global'
import { readKey, writeKey } from '@/lib/storage'
import { $connection } from '@/store/session'

import { HOSTED_PROJECT_FILE_MAX_BYTES, type HostedProject, type HostedProjectAccess, type HostedProjectCatalog, type HostedProjectFileSelection, type HostedProjectState, type HostedProjectTaskBinding, isHostedProjectFileSelection, isHostedProjectId } from '../../../shared/src/hosted-project-transport'

export const HOSTED_PROJECT_ALL = '__all_projects__'
export const HOSTED_PROJECT_UNSELECTED = '__select_project__'
type Owner = NonNullable<HermesConnection['workspaceScope']>
export type { HostedProjectState, HostedProjectTaskBinding } from '../../../shared/src/hosted-project-transport'
const initial: HostedProjectState = { key:'',epoch:0,selected:HOSTED_PROJECT_UNSELECTED,projects:[],status:'unavailable' }
export const $hostedProjectState = atom<HostedProjectState>(initial)
let generation = 0

// A view preference only: never persist a root, revision, files or authority.
const preferenceKey = (scopeKey: string) => 'hermes.desktop.hostedProjectPreference.' + encodeURIComponent(scopeKey)

function rememberSelection(scopeKey: string, id: string) {
  writeKey(preferenceKey(scopeKey), id===HOSTED_PROJECT_ALL || isHostedProjectId(id) ? id : null)
}

function context(connection: HermesConnection | null = $connection.get()) {
  if (connection?.transport !== 'semantier-workspace-http' || !connection.workspaceScope || !connection.connectionId ||
      (connection.profile && connection.profile !== 'default')) {return null}

  const scope = connection.workspaceScope

  if (!scope.userId || !scope.organizationId || !scope.workspaceId) {return null}

  return { key: JSON.stringify([connection.connectionId, connection.baseUrl, scope.userId, scope.organizationId, scope.workspaceId]),
           owner:{connectionId:connection.connectionId,profile:'default'}, scope }
}

export function resetHostedProjects() {
  generation += 1
  $hostedProjectState.set({...initial,epoch:generation})
}

$connection.listen(() => {
  if (context()?.key !== $hostedProjectState.get().key) {resetHostedProjects()}
})

function exactScope(value: HostedProjectCatalog['scope'], owner: Owner) {
  return value?.actor_id===owner.userId && value.organization_id===owner.organizationId && value.workspace_id===owner.workspaceId
}

function validProject(v: HostedProject): boolean {
  return !!v && isHostedProjectId(v.logical_project_id) && typeof v.name==='string' && v.name.length>0 &&
    ['BOUND','UNBOUND','UNAVAILABLE'].includes(v.binding_state) && Number.isSafeInteger(v.binding_revision) && v.binding_revision>=0 &&
    (v.binding_state!=='BOUND' || v.binding_revision>0)
}

export function selectedHostedProject(state = $hostedProjectState.get()): HostedProject | undefined {
  return state.status==='ready' ? state.projects.find(p=>p.logical_project_id===state.selected) : undefined
}

export function captureHostedProject() {
  const state = $hostedProjectState.get(), c=context(), project=selectedHostedProject(state)

  if (!c || c.key!==state.key || !project || project.binding_state!=='BOUND') {return null}
  const key=JSON.stringify([state.key,state.epoch,project.logical_project_id,project.binding_revision])

  return { key, project, scope:c.scope, owner:c.owner,
           isCurrent:()=>{const current=$hostedProjectState.get(), p=selectedHostedProject(current)

             return context()?.key===c.key && current.key===state.key && current.epoch===state.epoch &&
               p?.logical_project_id===project.logical_project_id && p.binding_revision===project.binding_revision && p.binding_state==='BOUND'} }
}

export async function refreshHostedProjects() {
  const c=context()

  if (!c) { resetHostedProjects();

 return }

  const previous=$hostedProjectState.get()
  const seq=++generation
  $hostedProjectState.set({key:c.key,epoch:seq,selected:previous.key===c.key?previous.selected:HOSTED_PROJECT_UNSELECTED,
                          projects:[],status:'loading'})

  try {
    const value=await hermesApiAs<HostedProjectCatalog>(c.owner,{path:'/api/workspace/projects',workspaceScope:c.scope})

    if (generation!==seq || context()?.key!==c.key) {return}

    if (!value || !exactScope(value.scope,c.scope) || !Array.isArray(value.projects) ||
        value.projects.some(p=>!validProject(p)) || new Set(value.projects.map(p=>p.logical_project_id)).size!==value.projects.length) {
      throw new Error('Invalid hosted project catalog')
    }

    // Only a freshly authorized catalog may resurrect a saved logical ID.
    // Missing/revoked projects clear the preference; known unbound projects
    // remain explicitly unavailable and cannot acquire a root by selection.
    const current=$hostedProjectState.get()
    const candidate=current.selected===HOSTED_PROJECT_UNSELECTED?readKey(preferenceKey(c.key)):current.selected

    const selected=candidate===HOSTED_PROJECT_ALL || value.projects.some(p=>p.logical_project_id===candidate)
      ? candidate! : HOSTED_PROJECT_UNSELECTED

    rememberSelection(c.key,selected)
    $hostedProjectState.set({...current,selected,projects:value.projects,status:'ready'})
  } catch {
    if (generation===seq && context()?.key===c.key) {$hostedProjectState.set({...$hostedProjectState.get(),projects:[],status:'failed'})}
  }
}

export function selectHostedProject(id:string) {
  const state=$hostedProjectState.get()

  if (context()?.key!==state.key || state.status!=='ready' || (id!==HOSTED_PROJECT_ALL && !state.projects.some(p=>p.logical_project_id===id))) {return}

  if (state.selected===id) {return}
  rememberSelection(state.key,id)
  $hostedProjectState.set({...state,selected:id,epoch:++generation})
}

async function mutate(path:string,body:Record<string,unknown>,selectCreated=false) {
  const c=context(), previous=$hostedProjectState.get()

  if (!c || previous.key!==c.key || previous.status!=='ready') {throw new Error('Project scope unavailable')}
  const selected=previous.selected
  const seq=++generation
  $hostedProjectState.set({...previous,epoch:seq,projects:[],status:'loading'})

  try {
    const result=await hermesApiAs<HostedProject>(c.owner,{path,method:'POST',body,workspaceScope:c.scope})

    if (context()?.key!==c.key || generation!==seq) {throw new Error('Project scope changed')}

    if (!validProject(result) || (!selectCreated && result.logical_project_id!==selected)) {throw new Error('Project response mismatch')}

    if (selectCreated) {$hostedProjectState.set({...$hostedProjectState.get(),selected:result.logical_project_id})}
    await refreshHostedProjects()

    return result
  } catch(e) {
    if (generation===seq && context()?.key===c.key) {$hostedProjectState.set({...$hostedProjectState.get(),projects:[],status:'failed'})}
    throw e
  }
}

export function createHostedProject(name:string) {
  return mutate('/api/workspace/projects',{name},true)
}

export function bindHostedProject(relativeRoot:string|null) {
  const current=selectedHostedProject()

  if (!current) {return Promise.reject(new Error('Project scope unavailable'))}

  return mutate('/api/workspace/projects/'+current.logical_project_id+'/binding',
    {expected_revision:current.binding_revision,relative_root:relativeRoot})
}

function exactTaskBinding(value:HostedProjectTaskBinding, captured:NonNullable<ReturnType<typeof captureHostedProject>>, session:string) {
  if(!captured.isCurrent() || value?.logical_project_id!==captured.project.logical_project_id || value.session_ref!==session ||
    value.project_binding_revision!==captured.project.binding_revision || !Number.isSafeInteger(value.revision) || value.revision<1)
    {throw new Error('Project task scope changed or unavailable')}

  return value
}

/** No task is silently rebound by selecting another project in Global Header. */
export async function readHostedTaskBinding(session:string) {
  const captured=captureHostedProject()

  if(!captured) {throw new Error('Project root unavailable')}
  const path='/api/workspace/projects/'+captured.project.logical_project_id+'/tasks/'+encodeURIComponent(session)+'?revision='+captured.project.binding_revision

  return exactTaskBinding(await hermesApiAs<HostedProjectTaskBinding>(captured.owner,{path,workspaceScope:captured.scope}),captured,session)
}

export async function bindHostedTask(session:string,expectedRevision:number) {
  const captured=captureHostedProject()

  if(!captured) {throw new Error('Project root unavailable')}
  const path='/api/workspace/projects/'+captured.project.logical_project_id+'/tasks/'+encodeURIComponent(session)

  return exactTaskBinding(await hermesApiAs<HostedProjectTaskBinding>(captured.owner,{path,method:'POST',
    body:{expected_revision:expectedRevision,project_binding_revision:captured.project.binding_revision},
    workspaceScope:captured.scope}),captured,session)
}

export function selectHostedFile(relativePath:string,name:string): HostedProjectFileSelection|null {
  const captured=captureHostedProject()

  if(!captured){return null}

  const descriptor:HostedProjectFileSelection={kind:'file',projectId:captured.project.logical_project_id,
    bindingRevision:captured.project.binding_revision,scopeEpoch:$hostedProjectState.get().epoch,relativePath,name}

  return isHostedProjectFileSelection(descriptor)?descriptor:null
}

/** Explicit task-bound read. HEAD pins selected bytes, then GET must match that SHA. */
export async function readHostedProjectFileSelection(descriptor:HostedProjectFileSelection,session:string,signal?:AbortSignal):Promise<{
  file:File; hash:string; binding:HostedProjectTaskBinding
}> {
  signal?.throwIfAborted()
  const captured=captureHostedProject()

  if(!captured || !isHostedProjectFileSelection(descriptor) || descriptor.scopeEpoch!==$hostedProjectState.get().epoch ||
    descriptor.projectId!==captured.project.logical_project_id || descriptor.bindingRevision!==captured.project.binding_revision)
    {throw new Error('Project file scope changed')}

  const binding=await readHostedTaskBinding(session)
  signal?.throwIfAborted()

  if(!captured.isCurrent()){throw new Error('Project file scope changed')}

  const query=new URLSearchParams({action:'download',path:descriptor.relativePath,project:descriptor.projectId,
    bindingRevision:String(descriptor.bindingRevision)})

  const probe=await hermesApiAs<{hash:string}>(captured.owner,{path:'/api/files?'+query,method:'HEAD',workspaceScope:captured.scope})
  signal?.throwIfAborted()

  if(!captured.isCurrent()||!/^sha256:[a-f0-9]{64}$/.test(probe?.hash||'')){throw new Error('Project file hash unavailable')}
  query.set('expectedSha256',probe.hash.slice(7))

  const data=await hermesApiAs<{hash:string;bytes:ArrayBuffer;contentType:string}>(captured.owner,
    {path:'/api/files?'+query,workspaceScope:captured.scope})

  signal?.throwIfAborted()

  if(!captured.isCurrent()||data?.hash!==probe.hash){throw new Error('Project file bytes mismatch')}
  // Electron/browser/embedded Workspace may return an ArrayBuffer from a
  // different JS realm. Verify the intrinsic brand, not instanceof.
  let raw:Uint8Array<ArrayBuffer>

  try {
    const length=Reflect.apply(Object.getOwnPropertyDescriptor(ArrayBuffer.prototype,'byteLength')!.get!,data.bytes,[])

    if(!Number.isSafeInteger(length)||length>HOSTED_PROJECT_FILE_MAX_BYTES){throw new Error('Project file too large')}
    raw=new Uint8Array(length)
    raw.set(new Uint8Array(data.bytes))
  } catch {throw new Error('Project file bytes mismatch')}

  const digest='sha256:'+Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw)),
    x=>x.toString(16).padStart(2,'0')).join('')

  if(!captured.isCurrent()||digest!==probe.hash){throw new Error('Project file bytes mismatch')}
  const latest=await readHostedTaskBinding(session)
  signal?.throwIfAborted()

  if(!captured.isCurrent()||latest.revision!==binding.revision||
    latest.logical_project_id!==binding.logical_project_id||latest.session_ref!==binding.session_ref||
    latest.project_binding_revision!==binding.project_binding_revision){throw new Error('Project task binding changed')}

  return {file:new File([raw],descriptor.name,{type:data.contentType}),hash:probe.hash,binding}
}

/** Compatibility helper for callers that need only the verified file. */
export async function readHostedProjectFile(descriptor:HostedProjectFileSelection,session:string,signal?:AbortSignal):Promise<File> {
  return (await readHostedProjectFileSelection(descriptor,session,signal)).file
}


// The host is the sole project store owner. Consumers receive no transport credentials.
export const hostedProjectAccess: HostedProjectAccess = {
  subscribeHostedProject: listener => $hostedProjectState.listen(listener),
  getHostedProject: () => $hostedProjectState.get(),
  captureHostedProject: () => {
    const captured = captureHostedProject()

    return captured ? {key: captured.key, project: captured.project, isCurrent: captured.isCurrent} : null
  },
  readHostedTaskBinding,
  bindHostedTask,
  readHostedProjectFileSelection,
}

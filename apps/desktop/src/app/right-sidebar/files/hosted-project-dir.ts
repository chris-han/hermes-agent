import { hermesApiAs } from '@/api/client'
import type { HermesReadDirResult } from '@/global'
import { captureHostedProject } from '@/store/hosted-projects'

export const HOSTED_TREE_PREFIX = 'hosted:'

export function hostedTreeContext() {
  const captured=captureHostedProject()

  if (!captured) {return null}
  const root='hosted-project:'+captured.project.logical_project_id+':'+captured.project.binding_revision

  return { root, scopeKey:HOSTED_TREE_PREFIX+captured.key, captured }
}

const validPart=(p:string)=>p!=='' && p!=='.' && p!=='..' && !p.startsWith('.') && !/[\\/:]/.test(p) && [...p].every(c=>c.charCodeAt(0)>=32)

export function relativeHostedNode(root:string,id:string): string|null {
  if (id===root) {return ''}

  if(!id.startsWith(root+'/')) {return null}
  const parts=id.slice(root.length+1).split('/')

  return parts.every(validPart)?parts.join('/'):null
}

type Listing={root:string;base:string;workspaceId:string;projectId:string;bindingRevision:number;
  entries:{name:string;path:string;type:'file'|'folder'}[]}

export async function readHostedProjectDirectory(dir:string,root:string,scopeKey:string):Promise<HermesReadDirResult> {
  const context=hostedTreeContext()

  if(!context || context.root!==root || context.scopeKey!==scopeKey) {return {entries:[],error:'PROJECT_SCOPE_UNAVAILABLE'}}
  const relative=relativeHostedNode(root,dir)

  if(relative===null) {return {entries:[],error:'PROJECT_SCOPE_UNAVAILABLE'}}
  const {captured}=context

  const query=new URLSearchParams({action:'list',path:relative,project:captured.project.logical_project_id,
    bindingRevision:String(captured.project.binding_revision)})

  try {
    const result=await hermesApiAs<Listing>(captured.owner,{path:'/api/files?'+query,workspaceScope:captured.scope})

    if(!captured.isCurrent()) {return {entries:[],error:'PROJECT_SCOPE_CHANGED'}}

    if(!result || result.root!==relative || result.base!=='project' || result.workspaceId!==captured.scope.workspaceId ||
      result.projectId!==captured.project.logical_project_id ||
      result.bindingRevision!==captured.project.binding_revision || !Array.isArray(result.entries)) {
      return {entries:[],error:'PROJECT_LISTING_MISMATCH'}
    }

    const prefix=relative?relative+'/':''

    if(result.entries.some(e=>!e || typeof e.path!=='string'||typeof e.name!=='string' || !validPart(e.name) ||
         e.path!==prefix+e.name || !['file','folder'].includes(e.type)) ||
         new Set(result.entries.map(e=>e.path)).size!==result.entries.length) {
      return {entries:[],error:'PROJECT_LISTING_MISMATCH'}
    }

    return {entries:result.entries.map(e=>({name:e.name,path:root+'/'+e.path,isDirectory:e.type==='folder'}))}
  } catch {
    return {entries:[],error:'PROJECT_FILES_UNAVAILABLE'}
  }
}

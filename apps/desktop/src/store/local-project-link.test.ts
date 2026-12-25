// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from 'vitest'

import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $projectScope } from '@/store/project-scope'
import { $projectTree } from '@/store/projects'
import { $connection } from '@/store/session'

import { captureLocalProjectLinkContext, readLinkableHostedProjects, readLocalProjectLink,
  removeLocalProjectLink, saveLocalProjectLink } from './local-project-link'
const m=vi.hoisted(()=>({api:vi.fn(),remote:vi.fn(),request:vi.fn(),epoch:0}))
vi.mock('@/api/client',()=>({hermesApiAs:m.api}))
vi.mock('@/renderer-host',()=>({getRendererHost:()=>({getConnectionFor:m.remote})}))
vi.mock('@/store/gateway',()=>{
  const gateway={connectionState:'open',request:m.request}

  return {activeGateway:()=>gateway,gatewayActivationEpoch:()=>m.epoch}
})
vi.mock('@/store/session',async()=>({$connection:(await import('nanostores')).atom<unknown>(null)}))
vi.mock('@/store/project-scope',async()=>({$projectScope:(await import('nanostores')).atom('')}))
vi.mock('@/store/projects',async()=>({$projectTree:(await import('nanostores')).atom<unknown[]>([]),
  projectRootCwd:(value:{root?:string}|undefined)=>value?.root??''}))
vi.mock('@/store/connection-registry-state',async()=>({$connectionsRegistry:(await import('nanostores')).atom<unknown>(null)}))
const local='p_1234abcd',remoteId='p_2345abcd'

const remote={connectionId:'cloud',transport:'semantier-workspace-http',profile:'default',baseUrl:'https://cloud.test',
  workspaceScope:{userId:'a',organizationId:'o',workspaceId:'w'}}

const chosen={logical_project_id:remoteId,name:'Same',binding_state:'BOUND' as const,binding_revision:9}

const catalog=(revision=9)=>({scope:{actor_id:'a',organization_id:'o',workspace_id:'w'},
  projects:[{...chosen,binding_revision:revision},{...chosen,logical_project_id:'p_2345abce',name:'Same',binding_state:'UNBOUND'}]})

beforeEach(()=>{
  m.api.mockReset();m.remote.mockReset();m.request.mockReset();m.epoch=1
  $projectScope.set(local)
  $connection.set({mode:'local',connectionId:'local',profile:'default',baseUrl:'http://127.0.0.1'} as never)
  $projectTree.set([{id:local,root:'/real/local'}] as never)
  $connectionsRegistry.set({connections:[{id:'cloud',transport:'semantier-workspace-http',url:'https://cloud.test'}]} as never)
  m.remote.mockResolvedValue(remote)
})
it('explicitly correlates exact signed remote id and revision via captured local CAS without any file path',async()=>{
  const ctx=captureLocalProjectLinkContext()!
  m.request.mockResolvedValueOnce({revision:3,link:null})
  expect(await readLocalProjectLink(ctx)).toEqual({revision:3,link:null})
  m.api.mockResolvedValue(catalog())
  const candidates=await readLinkableHostedProjects(ctx,'cloud')
  expect(candidates.projects).toEqual([chosen])

  const link={issuer:'https://cloud.test',actor_id:'a',organization_id:'o',workspace_id:'w',
    remote_project_id:remoteId,remote_binding_revision:'9'}

  m.request.mockResolvedValueOnce({revision:4,link})
  expect(await saveLocalProjectLink(ctx,3,candidates,chosen)).toEqual({revision:4,link})
  expect(m.request).toHaveBeenLastCalledWith('projects.host_link.set',{id:local,expected_revision:3,link})
  m.request.mockResolvedValueOnce({revision:5,link:null})
  await removeLocalProjectLink(ctx,4)
  expect(m.request).toHaveBeenLastCalledWith('projects.host_link.set',{id:local,expected_revision:4,link:null})
})
it('does not mutate local metadata after stale remote project or same-connection scope change',async()=>{
  const ctx=captureLocalProjectLinkContext()!
  m.api.mockResolvedValueOnce(catalog()).mockResolvedValueOnce(catalog(10))
  const candidates=await readLinkableHostedProjects(ctx,'cloud')
  await expect(saveLocalProjectLink(ctx,0,candidates,chosen)).rejects.toThrow('Remote project binding changed')
  expect(m.request).not.toHaveBeenCalled()
  $projectScope.set('p_1234abce');$projectScope.set(local)
  await expect(removeLocalProjectLink(ctx,0)).rejects.toThrow('Local project changed')
  expect(m.request).not.toHaveBeenCalled()
})
it('fails closed for forged catalog owner, nonlocal host and unbound roots',async()=>{
  const ctx=captureLocalProjectLinkContext()!
  m.api.mockResolvedValueOnce({...catalog(),scope:{actor_id:'other',organization_id:'o',workspace_id:'w'}})
  await expect(readLinkableHostedProjects(ctx,'cloud')).rejects.toThrow('scope changed')
  $projectTree.set([{id:local,root:''}] as never)
  expect(captureLocalProjectLinkContext()).toBeNull()
  $connection.set({...remote,mode:'remote'} as never)
  expect(captureLocalProjectLinkContext()).toBeNull()
})

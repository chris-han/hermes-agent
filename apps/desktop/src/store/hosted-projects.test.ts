// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { $connection } from '@/store/session'

import { $hostedProjectState, captureHostedProject, HOSTED_PROJECT_ALL, HOSTED_PROJECT_UNSELECTED, readHostedProjectFile, readHostedProjectFileSelection,
  refreshHostedProjects, resetHostedProjects, selectHostedFile, selectHostedProject } from './hosted-projects'
const mocks=vi.hoisted(()=>({api:vi.fn()}))
vi.mock('@/api/client',()=>({hermesApiAs:mocks.api}))
vi.mock('@/store/session',async()=>{const {atom}=await import('nanostores');

return {$connection:atom<HermesConnection|null>(null)}})

const connection=(actor='a')=>({transport:'semantier-workspace-http',connectionId:'cloud',baseUrl:'https://cloud.test',
  profile:'default',workspaceScope:{userId:actor,organizationId:'org',workspaceId:'ws'}} as HermesConnection)

const projects=[
  {logical_project_id:'p_1234abcd',name:'Same',binding_state:'BOUND',binding_revision:2},
  {logical_project_id:'p_1234abce',name:'Same',binding_state:'UNBOUND',binding_revision:0},
]

const catalog=(actor='a')=>({scope:{actor_id:actor,organization_id:'org',workspace_id:'ws'},projects})
beforeEach(()=>{window.localStorage.clear();mocks.api.mockReset();$connection.set(connection());resetHostedProjects()})
it('requires explicit project choice, rejects unbound roots, invalidates on account changes',async()=>{
  mocks.api.mockResolvedValue(catalog())
  await refreshHostedProjects()
  expect($hostedProjectState.get().selected).toBe(HOSTED_PROJECT_UNSELECTED)
  expect(captureHostedProject()).toBeNull()
  selectHostedProject('p_1234abce')
  expect(captureHostedProject()).toBeNull()
  selectHostedProject('p_1234abcd')
  const scoped=captureHostedProject()!
  expect(scoped.project.logical_project_id).toBe('p_1234abcd')
  selectHostedProject(HOSTED_PROJECT_ALL)
  expect(scoped.isCurrent()).toBe(false)
  expect(captureHostedProject()).toBeNull()
  selectHostedProject('p_1234abcd')
  const old=captureHostedProject()!
  $connection.set(connection('b'))
  expect(old.isCurrent()).toBe(false)
  expect($hostedProjectState.get().projects).toEqual([])
})
it('discards a slow catalog from another account even at the same connection',async()=>{
  let resolve!:(v:unknown)=>void
  mocks.api.mockImplementationOnce(()=>new Promise(r=>{resolve=r}))
  const pending=refreshHostedProjects()
  $connection.set(connection('b'))
  mocks.api.mockResolvedValueOnce(catalog('b'))
  await refreshHostedProjects()
  resolve(catalog('a'))
  await pending
  expect($hostedProjectState.get().key).toContain('"b"')
  expect($hostedProjectState.get().status).toBe('ready')
  expect($hostedProjectState.get().selected).toBe(HOSTED_PROJECT_UNSELECTED)
})
it('reads a task-bound exact file and refuses a stale descriptor after selection changes',async()=>{
  mocks.api.mockResolvedValueOnce(catalog())
  await refreshHostedProjects()
  selectHostedProject('p_1234abcd')
  const descriptor=selectHostedFile('inputs/test.docx','test.docx')!
  const bytes=new TextEncoder().encode('retained')
  const hash='sha256:'+Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('')
  const task={logical_project_id:'p_1234abcd',session_ref:'ws:task',revision:1,project_binding_revision:2}
  mocks.api.mockResolvedValueOnce(task).mockResolvedValueOnce({hash})
    .mockResolvedValueOnce({hash,bytes:bytes.buffer,contentType:'application/octet-stream'}).mockResolvedValueOnce(task)
  const file=await readHostedProjectFile(descriptor,'ws:task')
  expect(file.name).toBe('test.docx')
  expect(file.size).toBe(bytes.length)
  selectHostedProject(HOSTED_PROJECT_ALL)
  await expect(readHostedProjectFile(descriptor,'ws:task')).rejects.toThrow('scope changed')
  expect(mocks.api).toHaveBeenCalledTimes(5)
})

it('rejects a changed same-project task revision after exact bytes and returns the frozen receipt on success',async()=>{
  mocks.api.mockResolvedValueOnce(catalog())
  await refreshHostedProjects()
  selectHostedProject('p_1234abcd')
  const descriptor=selectHostedFile('inputs/test.docx','test.docx')!
  const bytes=new TextEncoder().encode('retained')
  const hash='sha256:'+Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('')
  const task={logical_project_id:'p_1234abcd',session_ref:'ws:task',revision:1,project_binding_revision:2}
  const data={hash,bytes:bytes.buffer,contentType:'application/octet-stream'}
  mocks.api.mockResolvedValueOnce(task).mockResolvedValueOnce({hash}).mockResolvedValueOnce(data)
    .mockResolvedValueOnce({...task,revision:2})
  await expect(readHostedProjectFileSelection(descriptor,'ws:task')).rejects.toThrow('Project task binding changed')
  mocks.api.mockResolvedValueOnce(task).mockResolvedValueOnce({hash}).mockResolvedValueOnce(data).mockResolvedValueOnce(task)
  const result=await readHostedProjectFileSelection(descriptor,'ws:task')
  expect(result.hash).toBe(hash)
  expect(result.binding).toEqual(task)
  expect(result.file.name).toBe('test.docx')
})

it('resumes only the same signed scope after cold reset and fresh authorized catalog, clearing revoked selection',async()=>{
  mocks.api.mockResolvedValue(catalog())
  await refreshHostedProjects()
  selectHostedProject('p_1234abcd')
  const original=captureHostedProject()!
  resetHostedProjects()
  expect(original.isCurrent()).toBe(false)
  expect(captureHostedProject()).toBeNull()
  // Fail closed on loading and failed catalog; no saved binding is replayed.
  mocks.api.mockRejectedValueOnce(new Error('offline'))
  await refreshHostedProjects()
  expect(captureHostedProject()).toBeNull()
  await refreshHostedProjects()
  expect(captureHostedProject()?.project.logical_project_id).toBe('p_1234abcd')
  $connection.set(connection('b'))
  mocks.api.mockResolvedValueOnce(catalog('b'))
  await refreshHostedProjects()
  expect($hostedProjectState.get().selected).toBe(HOSTED_PROJECT_UNSELECTED)
  $connection.set(connection())
  mocks.api.mockResolvedValueOnce({...catalog(),projects:projects.slice(1)})
  await refreshHostedProjects()
  expect($hostedProjectState.get().selected).toBe(HOSTED_PROJECT_UNSELECTED)
  resetHostedProjects()
  await refreshHostedProjects()
  expect($hostedProjectState.get().selected).toBe(HOSTED_PROJECT_UNSELECTED)
})

it('preserves deliberate All Projects and explicit unavailable root without granting task or file authority',async()=>{
  mocks.api.mockResolvedValue(catalog())
  await refreshHostedProjects()
  selectHostedProject(HOSTED_PROJECT_ALL)
  resetHostedProjects()
  await refreshHostedProjects()
  expect($hostedProjectState.get().selected).toBe(HOSTED_PROJECT_ALL)
  expect(captureHostedProject()).toBeNull()
  selectHostedProject('p_1234abce')
  resetHostedProjects()
  await refreshHostedProjects()
  expect($hostedProjectState.get().selected).toBe('p_1234abce')
  expect(captureHostedProject()).toBeNull()
  expect(selectHostedFile('inputs/test.docx','test.docx')).toBeNull()
})

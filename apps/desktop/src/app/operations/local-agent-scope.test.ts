import { webcrypto } from 'node:crypto'

import { describe, expect, it, vi } from 'vitest'

import type { KanbanBoard, KanbanTaskDetail } from '@/plugins/kanban/types'
import type { ProfileInfo } from '@/types/hermes'

import { createLocalAgentRead } from './local-agent-scope'

const profiles = [{name:'default',is_default:true},{name:'alpha',is_default:false},{name:'beta',is_default:false},{name:'empty',is_default:false}] as ProfileInfo[]
const task = (id:string, assignee:string) => ({id,title:id,status:'ready',assignee})
const board = (revision=7):KanbanBoard => ({columns:[{name:'ready',tasks:[task('a','alpha'),task('b','beta'),task('unassigned','')]}],assignees:['alpha','beta'],tenants:[],latest_event_id:revision,now:0})

const fixture = () => {
  let selected = ''
  let owner = 'local-board'
  const fetchBoard = vi.fn(async()=>board())
  const fetchProfiles = vi.fn(async()=>profiles)
  const fetchTask = vi.fn(async(id:string) => ({task: task(id,'alpha'), links:{parents:['b'],children:[]},comments:[],events:[],runs:[]} as KanbanTaskDetail))

  const read = createLocalAgentRead({owner:'local-board',ownerNow:()=>owner,selected:()=>selected,fetchBoard,fetchProfiles,fetchTask,
    digest: bytes => webcrypto.subtle.digest('SHA-256',bytes)})

  return {read,choose:(ref:string)=>{selected=ref},replaceOwner:()=>{owner='foreign'},fetchBoard,fetchTask,fetchProfiles}
}

describe('native local profile scoped Operations',()=>{
  it('exposes real profile assignments and an exact board revision; default is not a subagent',async()=>{
    const f=fixture()
    const roster=await f.read('agents') as {scopes:{scope_ref:string,kind:string,subagent_id:string,work_ids:string[]}[]}
    expect(roster.scopes.map(s=>[s.subagent_id,s.work_ids])).toEqual([['alpha',['a']],['beta',['b']],['empty',[]]])
    expect(roster.scopes.every(s=>s.kind==='native_local_profile')).toBe(true)
    f.choose(roster.scopes[0].scope_ref)
    expect(await f.read({workId:'a'})).toMatchObject({kind:'native-kanban-task.v1',board_revision:7,task:{id:'a',assignee:'alpha'},parents:['b']})
    await expect(f.read({workId:'b'})).rejects.toThrow()
    expect(f.fetchTask).toHaveBeenCalledTimes(1)
    expect(await f.read({agentScopeRef:roster.scopes[0].scope_ref})).toMatchObject({kind:'native-kanban-task-list.v1',items:[{task:{id:'a'}}]})
    f.choose(roster.scopes[2].scope_ref)
    await expect(f.read({workId:'a'})).rejects.toThrow()
    f.choose('unknown')
    await expect(f.read({workId:'a'})).rejects.toThrow()
    expect(f.fetchTask).toHaveBeenCalledTimes(2)
  })
  it('refuses stale owners and reassignment during detail',async()=>{
    const f=fixture()
    const {scopes}=await f.read('agents') as {scopes:{scope_ref:string}[]}
    f.choose(scopes[0].scope_ref)
    f.fetchTask.mockResolvedValueOnce({task:task('a','beta'),links:{parents:[],children:[]},comments:[],events:[],runs:[]} as KanbanTaskDetail)
    await expect(f.read({workId:'a'})).rejects.toThrow()
    f.fetchBoard.mockImplementationOnce(async()=>{f.replaceOwner();

return board()})
    await expect(f.read('agents')).rejects.toThrow()
  })
  it('refuses when board event watermark changes while reading the task',async()=>{
    const f=fixture()
    const {scopes}=await f.read('agents') as {scopes:{scope_ref:string}[]};f.choose(scopes[0].scope_ref)
    f.fetchBoard.mockResolvedValueOnce(board(7)).mockResolvedValueOnce(board(8))
    await expect(f.read({workId:'a'})).rejects.toThrow()
  })
})

import type { BrowserWorkspaceRouteProps } from '@/browser-main'
import type { KanbanBoard, KanbanTask, KanbanTaskDetail } from '@/plugins/kanban/types'
import type { ProfileInfo } from '@/types/hermes'

type Read = NonNullable<BrowserWorkspaceRouteProps['operationsRead']>
type LocalAgentSource = {
  owner: string
  ownerNow: () => string
  selected: () => string
  fetchBoard: () => Promise<KanbanBoard>
  fetchProfiles: () => Promise<ProfileInfo[]>
  fetchTask: (id: string) => Promise<KanbanTaskDetail>
  digest: (bytes: Uint8Array<ArrayBuffer>) => Promise<ArrayBuffer>
}

const ref = /^[A-Za-z0-9_.:-]{1,128}$/

async function profileRef(source: LocalAgentSource, profile: string) {
  const hash = await source.digest(new TextEncoder().encode(JSON.stringify([source.owner, profile])))

  return 'agent_local_profile_scope_' + Array.from(new Uint8Array(hash).slice(0, 16), value => value.toString(16).padStart(2, '0')).join('')
}

function exactTasks(board: KanbanBoard) {
  if (!Number.isSafeInteger(board.latest_event_id) || board.latest_event_id < 0) {
    throw new Error('The native board revision is unavailable.')
  }

  const tasks = board.columns.flatMap(column => column.tasks)

  if (tasks.some(task => !ref.test(task.id)) || new Set(tasks.map(task => task.id)).size !== tasks.length) {
    throw new Error('The native board contains inconsistent task identities.')
  }

  return tasks
}

// Read-only adapter over the existing local Kanban/Profile owners. A roster is
// presentation only: it does not change the active profile, launch a worker,
// modify a task, or mint a Core Work identity or receipt.
export function createLocalAgentRead(source: LocalAgentSource): Read {
  function assertOwner(signal?: AbortSignal) {
    signal?.throwIfAborted()

    if (!source.owner || source.ownerNow() !== source.owner) {throw new Error('The local Operations owner changed.')}
  }

  async function readRoster(signal?: AbortSignal) {
    assertOwner(signal)
    const [profiles, board] = await Promise.all([source.fetchProfiles(), source.fetchBoard()])
    assertOwner(signal)
    const tasks = exactTasks(board)
    const eligible = profiles.filter(profile => !profile.is_default && profile.name !== 'default')

    if (eligible.some(profile => !ref.test(profile.name)) ||
        new Set(eligible.map(profile => profile.name)).size !== eligible.length) {
      throw new Error('Native Profile identity is unavailable.')
    }

    const scopes = await Promise.all(eligible.map(async profile => ({
      scope_ref: await profileRef(source, profile.name),
      kind: 'native_local_profile' as const,
      subagent_id: profile.name,
      work_ids: tasks.filter(task => task.assignee === profile.name).map(task => task.id),
    })))

    assertOwner(signal)

    if (new Set(scopes.map(scope => scope.scope_ref)).size !== scopes.length) {throw new Error('Ambiguous native Profile scope.')}

    return { scopes, board, tasks }
  }

  return async (target, signal) => {
    const selected = source.selected()
    const roster = await readRoster(signal)

    if (target === 'agents') {return { scopes: roster.scopes }}

    // Ordinary local Operations retains its existing Kanban + Cron owners.
    // Never reinterpret a native schedule or board as a Core Work record.
    if (typeof target !== 'object') {throw new Error('A native agent Task must be selected.')}
    const bulk = 'agentScopeRef' in target
    const requestedScope = bulk && target.purpose === 'sitrep' ? target.agentScopeRef : selected
    const scope = roster.scopes.find(item => item.scope_ref === requestedScope)

    if (bulk && (target.agentScopeRef !== requestedScope || !scope)) {return { kind: 'native-kanban-task-list.v1', items: [] }}

    if (!scope || (!bulk && !scope.work_ids.includes(target.workId))) {throw new Error('Task is outside the current native Profile.')}
    const ids = bulk ? scope.work_ids : [target.workId]
    const items = []

    for (const taskId of ids) {
    assertOwner(signal)
    const detail = await source.fetchTask(taskId)
    assertOwner(signal)

    if (source.selected() !== selected || detail.task.id !== taskId ||
        detail.task.assignee !== scope.subagent_id || !Array.isArray(detail.links.parents) ||
        !detail.links.parents.every(parent => ref.test(parent))) {
      throw new Error('Native task attribution changed.')
    }

    // Only presentation fields and actual directed native dependency links.
    const task: Pick<KanbanTask, 'id' | 'title' | 'status' | 'assignee' | 'started_at'> = detail.task
    items.push({
      kind: 'native-kanban-task.v1', board_revision: roster.board.latest_event_id,
      task: { id: task.id, title: task.title, status: task.status, assignee: task.assignee,
        started_at: task.started_at ?? null },
      parents: [...new Set(detail.links.parents)],
    })
    }

    const current = await source.fetchBoard()
    assertOwner(signal)
    const present = new Set(exactTasks(current).filter(task => task.assignee === scope.subagent_id).map(task => task.id))

    if (current.latest_event_id !== roster.board.latest_event_id || ids.some(id => !present.has(id)) ||
        source.selected() !== selected) {throw new Error('The board changed; select the current native task again.')}

    return bulk ? { kind: 'native-kanban-task-list.v1', items } : items[0]
  }
}

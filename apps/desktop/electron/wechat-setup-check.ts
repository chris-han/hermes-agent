import type { IpcMain, IpcMainInvokeEvent, IpcRenderer } from 'electron'

import type { WorkspaceScope } from './semantier-workspace-client'

const connector = 'wechat_article_generation'
const channel = 'hermes:workspace:check-wechat-setup'
const adapter = 'chris-han/semantier-skills/plugins/' + connector

const hex = (value: unknown, length: number) =>
  typeof value === 'string' && value.length === length && /^[0-9a-f]+$/.test(value)

interface Install {
  id: string
  revision: string
  tree: string
}

export function wechatInstall(inventory: { plugins?: Record<string, unknown>[] }): Install | null {
  const matches = inventory?.plugins?.filter(row => row.id === connector)
  const plugin = matches?.[0]

  if (
    matches?.length !== 1 ||
    !plugin ||
    plugin.sourceTier !== 'workspace' ||
    plugin.enabled !== true ||
    plugin.installedVersion !== '0.6.1' ||
    plugin.hubIdentifier !== adapter ||
    typeof plugin.contentHash !== 'string' ||
    !plugin.contentHash.startsWith('sha256:') ||
    !hex(plugin.contentHash.slice(7), 64) ||
    typeof plugin.hubUpdatedAt !== 'string' ||
    !/^[a-zA-Z0-9.:+_-]{1,128}$/.test(plugin.hubUpdatedAt)
  ) {
    return null
  }

  return { id: connector, revision: plugin.hubUpdatedAt, tree: plugin.contentHash.slice(7) }
}

export function matchesWechatSetup(
  reply: Record<string, unknown>,
  scope: WorkspaceScope,
  body: { project: string; revision: number; nonce: string },
  install: Install
): boolean {
  const expected = {
    ...body,
    actor: scope.userId,
    organization: scope.organizationId,
    workspace: scope.workspaceId,
    adapter,
    version: '0.6.1',
    tree: install.tree,
    generation: install.revision,
    platform: 'wechat-official',
    purpose: 'publishing.wechat_official.setup'
  }

  return (
    !!reply &&
    Object.keys(reply).length === Object.keys(expected).length + 3 &&
    Object.entries(expected).every(([key, value]) => value === reply[key]) &&
    hex(reply.package_ref, 40) &&
    hex(reply.entry, 64) &&
    hex(reply.continuity, 64)
  )
}

// This contract also reaches the renderer through the IPC type surface. Keep
// main's registry implementation and credential fields out of that graph.
type SetupConnection = Readonly<{
  id: string
  kind: 'cloud' | 'local' | 'remote' | 'ssh'
  transport?: 'semantier-workspace-http'
  url?: string
}>

type SetupRoute = Readonly<{
  connectionId: string | null
  profile: string | undefined
  registryScoped: boolean
}>

export interface WechatSetupContext {
  assertViewer: (event: IpcMainInvokeEvent) => void
  routes: { get(webContentsId: number): SetupRoute | null }
  registry: () => { connections: readonly SetupConnection[] }
}

type Workspace = (origin: string) => {
  client: {
    checkWechatSetup: (
      scope: WorkspaceScope,
      project: string,
      revision: number,
      current: () => boolean
    ) => Promise<boolean>
  }
}

function sourceUrl(owner: WechatSetupContext, id: string) {
  const rows = owner.registry().connections.filter(source => source.id === id)
  const row = rows[0]

  return rows.length === 1 &&
    row?.kind === 'cloud' &&
    row.transport === 'semantier-workspace-http' &&
    row.url?.startsWith('https://')
    ? row.url
    : null
}

type SetupArgs = [string, string, string, string, string, number]

function validArgs(args: unknown[]): args is SetupArgs {
  return (
    args.length === 6 &&
    args.slice(0, 4).every(id => typeof id === 'string' && id.length <= 256 && /^\S+$/.test(id)) &&
    typeof args[4] === 'string' &&
    /^p_[0-9a-f]{8}$/.test(args[4]) &&
    typeof args[5] === 'number' &&
    Number.isSafeInteger(args[5]) &&
    args[5] > 0
  )
}

// Sandboxed preload. Pass only the fixed primitive tuple, never a caller-supplied object.
export function wechatReadBridge(ipc: Pick<IpcRenderer, 'invoke'>) {
  return async (connection: string, scope: WorkspaceScope, project: string, revision: number) => {
    if (!scope || Object.keys(scope).length !== 3) {
      return false
    }

    const args = [connection, scope.userId, scope.organizationId, scope.workspaceId, project, revision]

    return validArgs(args) && (await ipc.invoke(channel, ...args)) === true
  }
}

/** One explicit, nonsecret diagnostic. Neither the origin nor the connector is chosen by IPC. */
export function registerWechatSetupCheck(ipc: Pick<IpcMain, 'handle'>, connect: Workspace, owner?: WechatSetupContext) {
  if (!owner) {
    return
  }

  ipc.handle(channel, async (event, ...args: unknown[]) => {
    try {
      if (!validArgs(args)) {
        return false
      }

      const [connection, actor, org, workspace, project, revision] = args
      owner.assertViewer(event)
      const sender = event.sender
      const route = owner.routes.get(sender.id)
      const url = sourceUrl(owner, connection)

      if (!route?.registryScoped || route.connectionId !== connection || route.profile !== 'default' || !url) {
        return false
      }

      const current = () => {
        owner.assertViewer(event)

        return (
          !sender.isDestroyed() &&
          sender.isFocused() &&
          owner.routes.get(sender.id) === route &&
          sourceUrl(owner, connection) === url
        )
      }

      if (!current()) {
        return false
      }

      const scope = { userId: actor, organizationId: org, workspaceId: workspace }
      const checked = await connect(url).client.checkWechatSetup(scope, project, revision, current)

      return checked === true && current()
    } catch {
      return false
    }
  })
}

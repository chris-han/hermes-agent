import { createHash, randomBytes } from 'node:crypto'

import { BrowserWindow, ipcMain, session } from 'electron'

import { isHostedProjectEndpoint } from '../../shared/src/hosted-project-transport'
import { agentSitrepAction, assertAgentSitrepHistory } from '../../shared/src/workspace-session'

import { launchCloudWorkerTurn } from './cloud-worker-turn'
import { SEMANTIER_UI } from './desktop-experience'
import type {ManagedDeviceEnrollment} from './managed-device-enrollment'
import { nativeHostedRequestHash, observeHostedTurn, requireSameHostedTurn } from './native-hosted-turn'
import { bindOriginalNativeWindow, type BindProtectedNativeOperation } from './native-protected-window'
import type {PersonalCapabilitySync,PersonalPin,PersonalSnapshot} from './personal-capability-sync'
import type { TenderWorkbenchOperationResult, TenderWorkbenchReadResult } from './semantier-tender-workbench-transport'
import type { WorkspaceAuthApi } from './semantier-workspace-auth'
import { registerWorkspaceAuthentication } from './semantier-workspace-auth-ipc'
import { isOperationsDemoCommand, type OperationsDemoRequest, type TutorProgress } from './semantier-workspace-client'
import { assertWorkspaceScope, createSemantierWorkspaceClient, desktopOperationsOwnerPath, type ManagedDeviceInventory, type ManagedDevicePermission, type PersistentFollowup, requireNativeCompletion, requireWorkspaceCompletion, type WingmanCapability, WORKSPACE_USER_STOP_ERROR, workspaceDesktopRead, type WorkspaceHistory, type WorkspaceIdentity, type WorkspaceMainContext, type WorkspaceNativeCancellation, type WorkspaceNativeSnapshot, type WorkspaceNativeSubmission, type WorkspaceScope, workspaceSidebarSessions, type WorkspaceWeixinApproval, type WorkspaceWeixinAssignment, type WorkspaceWeixinWork, type WorkspaceWingmanProfile } from './semantier-workspace-client'
import type { WorkspaceProject, WorkspaceProjectCommit, WorkspaceProjectContinuation, WorkspaceProjectHead, WorkspaceProjectMaterials, WorkspaceProjectPin } from './semantier-workspace-client'
import { SocialDraftEffectOwner, SocialPreviewOwner, type SocialPreviewRequest } from './social-preview-owner'
import { registerWechatSetupCheck, type WechatSetupContext } from './wechat-setup-check'

export { assertWorkspaceScope } from './semantier-workspace-client'
export type { WorkspaceScope } from './semantier-workspace-client'

export interface DesktopWorkspaceApi extends WorkspaceAuthApi {
  checkWechatSetup?: (connection: string, scope: WorkspaceScope, project: string, revision: number) => Promise<boolean>
  applicationInventory?: (origin: string, scope: WorkspaceScope) => Promise<unknown>
  applicationModule?: (origin: string, scope: WorkspaceScope, id: string, digest: string) => Promise<string>
  applicationProject?: (origin: string, scope: WorkspaceScope, id: string, revision: string, path: string,
    method: string, body?: Record<string, unknown>) => Promise<unknown>
  projectMaterials: (origin: string, scope: WorkspaceScope) => Promise<WorkspaceProjectMaterials>
  projects: (origin: string, scope: WorkspaceScope) => Promise<WorkspaceProject[]>
  createProject: (origin: string, scope: WorkspaceScope, graph: WorkspaceProjectPin, consent: true) => Promise<WorkspaceProject>
  tutorProgress: (origin: string, scope: WorkspaceScope, projectRef: string, planRef: string) => Promise<TutorProgress>
  continueProject: (origin: string, scope: WorkspaceScope, projectRef: string) => Promise<WorkspaceProjectContinuation>
  commitProject: (origin: string, scope: WorkspaceScope, projectRef: string, decision: WorkspaceProjectCommit) => Promise<WorkspaceProjectHead>
  replayProject: (origin: string, scope: WorkspaceScope, projectRef: string, head: WorkspaceProjectPin) => Promise<{ head: WorkspaceProjectHead }>
  personalPreview:(origin:string,scope:WorkspaceScope,skillId:string)=>ReturnType<PersonalCapabilitySync['preview']>
  personalSources:(origin:string,scope:WorkspaceScope)=>ReturnType<PersonalCapabilitySync['sources']>
  personalShare:(origin:string,scope:WorkspaceScope,selected:PersonalSnapshot,context:PersonalSnapshot['contexts'][number])=>ReturnType<PersonalCapabilitySync['share']>
  personalPrepare:(origin:string,scope:WorkspaceScope,receipt:PersonalPin)=>ReturnType<PersonalCapabilitySync['prepare']>
  personalAdmit:(origin:string,scope:WorkspaceScope,receipt:PersonalPin,candidate:PersonalPin)=>ReturnType<PersonalCapabilitySync['admit']>
  personalInstall:(origin:string,scope:WorkspaceScope,receipt:PersonalPin,candidate:PersonalPin,replaceExisting?:boolean)=>ReturnType<PersonalCapabilitySync['install']>

  managedDeviceEnroll:(origin:string,scope:WorkspaceScope,replacesDeviceId?:string)=>ReturnType<ManagedDeviceEnrollment['enroll']>
  managedDevices: (origin: string, scope: WorkspaceScope) => Promise<ManagedDeviceInventory>
  managedDeviceConsent: (origin: string, scope: WorkspaceScope, deviceId: string, permissions: ManagedDevicePermission[]) => Promise<unknown>
  managedDeviceRevoke: (origin: string, scope: WorkspaceScope, deviceId: string) => Promise<{ device_id: string; status: 'revoked' }>
  identity: (origin: string) => Promise<WorkspaceIdentity>
  maDueDiligence: (origin: string, scope: WorkspaceScope, command: Record<string, unknown>) => Promise<unknown>
  tenderReview: (origin: string, path: string, method?: string, body?: unknown) => Promise<unknown>
  cancelTenderWorkbenchOperation: (requestId:string) => Promise<void>
  tenderWorkbenchCreate: (origin:string,scope:WorkspaceScope,label:string,requestIdentity:string) => Promise<TenderWorkbenchReadResult>
  tenderWorkbenchOperation: (origin:string,scope:WorkspaceScope,path:string,method:string,requestId:string,session?:string,body?:Record<string,unknown>) => Promise<TenderWorkbenchOperationResult>
  logout: (origin: string) => Promise<void>
  saveAccount: (origin: string, scope: WorkspaceScope, displayName: string) => Promise<WorkspaceIdentity>
  openWorkspace: (origin: string, scope: WorkspaceScope) => Promise<string>
  onIdentityChanged: (callback: (origin: string) => void) => () => void
  wingmanCapability: (origin: string, scope: WorkspaceScope, enabled?: boolean) => Promise<WingmanCapability>
  persistentFollowups: (origin: string, scope: WorkspaceScope) => Promise<{ items: PersistentFollowup[] }>
  persistentReminder: (origin: string, scope: WorkspaceScope, workId: string) => Promise<string | null>
  ensureWingmanChat: (origin: string, scope: WorkspaceScope) => Promise<WorkspaceWingmanProfile>
  createWeixinWork: (origin: string, scope: WorkspaceScope, conversationId: string, turnId: string, title: string, text: string, assignment?: WorkspaceWeixinAssignment) => Promise<WorkspaceWeixinWork>
  weixinWork: (origin: string, scope: WorkspaceScope, conversationId: string, turnId: string) => Promise<WorkspaceWeixinWork>
  updateWeixinWork: (origin: string, scope: WorkspaceScope, conversationId: string, turnId: string, action: 'resume' | 'cancel') => Promise<WorkspaceWeixinWork>
  approveWeixin: (origin: string, scope: WorkspaceScope, conversationId: string, turnId: string,
    proposal: WorkspaceWeixinApproval) => Promise<void>
  weixinWorkQr: (origin: string, scope: WorkspaceScope, conversationId: string, turnId: string) => Promise<string | null>
  createSession: (origin: string, scope: WorkspaceScope, label: string, requestIdentity: string) => Promise<WorkspaceHistory>
  sessions: (origin: string, scope: WorkspaceScope) => Promise<{ sessions: Array<{ key: string; title?: string }> }>
  history: (origin: string, scope: WorkspaceScope, sessionId: string, afterId?: string) => Promise<WorkspaceHistory>
  nativeContext: (origin: string, scope: WorkspaceScope, sessionId: string) => Promise<WorkspaceMainContext | null>
  bindNativeContext: (origin: string, scope: WorkspaceScope, sessionId: string, originalSessionKey: string) => Promise<WorkspaceMainContext>
  sendNative: (origin: string, scope: WorkspaceScope, sessionId: string, message: string, requestId: string, bindingId: string) => Promise<WorkspaceNativeSnapshot>
  cancelNative: (origin: string, scope: WorkspaceScope, sessionId: string, admissionId: string) => Promise<WorkspaceNativeCancellation>
  nativeHistory: (origin: string, scope: WorkspaceScope, sessionId: string) => Promise<WorkspaceNativeSnapshot>
  interrupt: (origin: string, scope: WorkspaceScope, sessionId: string, requestId: string) => Promise<{ cancel_requested: boolean; request_id?: string }>
  send: (origin: string, scope: WorkspaceScope, sessionId: string, message: string, requestIdentity: string) => Promise<WorkspaceHistory>
  onSocialPreview: (callback: (request: SocialPreviewRequest) => void) => () => void
  respondSocialPreview: (id: string, answer: Record<string, unknown>) => Promise<boolean>
}

const watchedIdentityPartitions = new WeakMap<Electron.Session, AbortController>()

function notifyWorkspaceIdentityChanged(origin: string) {
  for (const window of BrowserWindow.getAllWindows()) {
    window.webContents.send('hermes:workspace:identity-changed', origin)
  }
}

/** Cookies stay in an origin-owned Chromium jar, never in renderer payloads. */
export function workspace(origin: string) {
  // Validate before creating a persisted jar; the HTTP client owns origin policy.
  createSemantierWorkspaceClient(origin, fetch)
  const canonicalOrigin = new URL(origin).origin
  const partition = 'persist:semantier-workspace-' + createHash('sha256').update(canonicalOrigin).digest('hex')
  const owned = session.fromPartition(partition)

  const canWatchIdentity = typeof owned.cookies?.on === 'function'

  if (canWatchIdentity && !watchedIdentityPartitions.has(owned)) {
    owned.cookies.on('changed', (_event, cookie) => {
      if (cookie.name !== 'vt_session') {return}

      watchedIdentityPartitions.get(owned)?.abort()
      watchedIdentityPartitions.set(owned, new AbortController())
      pendingReadContexts.delete(owned)

      notifyWorkspaceIdentityChanged(canonicalOrigin)
    })
    watchedIdentityPartitions.set(owned, new AbortController())
  }

  const identity = canWatchIdentity ? watchedIdentityPartitions.get(owned)?.signal : undefined

  return { owned, origin: canonicalOrigin, partition, identity, client: createSemantierWorkspaceClient(canonicalOrigin, owned.fetch.bind(owned), identity) }
}

/** These local Gateway surfaces have no Workspace HTTP adapter. */
export function isUnsupportedWorkspaceStartupRequest(method: string, pathname: string): boolean {
  return (method === 'POST' && pathname === '/api/sessions/owner-backfill') ||
    (method === 'GET' && (pathname === '/api/status' || pathname === '/api/cron/jobs' || pathname === '/api/profiles/active' ||
      /^\/api\/sessions\/[^/]+\/timeline$/.test(pathname)))
}

const startupReadPaths = new Set(['/api/profiles', '/api/sessions', '/api/profiles/sessions', '/api/profiles/sessions/sidebar'])
const pendingStartupReads = new WeakMap<object, Map<string, Promise<unknown>>>()

// The catalog, Main history and Bot binding compete for the same protected
// SessionDB reader. Start each signed operation when its partition is free.
const protectedReadTail = new WeakMap<object, Promise<void>>()

function scheduleProtectedRead<T>(partition: object, read: () => Promise<T>): Promise<T> {
  const prior = protectedReadTail.get(partition)
  const result = prior ? prior.then(read) : read()
  const tail = result.then(() => {}, () => {})
  protectedReadTail.set(partition, tail)
  void tail.then(() => {
    if (protectedReadTail.get(partition) === tail) {protectedReadTail.delete(partition)}
  })

  return result
}

const pendingReadContexts = new WeakMap<object, Promise<WorkspaceIdentity>>()

export function readPendingWorkspaceIdentity(target: ReturnType<typeof workspace>) {
  const { owned, client } = target
  let current = pendingReadContexts.get(owned)

  if (!current) {
    current = client.identity().finally(() => {
      if (pendingReadContexts.get(owned) === current) {pendingReadContexts.delete(owned)}
    })
    pendingReadContexts.set(owned, current)
  }

  return current
}

/** Never open a signed session for an unsupported Desktop mutation. */
export async function runScopedOperationsDemo(
  connection: { baseUrl: string; workspaceScope: WorkspaceScope; profile: string },
  request: OperationsDemoRequest
) {
  if (connection.profile !== 'default' || !/^http:\/\/127\.0\.0\.1:\d+\/?$/.test(connection.baseUrl) ||
      !isOperationsDemoCommand(request, connection.workspaceScope)) {
    throw new Error('This Semantier Workspace Desktop mutation is not implemented.')
  }

  return workspace(connection.baseUrl).client.runOperationsDemo(request, connection.workspaceScope, connection.profile)
}

export async function readScopedWorkspaceDesktop(
  origin: string, scope: WorkspaceScope, path: string, profile: string, resolvedScope?: WorkspaceScope
) {
  const url = new URL(path, 'https://desktop.invalid')
  const queryProfile = url.searchParams.get('profile')
  const sidebarProfile = url.searchParams.get('recents_profile')

  const mainSidebar = url.pathname === '/api/profiles/sessions/sidebar' && profile === 'default' &&
    (!queryProfile || queryProfile === 'default') && (!sidebarProfile || sidebarProfile === 'default')

  // Both entrypoints project the same server-owned Main inventory.
  if (mainSidebar) {
    const inventory = await readScopedWorkspaceDesktop(origin, scope, '/api/sessions', profile, resolvedScope) as { sessions: unknown[] }

    return workspaceSidebarSessions(inventory.sessions)
  }

  const target = workspace(origin)
  const { owned, client } = target

  if (resolvedScope) {
    // The registry dispatcher just obtained this scope from the same
    // origin-owned cookie jar. Only its internal call may supply it.
    if (scope?.userId !== resolvedScope.userId || scope?.workspaceId !== resolvedScope.workspaceId ||
        scope?.organizationId !== resolvedScope.organizationId) {
      throw new Error('The Semantier account or workspace changed. Reconnect before continuing.')
    }
  }

  const sessionDetail = /^\/api\/sessions\/[^/]+(?:\/messages)?$/.test(url.pathname)
  const operationsRead = desktopOperationsOwnerPath(url) !== null
  const protectedRead = startupReadPaths.has(url.pathname) || sessionDetail || operationsRead
  const checkBeforeRead = !resolvedScope || protectedRead || isHostedProjectEndpoint(path)

  const read = async (initialCheckFinished?: () => void) => {
    try {
      if (checkBeforeRead) {
        assertWorkspaceScope(await readPendingWorkspaceIdentity(target), scope)
      }
    } finally {
      initialCheckFinished?.()
    }

    const result = await workspaceDesktopRead(client, path, profile, scope)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  }

  if (!protectedRead) {return read()}

  if (sessionDetail || operationsRead) {return scheduleProtectedRead(owned, () => read())}

  let pending = pendingStartupReads.get(owned)

  if (!pending) {
    pending = new Map()
    pendingStartupReads.set(owned, pending)
  }

  const key = JSON.stringify([scope?.userId, scope?.organizationId, scope?.workspaceId, profile, path])
  const existing = pending.get(key)

  if (existing) {return existing}

  // Join only while the initial signed check is in flight. A later caller must
  // run its own check before starting a new server read.
  const operation = scheduleProtectedRead(owned, () => read(() => pending.delete(key)))
  pending.set(key, operation)

  return operation
}

interface CloudLocalRuntime {
  python: string
  home: string
  cwd: string
  workDir: string
  env: NodeJS.ProcessEnv
}

async function withProjectScope<T>(
  origin: string, scope: WorkspaceScope,
  run: (client: ReturnType<typeof createSemantierWorkspaceClient>) => Promise<T>
): Promise<T> {
  const { client } = workspace(origin)

  assertWorkspaceScope(await client.identity(), scope)
  const result = await run(client)

  assertWorkspaceScope(await client.identity(), scope)

  return result
}

function assertCloudTurnHistory(result: WorkspaceHistory, requestIdentity: string, message: string, cloudAnswer: string) {
  const requestHash = createHash('sha256').update(message).digest('hex')

  const matches = result.messages.flatMap((row, index) =>
    row.role === 'user' && row.metadata?.durable_request_id === requestIdentity ? [index] : [])

  const start = matches[0]

  if (matches.length !== 1 || result.messages[start].metadata?.durable_request_hash !== requestHash) {
    throw new Error('The local Cloud turn receipt is uncertain. Recover the original conversation.')
  }

  const tail = result.messages.slice(start + 1)
  const nextUser = tail.findIndex(row => row.role === 'user')
  const replies = nextUser < 0 ? tail : tail.slice(0, nextUser)

  if (!replies.some(row => row.role === 'assistant' && (row.text ?? row.content) === cloudAnswer)) {
    throw new Error('The local Cloud answer is not in the authoritative history.')
  }
}

/** Bind the originating window synchronously, before either worker or hosted admission. */
function captureProtectedTurn(
  event: Electron.IpcMainInvokeEvent, scope: WorkspaceScope, sessionId: string, message: string, requestIdentity: string,
  stream: { origin: string; local: boolean; controller: AbortController }, isCurrent: () => boolean,
  client: ReturnType<typeof workspace>['client'], identitySignal: AbortSignal | undefined, setup?: WechatSetupContext,
  bindProtectedNativeOperation?: BindProtectedNativeOperation,
) {
  if (!bindProtectedNativeOperation || !setup || !identitySignal) {return null}
  const originalRoute = setup.routes.get(event.sender.id)
  const ownedRoute = () => {
    const current = setup.routes.get(event.sender.id)
    if (!originalRoute?.registryScoped || originalRoute.profile !== 'default' ||
        !originalRoute.connectionId || current !== originalRoute) { return null }
    const rows = setup.registry().connections.filter(row => row.id === originalRoute.connectionId)
    const source = rows[0]
    return rows.length === 1 && source.kind === 'cloud' && source.transport === 'semantier-workspace-http' &&
      !!source.url && new URL(source.url).origin === stream.origin ? originalRoute : null
  }
  const foreground = bindOriginalNativeWindow(event, AbortSignal.any([stream.controller.signal, identitySignal]),
    () => setup.assertViewer(event), ownedRoute, isCurrent)
  if (!foreground) {return null}

  return {
    dispose: () => foreground.dispose(),
    async local(canonicalSessionId: string, retireUnstarted: () => Promise<void>) {
      if (identitySignal.aborted) {return}
      const nativeTurn = Object.freeze({ origin: stream.origin, scope: Object.freeze({ ...scope }),
        canonicalSessionId, renderedSessionId: sessionId,
        senderId: event.sender.id, streamId: requestIdentity })
      try {
        await bindProtectedNativeOperation(nativeTurn, AbortSignal.any([stream.controller.signal, identitySignal]), foreground)
      } catch (error) {
        foreground.dispose()
        await retireUnstarted()
        throw error
      }
    },
    async hosted() {
      if (stream.local) {return}
      const signal = AbortSignal.any([stream.controller.signal, identitySignal])
      const current = () => isCurrent() && !event.sender.isDestroyed()
      // Existing normal chat must stay usable if a native source cannot be
      // established. No protected operation is admitted from that absence.
      const receipt = await Promise.resolve().then(() => observeHostedTurn(client, scope, sessionId,
        requestIdentity, nativeHostedRequestHash(message), signal, current)).catch(() => null)
      if (receipt && !signal.aborted) {
        const turn = Object.freeze({ origin: stream.origin, scope: Object.freeze({ ...scope }),
          canonicalSessionId: receipt.canonicalSessionId, renderedSessionId: receipt.renderedSessionId,
          senderId: event.sender.id, streamId: receipt.requestId, hostedReceipt: receipt })
        const refresh = async () => {
          const observed = await observeHostedTurn(client, scope, sessionId, requestIdentity, receipt.requestHash, signal, current)
          requireSameHostedTurn(observed, receipt)
          return observed
        }
        await bindProtectedNativeOperation(turn, signal, foreground, refresh)
      }
    },
  }
}

export function registerSemantierWorkspaceIpc(onAccountChanged?: (origin: string, authenticated: boolean) => void, beforeAccountChange?: (origin:string)=>Promise<void>, enrollment?:ManagedDeviceEnrollment, personal?:PersonalCapabilitySync,
                                                resolveCloudLocalRuntime?: (origin: string, scope: WorkspaceScope) => Promise<CloudLocalRuntime>,
                                                setup?: WechatSetupContext,
                                                bindProtectedNativeOperation?: BindProtectedNativeOperation): void {

  const personalOwner=()=>{if(!personal){throw new Error('Personal sync is unavailable')}

return personal}

  ipcMain.handle('hermes:workspace:personal-preview',(_event,origin:string,scope:WorkspaceScope,skillId:string)=>personalOwner().preview(origin,scope,skillId))
  ipcMain.handle('hermes:workspace:personal-sources',(_event,origin:string,scope:WorkspaceScope)=>personalOwner().sources(origin,scope))
  ipcMain.handle('hermes:workspace:personal-share',(_event,origin:string,scope:WorkspaceScope,selected:PersonalSnapshot,context:PersonalSnapshot['contexts'][number])=>personalOwner().share(origin,scope,selected,context))
  ipcMain.handle('hermes:workspace:personal-prepare',(_event,origin:string,scope:WorkspaceScope,receipt:PersonalPin)=>personalOwner().prepare(origin,scope,receipt))
  ipcMain.handle('hermes:workspace:personal-admit',(_event,origin:string,scope:WorkspaceScope,receipt:PersonalPin,candidate:PersonalPin)=>personalOwner().admit(origin,scope,receipt,candidate))
  ipcMain.handle('hermes:workspace:personal-install',(_event,origin:string,scope:WorkspaceScope,receipt:PersonalPin,candidate:PersonalPin,replaceExisting?:boolean)=>personalOwner().install(origin,scope,receipt,candidate,replaceExisting))

  // Ephemeral ownership of this renderer's pending HTTP stream, never task state.
  const streams = new Map<string, {
    controller: AbortController; requestId: string; origin: string
    local: boolean; ownsWorkerAdmission: boolean; done: Promise<void>
  }>()

  const socialOwner = new SocialPreviewOwner()

  ipcMain.handle('hermes:workspace:social-preview-response', (event, id: string, answer: unknown) => {
    return typeof id === 'string' && socialOwner.answer(event.sender.id, id, answer)
  })

  async function changeAccount(origin: string) {
    const active = [...streams.values()].filter(stream => stream.origin === origin && stream.local)

    for (const stream of active) {stream.controller.abort()}
    await Promise.all(active.filter(stream => stream.ownsWorkerAdmission).map(stream => stream.done))
    await beforeAccountChange?.(origin)
  }

  const nativeStreams = new Map<string, { controller: AbortController; requestId: string; admission?: Promise<WorkspaceNativeSubmission> }>()

  const streamKey = (senderId: number, origin: string, scope: WorkspaceScope, sessionId: string) =>
    JSON.stringify([senderId, new URL(origin).origin, scope.userId, scope.workspaceId, scope.organizationId, sessionId])

  ipcMain.handle('hermes:workspace:interrupt', async (event, origin: string, scope: WorkspaceScope, sessionId: string, requestId: string) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const key = streamKey(event.sender.id, origin, scope, sessionId)
    const native = nativeStreams.get(key)

    if (native && native.requestId === requestId) {
      native.controller.abort()

      if (!native.admission) {return { cancel_requested: true, request_id: native.requestId }}
      // Await the original admission, never abort/replay an uncertain admission POST.
      const admitted = await native.admission
      const result = await client.cancelNative(sessionId, admitted.receipt.admission_id)
      assertWorkspaceScope(await client.identity(), scope)

      return { ...result, request_id: native.requestId }
    }

    const stream = streams.get(key)

    if (!stream || stream.requestId !== requestId) {return { cancel_requested: false }}
    stream.controller.abort()

    return { cancel_requested: true, request_id: stream.requestId }
  })
  ipcMain.handle('hermes:workspace:managed-device-enroll',async (_event,origin:string,scope:WorkspaceScope,replacesDeviceId?:string)=>{
    const {client}=workspace(origin)
    assertWorkspaceScope(await client.identity(),scope)

    if(!enrollment){throw new Error('Native managed enrollment is unavailable')}

    try{return await enrollment.enroll(origin,scope,replacesDeviceId)}catch(error){
      const e=error as {managedDeviceCode?:string;nativeDeviceCode?:string}
      const code=e.managedDeviceCode||e.nativeDeviceCode

      if(code&&['DEVICE_SEAT_LIMIT','TECHNICAL_DEVICE_LIMIT','NATIVE_DEVICE_KEY_UNAVAILABLE','device_revoked'].includes(code)){throw new Error(code)}
      throw error
    }
  })

  registerWechatSetupCheck(ipcMain, workspace, SEMANTIER_UI ? setup : undefined)

  ipcMain.handle('hermes:workspace:application-inventory', (_event, origin: string, scope: WorkspaceScope) =>
    withProjectScope(origin, scope, client => client.applicationInventory(scope)))
  ipcMain.handle('hermes:workspace:application-module', (_event, origin: string, scope: WorkspaceScope, id: string, digest: string) =>
    withProjectScope(origin, scope, client => client.applicationModule(scope, id, digest)))
  ipcMain.handle('hermes:workspace:application-project', (_event, origin: string, scope: WorkspaceScope,
    id: string, revision: string, path: string, method: string, body?: Record<string, unknown>) =>
    withProjectScope(origin, scope, client => client.applicationProject(scope, id, revision, path, method, body)))
  ipcMain.handle('hermes:workspace:project-materials', (_event, origin: string, scope: WorkspaceScope) =>
    withProjectScope(origin, scope, client => client.projectMaterials()))
  ipcMain.handle('hermes:workspace:projects', (_event, origin: string, scope: WorkspaceScope) =>
    withProjectScope(origin, scope, client => client.projects()))
  ipcMain.handle('hermes:workspace:create-project', (_event, origin: string, scope: WorkspaceScope, graph: WorkspaceProjectPin, consent: true) =>
    withProjectScope(origin, scope, client => client.createProject(graph, consent)))
  ipcMain.handle('hermes:workspace:tutor-progress', (_event, origin: string, scope: WorkspaceScope, ref: string, plan: string) =>
    withProjectScope(origin, scope, client => client.tutorProgress(ref, plan)))
  ipcMain.handle('hermes:workspace:continue-project', (_event, origin: string, scope: WorkspaceScope, ref: string) =>
    withProjectScope(origin, scope, client => client.continueProject(ref)))
  ipcMain.handle('hermes:workspace:commit-project', (_event, origin: string, scope: WorkspaceScope, ref: string, decision: WorkspaceProjectCommit) =>
    withProjectScope(origin, scope, client => client.commitProject(ref, decision)))
  ipcMain.handle('hermes:workspace:replay-project', (_event, origin: string, scope: WorkspaceScope, ref: string, head: WorkspaceProjectPin) =>
    withProjectScope(origin, scope, client => client.replayProject(ref, head)))

  ipcMain.handle('hermes:workspace:managed-devices', async (_event, origin: string, scope: WorkspaceScope) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.managedDevices()
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:managed-device-consent', async (_event, origin: string, scope: WorkspaceScope, deviceId: string, permissions: ManagedDevicePermission[]) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.managedDeviceConsent(deviceId, permissions)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:managed-device-revoke', async (_event, origin: string, scope: WorkspaceScope, deviceId: string) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.managedDeviceRevoke(deviceId)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:identity', (_event, origin: string) => readPendingWorkspaceIdentity(workspace(origin)))
  registerWorkspaceAuthentication(workspace, changeAccount, onAccountChanged)
  ipcMain.handle('hermes:workspace:save-account', async (_event, origin: string, scope: WorkspaceScope, displayName: string) => {
    const target = workspace(origin)
    assertWorkspaceScope(await target.client.identity(), scope)
    await target.client.saveAccount(scope, displayName)
    const identity = await target.client.identity()
    assertWorkspaceScope(identity, scope)

    pendingReadContexts.delete(target.owned)
    notifyWorkspaceIdentityChanged(target.origin)

    return identity
  })
  ipcMain.handle('hermes:workspace:open-owned-workspace', async (_event, origin: string, scope: WorkspaceScope) => {
    const target = workspace(origin)
    assertWorkspaceScope(await target.client.identity(), scope)

    return target.partition
  })
  ipcMain.handle('hermes:workspace:wingman-capability', async (_event, origin: string, scope: WorkspaceScope, enabled?: boolean) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.wingmanCapability(scope, enabled)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:persistent-followups', async (_event, origin: string, scope: WorkspaceScope) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.persistentFollowups(scope)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:persistent-reminder', async (_event, origin: string, scope: WorkspaceScope, workId: string) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const { items } = await client.persistentFollowups(scope)
    const work = items.find(item => item.id === workId && item.receipt)

    if (!work) { return null }
    const content = await client.persistentReminder(work)
    assertWorkspaceScope(await client.identity(), scope)

    return content
  })
  ipcMain.handle('hermes:workspace:ensure-wingman-chat', async (_event, origin: string, scope: WorkspaceScope) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.ensureWingmanChat()
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:create-weixin-work', async (_event, origin: string, scope: WorkspaceScope,
    conversationId: string, turnId: string, title: string, text: string, assignment?: WorkspaceWeixinAssignment) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.createWeixinWork(scope, conversationId, turnId, title, text, assignment)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:weixin-work', async (_event, origin: string, scope: WorkspaceScope,
    conversationId: string, turnId: string) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.weixinWork(scope, conversationId, turnId)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:update-weixin-work', async (_event, origin: string, scope: WorkspaceScope,
    conversationId: string, turnId: string, action: 'resume' | 'cancel') => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.updateWeixinWork(scope, conversationId, turnId, action)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:approve-weixin', async (_event, origin: string, scope: WorkspaceScope,
    conversationId: string, turnId: string, proposal: WorkspaceWeixinApproval) => {
    const {client} = workspace(origin)

    assertWorkspaceScope(await client.identity(), scope)
    await client.approveWeixin(scope, conversationId, turnId, proposal)
    assertWorkspaceScope(await client.identity(), scope)
  })
  ipcMain.handle('hermes:workspace:weixin-work-qr', async (_event, origin: string, scope: WorkspaceScope,
    conversationId: string, turnId: string) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.weixinWorkQr(scope, conversationId, turnId)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:create-session', async (_event, origin: string, scope: WorkspaceScope, label: string, requestIdentity: string) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const created = await client.createSession(label, requestIdentity)
    const history = await client.history(created.sessionKey)
    assertWorkspaceScope(await client.identity(), scope)

    return history
  })
  ipcMain.handle('hermes:workspace:sessions', async (_event, origin: string, scope: WorkspaceScope) => {
    // Join the already owned, signed startup inventory path rather than making
    // a second independent context → sessions → context burst during Main open.
    return readScopedWorkspaceDesktop(origin, scope, '/api/sessions', 'default')
  })
  ipcMain.handle('hermes:workspace:history', async (_event, origin: string, scope: WorkspaceScope, sessionId: string, afterId?: string) => {
    const target = workspace(origin)
    const { client } = target

    return scheduleProtectedRead(target.owned, async () => {
      assertWorkspaceScope(await readPendingWorkspaceIdentity(target), scope)
      const result = await client.history(sessionId, ...(afterId === undefined ? [] : [afterId]))
      assertWorkspaceScope(await client.identity(), scope)

      return result
    })
  })
  ipcMain.handle('hermes:workspace:native-context', async (_event, origin: string, scope: WorkspaceScope, sessionId: string) => {
    const target = workspace(origin)
    const { client } = target

    return scheduleProtectedRead(target.owned, async () => {
      assertWorkspaceScope(await readPendingWorkspaceIdentity(target), scope)
      const result = await client.nativeContext(sessionId)
      assertWorkspaceScope(await client.identity(), scope)

      return result
    })
  })
  ipcMain.handle('hermes:workspace:bind-native-context', async (_event, origin: string, scope: WorkspaceScope, sessionId: string, originalSessionKey: string) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.bindNativeContext(sessionId, originalSessionKey)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:send-native', async (event, origin: string, scope: WorkspaceScope, sessionId: string, message: string, requestId: string, bindingId: string) => {
    const { client } = workspace(origin)
    const key = streamKey(event.sender.id, origin, scope, sessionId)

    if (nativeStreams.has(key)) {throw new Error('A Native admission is already pending in this renderer.')}
    const native: { controller: AbortController; requestId: string; admission?: Promise<WorkspaceNativeSubmission> } = { controller: new AbortController(), requestId }
    nativeStreams.set(key, native)

    try {
      assertWorkspaceScope(await client.identity(), scope)
      native.controller.signal.throwIfAborted()
      native.admission = client.sendNative(sessionId, message, requestId, bindingId)
      const admitted = await native.admission
      const result = await requireNativeCompletion(client, sessionId, admitted.receipt.admission_id, native.controller.signal)
      assertWorkspaceScope(await client.identity(), scope)

      return result
    } finally {
      if (nativeStreams.get(key) === native) {nativeStreams.delete(key)}
    }
  })
  ipcMain.handle('hermes:workspace:cancel-native', async (event, origin: string, scope: WorkspaceScope, sessionId: string, admissionId: string) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const pending = nativeStreams.get(streamKey(event.sender.id, origin, scope, sessionId))

    if (pending?.admission && (await pending.admission).receipt.admission_id === admissionId) {pending.controller.abort()}
    const result = await client.cancelNative(sessionId, admissionId)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:native-history', async (_event, origin: string, scope: WorkspaceScope, sessionId: string) => {
    const { client } = workspace(origin)
    assertWorkspaceScope(await client.identity(), scope)
    const result = await client.nativeHistory(sessionId)
    assertWorkspaceScope(await client.identity(), scope)

    return result
  })
  ipcMain.handle('hermes:workspace:send', async (event, origin: string, scope: WorkspaceScope, sessionId: string, message: string, requestIdentity: string) => {
    const { client, identity: identitySignal } = workspace(origin)
    const key = streamKey(event.sender.id, origin, scope, sessionId)
    const sitrepAction = agentSitrepAction(message)
    const ordinaryTurn = !sitrepAction && !/^\/followup(?:\s|$)/.test(message)

    if (streams.has(key)) {throw new Error('A Main stream is already pending in this renderer.')}
    let settled!: () => void
    const done = new Promise<void>(resolve => {settled = resolve})

    const stream = { controller: new AbortController(), requestId: requestIdentity, origin: new URL(origin).origin,
      local: Boolean(resolveCloudLocalRuntime && ordinaryTurn), ownsWorkerAdmission: false, done }

    let admissionUnconfirmed = false

    streams.set(key, stream)
    const native = ordinaryTurn ? captureProtectedTurn(event, scope, sessionId, message, requestIdentity,
      stream, () => streams.get(key) === stream, client, identitySignal, setup, bindProtectedNativeOperation) : null

    try {
      assertWorkspaceScope(await client.identity(), scope)
      stream.controller.signal.throwIfAborted()

      const localCloudTurn = resolveCloudLocalRuntime && !sitrepAction && !/^\/followup(?:\s|$)/.test(message)
      let cloudAnswer: string | undefined

      if (localCloudTurn) {
        const executionRef = createHash('sha256')
          .update(JSON.stringify([scope.userId, scope.workspaceId, scope.organizationId, sessionId, requestIdentity]))
          .digest('hex').slice(0, 32)

        const previous = await client.cloudWorkerCompletion(sessionId, scope, executionRef)

        if (previous) {
          const requestHash = createHash('sha256').update(message).digest('hex')

          if (previous.request_id !== requestIdentity || previous.request_hash !== requestHash) {
            throw new Error('The Cloud turn request does not match the committed receipt.')
          }

          const history = await client.history(sessionId)
          assertWorkspaceScope(await client.identity(), scope)
          const user = history.messages.find(row => row.messageId === previous.user_message_id)
          const reply = history.messages.find(row => row.messageId === previous.assistant_message_id)
          const answer = reply?.text ?? reply?.content

          if (user?.role !== 'user' || user.metadata?.durable_request_id !== requestIdentity ||
              user.metadata?.durable_request_hash !== requestHash || reply?.role !== 'assistant' ||
              typeof answer !== 'string' || createHash('sha256').update(answer).digest('hex') !== previous.answer_hash) {
            throw new Error('The committed Cloud turn is unavailable in the current history.')
          }

          return history
        }

        const runtime = await resolveCloudLocalRuntime(origin, scope)

        stream.controller.signal.throwIfAborted()
        stream.ownsWorkerAdmission = true
        admissionUnconfirmed = true

        const worker = await client.openCloudWorker(sessionId, scope, executionRef,
          randomBytes(32).toString('base64url'), runtime.workDir, requestIdentity)

        const retireUnstarted = async () => {
          admissionUnconfirmed = true
          await worker.retireUnstarted()
          admissionUnconfirmed = false
        }

        if (stream.controller.signal.aborted) {
          await retireUnstarted()
          stream.controller.signal.throwIfAborted()
        }

        admissionUnconfirmed = false

        const socialEffect = new SocialDraftEffectOwner(worker.sessionId, sessionId, worker.socialDraftQualification)
        if (native) {await native.local(worker.sessionId, retireUnstarted)}
        const completed = await launchCloudWorkerTurn({
          python: runtime.python, cwd: runtime.cwd, env: runtime.env,
          signal: stream.controller.signal, worker: { ...worker, retireUnstarted },
          turn: {
            version: 1, home: runtime.home, api_key: null, text: message, route: 'cloud:' + executionRef,
            user_id: scope.userId, chat_id: worker.sessionId, turn_author: null,
            safe_mode: false, ignore_user_config: false
          },
          onSocialPreview: async frame => {
            assertWorkspaceScope(await client.identity(), scope)
            stream.controller.signal.throwIfAborted()

            if (streams.get(key) !== stream || event.sender.isDestroyed()) {
              throw new Error('Managed Social owner unavailable.')
            }

            const owned = socialEffect.preparePreview(frame)
            const request: SocialPreviewRequest = {
              id: String(frame.id), origin: stream.origin, scope: { ...scope },
              sessionId, requestIdentity, method: owned.method, params: owned.params
            }
            const answer = await socialOwner.ask(event.sender.id, request, stream.controller.signal,
              current => event.sender.send('hermes:workspace:social-preview', current),
              owned.method === 'approval' ? 180_000 : 20_000).catch(error => {
              // Reuse the existing renderer request.cancel handling, including
              // stopping pending native input and removing a parked approval.
              if (!event.sender.isDestroyed()) {
                event.sender.send('hermes:workspace:social-preview',
                  { ...request, method: 'request.cancel', params: { id: request.id, reason: 'interrupted' } })
              }
              throw error
            })

            assertWorkspaceScope(await client.identity(), scope)
            stream.controller.signal.throwIfAborted()

            socialEffect.observePreview(frame, answer)

            return answer
          },
          onSocialReceipt: async (frame, relay) => {
            assertWorkspaceScope(await client.identity(), scope)
            stream.controller.signal.throwIfAborted()

            if (streams.get(key) !== stream || event.sender.isDestroyed()) {
              throw new Error('Managed Social owner unavailable.')
            }

            const receipt = await socialEffect.receipt(frame, relay)
            stream.controller.signal.throwIfAborted()

            return receipt
          },
          onEvent: async frame => {
            if (frame.type === 'approval' || frame.type === 'clarify') {
              throw new Error('Cloud local turn requires an interactive response.')
            }
          }
        })

        if (completed.failed || completed.interrupted || completed.error ||
            typeof completed.final_response !== 'string' || !completed.final_response.trim()) {
          throw new Error('The local Cloud turn did not complete. Recover the original conversation.')
        }

        cloudAnswer = completed.final_response
      } else if (sitrepAction) {
        await client.explicitSitrep(sessionId, message, requestIdentity, scope, stream.controller.signal)
      } else if (/^\/followup(?:\s|$)/.test(message)) {
        await client.explicitWork(sessionId, message, requestIdentity, scope, stream.controller.signal)
      } else {
        const response = await client.send(sessionId, message, requestIdentity, stream.controller.signal)
        // Closing this finite SSE does not authorize replay or cancel durable responsibilities.
        await requireWorkspaceCompletion(response)
      }

      assertWorkspaceScope(await client.identity(), scope)
      const result = await client.history(sessionId)
      assertWorkspaceScope(await client.identity(), scope)
      if (sitrepAction) {assertAgentSitrepHistory(result, requestIdentity)}

      // Normal packaged Hosted turns use the real signed Workspace history,
      // not the development-only local worker or its private claim. This
      // supplies an observed source anchor to the optional trusted startup
      // native owner. It does not authorize an operation on its own.
      if (native) {await native.hosted()}

      if (cloudAnswer !== undefined) {
        assertCloudTurnHistory(result, requestIdentity, message, cloudAnswer)
      }

      return result
    } catch (error) {
      if (stream.controller.signal.aborted && !admissionUnconfirmed) {
        throw new Error(`${WORKSPACE_USER_STOP_ERROR}:${requestIdentity}`)
      }

      throw error
    } finally {
      native?.dispose()
      settled()

      if (streams.get(key) === stream) {streams.delete(key)}
    }
  })
}

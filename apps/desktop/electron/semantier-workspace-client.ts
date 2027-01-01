import { agentSitrepAction, hasWorkspaceNextPrompt, NEXT_PROMPT_TASK, requireAgentSitrepCompletion } from '../../shared/src/workspace-session'

import { readAccountJson, workspaceAuthRequests } from './semantier-workspace-auth'
import { matchesWechatSetup, wechatInstall } from './wechat-setup-check'

export const WORKSPACE_USER_STOP_ERROR = 'semantier.workspace.user_stop.v1'

/** Semantier's existing Workspace HTTP resources, using an owned Electron session. */
export interface WorkspaceIdentity {
  authenticated: boolean
  password_login_enabled?: boolean
  protected_weixin_account_linking?: boolean
  protected_weixin_pc_qr?: boolean
  account_provisioning?: { inference_ready?: boolean; reason?: string | null }
  organization_id?: null | string
  currentWorkspaceId?: null | string
  membership_status?: null | string
  dataset_type?: null | string
  user?: null | { user_id: string; workspace_id: string; organization_id?: string | null; membership_status?: string | null; name?: string; avatar_url?: null | string; password_login_name?: string | null; weixin_linked?: boolean; weixin_pc_linked?: boolean; weixin_pc_connection?: string }
  workspace?: null | { id: string; slug?: string }
}

export interface WorkspaceScope {
  userId: string
  workspaceId: string
  organizationId: string
}

export function assertWorkspaceScope(identity: WorkspaceIdentity, expected: WorkspaceScope): void {
  if (!identity.authenticated || !expected?.userId || !expected.workspaceId || !expected.organizationId ||
    identity.user?.user_id !== expected.userId || identity.workspace?.id !== expected.workspaceId ||
    identity.organization_id !== expected.organizationId) {
    throw new Error('The Semantier account or workspace changed. Reconnect before continuing.')
  }
}

export interface WingmanCapability {
  desired: { enabled: boolean; revision: number }
  execution: 'disabled' | 'ready' | 'unavailable'
}

export interface WorkspaceWeixinAssignment {
  sessionId: string
  bindingId: string
}

type WorkspaceWeixinTarget = { round: number; peer_name: string }
export type WorkspaceWeixinApproval = WorkspaceWeixinTarget & (
  { kind: 'text'; text: string } | { kind: 'file'; path: string; sha256: string; owner_copy?: boolean }
)
type WeixinCounterproposalReview = { original_text: string; peer_text: string }
export type WorkspaceWeixinDraft = WorkspaceWeixinApproval & {
  approved: boolean
  expired?: boolean
  counterproposal_review?: WeixinCounterproposalReview
}
type RawWeixinTextDraft = WorkspaceWeixinTarget & {
  text: string; approved: boolean; expired?: boolean; counterproposal_review?: WeixinCounterproposalReview
}
type RawWeixinFileDraft = WorkspaceWeixinTarget & { path: string; sha256: string; approved: boolean }

function validWeixinTarget(draft: WorkspaceWeixinTarget): boolean {
  return Number.isInteger(draft?.round) && draft.round >= 1 && draft.round <= 32 &&
    typeof draft.peer_name === 'string' && !!draft.peer_name.trim() && draft.peer_name.length <= 200
}

function validWeixinPath(path: string, sha256: string): boolean {
  return typeof path === 'string' && path.length > 0 && path.length <= 512 &&
    !/[\\:]/.test(path) && !path.includes('\0') && path.split('/').every(part => part && part !== '.' && part !== '..') &&
    typeof sha256 === 'string' && /^[a-f0-9]{64}$/.test(sha256)
}

export interface WorkspaceWeixinWork {
  conversationId: string
  turnId: string
  workId: string
  state: string
  awaitingScan: boolean
  meetingAgreementReady?: boolean
  meeting?: { id: string; start: string; end: string; timezone: string; location: string }
  drafts?: WorkspaceWeixinDraft[]
  resultText?: string
}

function weixinWorkPath(conversationId: string, turnId?: string): string {
  if (!/^[A-Za-z0-9_-]{1,128}$/.test(conversationId) ||
      (turnId !== undefined && !/^[A-Za-z0-9_-]{1,128}$/.test(turnId))) {
    throw new Error('Invalid WeChat task reference.')
  }

  return '/api/conversations/' + conversationId + (turnId === undefined ? '' : '/turns/' + turnId)
}

function readWeixinWork(value: {
  id?: string
  turns?: Array<{ id?: string; work_id?: string; connector?: string; state?: string; weixin_login?: string; weixin_agreement_ready?: boolean; weixin_text_drafts?: RawWeixinTextDraft[]; weixin_file_drafts?: RawWeixinFileDraft[] }>
  messages?: Array<{ turn_id?: string; role?: string; content?: string }>
  weixin_meeting?: { meeting_id?: string; status?: string; selected_slot?: {
    start_time?: string; end_time?: string; timezone?: string; location?: string
  } }
}, conversationId: string, turnId: string): WorkspaceWeixinWork {
  const turn = value?.id === conversationId && Array.isArray(value.turns)
    ? value.turns.find(item => item?.id === turnId) : undefined

  if (turn?.connector !== 'weixin_pc' || !turn.work_id || !turn.state) {
    throw new Error('The retained WeChat task is unavailable.')
  }

  const drafts: WorkspaceWeixinDraft[] = []

  for (const draft of Array.isArray(turn.weixin_text_drafts) ? turn.weixin_text_drafts : []) {
    if (validWeixinTarget(draft) && typeof draft.text === 'string' && typeof draft.approved === 'boolean') {
      const {round, peer_name, text, approved, counterproposal_review: review} = draft

      const authorizedReview = review && typeof review.original_text === 'string' && typeof review.peer_text === 'string'
        && review.original_text.length <= 4096 && review.peer_text.length <= 4096 ? review : null

      drafts.push({round, peer_name, text, approved, kind: 'text',
        ...(draft.expired === true ? {expired: true} : {}),
        ...(authorizedReview ? {counterproposal_review: authorizedReview} : {})})
    }
  }

  for (const draft of Array.isArray(turn.weixin_file_drafts) ? turn.weixin_file_drafts : []) {
    if (validWeixinTarget(draft) && validWeixinPath(draft.path, draft.sha256) && typeof draft.approved === 'boolean') {
      drafts.push({...draft, kind: 'file'})
    }
  }

  const result = turn.state === 'completed' && Array.isArray(value.messages)
    ? value.messages.find(message => message?.turn_id === turnId && message.role === 'assistant') : null

  const commitment = value.weixin_meeting
  const selected = commitment?.selected_slot

  const meeting = commitment?.status === 'consented' && typeof commitment.meeting_id === 'string'
    && typeof selected?.start_time === 'string' && typeof selected.end_time === 'string'
    && typeof selected.timezone === 'string' && typeof selected.location === 'string'
    ? {id: commitment.meeting_id, start: selected.start_time, end: selected.end_time,
      timezone: selected.timezone, location: selected.location} : null

  return {conversationId, turnId, workId: turn.work_id, state: turn.state,
    ...(turn.weixin_agreement_ready === true ? {meetingAgreementReady: true} : {}),
    ...(meeting ? {meeting} : {}),
    awaitingScan: turn.weixin_login === 'pending', ...(drafts.length ? {drafts} : {}),
    ...(typeof result?.content === 'string' ? {resultText: result.content} : {})}
}

export interface PersistentFollowup {
  id: string
  title: string
  scheduled_at: string
  phase: string
  receipt: string | null
  conversation: string
}

/** Public registration data only. Private device keys remain native-process owned. */
export type ManagedDevicePermission = 'skills:sync' | 'knowledge:sync' | 'plugin:execute'
export interface ManagedDeviceChallengeCommand {
  public_key: string
  intent: 'register' | 'reconnect' | 'replace'
  replaces_device_id?: string | null
}
export interface ManagedDeviceEnrollmentProof {
  challenge_id: string
  signature: string
  attestation?: Record<string, unknown>
}
export interface ManagedDeviceSeatSummary {
  included_windows_seats: number
  purchased_windows_seats: number
  development_windows_seats: number
  licensed_windows_seats: number
  active_windows_devices: number
  new_enrollment_limit: number
  retained_above_capacity: number
  capacity_revision: string
}
export interface ManagedDeviceInventory {
  enrollment_policy?: 'hardware_attested' | 'development_key_proof' | 'development_account_first'
  enrollment_available?: boolean
  seat_summary?: ManagedDeviceSeatSummary
  devices_has_more?: boolean
  included_windows_seats: number
  devices: ManagedDeviceRow[]
  additional_seat_checkout: string
}
export interface ManagedDeviceReceipt {
  device_id: string
  status: 'active'
  assurance: string
  hardware_attestation?: string
  hardware_verified?: boolean
  capacity_revision: string
}
export interface ManagedDeviceRow {
  hardware_attestation?: string
  hardware_verified?: boolean
  device_id: string
  status: 'active' | 'revoked'
  assurance: string
  created_at: string
  last_seen_at: string
  revoked_at: string | null
}

export interface WorkspaceMessage {
  messageId: string
  role: string
  linkedAttemptId?: string
  toolCallId?: string
  text?: string
  content?: unknown
  metadata?: Record<string, unknown>
}

export interface WorkspaceWingmanProfile {
  bot_id: string
  native_profile_id: string
  profile: { name: string; path: string; canonical_session?: { id: string; resolved_id?: string } | null; [key: string]: unknown }
  bot_mode_protocol?: boolean
}

export interface WorkspaceMainContext {
  user_id: string
  workspace_id: string
  organization_id: string
  native_profile_id: string
  binding_id: string
  original_conversation: { session_key: string; session_id: string }
}

export interface WorkspaceNativeReceipt {
  admission_id: string
  status: 'queued' | 'started' | 'unknown' | 'terminal'
  outcome: string | null
}

export interface WorkspaceNativeCancellation {
  cancel_requested: boolean
  receipt: WorkspaceNativeReceipt
}

export interface WorkspaceNativeSubmission {
  bot_id: string
  session_id: string
  receipt: WorkspaceNativeReceipt
}

export interface WorkspaceNativeSnapshot {
  admission_receipt?: WorkspaceNativeReceipt
  session_id: string
  canonical_session: { id: string; resolved_id?: string }
  bot_id: string
  native_profile_id: string
  messages: Array<Record<string, unknown>>
  [key: string]: unknown
}

export interface WorkspaceHistory {
  nextCursor?: string
  hasMore?: boolean
  sessionId: string
  messages: WorkspaceMessage[]
}

export function normalizeSemantierWorkspaceOrigin(origin: string): string {
  const base = new URL(origin)
  const loopback = ['localhost', '127.0.0.1', '[::1]'].includes(base.hostname)

  if ((base.protocol !== 'https:' && !(base.protocol === 'http:' && loopback)) ||
    base.username || base.password || base.pathname !== '/' || base.search || base.hash) {
    throw new Error('Use a secure Semantier workspace origin.')
  }

  return base.origin
}

export type WorkspaceProjectPin = { artifact_kind: string; artifact_ref: string; artifact_hash: string }

export type WorkspaceProjectMaterial = { pin: WorkspaceProjectPin; label: string }
export type WorkspaceProjectMaterials = { graphs: WorkspaceProjectMaterial[]; notes: WorkspaceProjectMaterial[] }

export type WorkspaceProject = { project_ref: string; graph: WorkspaceProjectPin }

export type WorkspaceProjectDraft = {
  goal: string
  question: string
  claim: string
  rationale: string
}

export type WorkspaceProjectHead = WorkspaceProjectDraft & {
  artifact_ref: string
  artifact_hash: string
  revision: number
  parent: WorkspaceProjectPin | null
  note: WorkspaceProjectPin
  graph: WorkspaceProjectPin
  evidence: WorkspaceProjectPin[]
  decision: WorkspaceProjectPin
}

export type TutorCitation = { evidence: WorkspaceProjectPin; source_version: string; source_block_id: string; locator: {selector: {exact_quote?: string}} | null }

export type TutorProgress = {
  release: {id: string; source: string; path: string; version: string; package_ref: string; content_hash: string}
  project_ref: string
  plan_ref: string
  revision: number
  objectives: { objective_ref: string; title?: string; archived: boolean; status: string; knowledge_type?: string; mastery?: {estimate: number | null}
    lessons: { lesson: WorkspaceProjectPin; explanation: string | null; sources: TutorCitation[] }[]
    assessments: { attempt_ref: string; feedback: string; result: string; assistance: string; submitted_at: string; assessment: WorkspaceProjectPin; sources: TutorCitation[] }[] }[]
}

export type WorkspaceProjectContinuation = {
  tutor_plans?: { plan_ref: string; goal: string; revision: number }[]
  project: WorkspaceProject
  head: WorkspaceProjectHead | null
  working_context: { context_graph: WorkspaceProjectPin; evidence: WorkspaceProjectPin[]; task_goal: string }
}

export type WorkspaceProjectCommit = WorkspaceProjectDraft & {
  request_id: string
  expected_head: WorkspaceProjectPin | null
  note: WorkspaceProjectPin
}

const PROJECTS_PATH = '/api/workbench/projects'

function projectPath(ref: string): string {
  if (!/^project:[a-f0-9]{32}$/.test(ref)) {throw new Error('Invalid Project reference.')}

  return PROJECTS_PATH + '/' + encodeURIComponent(ref)
}

export type OperationsDemoRequest = {
  method?: string; path: string; workspaceScope?: WorkspaceScope; body?: unknown; upload?: unknown
}

export function isOperationsDemoCommand(input: OperationsDemoRequest, expected: WorkspaceScope): boolean {
  if (!expected?.userId || !expected.workspaceId || !expected.organizationId) {return false}

  return input.workspaceScope?.userId === expected.userId &&
    input.workspaceScope.workspaceId === expected.workspaceId &&
    input.workspaceScope.organizationId === expected.organizationId &&
    input.method === 'POST' && input.body === undefined && input.upload === undefined && typeof input.path === 'string' &&
    /^\/api\/work-items\/demo-[a-f0-9]{32}\/operations-demo$/.test(input.path)
}

/** Fixed resources only; callers cannot turn the signed cookie jar into a proxy. */
export function desktopOperationsOwnerPath(url: URL): string | null {
  if (!url.search && !url.hash && /^\/api\/work-items\/demo-[a-f0-9]{32}\/operations-receipt$/.test(url.pathname)) {
    return url.pathname
  }

  if (url.pathname === '/api/scheduled-work' && !url.search) {return '/api/scheduled-work'}

  if (url.pathname === '/api/work-agent-scopes' && !url.search) {return '/api/work-agent-scopes'}

  if (url.pathname === '/api/work-items' && url.search === '?limit=25') {return '/api/work-items?limit=25'}

  const match = !url.search && /^\/api\/work-items\/([^/]+)$/.exec(url.pathname)

  if (!match) {return null}

  let workId: string

  try {
    workId = decodeURIComponent(match[1])
  } catch {
    return null
  }

  return /^[A-Za-z0-9_.:-]{1,128}$/.test(workId) && workId !== '.' && workId !== '..'
    ? '/api/work-items/' + encodeURIComponent(workId)
    : null
}

import { applicationOwnerPath, decodeApplicationResponse, decodeHostedProjectFileResponse, hostedProjectOwnerPath } from '../../shared/src/hosted-project-transport'

function workspaceTimeoutMs(path: string, hasBody: boolean, workbenchSession?: string) {
  return hasBody ? 120_000
    : path.startsWith('/auth/weixin/login/status?') ? 25_000
    : workbenchSession ? 60_000
    : path === '/auth/context' ? 35_000
    // Allow the bounded Workspace read to finish before the client aborts.
    : path === '/api/scheduled-work' || /^\/api\/conversations\/[A-Za-z0-9_-]+$/.test(path) ? 70_000
    : 15_000
}

export function createSemantierWorkspaceClient(origin: string, fetchSession: (input: string, init?: RequestInit) => Promise<Response>, partitionIdentity?: AbortSignal) {
  const base = new URL(normalizeSemantierWorkspaceOrigin(origin))

  async function request(path: string, body?: Record<string, unknown>, method = 'POST', signal?: AbortSignal, scope?: WorkspaceScope,
                         workbenchSession?: string,
                         worker?: { claim: string; executionRef?: string; localTurn?: boolean }, returnStatus = false, multipart?:FormData, application?: {id:string; revision:string}) {
    const hasBody=body!==undefined||multipart!==undefined
    const timeout = AbortSignal.timeout(workspaceTimeoutMs(path, hasBody, workbenchSession))

    const response = await fetchSession(new URL(path, base.origin).href, {
      method: hasBody ? method : method === 'HEAD' ? 'HEAD' : 'GET',
      credentials: 'include',
      cache: 'no-store',
      redirect: 'error',
      headers: {
        ...(hasBody ? { Origin:base.origin, 'X-Semantier-CSRF':'1' } : {}),
        ...(body ? { 'Content-Type': 'application/json' } : {}),
        ...(application ? { 'X-Semantier-Application': application.id, 'X-Semantier-Installation': application.revision } : {}),
        ...(workbenchSession ? { 'X-Workbench-Session-Ref': workbenchSession } : {}),
        ...(worker ? { 'X-Semantier-Worker-Claim': worker.claim } : {}),
        ...(worker?.executionRef ? { 'X-Semantier-Worker-Execution': worker.executionRef } : {}),
        ...(worker?.localTurn ? { 'X-Semantier-Worker-Local-Turn': '1' } : {}),
        ...(scope ? { 'X-Semantier-User-Id': scope.userId, 'X-Semantier-Workspace-Id': scope.workspaceId,
          'X-Semantier-Organization-Id': scope.organizationId } : {})
      },
      body: multipart ?? (body ? JSON.stringify(body) : undefined),
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout
    })

    if (!response.ok && !returnStatus) {
      if (response.status === 409 && path.startsWith(PROJECTS_PATH + '/')) {
        const error = await response.json().catch(() => null)

        if (error?.detail === 'PROJECT_HEAD_CONFLICT') {throw new Error('PROJECT_HEAD_CONFLICT')}
      }

      let managedDeviceCode: string | undefined

      if (path.startsWith('/api/cloud-provider/device/managed')) {
        try {
          const detail = (await response.json())?.detail

          if (typeof detail === 'string' && /^[A-Za-z0-9_.:-]{1,128}$/.test(detail)) { managedDeviceCode = detail }
        } catch { /* A non-JSON refusal retains its HTTP status. */ }
      }

      throw Object.assign(new Error(`Semantier workspace request failed (${response.status}).`), {
        statusCode: response.status,
        ...(managedDeviceCode ? { managedDeviceCode } : {}),
        needsWorkspaceLogin: response.status === 401 || response.status === 403
      })
    }

    return response
  }

  return {
    async applicationInventory(scope: WorkspaceScope) {
      const response = await request('/api/plugins?owner=renderer', undefined, 'GET', undefined, scope)
      return response.json()
    },
    async checkWechatSetup(scope: WorkspaceScope, project: string, revision: number, current: () => boolean) {
      const live = () => partitionIdentity && !partitionIdentity.aborted && current()

      const signed = async () => {
        const identity = await this.identity()

        assertWorkspaceScope(identity, scope)

        return identity.authenticated === true && live() === true
      }

      try {
        if (!live() || base.protocol !== 'https:' || !/^p_[0-9a-f]{8}$/.test(project) ||
          !Number.isSafeInteger(revision) || revision < 1 || !await signed()) {return false}

        const install = wechatInstall(await this.applicationInventory(scope))

        if (!install || !live()) {return false}

        const nonce = Array.from(crypto.getRandomValues(new Uint8Array(32)), byte => byte.toString(16).padStart(2, '0')).join('')
        const body = { project, revision, nonce }

        const response = await request('/api/settings/wechat/snapshot', body, 'POST', partitionIdentity, scope,
          undefined, undefined, false, undefined, install)

        if (!live() || response.headers.get('cache-control') !== 'no-store' ||
          !matchesWechatSetup(await response.json(), scope, body, install) || !live()) {return false}

        return await signed()
      } catch {
        return false
      }
    },
    async applicationModule(scope: WorkspaceScope, id: string, digest: string) {
      if (!/^[a-z0-9][a-z0-9_-]*$/.test(id) || !/^[a-f0-9]{64}$/.test(digest)) {
        throw Error('Invalid application module')
      }
      const response = await request('/api/semantier-proxy/system/plugins/' + id + '/ui-module/' + digest,
        undefined, 'GET', undefined, scope)
      const bytes = await response.arrayBuffer()
      const hash = await crypto.subtle.digest('SHA-256', bytes)
      if (Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('') !== digest) {
        throw Error('Application module changed')
      }
      return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
    },
    async applicationProject(scope: WorkspaceScope, id: string, revision: string, path: string,
                             method: string, body?: Record<string, unknown>) {
      const resource = applicationOwnerPath(id, path, method, body)
      if (!resource || !/^[a-z0-9][a-z0-9_-]*$/.test(id) ||
          !/^[a-zA-Z0-9.:+_-]{1,128}$/.test(revision)) {throw Error('Unsupported application operation')}
      const response = await request(resource, body, method, undefined, scope, undefined,
        undefined, false, undefined, { id, revision })
      return decodeApplicationResponse(method,response)
    },
    async hostedProjectOperation(path: string, method: string, scope: WorkspaceScope, body?: Record<string, unknown>) {
      const resource = hostedProjectOwnerPath(path, method, body)

      if (!resource) {throw new Error('Unsupported hosted project operation.')}

      return decodeHostedProjectFileResponse(resource,method,await request(resource, body, method, undefined, scope))
    },
    async runOperationsDemo(input: OperationsDemoRequest, expected: WorkspaceScope, profile: string) {
      const scope = { ...expected }

      if (base.hostname !== '127.0.0.1' || profile !== 'default' || !isOperationsDemoCommand(input, scope)) {
        throw new Error('Unsupported or changed Operations demo scope.')
      }

      const path = input.path

      assertWorkspaceScope(await this.identity(), scope)
      const response = await request(path, {}, 'POST', undefined, scope)
      assertWorkspaceScope(await this.identity(), scope)

      if (response.status !== 202 || (await response.json())?.accepted !== true) {
        throw new Error('Demo outcome unconfirmed. Check Work history.')
      }

      return { accepted: true }
    },
    async operationsRead(path: string, scope: WorkspaceScope) {
      const resource = desktopOperationsOwnerPath(new URL(path, 'https://desktop.invalid'))

      if (!resource || path !== resource) {throw new Error('Unsupported Workspace Operations read.')}

      try {
        return await (await request(resource, undefined, 'GET', undefined, scope)).json() as unknown
      } catch (error) {
        if (resource.endsWith('/operations-receipt') && (error as { statusCode?: number }).statusCode === 404) {
          return null
        }
        throw error
      }
    },
    async cloudWorkerCompletion(sessionId: string, scope: WorkspaceScope, executionRef: string) {
      const path = '/api/sessions/' + encodeURIComponent(sessionId) + '/worker-completion/' + executionRef

      try {
        return await (await request(path, undefined, 'GET', undefined, scope)).json() as {
          request_id: string; request_hash: string; answer_hash: string
          user_message_id: string; assistant_message_id: string
        }
      } catch (error) {
        if ((error as { statusCode?: number }).statusCode === 404) {return null}
        throw error
      }
    },
    async openCloudWorker(sessionId: string, scope: WorkspaceScope, executionRef: string, claim: string,
                          cwd: string, requestIdentity: string) {
      const expected = { ...scope }

      const canonicalId = sessionId.startsWith(expected.workspaceId + ':')
        ? sessionId : expected.workspaceId + ':' + sessionId

      if (!/^[A-Za-z0-9_.:-]+$/.test(sessionId) || !/^[a-f0-9]{32}$/.test(executionRef) ||
        !/^[A-Za-z0-9_-]{43}$/.test(claim) || !expected.userId || !expected.workspaceId || !expected.organizationId ||
        !/^[A-Za-z0-9_-]{1,128}$/.test(requestIdentity)) {
        throw new Error('Invalid Cloud worker assignment request.')
      }

      const path = '/api/sessions/' + encodeURIComponent(canonicalId)

      const admit = async () => (await request(path + '/worker-assignment', {}, 'POST', undefined, expected,
        undefined, { claim, executionRef, localTurn: true })).json()

      const assignment = await admit().catch((error: { statusCode?: number } | null) => {
        if (error?.statusCode !== undefined) {throw error}

        // Admission is idempotent only for the original execution and private claim.
        // Recover an ambiguous transport/read failure once using that same pair.
        return admit()
      })

      if (assignment.session_id !== canonicalId || assignment.execution_id !== 'cloud:' + executionRef ||
        !Number.isSafeInteger(assignment.owner_epoch) || assignment.owner_epoch < 1 ||
        !Number.isSafeInteger(assignment.generation) || assignment.generation < 0) {
        throw new Error('Invalid Cloud worker assignment response.')
      }

      const { launch, execution_id, owner_epoch: epoch, generation } = assignment

      if (!launch || [launch.model, launch.account_id, launch.revision].some(value => typeof value !== 'string' || !value)) {
        throw new Error('Cloud worker requires the confirmed session model.')
      }


      async function persist(target: string, sequence: number, operation: string, payload: Record<string, unknown>) {
        const result = await request('/api/sessions/' + encodeURIComponent(target) + '/worker-receipts',
          { execution_id, epoch, generation, sequence, operation, payload }, 'POST', undefined, expected,
          undefined, { claim })

        return result.json()
      }

      return {
        sessionId: canonicalId,
        socialDraftQualification: launch.social_draft_qualification === true,
        persist: (sequence: number, operation: string, payload: Record<string, unknown>) =>
          persist(canonicalId, sequence, operation, payload),
        async retireUnstarted() {
          const result = await persist(canonicalId, 1, 'execution.finish', {})

          if (result?.status !== 'terminal') {
            throw new Error('Cloud worker retirement is uncertain.')
          }
        },
        bootstrap(pid: number) {
          return {
            sessiondb_transport: 'cloud-owner', request_identity: requestIdentity,
            ...(launch.social_draft_qualification === true ? { social_draft_qualification: true } : {}),
            policy: { model: launch.model, account_id: launch.account_id, revision: launch.revision, origin: base.origin, cwd },
            scope: { session_id: canonicalId, execution_id, epoch, generation, pid }
          }
        },
        async relay(frame: Record<string, unknown>) {
          const { id, session_id, sequence, operation, payload } = frame

          if (frame.type !== 'sessiondb.persist' || typeof id !== 'string' || !/^[a-f0-9]{32}$/.test(id) ||
              frame.execution_id !== execution_id || frame.epoch !== epoch || frame.generation !== generation ||
              typeof session_id !== 'string' || !session_id.startsWith(expected.workspaceId + ':') ||
              !/^[A-Za-z0-9_.:-]+$/.test(session_id) || typeof sequence !== 'number' ||
              !Number.isSafeInteger(sequence) || sequence < 1 || typeof operation !== 'string' ||
              !payload || typeof payload !== 'object' || Array.isArray(payload)) {
            throw new Error('Invalid Cloud worker receipt request.')
          }

          try {
            const result = await persist(session_id, sequence, operation, payload as Record<string, unknown>)

            return { type: 'sessiondb.receipt', id, result }
          } catch {
            return { type: 'sessiondb.receipt', id, error: 'cloud_worker_receipt_unavailable' }
          }
        }
      }
    },
    async readPreparedSourceDocument(
      scope: WorkspaceScope, session: string,
      source: { sourceIdentityRef: string; sourceHash: string; mediaType: string },
      signal?: AbortSignal
    ) {
      if (!/^[A-Za-z0-9_-]{1,500}$/.test(session) ||
          !/^governed-source:[A-Za-z0-9_-]+$/.test(source.sourceIdentityRef) ||
          !/^sha256:[a-f0-9]{64}$/.test(source.sourceHash)) {
        throw new Error('A pinned prepared source and Workspace session are required.')
      }

      const path = '/api/semantier-proxy/api/contextgraph/source-documents/' +
        encodeURIComponent(source.sourceIdentityRef) + '/content?representation=original'

      const response = await request(path, undefined, 'GET', signal, scope, session)
      const mediaType = response.headers.get('content-type')?.split(';')[0].trim()
      const bytes = await response.arrayBuffer()
      const digest = await crypto.subtle.digest('SHA-256', bytes)
      const hash = 'sha256:' + Buffer.from(digest).toString('hex')

      if (hash !== source.sourceHash || mediaType !== source.mediaType) {
        throw new Error('The prepared source bytes do not match the document revision.')
      }

      signal?.throwIfAborted()

      return Buffer.from(bytes)
    },
    async nextPrompt(scope: WorkspaceScope, command: Record<string, unknown>) {
      return (await request('/api/semantier-proxy/api/plugins/context_aware_next_prompt/v1', command, 'POST', undefined, scope)).json()
    },
    async maDueDiligence(scope: WorkspaceScope, command: Record<string, unknown>) {
      return (await request('/api/semantier-proxy/api/plugins/ma_due_diligence/v1', command, 'POST', undefined, scope)).json()
    },
    async wingmanCapability(scope: WorkspaceScope, enabled?: boolean): Promise<WingmanCapability> {
      return (await request('/api/winman/capability', enabled === undefined ? undefined : { enabled },
        'PUT', undefined, scope)).json()
    },
    async persistentFollowups(scope: WorkspaceScope): Promise<{ items: PersistentFollowup[] }> {
      try {
        return await (await request('/api/winman/persistent-work', undefined, 'GET', undefined, scope)).json()
      } catch (error) {
        if ((error as {statusCode?: number}).statusCode === 404) { return { items: [] } }
        throw error
      }
    },
    async persistentReminder(item: PersistentFollowup): Promise<string | null> {
      const path = '/api/sessions/' + encodeURIComponent(item.conversation) + '/messages'
      const history = await (await request(path)).json()

      if (history.session_id !== item.conversation) { return null }

      const row = history.messages?.find((message: {id: string | number; role: string}) =>
        String(message.id) === item.receipt && message.role === 'assistant')

      return typeof row?.content === 'string' ? row.content : null
    },
    async projectMaterials(): Promise<WorkspaceProjectMaterials> {
      return (await request(PROJECTS_PATH + '/materials')).json()
    },
    async projects(): Promise<WorkspaceProject[]> {
      return (await request(PROJECTS_PATH)).json()
    },
    async createProject(graph: WorkspaceProjectPin, consent: true): Promise<WorkspaceProject> {
      return (await request(PROJECTS_PATH, { graph, consent })).json()
    },
    async continueProject(projectRef: string): Promise<WorkspaceProjectContinuation> {
      return (await request(projectPath(projectRef))).json()
    },
    async tutorProgress(projectRef: string, planRef: string): Promise<TutorProgress> {
      const progress: TutorProgress = await (await request(projectPath(projectRef) + '/tutor/progress?plan_ref=' + encodeURIComponent(planRef))).json()

      if (progress.project_ref !== projectRef || progress.plan_ref !== planRef) {
        throw new Error('Tutor plan mismatch')
      }

      return progress
    },
    async commitProject(projectRef: string, decision: WorkspaceProjectCommit): Promise<WorkspaceProjectHead> {
      return (await request(projectPath(projectRef) + '/heads', decision)).json()
    },
    async replayProject(projectRef: string, head: WorkspaceProjectPin): Promise<{ head: WorkspaceProjectHead }> {
      const path = projectPath(projectRef) + '/heads/' + encodeURIComponent(head.artifact_ref)

      return (await request(path + '?hash=' + encodeURIComponent(head.artifact_hash))).json()
    },
    async personalSources() {
      return (await request('/api/personal-capabilities/skills/list', {})).json()
    },
    async personalUpload(transfer: Record<string, unknown>) {
      return (await request('/api/personal-capabilities/skills', transfer)).json()
    },
    async personalRead(receipt: Record<string, unknown>) {
      return (await request('/api/personal-capabilities/skills/read', {receipt})).json()
    },
    async personalPropose(receipt: Record<string, unknown>) {
      return (await request('/api/personal-capabilities/skills/propose', {receipt,request_id:'personal-sync:'+receipt.artifact_hash})).json()
    },
    async personalPackage(receipt: Record<string, unknown>, candidate: Record<string, unknown>) {
      return (await request('/api/personal-capabilities/skills/package', {receipt,candidate})).json()
    },
    async personalLearningAction(command: Record<string, unknown>) {
      return (await request('/api/learning/action', command)).json()
    },
    async managedDevices(): Promise<ManagedDeviceInventory> {
      return (await request('/api/cloud-provider/device/managed')).json()
    },
    async managedDeviceChallenge(command: ManagedDeviceChallengeCommand): Promise<{ context: Record<string, string | null>; assurance_required: string }> {
      return (await request('/api/cloud-provider/device/managed/challenge', { ...command })).json()
    },
    async managedDeviceEnroll(proof: ManagedDeviceEnrollmentProof): Promise<ManagedDeviceReceipt> {
      return (await request('/api/cloud-provider/device/managed/enroll', { ...proof })).json()
    },
    async managedDeviceConsent(deviceId: string, permissions: ManagedDevicePermission[]): Promise<unknown> {
      return (await request('/api/cloud-provider/device/managed/consent', { device_id: deviceId, permissions })).json()
    },
    async managedDeviceRevoke(deviceId: string): Promise<{ device_id: string; status: 'revoked' }> {
      return (await request('/api/cloud-provider/device/managed/revoke', { device_id: deviceId })).json()
    },
    async fileSyncBinding(): Promise<{userId:string;workspaceId:string;remoteRoot:string;token:string;enginePath:string;version:string}> {
      return (await request('/api/file-sync/binding', {})).json()
    },
    async createSession(label: string, requestIdentity: string): Promise<{ sessionKey: string }> {
      if (!/^[A-Za-z0-9_-]{1,96}$/.test(requestIdentity)) { throw new Error('Invalid Main creation request identity.') }
      const result = await (await request('/api/sessions', { label, requestIdentity })).json()

      if (result.ok !== true || typeof result.sessionKey !== 'string' || !result.sessionKey ||
        result.sessionKey !== result.entry?.key) { throw new Error('Main creation did not return its server-owned conversation.') }

      return { sessionKey: result.sessionKey }
    },
    async composerConfig() {
      const data = await (await request('/api/hermes-config')).json()

      return data.config
    },
    async modelInfo() {
      const [config, catalog] = await Promise.all([
        request('/api/hermes-config').then(r => r.json()),
        request('/api/hermes-proxy/api/cloud-provider/catalog').then(r => r.json())
      ])

      const selection = catalog.assignments?.main

      if (selection?.provider !== 'semantier-cloud' || typeof selection.model !== 'string' || !selection.model) {
        return { model: config.activeModel || '', provider: config.activeProvider || '' }
      }

      const profile = catalog.data?.find((entry: { id?: string; account_id?: string; revision?: string }) =>
        entry.id === selection.model && entry.account_id === selection.account_id && entry.revision === selection.revision
      )

      return {
        model: selection.model,
        provider: selection.provider,
        ...(profile ? {
          effective_context_length: profile.context_window,
          capabilities: profile.capabilities,
          cloud_profile: profile
        } : {})
      }
    },
    async billingState(commerce: boolean) {
      return (await request(commerce ? '/api/billing/commerce/state' : '/api/billing/state')).json()
    },
    async auxiliaryModels(scope?: WorkspaceScope) {
      const data = await (await request('/api/hermes-config')).json()
      const main = data.config?.model || {}
      const task = NEXT_PROMPT_TASK
      const tasks = Object.entries(data.config?.auxiliary || {}).filter(([key]) => key !== task).map(([key,value])=>{
        const r = value as Record<string, unknown>

        return {task:key,provider:r.provider || '',model:r.model || r.default || '',base_url:r.base_url || ''}
      })

      const result = { main: { provider: main.provider || '', model: main.default || '' }, tasks }

      // Inference config supplies built-ins, not the current signed profile's plugin opt-in.
      if (!scope?.userId || !scope.workspaceId || !scope.organizationId) {return result}

      if (!hasWorkspaceNextPrompt(await this.pluginInventory(scope))) {return result}

      const catalog = await (await request('/api/hermes-proxy/api/cloud-provider/catalog', undefined, 'GET', partitionIdentity, scope)).json()

      if (catalog?.object !== 'list' || catalog.organization_id !== scope.organizationId ||
          !Array.isArray(catalog.supported_purposes) || !catalog.supported_purposes.includes(task)) {return result}

      const selected = catalog.assignments?.auxiliary?.[task]

      const model = selected?.provider === 'semantier-cloud' && typeof selected.model === 'string' &&
        selected.account_id && selected.revision ? selected.model : ''

      return { ...result, tasks: [...tasks, {
        task, provider: model ? 'semantier-cloud' : '', model, base_url: '',
        label: 'Context-aware Next Prompt', hint: 'Explicit auxiliary model; no main-model fallback', managed_explicit: true
      }] }
    },
    async modelOptions(refresh: boolean) {
      const [inventory, config, catalog] = await Promise.all([
        request('/api/hermes-proxy/api/available-models?provider=configured&refresh=' + refresh).then(r => r.json()),
        request('/api/hermes-config').then(r => r.json()),
        request('/api/hermes-proxy/api/cloud-provider/catalog').then(r => r.json()).catch(error => {
          if (error.statusCode === 401) {throw error}

          return {object:'list',data:[],discovery_state:'error'}
        })
      ])

      if (inventory.discovery_contract !== 'provider-query-v1' || !Array.isArray(inventory.providers) ||
          catalog.object !== 'list' || !Array.isArray(catalog.data)) {
        throw new Error('The Workspace model discovery contract is unavailable.')
      }

      const managed = catalog.data

      return { discovery_contract: 'provider-query-v1',
        provider: catalog.assignments?.main?.provider || config.activeProvider || '',
        model: catalog.assignments?.main?.model || config.activeModel || '',
        providers: [...inventory.providers, {slug:'semantier-cloud', name:'Semantier Model Provider',
          authenticated:catalog.discovery_state !== 'error', models:managed.map((r: any)=>r.id), eligible_models:managed.map((r: any)=>r.id),
          model_profiles:Object.fromEntries(managed.map((r: any)=>[r.id,r])),
          discovery_state:catalog.discovery_state || 'fresh', discovery_source_id:'managed:' + JSON.stringify(managed.map((r: any)=>[r.account_id,r.revision])),
          discovery_fetched_at:new Date().toISOString(), total_models:managed.length}]
      }
    },
    async setRegistryModelAssignment(body: Record<string, unknown>, scope: WorkspaceScope, expected?: WorkspaceScope, upload?: unknown) {
      if (body?.scope !== 'auxiliary') {
        return this.setMainModel(body, scope)
      }
      if (upload || !scope || !expected || scope.userId !== expected.userId ||
          scope.workspaceId !== expected.workspaceId || scope.organizationId !== expected.organizationId) {
        throw new Error('Unsupported or changed Workspace auxiliary scope.')
      }
      return this.setNextPromptModel(body, expected)
    },
    async setNextPromptModel(body: Record<string, unknown>, scope: WorkspaceScope) {
      const task = 'context_aware_next_prompt'
      if (body.scope !== 'auxiliary' || body.task !== task || body.provider !== 'semantier-cloud' ||
          typeof body.model !== 'string' || !body.model.trim() ||
          typeof body.account_id !== 'string' || !body.account_id || typeof body.revision !== 'string' || !body.revision ||
          Object.keys(body).some(k => !['scope','task','provider','model','account_id','revision'].includes(k))) {
        throw new Error('Only an explicit managed Next-Prompt model selection is supported here.')
      }

      assertWorkspaceScope(await this.identity(), scope)
      const catalog = await (await request('/api/hermes-proxy/api/cloud-provider/catalog')).json()
      const matches = Array.isArray(catalog.data) ? catalog.data.filter((p: any) => p.id === body.model) : []
      if (catalog.object !== 'list' || catalog.organization_id !== scope.organizationId ||
          !Array.isArray(catalog.supported_purposes) || !catalog.supported_purposes.includes(task) ||
          matches.length !== 1 || matches[0].account_id !== body.account_id || matches[0].revision !== body.revision) {
        throw new Error('Refresh the authorized managed Next-Prompt model catalog before selecting.')
      }

      const profile = matches[0]
      assertWorkspaceScope(await this.identity(), scope)
      await request('/api/hermes-proxy/api/model/set', {
        scope:'auxiliary',task,provider:'semantier-cloud',model:profile.id,
        account_id:profile.account_id,revision:profile.revision,
        expected_scope:{user_id:scope.userId,workspace_id:scope.workspaceId,organization_id:scope.organizationId}
      }, 'POST', undefined, scope)
      assertWorkspaceScope(await this.identity(), scope)
      return {ok:true,provider:'semantier-cloud',model:profile.id}
    },
    async setMainModel(body: Record<string, unknown>, scope: WorkspaceScope) {
      if (body.scope !== 'main' || Object.keys(body).some(k=>!['scope','provider','model'].includes(k)) ||
          typeof body.provider !== 'string' || typeof body.model !== 'string') {
        throw new Error('Only an explicit Main Model selection is supported here.')
      }

      const expected_scope = {user_id:scope.userId,workspace_id:scope.workspaceId,organization_id:scope.organizationId}
      const config = await (await request('/api/hermes-config')).json()

      if (body.provider === 'semantier-cloud') {
        const catalog = await (await request('/api/hermes-proxy/api/cloud-provider/catalog')).json()
        const profile = catalog.data?.find((p: any)=>p.id === body.model)

        if (!profile) {throw new Error('Refresh the authorized managed model catalog before selecting.')}
        await request('/api/hermes-proxy/api/model/set', {...body,account_id:profile.account_id,revision:profile.revision,expected_scope})
      } else {
        const route = config.config?.providers?.[body.provider]

        if (!route || !['alibaba','openai','custom','litellm'].includes(body.provider)) {throw new Error('Configure this provider in Workspace before selecting.')}
        await request('/api/hermes-config', {expected_scope,config:{provider:body.provider,model:{provider:body.provider,
          default:body.model,base_url:route.base_url || '',key_env:route.key_env || '',api_key:'',api_key_env:'',
          api_mode:route.api_mode || '',transport:route.transport || ''}}}, 'PATCH')
      }

      return {ok:true,provider:body.provider,model:body.model}
    },
    ...workspaceAuthRequests(request),
    async logout() {
      await request('/auth/logout', {})
    },
    async saveAccount(scope: WorkspaceScope, displayName: string) {
      await request('/auth/profile/complete', { display_name: displayName }, 'POST', undefined, scope)
    },
    async identity(): Promise<WorkspaceIdentity> {
      try {
        return await readAccountJson(await request('/auth/context'))
      } catch (error) {
        if ((error as { statusCode?: number }).statusCode === 401) {
          return { authenticated: false }
        }

        throw error
      }
    },
    async wingman(): Promise<WorkspaceWingmanProfile> {
      const result = await (await request('/api/winman')).json()

      if (!result?.bot_id || !result.native_profile_id || !result.profile?.name ||
        result.profile.path !== result.native_profile_id) {
        throw new Error('The server-owned Wingman profile is unavailable.')
      }

      return result
    },
    async ensureWingmanChat(): Promise<WorkspaceWingmanProfile> {
      // No automatic retry. Native's durable title creation identity owns recovery.
      const result: WorkspaceWingmanProfile = await (await request('/api/winman', {})).json()

      if (!result?.bot_id || !result.native_profile_id || !result.profile?.name ||
          result.profile.path !== result.native_profile_id || !result.profile.canonical_session?.id) {
        throw new Error('The server-owned canonical Bot Chat is unavailable.')
      }

      return result
    },
    async pluginInventory(scope?: WorkspaceScope) {
      return (await request('/api/semantier-proxy/system/plugins', undefined, 'GET', partitionIdentity, scope)).json()
    },
    async sessions(): Promise<{ sessions: Array<{ id?: string; key?: string; title?: string }> }> {
      return (await request('/api/sessions')).json()
    },
    async retainedSession(sessionKey: string, scope?: WorkspaceScope) {
      const query = new URLSearchParams({ sessionKey, owner: 'sessiondb' })
      const result = await (await request(`/api/session-status?${query}`)).json()
      const payload = result?.payload
      const row = payload?.sessions?.find((entry: { key: string }) => entry.key === sessionKey)

      if (result?.ok !== true || payload?.sessionKey !== sessionKey || !row) {
        throw Object.assign(new Error('Session not found in the signed Workspace.'), { statusCode: 404 })
      }

      // The status inventory is not model authority. Only the current signed
      // exact SessionDB detail can confirm both model and provider.
      const detail = scope ? await request('/api/hermes-proxy/api/sessions/' + encodeURIComponent(sessionKey),
        undefined, 'GET', undefined, scope).then(r => r.json()).catch(error => {
        if (error?.statusCode !== 404 && error?.statusCode !== 501) { throw error }
        return null
      }) : null
      const modelIdentity = detail?.id === sessionKey && detail?.session_id === sessionKey &&
        detail.modelConfirmed === true && typeof detail.model === 'string' && detail.model.trim() &&
        typeof detail.modelProvider === 'string' && detail.modelProvider.trim()
        ? { session_id: sessionKey, modelConfirmed: true, model: detail.model, modelProvider: detail.modelProvider } : {}

      return {
        ...modelIdentity,
        id: sessionKey,
        title: typeof row.label === 'string' ? row.label : sessionKey,
        profile: 'default',
        last_active: typeof row.updatedAt === 'number' ? row.updatedAt / 1000 : undefined,
        is_active: payload.status === 'active' || payload.status === 'running',
      }
    },
    async nativeContext(sessionId: string): Promise<WorkspaceMainContext | null> {
      return (await request(`/api/winman/context/${encodeURIComponent(sessionId)}`)).json()
    },
    async bindNativeContext(sessionId: string, originalSessionKey: string): Promise<WorkspaceMainContext> {
      return (await request(`/api/winman/context/${encodeURIComponent(sessionId)}`, { original_session_key: originalSessionKey })).json()
    },
    async createWeixinWork(scope: WorkspaceScope, conversationId: string, turnId: string,
      title: string, text: string, assignment?: WorkspaceWeixinAssignment): Promise<WorkspaceWeixinWork> {
      const path = weixinWorkPath(conversationId)
      weixinWorkPath(conversationId, turnId)

      if (!title.trim() || title.length > 200 || !text.trim() || Buffer.byteLength(text) > 16_384) {
        throw new Error('A title and bounded WeChat task message are required.')
      }

      const creation = await (await request('/api/conversations', {request_id: conversationId, title},
        'POST', undefined, scope)).json()

      if (creation?.id !== conversationId) { throw new Error('The WeChat task conversation changed.') }

      const result = await (await request(path + '/turns', {
        request_id: turnId, content: text, connector: 'weixin_pc',
        ...(assignment ? {native_wingman: {session_id: assignment.sessionId, binding_id: assignment.bindingId}} : {})
      }, 'POST', undefined, scope)).json()

      return readWeixinWork(result, conversationId, turnId)
    },
    async weixinWork(scope: WorkspaceScope, conversationId: string, turnId: string): Promise<WorkspaceWeixinWork> {
      weixinWorkPath(conversationId, turnId)
      const result = await (await request(weixinWorkPath(conversationId), undefined, 'GET', undefined, scope)).json()

      return readWeixinWork(result, conversationId, turnId)
    },
    async updateWeixinWork(scope: WorkspaceScope, conversationId: string, turnId: string,
      action: 'resume' | 'cancel'): Promise<WorkspaceWeixinWork> {
      if (action !== 'resume' && action !== 'cancel') { throw new Error('Invalid WeChat task action.') }
      const suffix = action === 'resume' ? '/weixin-resume' : '/cancel'

      const response = await request(weixinWorkPath(conversationId, turnId) + suffix,
        {}, 'POST', undefined, scope)

      return readWeixinWork(await response.json(), conversationId, turnId)
    },
    async approveWeixin(scope: WorkspaceScope, conversationId: string, turnId: string,
      proposal: WorkspaceWeixinApproval): Promise<void> {
      if (!validWeixinTarget(proposal)) { throw new Error('An exact WeChat proposal is required.') }
      const {kind, round, peer_name} = proposal
      let content: {text: string} | {path: string; sha256: string}

      if (kind === 'text' && typeof proposal.text === 'string' && proposal.text.trim() &&
          Buffer.byteLength(proposal.text) <= 4096) {
        content = {text: proposal.text}
      } else if (kind === 'file' && validWeixinPath(proposal.path, proposal.sha256)) {
        content = {path: proposal.path, sha256: proposal.sha256}
      } else {
        throw new Error('An exact WeChat proposal is required.')
      }

      const ownerCopy = proposal.kind === 'file' && proposal.owner_copy === true
      await request(weixinWorkPath(conversationId, turnId) + '/weixin-' + (ownerCopy ? 'owner-file' : kind) + '-approval',
        ownerCopy ? {round, ...content} : {round, peer_name, ...content}, 'POST', undefined, scope)
    },
    async weixinWorkQr(scope: WorkspaceScope, conversationId: string, turnId: string): Promise<string | null> {
      const response = await request(weixinWorkPath(conversationId, turnId) + '/weixin-qr',
        undefined, 'GET', undefined, scope)

      if (response.status === 204) { return null }

      if (response.headers.get('content-type') !== 'image/png' || !response.body) {
        throw new Error('The WeChat task returned an invalid QR image.')
      }

      const reader = response.body.getReader()
      const chunks: Uint8Array[] = []
      let size = 0

      try {
        for (;;) {
          const {done, value} = await reader.read()

          if (done) { break }
          size += value.byteLength

          if (size > 256 * 1024) {
            await reader.cancel()
            throw new Error('The WeChat task returned an oversized QR image.')
          }

          chunks.push(value)
        }
      } finally {
        reader.releaseLock()
      }

      const image = Buffer.concat(chunks, size)

      if (!image.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) {
        throw new Error('The WeChat task returned an invalid QR image.')
      }

      return 'data:image/png;base64,' + image.toString('base64')
    },
    async sendNative(sessionId: string, text: string, requestId: string, bindingId: string): Promise<WorkspaceNativeSubmission> {
      if (!/^[A-Za-z0-9_-]{1,128}$/.test(requestId) || !bindingId || !text.trim()) { throw new Error('A retained Native request identity and Main binding are required.') }

      const result: WorkspaceNativeSubmission = await (await request(`/api/winman/messages/${encodeURIComponent(sessionId)}`, {
        text, request_id: requestId, binding_id: bindingId
      })).json()

      if (!result.bot_id || result.session_id !== sessionId || !/^[a-f0-9]{32}$/.test(result.receipt?.admission_id)) {
        throw new Error('Native admission identity is unavailable. Recover history before sending again.')
      }

      return result
    },
    async cancelNative(sessionId: string, admissionId: string): Promise<WorkspaceNativeCancellation> {
      if (!/^[a-f0-9]{32}$/.test(admissionId)) {throw new Error('Exact Native admission required.')}
      const result: WorkspaceNativeCancellation = await (await request(`/api/winman/messages/${encodeURIComponent(sessionId)}/cancel`, { admission_id: admissionId })).json()

      if (typeof result.cancel_requested !== 'boolean' || result.receipt?.admission_id !== admissionId)
        {throw new Error('Native cancellation receipt is uncertain; recover history before retrying.')}

      return result
    },
    async nativeHistory(sessionId: string, admissionId?: string): Promise<WorkspaceNativeSnapshot> {
      if (admissionId !== undefined && !/^[a-f0-9]{32}$/.test(admissionId)) { throw new Error('Invalid Native admission identity.') }
      const query = admissionId === undefined ? '' : `?admission_id=${admissionId}`
      const result: WorkspaceNativeSnapshot = await (await request(`/api/winman/history/${encodeURIComponent(sessionId)}${query}`)).json()
      const ids = [result.canonical_session?.id, result.canonical_session?.resolved_id]

      if (!result.bot_id || !result.native_profile_id || !ids.includes(sessionId) || !ids.includes(result.session_id)) {
        throw new Error('This canonical Bot Chat is unavailable in the current workspace.')
      }

      return result
    },
    async explicitSitrep(sessionKey: string, message: string, requestIdentity: string, scope: WorkspaceScope, signal?: AbortSignal) {
      const toolAction = agentSitrepAction(message)
      if (!toolAction) {throw new Error('Invalid SITREP request.')}

      const path = '/api/sessions/' + encodeURIComponent(sessionKey) + '/chat'
      const response = await request(path, { message, requestIdentity, tool_action: toolAction }, 'POST', signal, scope)
      await requireAgentSitrepCompletion(response, sessionKey, requestIdentity)
    },
    async explicitWork(sessionKey: string, message: string, requestIdentity: string, scope: WorkspaceScope, signal?: AbortSignal) {
      const path = '/api/sessions/' + encodeURIComponent(sessionKey) + '/chat'
      const response = await (await request(path, { message, requestIdentity }, 'POST', signal, scope)).json()

      if (!response.ok || response.session_id !== sessionKey) {
        throw new Error('Persistent work action did not complete in the original Main conversation.')
      }
    },
    async history(sessionKey: string, afterId?: string): Promise<WorkspaceHistory> {
      if (afterId !== undefined && !/^\d+$/.test(afterId)) { throw new Error('Invalid message cursor.') }
      const query = new URLSearchParams({ sessionKey })

      if (afterId !== undefined) { query.set('afterId', afterId) }

      if (sessionKey.startsWith('session_')) { query.set('owner', 'sessiondb') }
      let result: WorkspaceHistory

      try {
        result = await (await request(`/api/history?${query}`)).json()
      } catch (error) {
        if ((error as { statusCode?: number }).statusCode !== 404) { throw error }
        const nativeQuery = afterId === undefined ? '' : '?after_id=' + encodeURIComponent(afterId)

        const snapshot = await (await request(
          '/api/sessions/' + encodeURIComponent(sessionKey) + '/messages' + nativeQuery
        )).json()

        result = {
          sessionId: snapshot.session_id, hasMore: snapshot.pagination?.has_more,
          nextCursor: snapshot.pagination?.next_cursor,
          messages: snapshot.messages.map((row: { id: number; role: string; content: unknown; metadata?: Record<string, unknown> }) =>
            ({ messageId: String(row.id), role: row.role, content: row.content, metadata: row.metadata }))
        }
      }

      // A foreign/missing Workspace history may deliberately be an empty 200.
      // Never adopt its "new" placeholder as the requested durable session.
      if (result.sessionId !== sessionKey) {
        throw Object.assign(new Error('This conversation is unavailable in the current workspace.'), { statusCode: 404 })
      }

      return result
    },
    async coreActivity(sessionKey: string, turnId: string): Promise<unknown> {
      const coreId = /^[A-Za-z0-9_-]{1,100}$/

      if (sessionKey.startsWith('session_') || !coreId.test(sessionKey) || !coreId.test(turnId)) {return}

      const value = await (await request(
        '/api/conversation-history/' + sessionKey + '/turns/' + turnId + '/inspection'
      )).json()

      if (value.conversation_id !== sessionKey || value.turn_id !== turnId) {return}

      return { turnId, state: value.state, items: value.observations?.items ?? [] }
    },
    async send(sessionKey: string, message: string, requestIdentity: string, signal?: AbortSignal) {
      if (!requestIdentity.trim()) { throw new Error('A message request identity is required.') }

      // No automatic POST retry: a lost response is not permission to execute again.
      return request('/api/send-stream', {
        sessionKey, friendlyId: sessionKey, message, history: [],
        requestIdentity, idempotencyKey: requestIdentity, locale: 'en'
      }, 'POST', signal)
    }
  }
}

/** Present existing server IDs in Desktop's transcript shape; never mint replacements. */
export function workspaceTranscript(history: WorkspaceHistory) {
  return history.messages.map(message => {
    const numericId = /^\d+$/.test(message.messageId) ? Number(message.messageId) : NaN

    return {
      ...message,
      content: message.text ?? message.content,
      ...(Number.isSafeInteger(numericId) ? { id: numericId, row_id: numericId } : {}),
      display_metadata: message.metadata,
      // Workspace timestamps are milliseconds; Native transcript timestamps are seconds.
      timestamp: typeof (message as WorkspaceMessage & { timestamp?: number }).timestamp === 'number'
        ? (message as WorkspaceMessage & { timestamp: number }).timestamp / 1000
        : undefined
    }
  })
}

async function optionalNativeProfiles(client: ReturnType<typeof createSemantierWorkspaceClient>) {
  try {
    const result = await client.wingman()

    return { profiles: [{ ...result.profile, runtime_bot_id: result.bot_id,
      native_profile_id: result.native_profile_id }], bot_mode_protocol: result.bot_mode_protocol }
  } catch (error) {
    // Cloud can omit the optional Wingman route while still serving signed Main.
    const status = (error as { statusCode?: number }).statusCode

    if (status !== 404 && status !== 503) { throw error }

    return { profiles: [], unavailable: true }
  }
}

export function workspaceSidebarSessions(sessions: unknown[]) {
  return {
    recents: { sessions },
    cron: { sessions: [], unavailable: true },
    messaging: { sessions: [], unavailable: true }
  }
}

/** Read projection for the existing Desktop Sessions surface, not another store. */
export async function workspaceDesktopRead(
  client: ReturnType<typeof createSemantierWorkspaceClient>,
  path: string,
  routeProfile?: string,
  scope?: WorkspaceScope
): Promise<unknown> {
  const url = new URL(path, 'https://desktop.invalid')
  const pathname = url.pathname
  const operations = desktopOperationsOwnerPath(url)

  if (scope && (!routeProfile || routeProfile === 'default') && hostedProjectOwnerPath(path, 'GET')) {
    return client.hostedProjectOperation(path, 'GET', scope)
  }

  if (operations && scope && (!routeProfile || routeProfile === 'default')) {
    return client.operationsRead(path, scope)
  }

  const profile = routeProfile && routeProfile !== 'default' ? routeProfile : url.searchParams.get('profile')

  if ((pathname === '/api/billing/state' || pathname === '/api/billing/commerce/state') &&
      (!profile || profile === 'default') && !url.search) {
    return client.billingState(pathname === '/api/billing/commerce/state')
  }

  if ((!profile || profile === 'default') && !url.search) {
    if (pathname === '/api/model/info') {return client.modelInfo()}

    if (pathname === '/api/config') {return client.composerConfig()}
  }

  // The signed inventory belongs to the Workspace, independent of the selected agent profile.
  if (pathname === '/api/system/plugins' && !url.search) {return client.pluginInventory()}

  if (pathname === '/api/model/auxiliary' && (!profile || profile === 'default')) {
    return client.auxiliaryModels(scope)
  }

  if (pathname === '/api/model/options' && (!profile || profile === 'default')) {
    return client.modelOptions(url.searchParams.get('refresh') === '1')
  }

  if (profile && profile !== 'default' && profile !== 'all') {
    const owner = await client.wingman()

    if (owner.profile.name !== profile) {
      throw Object.assign(new Error('This Native profile is unavailable in the current workspace.'), { statusCode: 404 })
    }

    if (pathname === '/api/profiles') {
      return { profiles: [{ ...owner.profile, runtime_bot_id: owner.bot_id,
        native_profile_id: owner.native_profile_id }], bot_mode_protocol: owner.bot_mode_protocol }
    }

    const canonical = owner.profile.canonical_session as null | { id: string; resolved_id?: string; [key: string]: unknown }
    const match = /^\/api\/sessions\/([^/]+)(\/messages)?$/.exec(pathname)

    if (match && canonical && [canonical.id, canonical.resolved_id].includes(decodeURIComponent(match[1]))) {
      if (match[2]) {
        const snapshot = await client.nativeHistory(decodeURIComponent(match[1]))

        return { session_id: snapshot.session_id, messages: snapshot.messages, total: snapshot.messages.length }
      }

      return { ...canonical, id: decodeURIComponent(match[1]), profile }
    }

    if (pathname === '/api/sessions' || pathname === '/api/profiles/sessions') {
      return { sessions: canonical ? [{ ...canonical, profile }] : [], total: canonical ? 1 : 0, offset: 0 }
    }

    throw Object.assign(new Error('This Native Bot Chat operation is unavailable.'), { statusCode: 404 })
  }

  if (url.searchParams.get('archived') === 'only') {
    throw Object.assign(new Error('Archived-only enumeration is unavailable on this Workspace route.'), { statusCode: 501 })
  }

  const missing = () => Object.assign(new Error(`Semantier Workspace does not expose this Desktop operation: ${pathname}`), { statusCode: 404 })

  const list = async () => {
    const { sessions } = await client.sessions()

    return sessions.map(item => {
      const row = item as typeof item & {
        createdAt?: number; updatedAt?: number; status?: string; model?: string; platform?: string
        session_key?: string; started_at?: number; last_active?: number; is_active?: boolean; source?: string
      }

      return {
        ...row, id: row.key || row.session_key || row.id, profile: 'default',
        started_at: row.createdAt === undefined ? row.started_at : row.createdAt / 1000,
        last_active: row.updatedAt === undefined ? row.last_active : row.updatedAt / 1000,
        is_active: row.status === undefined ? row.is_active : row.status === 'running',
        source: row.source || row.platform
      }
    })
  }

  if (pathname === '/api/profiles') {
    return optionalNativeProfiles(client)
  }

  if (pathname === '/api/sessions' || pathname === '/api/profiles/sessions') {
    const sessions = await list()

    // This is the actual returned page, not a fabricated global count.
    return { sessions, total: sessions.length, offset: 0 }
  }

  if (pathname === '/api/profiles/sessions/sidebar') {
    return workspaceSidebarSessions(await list())
  }

  const match = /^\/api\/sessions\/([^/]+)(\/messages)?$/.exec(pathname)

  if (match) {
    const sessionId = decodeURIComponent(match[1])

    if (match[2]) {
      const history = await client.history(sessionId)
      const inspectActivity = url.searchParams.get('inspect_activity') === '1'

      const messages = workspaceTranscript(history).map((row, index) => {
        const scoped = { ...row, session_id: history.sessionId }

        if (!inspectActivity) {return scoped}

        if (row.role === 'toolResult' && row.toolCallId) {
          return { ...scoped, role: 'tool', tool_call_id: row.toolCallId }
        }

        // The signed Workspace history encodes retained calls in assistant content parts.
        const parts = history.messages[index].content

        if (row.role !== 'assistant' || !Array.isArray(parts)) {return scoped}

        const toolCalls = parts.flatMap(part => (
          part?.type === 'toolCall' && typeof part.id === 'string' && typeof part.name === 'string'
            ? [{ id: part.id, function: { name: part.name, arguments: JSON.stringify(part.arguments) } }]
            : []
        ))

        return toolCalls.length ? { ...scoped, tool_calls: toolCalls } : scoped
      })

      const offset = Number(url.searchParams.get('offset') ?? 0)
      const limit = Number(url.searchParams.get('limit') ?? 200)

      // Workspace returns its latest window in chronological order. Keep that
      // order while taking the requested tail within the returned window.
      if (url.searchParams.get('order') === 'latest' && offset === 0 && Number.isInteger(limit) && limit > 0) {
        const page = messages.slice(-limit)
        const prompt = page.findLast(row => row.role === 'user')
        const turnId = prompt?.linkedAttemptId
        // The signed Core history projection ties its user row to the exact turn.
        // Caller-assigned Core conversation IDs need not start with conversation_.
        const linkedCoreTurn = !sessionId.startsWith('session_') && !!turnId && prompt?.messageId === turnId + ':user'
        const awaitingCoreHistory = page.length === 0 && /^conversation_[A-Za-z0-9_-]{1,87}$/.test(sessionId)
        const coreHistory = inspectActivity && (linkedCoreTurn || awaitingCoreHistory)

        const coreActivity = inspectActivity && linkedCoreTurn
          ? await client.coreActivity(sessionId, turnId).catch(() => undefined)
          : undefined

        return {
          session_id: history.sessionId, messages: page, total: messages.length,
          pagination: { order: 'latest', limit, offset, returned: page.length },
          ...(coreHistory ? { core_history: true } : {}),
          ...(coreActivity ? { core_activity: coreActivity } : {}),
        }
      }

      return { session_id: history.sessionId, messages, total: messages.length }
    }

    if (sessionId.startsWith('session_')) { return client.retainedSession(sessionId, scope) }

    const row = (await list()).find(item => item.id === sessionId)

    if (!row) { throw missing() }

    return row
  }

  throw missing()
}

/** A lost or error terminal event is not a successful send, and never authorizes retry. */
export async function requireWorkspaceCompletion(response: Response): Promise<void> {
  const stream = (await response.text()).replace(/\r\n/g, '\n')
  let completed = false

  for (const frame of stream.split('\n\n')) {
    const lines = frame.split('\n')

    if (!lines.some(line => line.trim() === 'event: done')) { continue }
    const data = lines.filter(line => line.startsWith('data:')).map(line => line.slice(5).trimStart()).join('\n')
    const terminal = JSON.parse(data)

    if (terminal.state === 'error') { throw new Error('The Cloud turn failed. Recover its history before trying again.') }

    if (terminal.state === 'complete') { completed = true }
  }

  if (!completed) { throw new Error('The Cloud send outcome is uncertain. Recover its history before trying again.') }
}

/** Finite receipt reads after one explicit submit; an uncertain outcome never resubmits. */
export async function requireNativeCompletion(
  client: Pick<ReturnType<typeof createSemantierWorkspaceClient>, 'nativeHistory'>,
  sessionId: string, admissionId: string, cancelRequested?: AbortSignal
): Promise<WorkspaceNativeSnapshot> {
  const deadline = Date.now() + 120_000
  let delay = 250

  while (Date.now() < deadline) {
    const snapshot = await client.nativeHistory(sessionId, admissionId)
    const receipt = snapshot.admission_receipt

    if (receipt?.admission_id !== admissionId) { throw new Error('Native receipt changed. Recover history before sending again.') }

    if (receipt.status === 'terminal') {
      if (cancelRequested?.aborted && ['cancelled', 'interrupted'].includes(receipt.outcome || '')) {return snapshot}

      if (receipt.outcome !== 'completed') { throw new Error('Wingman did not complete this request. Recover its status before sending again.') }

      return snapshot
    }

    if (receipt.status === 'unknown') { throw new Error('Wingman execution outcome is unknown. Recover its status before sending again.') }
    await new Promise(resolve => setTimeout(resolve, delay))
    delay = Math.min(delay * 2, 2_000)
  }

  throw new Error('Wingman is still processing the retained request. Recover its status before sending again.')
}

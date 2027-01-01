import {
  type ConnectionState,
  type GatewayEvent,
  GatewayEventHub,
  type GatewayEventName,
  JsonRpcGatewayClient,
  type ServerRequest,
  type ServerRequestHandler
} from '@hermes/shared'
import { map, type MapStore } from 'nanostores'

import type { HermesApiRequest } from '@/global'
import { getRendererHost, type RendererWorkspacePort } from '@/renderer-host'

import { assertWorkspaceScope, WORKSPACE_USER_STOP_ERROR, type WorkspaceScope, workspaceTranscript } from '../../../shared/src/workspace-session'
import type { WorkspaceMainContext, WorkspaceWeixinApproval } from '../../electron/semantier-workspace-client'

import { CANONICAL_GATEWAY_PROTOCOL, CanonicalDesktopProtocol, canonicalProfile, canonicalSessionKey, recordCanonicalOwner, splitRewindSubmit } from './canonical-protocol'
import { WeixinAssignmentPreparationError } from './weixin-assignment-error'
import { readWorkspaceResumeModel } from './workspace-resume-model'

/** A local user withdrew its retry intent; this is not a server completion receipt. */
export class WorkspaceRequestStopped extends Error {
  constructor(readonly requestId: string) { super('Workspace request stopped by user'); this.name = 'WorkspaceRequestStopped' }
}

// Desktop startup fires a burst of read-only data calls (config, profiles,
// model info/options, cron) the moment the backend passes readiness. On a
// profile-heavy or remote install these can each take tens of seconds — e.g.
// /api/profiles runs list_profiles(), which does a recursive skill-tree walk
// per profile — so the 15s default (DEFAULT_FETCH_TIMEOUT_MS in hardening.ts)
// times out a backend that is alive-but-busy, surfacing as a spurious
// "Timed out connecting to Hermes backend" that hangs the UI (#48504).
//
// Give the boot burst a generous per-call timeout instead of raising the
// global default: interactive/runtime calls and the liveness poll (/api/status)
// keep the short default so a genuinely-dead backend is still detected fast.
export const STARTUP_REQUEST_TIMEOUT_MS = 60_000
const DEFAULT_GATEWAY_REQUEST_TIMEOUT_MS = 30_000
// prompt.submit is effectively fire-and-forget: turn completion is signaled by
// stream / message.complete events, NOT by the RPC return. A long turn (MoA
// presets running references + aggregator in series, deep reasoning, large tool
// chains) can legitimately take minutes to ACK, so bounding the ack by the
// generic 30s default surfaces a false "request timed out" toast while the turn
// is still running and will succeed (issue #55024). Match the backend's
// agent-turn ceiling (agent.gateway_timeout = 1800s) so the ack timeout only
// ever fires when the turn itself would have been abandoned server-side.
export const PROMPT_SUBMIT_REQUEST_TIMEOUT_MS = 1_800_000

export const GATEWAY_NOT_CONNECTED_MESSAGE = 'Hermes gateway is not connected'

// Canonical shared prompts (`gateway/session_pending_controls.py`) travel as
// `approval.request` / `clarify.request` EVENTS keyed by `prompt_id` and are
// answered through `approval.respond` / `clarify.respond`. The renderer only
// knows server→client REQUESTS (#110521), so each prompt event is delivered to
// the same `onRequest` registry as a request whose `respond` issues the RPC.
const CANONICAL_PROMPT_EVENTS: Record<string, 'approval' | 'clarify'> = { 'approval.request': 'approval', 'clarify.request': 'clarify' }

const ATTACH_REQUIRED = new Set(['session.native_voice_records', 'prompt.submit', 'approval.respond', 'clarify.respond', 'session.interrupt', 'prompt.cancel', 'session.rewind'])
// A branch is a CAS mutation on the PARENT: an un-attached parent (right-click on a sidebar row
// that was never opened) has no cached revision, so attach it first to learn one. Move to project
// (`session_key`) is the same CAS mutation on a sidebar row.
const PARENT_ATTACH_REQUIRED = new Set(['session.branch_stored', 'session.branch_whole', 'session.workspace.move'])

// Canonical-only identity keys. The legacy `hermes serve` contract refuses an unknown key as
// version skew (4000), so they are stripped on a non-canonical dial. `prompt.submit` keeps its
// `submission_id` on purpose: the submit path retries identityless on that exact refusal and
// records the send as legacy-attempted, which a silent strip here would hide. A message-level
// `session.branch` keeps its legacy `count` prefix; only the canonical row boundary is dropped.
const LEGACY_STRIP: Record<string, string[]> = {
  'session.create': ['request_id'],
  'session.branch_stored': ['request_id'],
  'session.branch': ['through_message_id']
}

function legacyParams(method: string, params: Record<string, unknown>): Record<string, unknown> {
  const strip = LEGACY_STRIP[method]

  if (!strip || !strip.some(key => key in params)) { return params }

  return Object.fromEntries(Object.entries(params).filter(([key]) => !strip.includes(key)))
}

function remainingRequestBudget(deadline: number, signal?: AbortSignal): number {
  signal?.throwIfAborted()
  const remaining = deadline - Date.now()

  if (remaining <= 0) { throw new Error('Hermes gateway request timed out') }

  return remaining
}

const workspaceReadScopes = new Map<string, { scope: WorkspaceScope; origin: string }>()
// HTTP aliases share a server workspace, not one physical WebSocket/client instance.
const workspacePendingRequests = new Map<string, { owner: object; requestId: string; stopRequested?: boolean }>()

export class HermesGateway extends JsonRpcGatewayClient {
  private workspaceConnection: { origin: string; scope: WorkspaceScope; connectionId?: string; profile?: string } | null = null
  private workspaceDial: Promise<void> | null = null
  private workspaceState: ConnectionState = 'idle'
  private readonly workspaceStates = new Set<(state: ConnectionState) => void>()
  private readonly workspaceEvents = new GatewayEventHub()

  private workspacePollTimer: ReturnType<typeof setTimeout> | null = null
  private workspacePollGeneration: number | null = null
  private workspacePollDelay = 2_000
  private readonly workspaceOriginalContexts = new Map<string, WorkspaceMainContext>()
  private readonly workspaceSnapshots = new Map<string, { profile: string; messages: string; cursor?: string; fullReadAt: number }>()
  private readonly wakeWorkspacePoll = () => {
    if (this.workspaceConnection) { this.scheduleWorkspacePoll(0) }
  }

  private stopWorkspacePoll(): void {
    if (this.workspacePollTimer !== null) { clearTimeout(this.workspacePollTimer) }
    this.workspacePollTimer = null
    this.workspaceSnapshots.clear()
    this.workspaceOriginalContexts.clear()

    for (const [key, pending] of workspacePendingRequests) {
      if (pending.owner === this) {workspacePendingRequests.delete(key)}
    }

    if (typeof window !== 'undefined') {
      window.removeEventListener('online', this.wakeWorkspacePoll)
      window.removeEventListener('focus', this.wakeWorkspacePoll)
    }

    if (typeof document !== 'undefined') {document.removeEventListener('visibilitychange', this.wakeWorkspacePoll)}
  }

  private scheduleWorkspacePoll(delay = this.workspacePollDelay): void {
    if (this.workspacePollTimer !== null) { clearTimeout(this.workspacePollTimer) }
    this.workspacePollTimer = setTimeout(() => {
      this.workspacePollTimer = null
      void this.reconcileWorkspace()
    }, delay)
  }

  private rememberWorkspaceSnapshot(sessionId: string, profile: string, messages: unknown, cursor?: string): void {
    this.workspaceSnapshots.set(sessionId, { profile, messages: JSON.stringify(messages), cursor, fullReadAt: Date.now() })

    if (this.workspacePollTimer === null && this.workspacePollGeneration !== this.connectionGeneration) { this.scheduleWorkspacePoll() }
  }

  private async reconcileWorkspace(): Promise<void> {
    const connection = this.workspaceConnection

    if (!connection || this.workspacePollGeneration === this.connectionGeneration) { return }
    const generation = this.connectionGeneration
    this.workspacePollGeneration = generation
    let changed = false

    try {
      for (const [sessionId, previous] of this.workspaceSnapshots) {
        const bridge = getRendererHost()?.workspace

        if (!bridge) { throw new Error('Workspace session transport is unavailable.') }
        const incremental = previous.profile === 'default' && previous.cursor !== undefined && Date.now() - previous.fullReadAt < 60_000

        const snapshot = previous.profile === 'default'
          ? await bridge.history(connection.origin, connection.scope, sessionId, ...(incremental ? [previous.cursor!] : []))
          : bridge.nativeHistory
            ? await bridge.nativeHistory(connection.origin, connection.scope, sessionId)
            : (() => { throw new Error('Native Workspace history is unavailable.') })()

        this.requireConnectionGeneration(generation)
        const messages = JSON.stringify(snapshot.messages)

        // A concurrent explicit resume owns its newer snapshot; do not rewind its cursor.
        if (this.workspaceSnapshots.get(sessionId) !== previous) { continue }
        const cursor = 'nextCursor' in snapshot && typeof snapshot.nextCursor === 'string' ? snapshot.nextCursor : undefined
        const isDelta = incremental && cursor !== undefined
        const hasChanges = isDelta ? snapshot.messages.length > 0 : messages !== previous.messages
        this.workspaceSnapshots.set(sessionId, { profile: previous.profile,
          messages: isDelta ? previous.messages : messages, cursor,
          fullReadAt: isDelta ? previous.fullReadAt : Date.now() })

        if (hasChanges) {
          changed = true
          this.workspaceEvents.dispatch({ type: 'session.replay_gap', session_id: sessionId, profile: previous.profile, payload: {} })
        }
      }

      this.workspacePollDelay = changed ? 2_000 : Math.min(this.workspacePollDelay * 2, 30_000)
    } catch {
      // Reads may retry; never retry a send. IPC enforces the current account on every read.
      this.workspacePollDelay = Math.min(this.workspacePollDelay * 2, 30_000)
    } finally {
      if (this.workspacePollGeneration === generation) { this.workspacePollGeneration = null }

      if (this.workspaceConnection === connection && generation === this.connectionGeneration) {
        this.scheduleWorkspacePoll(document.visibilityState === 'hidden' ? Math.max(this.workspacePollDelay, 120_000) : this.workspacePollDelay)
      }
    }
  }

  override get connectionState(): ConnectionState {
    return this.workspaceConnection ? this.workspaceState : super.connectionState
  }

  override onState(handler: (state: ConnectionState) => void): () => void {
    this.workspaceStates.add(handler)
    const off = super.onState(state => { if (!this.workspaceConnection) { handler(state) } })

    if (this.workspaceConnection) { handler(this.workspaceState) }

    return () => { off(); this.workspaceStates.delete(handler) }
  }

  private setWorkspaceState(state: ConnectionState): void {
    this.workspaceState = state

    for (const handler of this.workspaceStates) { handler(state) }
  }

  /** HTTP readiness is an authenticated resource check, never a gateway.ready handshake. */
  async connectWorkspace(origin: string, scope: WorkspaceScope, connectionId?: string, profile = 'default'): Promise<void> {
    const current = this.workspaceConnection

    const same = current?.origin === origin && current.connectionId === connectionId && current.profile === profile &&
      current.scope.userId === scope.userId && current.scope.workspaceId === scope.workspaceId &&
      current.scope.organizationId === scope.organizationId

    if (same && this.workspaceState === 'connecting' && this.workspaceDial) {return this.workspaceDial}

    if (same && this.workspaceState === 'open') {
      const generation = this.connectionGeneration
      const identity = await getRendererHost()?.workspace?.identity(origin)

      if (!identity) { throw new Error('Workspace session transport is unavailable.') }
      this.requireConnectionGeneration(generation)
      assertWorkspaceScope(identity, scope)

      return
    }

    const pending = this.openWorkspace(origin, scope, connectionId, profile)
    this.workspaceDial = pending

    try {await pending} finally {if (this.workspaceDial === pending) {this.workspaceDial = null}}
  }

  private async openWorkspace(origin: string, scope: WorkspaceScope, connectionId?: string, profile = 'default'): Promise<void> {
    this.stopWorkspacePoll()
    this.workspacePollDelay = 2_000
    this.connectionGeneration++
    const generation = this.connectionGeneration
    super.close()
    this.workspaceConnection = { origin, scope, connectionId, profile }
    this.setWorkspaceState('connecting')

    try {
      const workspace = getRendererHost()?.workspace

      if (!workspace) { throw new Error('Workspace session transport is unavailable.') }
      const identity = await workspace.identity(origin)
      this.requireConnectionGeneration(generation)
      assertWorkspaceScope(identity, scope)

      if (connectionId) {
        const known = workspaceReadScopes.get(connectionId)
        const normalizedOrigin = new URL(origin).origin

        if (!known || known.origin !== normalizedOrigin || known.scope.userId !== scope.userId ||
          known.scope.workspaceId !== scope.workspaceId || known.scope.organizationId !== scope.organizationId) {
          workspaceReadScopes.set(connectionId, { scope: { ...scope }, origin: normalizedOrigin })
        }
      }

      this.setWorkspaceState('open')
      window.addEventListener('online', this.wakeWorkspacePoll)
      window.addEventListener('focus', this.wakeWorkspacePoll)
      document.addEventListener('visibilitychange', this.wakeWorkspacePoll)
    } catch (error) {
      if (generation === this.connectionGeneration) { this.setWorkspaceState('error') }
      throw error
    }
  }

  private rememberWorkspaceOriginal(sessionId: string, context: WorkspaceMainContext): void {
    const scope = this.workspaceConnection!.scope

    if (context.user_id !== scope.userId || context.workspace_id !== scope.workspaceId ||
      context.organization_id !== scope.organizationId || !context.binding_id || !context.original_conversation?.session_key) {
      throw new Error('The original Main conversation owner changed. Reopen Wingman from Main.')
    }

    this.workspaceOriginalContexts.set(sessionId, context)
  }

  private async readWorkspaceHistoryWithModel(
    bridge: RendererWorkspacePort,
    connection: NonNullable<HermesGateway['workspaceConnection']>,
    sessionId: string,
    generation: number,
    signal?: AbortSignal
  ) {
    const history = await bridge.history(connection.origin, connection.scope, sessionId)
    this.requireConnectionGeneration(generation)
    signal?.throwIfAborted()
    const connectionId = connection.connectionId
    const info = await readWorkspaceResumeModel(sessionId, history.sessionId, connectionId
      ? () => hermesApiAs({ connectionId, profile: 'default' }, { path: '/api/sessions/' + encodeURIComponent(sessionId) })
      : undefined, async () => assertWorkspaceScope(await bridge.identity(connection.origin), connection.scope))

    return { history, info }
  }

  private async requestWorkspace<T>(method: string, params: Record<string, unknown>, signal?: AbortSignal): Promise<T> {
    const connection = this.workspaceConnection!
    const generation = this.connectionGeneration
    const bridge = getRendererHost()?.workspace

    if (!bridge) { throw new Error('Workspace session transport is unavailable.') }
    signal?.throwIfAborted()
    const sessionId = String(params.session_id || params.session_key || '')

    const pendingKey = JSON.stringify([new URL(connection.origin).origin, connection.scope.userId,
      connection.scope.workspaceId, connection.scope.organizationId, sessionId])

    if (method === 'weixin.work.create' || method === 'weixin.work.read' || method === 'weixin.work.qr' || method === 'weixin.work.resume' || method === 'weixin.work.cancel' || method === 'weixin.work.approve') {
      const conversationId = String(params.conversation_id || '')
      const turnId = String(params.turn_id || '')

      if (method === 'weixin.work.create') {
        if (!bridge.nativeContext || !bridge.createWeixinWork || !sessionId ||
            ((params.profile || connection.profile || 'default') === 'default' && (!bridge.ensureWingmanChat || !bridge.bindNativeContext))) {
          throw new WeixinAssignmentPreparationError('WeChat task assignment requires the current Cloud Wingman conversation.')
        }

        let wingmanSessionId = sessionId
        let context: WorkspaceMainContext | null

        try {
          if ((params.profile || connection.profile || 'default') === 'default') {
            const ensureWingmanChat = bridge.ensureWingmanChat
            const bindNativeContext = bridge.bindNativeContext

            if (!ensureWingmanChat || !bindNativeContext) { throw new Error('Cloud Wingman task assignment is unavailable.') }
            const wingman = await ensureWingmanChat(connection.origin, connection.scope)
            this.requireConnectionGeneration(generation)
            signal?.throwIfAborted()
            const canonical = wingman.profile.canonical_session

            if (!canonical?.id) { throw new Error('The canonical Wingman conversation is unavailable.') }
            wingmanSessionId = canonical.resolved_id || canonical.id
            context = await bindNativeContext(connection.origin, connection.scope, wingmanSessionId, sessionId)
          } else {
            context = await bridge.nativeContext(connection.origin, connection.scope, sessionId)
          }

          this.requireConnectionGeneration(generation)
          signal?.throwIfAborted()

          if (!context) { throw new Error('Open Wingman from the original Main conversation first.') }
          this.rememberWorkspaceOriginal(wingmanSessionId, context)
        } catch (cause) {
          throw new WeixinAssignmentPreparationError('The Cloud Wingman conversation is unavailable.', { cause })
        }

        const result = await bridge.createWeixinWork(connection.origin, connection.scope, conversationId, turnId,
          'WeChat task', String(params.text || ''), {sessionId: wingmanSessionId, bindingId: context.binding_id})

        this.requireConnectionGeneration(generation)

        return result as T
      }

      if (method === 'weixin.work.resume' || method === 'weixin.work.cancel') {
        if (!bridge.updateWeixinWork) { throw new Error('Workspace WeChat task updates are unavailable.') }
        const action = method === 'weixin.work.resume' ? 'resume' : 'cancel'
        const result = await bridge.updateWeixinWork(connection.origin, connection.scope, conversationId, turnId, action)

        this.requireConnectionGeneration(generation)

        return result as T
      }

      if (method === 'weixin.work.approve') {
        if (!bridge.approveWeixin) { throw new Error('Workspace WeChat approvals are unavailable.') }
        await bridge.approveWeixin(connection.origin, connection.scope, conversationId, turnId,
          params.proposal as WorkspaceWeixinApproval)
        this.requireConnectionGeneration(generation)

        return undefined as T
      }

      const read = method === 'weixin.work.read' ? bridge.weixinWork : bridge.weixinWorkQr

      if (!read) { throw new Error('Workspace WeChat task reads are unavailable.') }

      const result = method === 'weixin.work.read'
        ? await bridge.weixinWork!(connection.origin, connection.scope, conversationId, turnId)
        : await bridge.weixinWorkQr!(connection.origin, connection.scope, conversationId, turnId)

      this.requireConnectionGeneration(generation)

      return result as T
    }

    if (method === 'plugins.manage' && params.action === 'list') {
      if (!connection.connectionId) { throw new Error('The Cloud inventory requires an explicit connection owner.') }
      const { plugins } = await hermesApiAs<{ plugins: Array<{
        id: string; version?: string; description: string; sourceLabel: string; enabled: boolean; tools: string[]
      }> }>({ connectionId: connection.connectionId, profile: 'default' }, { path: '/api/system/plugins' })
      this.requireConnectionGeneration(generation)

      return { plugins: plugins.map(plugin => ({
        key: plugin.id,
        name: plugin.id,
        version: plugin.version ?? '',
        description: plugin.description,
        source: plugin.sourceLabel,
        status: plugin.enabled ? 'enabled' : 'disabled',
        managed: true,
        tools: plugin.enabled ? plugin.tools : []
      })) } as T
    }

    if (method === 'billing.state') {
      const schema = params.schema_version

      if (Object.keys(params).some(key => key !== 'schema_version') ||
          (schema !== 'semantier.billing.v1' && schema !== 'semantier.billing.v2')) {
        throw new Error('Billing state requires a supported schema for the active Workspace.')
      }

      const path = schema === 'semantier.billing.v2' ? '/api/billing/commerce/state' : '/api/billing/state'

      const result = await hermesApiAs<T>({ connectionId: connection.connectionId || null, profile: 'default' }, { path })
      this.requireConnectionGeneration(generation)

      return result
    }

    if (method === 'model.options') {
      if (params.query_only !== true || typeof params.query_scope !== 'string' || !params.query_scope.trim()) {
        throw new Error('Cloud model discovery requires the query-only source contract.')
      }

      const query = new URLSearchParams({query_only:'1',query_scope:params.query_scope})

      if (params.refresh === true) {query.set('refresh','1')}

      const result = await hermesApiAs<T>({connectionId:connection.connectionId || null,profile:connection.profile || 'default'},
        {path:'/api/model/options?' + query})

      this.requireConnectionGeneration(generation)

      return result
    }

    if (method === 'session.bind_original') {
      if (!bridge.bindNativeContext || (connection.profile || 'default') === 'default') {
        throw new Error('Native original-chat binding requires its Cloud owner adapter.')
      }

      const context = await bridge.bindNativeContext(connection.origin, connection.scope, sessionId, String(params.original_session_key || ''))
      this.requireConnectionGeneration(generation)
      this.rememberWorkspaceOriginal(sessionId, context)

      return context as T
    }

    if (method === 'session.create') {
      if (String(params.profile || connection.profile || 'default') === 'default') {
        const unsupported = ['model', 'provider', 'toolsets', 'reasoning_effort', 'reasoning', 'service_tier']
          .filter(key => params[key] !== undefined)

        // The composer always includes false for its default normal-speed mode.
        if (params.fast !== undefined && params.fast !== false) { unsupported.push('fast') }

        if (params.cwd_explicit === true) { unsupported.push('cwd') }

        if (params.hidden === true) { unsupported.push('hidden') }

        if (unsupported.length) { throw new Error(`Cloud Main creation uses server settings; explicit options are unavailable: ${unsupported.join(', ')}`) }

        if (!bridge.createSession) { throw new Error('Cloud Main creation is unavailable in this Desktop build.') }
        const prepared = this.protocol.prepare('session.create', params)
        const snapshot = await bridge.createSession(connection.origin, connection.scope, String(params.title || ''), String(prepared.request_id))
        this.requireConnectionGeneration(generation)
        this.rememberWorkspaceSnapshot(snapshot.sessionId, 'default', snapshot.messages, snapshot.nextCursor)

        return this.protocol.result('session.create', prepared, {
          session_id: snapshot.sessionId, stored_session_id: snapshot.sessionId, messages: workspaceTranscript(snapshot)
        }) as T
      }

      if (params.title !== 'Bot Chat' || !connection.connectionId) {
        throw new Error('Cloud creation is available only for the canonical Bot Chat.')
      }

      const target = String(params.profile || connection.profile || 'default')

      const roster = await hermesApiAs<{ profiles: Array<{ name: string }> }>(
        { connectionId: connection.connectionId, profile: 'default' }, { path: '/api/profiles' })

      this.requireConnectionGeneration(generation)

      if (!roster.profiles.some(profile => profile.name === target)) {
        throw new Error('This Native profile is unavailable in the current workspace.')
      }

      if (!bridge.ensureWingmanChat) { throw new Error('Native profile creation is unavailable in this host.') }
      const result = await bridge.ensureWingmanChat(connection.origin, connection.scope)
      this.requireConnectionGeneration(generation)

      if (result.profile.name !== target || !result.profile.canonical_session?.id) {
        throw new Error('The canonical Native profile changed during creation.')
      }

      const canonical = result.profile.canonical_session

      return { session_id: canonical.resolved_id || canonical.id, stored_session_id: canonical.id } as T
    }

    if (method === 'profiles.list') {
      if (!connection.connectionId) { throw new Error('The Cloud roster requires an explicit connection owner.') }
      const result = await hermesApiAs<T>({ connectionId: connection.connectionId, profile: 'default' }, { path: '/api/profiles' })
      this.requireConnectionGeneration(generation)

      return result
    }

    if (method === 'session.list' && params.title === 'Bot Chat') {
      if (!connection.connectionId) { throw new Error('The Cloud registry requires an explicit connection owner.') }

      const roster = await hermesApiAs<{ profiles: Array<{ name: string; canonical_session?: {
        id: string; resolved_id?: string; title?: string; root_title?: string; [key: string]: unknown
      } | null }> }>({ connectionId: connection.connectionId, profile: 'default' }, { path: '/api/profiles' })

      this.requireConnectionGeneration(generation)
      const profile = roster.profiles.find(row => row.name === params.profile)

      if (!profile) { throw new Error('This Native profile is unavailable in the current workspace.') }
      const canonical = profile.canonical_session

      if (canonical && (canonical.root_title || canonical.title) !== 'Bot Chat') {
        throw new Error('The Native Bot Chat title registry is unavailable.')
      }

      return { sessions: canonical ? [{ ...canonical, session_id: canonical.resolved_id || canonical.id }] : [], scope: 'stored' } as T
    }

    if (method === 'ping') {
      const identity = await bridge.identity(connection.origin)
      this.requireConnectionGeneration(generation)
      assertWorkspaceScope(identity, connection.scope)

      return { ok: true } as T
    }

    if (method === 'setup.status' || method === 'setup.runtime_check') {
      if (!connection.connectionId) { throw new Error('Inference readiness requires an explicit Workspace connection.') }

      const billing = await hermesApiAs<{ account_provisioning?: { inference_ready?: boolean; reason?: string | null } }>(
        { connectionId: connection.connectionId, profile: 'default' }, { path: '/api/billing/state' })

      this.requireConnectionGeneration(generation)
      signal?.throwIfAborted()
      const provisioning = billing.account_provisioning
      const ready = provisioning?.inference_ready

      if (typeof ready !== 'boolean') { throw new Error('Workspace inference readiness is unavailable.') }

      return (method === 'setup.status'
        ? { ready, provider_configured: ready }
        : { ok: ready, error: ready ? undefined : provisioning?.reason }) as T
    }

    if (method === 'session.resume' || method === 'session.activate') {
      if ((params.profile || connection.profile || 'default') !== 'default') {
        if (!bridge.nativeHistory) { throw new Error('Native Workspace history is unavailable.') }
        const snapshot = await bridge.nativeHistory(connection.origin, connection.scope, sessionId)
        this.requireConnectionGeneration(generation)
        signal?.throwIfAborted()

        if (bridge.nativeContext && !this.workspaceOriginalContexts.has(sessionId)) {
          const context = await bridge.nativeContext(connection.origin, connection.scope, sessionId)
          this.requireConnectionGeneration(generation)

          if (context) { this.rememberWorkspaceOriginal(sessionId, context) }
        }

        this.rememberWorkspaceSnapshot(sessionId, String(params.profile || connection.profile), snapshot.messages)

        return snapshot as T
      }

      const { history, info } = await this.readWorkspaceHistoryWithModel(bridge, connection, sessionId, generation, signal)
      this.requireConnectionGeneration(generation)
      signal?.throwIfAborted()
      this.rememberWorkspaceSnapshot(sessionId, 'default', history.messages, history.nextCursor)

      const running = workspacePendingRequests.has(pendingKey)

      return { resumed: history.sessionId, session_id: history.sessionId, session_key: history.sessionId,
        message_count: history.messages.length, messages: workspaceTranscript(history), running, info: { ...info, workspace_model_read_only: true },
        workspace_turn_settled: !running && history.messages.at(-1)?.role === 'assistant' } as T
    }

    if (method === 'prompt.cancel' && (params.profile || connection.profile || 'default') !== 'default') {
      if (!bridge.cancelNative) {throw new Error('Native admission cancellation requires its Cloud owner adapter.')}
      const result = await bridge.cancelNative(connection.origin, connection.scope, sessionId, String(params.admission_id || ''))
      this.requireConnectionGeneration(generation)

      return result.receipt as T
    }

    if (method === 'session.interrupt') {
      if (!bridge.interrupt) {throw new Error('Stream interruption requires its Cloud owner adapter.')}
      const pending = workspacePendingRequests.get(pendingKey)

      if (!pending) {return { cancel_requested: false } as T}
      pending.stopRequested = true
      const result = await bridge.interrupt(connection.origin, connection.scope, sessionId, pending.requestId)
      this.requireConnectionGeneration(generation)

      return result as T
    }

    if (method === 'prompt.submit') {
      const requestId = String(params.submission_id || params.request_id || '')

      if (!requestId) {throw new Error('A retained request identity is required to send a Cloud message.')}

      if (workspacePendingRequests.has(pendingKey)) {throw new Error('A Cloud request is already pending in this conversation.')}
      const pending = { owner: this, requestId, stopRequested: false }
      workspacePendingRequests.set(pendingKey, pending)

      try {
        if ((params.profile || connection.profile || 'default') !== 'default') {
          if (!bridge.sendNative) { throw new Error('Native Bot Chat submission requires its Cloud owner adapter.') }

          if (!this.workspaceOriginalContexts.has(sessionId) && bridge.nativeContext) {
            const recovered = await bridge.nativeContext(connection.origin, connection.scope, sessionId)
            this.requireConnectionGeneration(generation)
            signal?.throwIfAborted()

            if (recovered) {this.rememberWorkspaceOriginal(sessionId, recovered)}
          }

          const context = this.workspaceOriginalContexts.get(sessionId)

          if (!context) { throw new Error('Open Wingman from the original Main conversation before sending.') }
          const identity = String(params.submission_id || params.request_id || '')

          if (!identity) { throw new Error('A retained Native request identity is required.') }
          const snapshot = await bridge.sendNative(connection.origin, connection.scope, sessionId, String(params.text || ''), identity, context.binding_id)
          this.requireConnectionGeneration(generation)
          this.rememberWorkspaceSnapshot(sessionId, String(params.profile || connection.profile), snapshot.messages)
          this.workspaceEvents.dispatch({ type: 'session.replay_gap', session_id: sessionId, profile: String(connection.profile), payload: {} })

          return this.protocol.result('prompt.submit', params, snapshot.admission_receipt) as T
        }

        const identity = String(params.submission_id || params.request_id || '')

        if (!identity) { throw new Error('A retained request identity is required to send a Cloud message.') }

        if (!bridge.send) { throw new Error('Cloud Workspace message streaming is unavailable in this host.') }
        const socialPreviewOff = bridge.onSocialPreview?.(current => {
          const pendingOwner = workspacePendingRequests.get(pendingKey)

          if (generation !== this.connectionGeneration || pendingOwner?.owner !== this ||
              pendingOwner.requestId !== identity ||
              current.origin !== new URL(connection.origin).origin || current.sessionId !== sessionId ||
              current.requestIdentity !== identity || current.scope.userId !== connection.scope.userId ||
              current.scope.workspaceId !== connection.scope.workspaceId ||
              current.scope.organizationId !== connection.scope.organizationId || !bridge.respondSocialPreview) {return}

          if (current.method === 'request.cancel') {
            this.workspaceEvents.dispatch({ type:'request.cancel', session_id:sessionId, profile:'default',
              payload:{ id:current.id, reason:'interrupted' } })

            return
          }

          if (pendingOwner.stopRequested) {return}
          let settled = false
          const answer = (value: unknown) => {
            if (settled || generation !== this.connectionGeneration ||
                workspacePendingRequests.get(pendingKey) !== pendingOwner || pendingOwner.stopRequested) {return}

            settled = true
            void bridge.respondSocialPreview?.(current.id, { value: typeof value === 'string' ? value : '' }).catch(() => {})
          }
          const request: ServerRequest = {
            id: current.id, method: current.method, params: { ...current.params, session_id: sessionId },
            respond: result => answer(current.method === 'approval' ? (result.choice === 'once' ? 'once' : 'deny') : result.value),
            fail: () => answer(''), decline: () => answer('')
          }

          recordCanonicalOwner(request, connection.profile ?? 'default')

          for (const handler of this.promptHandlers) {
            if (handler(request) !== false) {return}
          }
          answer('')
        })

        const snapshot = await bridge.send(connection.origin, connection.scope, sessionId, String(params.text || ''), identity)
          .finally(() => socialPreviewOff?.())
        this.requireConnectionGeneration(generation)
        // IPC requires the completed server stream before returning real history.
        const rows = snapshot.messages.filter(message => message.role === 'user' && message.metadata?.durable_request_id === identity)

        if (snapshot.sessionId !== sessionId || rows.length !== 1) { throw new Error('The Main completion receipt is uncertain. Recover history before sending again.') }
        const rowId = Number(rows[0].messageId)
        this.rememberWorkspaceSnapshot(sessionId, 'default', snapshot.messages, snapshot.nextCursor)
        this.workspaceEvents.dispatch({ type: 'session.replay_gap', session_id: sessionId, profile: 'default', payload: {} })

        return { session_id: sessionId, submission_id: identity, status: 'terminal',
          ...(Number.isSafeInteger(rowId) && rowId > 0 ? { user_row_id: rowId } : {}) } as T
      } catch (error) {
        if (pending.stopRequested && error instanceof Error && error.message.endsWith(`${WORKSPACE_USER_STOP_ERROR}:${requestId}`))
          {throw new WorkspaceRequestStopped(requestId)}

        throw error
      } finally {
        if (workspacePendingRequests.get(pendingKey)?.owner === this && workspacePendingRequests.get(pendingKey)?.requestId === requestId)
          {workspacePendingRequests.delete(pendingKey)}
      }
    }

    throw Object.assign(new Error(`Semantier Workspace does not support Desktop operation ${method}.`), { code: -32601 })
  }

  private canonical = false
  private readonly protocol = new CanonicalDesktopProtocol()
  private readonly promptHandlers = new Set<ServerRequestHandler>()
  // A stored ID can exist in several profile islands (for example after import).
  private readonly deliveredPrompts = new Map<string, { sessionId: string; profile: string }>()
  private readonly sessionProfiles = new Map<string, Set<string>>()
  private readonly profileAliases = new Map<string, string>()
  private readonly replayProfiles = new Map<string, { sessionId: string; profile: string }>()
  private readonly displayProfiles = new Map<string, string>()
  private readonly eventRoutes = new WeakMap<GatewayEvent, string>()
  private readonly reconciledEpochs = new Set<string>()
  // Frames of an ambiguous (session, epoch) parked until its owner probes settle.
  private readonly parkedFrames = new Map<string, Array<() => void>>()
  private connectionGeneration = 0
  private nativeVoiceHistoryCycle = 0
  private nativeVoiceHistoryState?: ConnectionState

  override onRequest(handler: ServerRequestHandler): () => void {
    this.promptHandlers.add(handler)
    const off = super.onRequest(handler)

    return () => {
      this.promptHandlers.delete(handler)
      off()
    }
  }

  private deliverCanonicalPrompt(event: { type: string; session_id?: string; profile?: string; payload?: unknown }, replayed: boolean) {
    const kind = CANONICAL_PROMPT_EVENTS[event.type]
    const p = event.payload as Record<string, unknown> | undefined
    const sid = event.session_id

    if (!kind || !p || !sid || typeof p.prompt_id !== 'string') { return }
    const id = p.prompt_id
    const profile = canonicalProfile(event.profile)
    const generation = this.connectionGeneration

    if (this.deliveredPrompts.has(id)) { return }
    this.deliveredPrompts.set(id, { sessionId: sid, profile })
    const choices = Array.isArray(p.choices) ? p.choices : []

    // The question card reads one `questions[]` shape. A canonical clarify prompt is one
    // question (the shared gateway asks a batch one card at a time), so its prompt id doubles
    // as the qid that `clarify.lock` answers with (see `request` below).
    const params: Record<string, unknown> = kind === 'clarify'
      ? { session_id: sid, answers: p.answers,
          questions: Array.isArray(p.questions) ? p.questions : [{ qid: id, question: p.question, choices, multi_select: p.multi_select }] }
      : { session_id: sid, request_id: id, command: p.command, description: p.description, choices,
          allow_permanent: choices.includes('always'), edit: p.edit }

    let settled = false

    const request: ServerRequest = {
      id,
      method: kind,
      params,
      replayed,
      respond: result => {
        if (settled || generation !== this.connectionGeneration) { return }
        settled = true

        // A clarify reply without an answer (skip, Stop, cancel) is the empty answer the
        // authority records as skipped; `clarify.respond` refuses a missing field.
        const answer = kind === 'clarify'
          ? { answer: typeof result.answer === 'string' ? result.answer : '' }
          : { choice: result.choice }

        void this.request(`${kind}.respond`, { session_id: sid, profile, request_id: id, ...answer })
          .catch(() => this.recoverCanonicalPrompt(id, sid, profile, generation))
      },
      // A card this window declined (a stopped session) is not delivered: the next authoritative
      // snapshot that still lists the prompt shows it again. Only answered prompts stay deduplicated.
      fail: () => {
        if (settled) { return }
        settled = true

        if (generation === this.connectionGeneration) { this.deliveredPrompts.delete(id) }
      }
    }

    recordCanonicalOwner(request, this.displayProfiles.get(canonicalSessionKey(sid, profile)) ?? profile)

    for (const handler of this.promptHandlers) {
      if (handler(request) !== false) { return }
    }
  }

  private async recoverCanonicalPrompt(id: string, sessionId: string, profile: string, generation: number): Promise<void> {
    if (generation !== this.connectionGeneration || !this.deliveredPrompts.has(id)) { return }
    this.deliveredPrompts.delete(id)

    // A lost reply may have committed. Reopen a card only if the authority's
    // snapshot still lists it; never resend an approval from a cached event.
    try { await this.request('session.resume', { session_id: sessionId, profile }) } catch {
      // A disconnected socket will reconcile its pending prompts on reattach.
    }
  }

  override close(): void {
    this.stopWorkspacePoll()

    if (this.workspaceConnection) { this.setWorkspaceState('closed') }
    this.workspaceConnection = null
    this.connectionGeneration++
    this.deliveredPrompts.clear()
    this.sessionProfiles.clear()
    this.profileAliases.clear()
    this.retainReplayOwners()
    this.displayProfiles.clear()
    this.reconciledEpochs.clear()
    this.parkedFrames.clear()
    this.attached.clear()
    super.close()
  }

  // An epoch's owner qualifies the shared client's retained replay cursor, not this socket's
  // attachments: it lives exactly as long as that cursor, so a redial replays to the same owner.
  private retainReplayOwners(): void {
    const cursors = this.getSeqWatermarks()

    for (const [epoch, owner] of this.replayProfiles) {
      if (!(owner.sessionId in cursors)) { this.replayProfiles.delete(epoch) }
    }
  }

  override on<K extends GatewayEventName>(type: K, handler: (event: GatewayEvent<K>) => void): () => void {
    // Named listeners run before wildcard listeners in the shared client.
    // Normalize before either kind sees the prompt, including replay delivery.
    const offHttp = this.workspaceEvents.on(type, handler)
    const offNative = super.on<K>(type, event => this.deliverNormalized(event, handler as (event: GatewayEvent) => void))

    return () => { offHttp(); offNative() }
  }

  override onAny(handler: (event: GatewayEvent) => void): () => void {
    const offHttp = this.workspaceEvents.onAny(handler)
    const offNative = super.onAny(event => this.deliverNormalized(event, handler))

    return () => { offHttp(); offNative() }
  }

  private deliverNormalized(event: GatewayEvent, handler: (event: GatewayEvent) => void): void {
    const key = JSON.stringify([event.session_id, event.replay_epoch])
    // While an owner probe for this (session, epoch) runs, its frames wait and deliver in order.
    const parked = this.canonical && event.session_id ? this.parkedFrames.get(key) : undefined

    const deliver = () => {
      if (!this.canonical || this.normalizeCanonicalEvent(event)) { handler(event) }
    }

    if (parked) {
      parked.push(deliver)
    } else if (!this.canonical || this.normalizeCanonicalEvent(event)) {
      handler(event)
    } else {
      // The owner probe this frame just started may establish its route; it is the first frame parked.
      this.parkedFrames.get(key)?.push(deliver)
    }
  }


  private rememberSessionProfile(sessionId: string, profile: unknown): void {
    const profiles = this.sessionProfiles.get(sessionId) ?? new Set<string>()
    profiles.add(this.resolveSessionProfile(sessionId, profile))
    this.sessionProfiles.set(sessionId, profiles)
  }

  private resolveSessionProfile(sessionId: string, profile: unknown): string {
    return this.profileAliases.get(canonicalSessionKey(sessionId, profile)) ?? canonicalProfile(profile)
  }

  private snapshotRoute(params: Record<string, unknown>, snapshot: any): Record<string, unknown> {
    const sid = snapshot?.session_id

    if (typeof sid !== 'string') { return params }
    const previous = canonicalProfile(params.profile)
    const replayOwner = this.replayProfiles.get(snapshot.replay_epoch)
    const named = snapshot.info?.profile_name

    const profile = typeof named === 'string' && named ? named :
      replayOwner?.sessionId === sid ? replayOwner.profile : previous

    this.profileAliases.set(canonicalSessionKey(sid, previous), profile)

    if (typeof snapshot.info?.profile_id === 'string') {
      this.profileAliases.set(canonicalSessionKey(sid, snapshot.info.profile_id), profile)
    }

    const profiles = this.sessionProfiles.get(sid)
    profiles?.delete(previous)
    this.rememberSessionProfile(sid, profile)

    // The implicit route of a named launch profile and its explicit name are
    // one owner. Store retry identities under that stable name across redials.
    return profile === previous ? params : { ...params, profile }
  }

  private normalizeCanonicalEvent(event: GatewayEvent): boolean {
    if (!event.session_id) { return true }
    const owner = event.replay_epoch ? this.replayProfiles.get(event.replay_epoch) : undefined
    const profiles = this.sessionProfiles.get(event.session_id)

    let profile = owner?.sessionId === event.session_id ? owner.profile : this.eventRoutes.get(event) ??
      (profiles?.size === 1 ? profiles.values().next().value : profiles?.size ? undefined : 'default')

    if (profile === undefined) {
      this.reconcileAmbiguousEvent(event.session_id, event.replay_epoch)

      return false
    }

    profile = this.resolveSessionProfile(event.session_id, profile)
    // The renderer already understands an owner profile tag on shared-socket events.
    this.eventRoutes.set(event, profile)
    event.profile = this.displayProfiles.get(canonicalSessionKey(event.session_id, profile)) ?? profile
    recordCanonicalOwner(event, event.profile)
    this.protocol.event({ ...event, profile })

    return true
  }

  private reconcileAmbiguousEvent(sessionId: string, epoch?: string): void {
    const key = JSON.stringify([sessionId, epoch])

    if (this.reconciledEpochs.has(key)) { return }
    this.reconciledEpochs.add(key)
    this.parkedFrames.set(key, [])
    const generation = this.connectionGeneration

    // A new/unknown replay epoch cannot choose between equal stored IDs. One
    // authoritative snapshot per known owner recovers cards and establishes routes.
    const probes = [...this.sessionProfiles.get(sessionId) ?? []].map(profile =>
      this.request('session.resume', { session_id: sessionId, profile }))

    void Promise.allSettled(probes).then(results => {
      if (generation !== this.connectionGeneration) { return }
      const parked = this.parkedFrames.get(key) ?? []
      this.parkedFrames.delete(key)

      // No owner answered: a later frame probes again instead of being dropped until reconnect.
      if (!results.some(result => result.status === 'fulfilled')) {
        this.reconciledEpochs.delete(key)

        return
      }

      for (const deliver of parked) { deliver() }
    })
  }

  override async connect(wsUrl: string): Promise<void> {
    this.stopWorkspacePoll()
    this.workspaceConnection = null
    this.connectionGeneration++
    this.canonical = new URL(wsUrl).searchParams.has('native_dial')
    this.attached.clear()
    this.deliveredPrompts.clear()
    this.sessionProfiles.clear()
    this.profileAliases.clear()
    this.retainReplayOwners()
    this.displayProfiles.clear()
    this.reconciledEpochs.clear()
    this.parkedFrames.clear()

    return super.connect(wsUrl)
  }

  // Sessions attached over THIS socket. An authority subscription is per
  // transport: when routing moves a session to another socket (a profile split,
  // a redial) the new socket must resume before it may submit or respond.
  private attached = new Set<string>()

  private routeCanonicalParams(method: string, params: Record<string, unknown>): Record<string, unknown> {
    if (method === 'session.events.since' && params.profile === undefined && typeof params.replay_epoch === 'string') {
      const owner = this.replayProfiles.get(params.replay_epoch)

      // The shared client's reconnect cursor predates the new socket's
      // attachments. Never route an unknown old cursor to the launch profile.
      if (!owner || owner.sessionId !== params.session_id) { throw new Error('Replay owner unavailable; reopen the session') }
      params = { ...params, profile: owner.profile }
    }

    // Prompt callbacks carry session identity, while sibling sessions share the
    // primary socket. Keep the route learned from their successful attachment.
    const sid = params.session_id ?? params.parent_session_id

    if (typeof sid === 'string' && params.profile !== undefined) {
      params = { ...params, profile: this.resolveSessionProfile(sid, params.profile) }
    }

    const profiles = this.sessionProfiles.get(String(sid ?? ''))

    if (params.profile === undefined && profiles?.size) {
      if (profiles.size !== 1) { throw new Error('Session ID belongs to several profiles; select its owner profile before continuing') }
      const profile = profiles.values().next().value!

      if (profile !== 'default') { params = { ...params, profile } }
    }

    if (typeof sid === 'string' && ['session.resume', 'session.activate'].includes(method)) {
      // Live frames may precede the attachment ACK. Register its explicit route
      // before the await; concurrent equal-ID mounts are reconciled above.
      this.rememberSessionProfile(sid, params.profile)
    }

    return params
  }

  /** Changes on every native transport state transition, even implicit redial. */
  nativeVoiceHistoryEpoch(): string | null {
    return this.canonical && !this.workspaceConnection && this.connectionState === 'open'
      ? `${this.connectionGeneration}:${this.nativeVoiceHistoryCycle}` : null
  }

  /** Signed local AuthorityConnection only; never route this actor-private record through REST/Workspace. */
  async nativeVoiceRecords(sessionId: string, profile: string, before: { ended_at: number; epoch: string } | null,
    signal?: AbortSignal): Promise<unknown> {
    const epoch = this.nativeVoiceHistoryEpoch()
    if (epoch === null) { return null }
    const result = await this.request('session.native_voice_records', { session_id: sessionId, profile, ...(before ? { before } : {}), limit: 50 },
      DEFAULT_GATEWAY_REQUEST_TIMEOUT_MS, signal)
    if (this.nativeVoiceHistoryEpoch() !== epoch) { throw new Error('Voice history connection changed') }
    return result
  }

  override async request<T>(method: string, params: Record<string, unknown> = {}, timeoutMs?: number, signal?: AbortSignal): Promise<T> {
    if (this.workspaceConnection) { return this.requestWorkspace<T>(method, params, signal) }

    if (!this.canonical) { return super.request<T>(method, legacyParams(method, params), timeoutMs, signal) }
    const generation = this.connectionGeneration
    const deadline = Date.now() + (timeoutMs ?? DEFAULT_GATEWAY_REQUEST_TIMEOUT_MS)
    // A truncating submit (edit / regenerate / restore) is the owner's rewind, then the submit.
    const rewind = method === 'prompt.submit' ? splitRewindSubmit(params) : null

    if (rewind) {
      if (rewind.rewind) { await this.request('session.rewind', rewind.rewind, remainingRequestBudget(deadline, signal), signal) }

      return this.request<T>('prompt.submit', rewind.submit, remainingRequestBudget(deadline, signal), signal)
    }

    // A question's owner is immutable even when a second profile attaches an
    // equal stored session ID while the first card remains open.
    const promptOwner = method === 'clarify.lock' ? this.deliveredPrompts.get(String(params.request_id ?? '')) : undefined

    if (promptOwner) {
      const answer = typeof params.answer === 'string' ? params.answer : ''

      return this.request<T>('clarify.respond', { session_id: promptOwner.sessionId, profile: promptOwner.profile, request_id: params.request_id, answer }, timeoutMs, signal)
    }

    params = this.routeCanonicalParams(method, params)

    await this.attachForRequest(method, params, deadline, signal)
    this.requireConnectionGeneration(generation)
    // The attach may have identified the named launch profile behind an
    // implicit route. Its revision and generation are cached under that owner.
    params = this.routeCanonicalParams(method, params)

    let prepared = this.protocol.prepare(method, params)
    const wireMethod = this.protocol.wire(method, prepared)

    try {
      const result = await super.request<T>(wireMethod, prepared, remainingRequestBudget(deadline, signal), signal)
      this.requireConnectionGeneration(generation)

      if (['session.resume', 'session.create', 'session.activate'].includes(method)) {
        prepared = this.snapshotRoute(prepared, result)
      }

      // A settle follow-up (compress -> resume) inherits the caller's deadline and cancellation.
      const followUp = (m: string, p: Record<string, unknown>) => {
        this.requireConnectionGeneration(generation)

        return this.request(m, p, remainingRequestBudget(deadline, signal), signal)
      }

      const settled = await this.protocol.settle(method, prepared, this.protocol.result(method, prepared, result), followUp) as T
      this.requireConnectionGeneration(generation)

      if (method === 'session.resume' || method === 'session.create' || method === 'session.activate') {
        this.adoptAttachedSnapshot(settled as { session_id?: string; prompts?: Array<Record<string, unknown>> }, prepared.profile)
      }

      return settled
    } catch (error) {
      this.protocol.failure(prepared, error)
      throw error
    }
  }

  private requireConnectionGeneration(generation: number): void {
    if (generation !== this.connectionGeneration) { throw new Error('Hermes gateway connection changed; reopen the session') }
  }

  // Resume the session (and, for branch-like methods, its parent) on THIS socket before a
  // method that needs an authority subscription here.
  private async attachForRequest(method: string, params: Record<string, unknown>, deadline: number, signal?: AbortSignal): Promise<void> {
    const sid = typeof params.session_id === 'string' ? params.session_id : null

    const resume = (sessionId: string) => this.request('session.resume', {
      session_id: sessionId, defer_history: true, omit_messages: true,
      ...(params.profile ? { profile: params.profile } : {})
    }, remainingRequestBudget(deadline, signal), signal)

    if (sid && ATTACH_REQUIRED.has(method) && !this.attached.has(canonicalSessionKey(sid, params.profile))) {
      await resume(sid)
    }

    const parent = PARENT_ATTACH_REQUIRED.has(method) ? params.parent_session_id ?? params.session_id ?? params.session_key : null

    if (typeof parent === 'string' && parent && !this.attached.has(canonicalSessionKey(parent, params.profile))) {
      await resume(parent)
    }
  }

  private adoptAttachedSnapshot(settled: { session_id?: string; replay_epoch?: string; info?: { profile_name?: string }; prompts?: Array<Record<string, unknown>> }, profile?: unknown): void {
    // Prompts still open on the authority re-deliver like `open_requests` after a reconnect.
    const sid = settled.session_id

    if (sid) {
      this.attached.add(canonicalSessionKey(sid, profile))
      this.rememberSessionProfile(sid, profile)

      if (settled.info?.profile_name) {
        this.displayProfiles.set(canonicalSessionKey(sid, profile), settled.info.profile_name)
      }

      if (typeof settled.replay_epoch === 'string') {
        this.replayProfiles.set(settled.replay_epoch, { sessionId: sid, profile: canonicalProfile(profile) })
      }
    }

    for (const prompt of (settled.prompts ?? [])) {
      this.deliverCanonicalPrompt({ type: `${prompt.kind}.request`, session_id: sid, profile: canonicalProfile(profile), payload: prompt }, true)
    }
  }

  constructor() {
    super({
      closedErrorMessage: 'Hermes gateway connection closed',
      connectErrorMessage: 'Could not connect to Hermes gateway',
      createRequestId: nextId => nextId,
      notConnectedErrorMessage: GATEWAY_NOT_CONNECTED_MESSAGE,
      // The channel already answered -32603; surface the crash in devtools like the dial-failure sink.
      onRequestHandlerError: (error, request) =>
        console.error(`[gateway] server request handler crashed for ${request.method} (${request.id}):`, error),
      // The channel already answered -32601; note the missing registry in devtools.
      onUnhandledRequest: request =>
        console.warn(`[gateway] Hermes Desktop has no server-request registry for ${request.method} (${request.id})`),
      requestTimeoutMs: DEFAULT_GATEWAY_REQUEST_TIMEOUT_MS,
      socketFactory: url => {
        const parsed = new URL(url)

        if (!parsed.searchParams.has('native_dial')) {return new WebSocket(url)}
        const ticket = parsed.searchParams.get('ticket')

        if (!ticket) {throw new Error('Native gateway requires a fresh private ticket')}
        parsed.searchParams.delete('ticket')

        return new WebSocket(parsed.toString(), [CANONICAL_GATEWAY_PROTOCOL, `hermes-gateway-ticket.${ticket}`])
      }
    })
    super.onState(state => {
      if (state !== this.nativeVoiceHistoryState) {
        this.nativeVoiceHistoryState = state
        this.nativeVoiceHistoryCycle++
      }
    })
    this.onEvent(event => {
      if (!this.canonical) { return }

      if (event.type in CANONICAL_PROMPT_EVENTS) {
        this.deliverCanonicalPrompt({ ...event, profile: this.eventRoutes.get(event) }, false)
      } else if (event.type.endsWith('.settled')) {
        const id = (event.payload as { prompt_id?: unknown } | undefined)?.prompt_id

        if (typeof id === 'string') { this.deliveredPrompts.delete(id) }
      }
    })
  }
}

// Profile that profile-scoped REST settings (config/env/skills/tools/model/…)
// should target. Mirrors $activeGatewayProfile, pushed in from the store via
// setApiRequestProfile so this module needs no store import (avoids a cycle).
// Electron main consumes request.profile as request scope. Local calls whose
// REST handlers accept profile reuse the primary dashboard via ?profile=;
// unscoped handlers retain a profile backend. Remote overrides still route to
// their owning backend. Null → primary, so single-profile users are unaffected.
interface ApiRequestScope {
  profile: string | null
  connectionId: string | null
}

// This is the request authority, not a second copy in a presentation store.
export const $apiRequestScope: MapStore<ApiRequestScope> = map<ApiRequestScope>({ profile: null, connectionId: null })

export function setApiRequestProfile(profile: null | string): void {
  $apiRequestScope.setKey('profile', profile || null)
}

// An explicit scope (string or object, not `undefined`/`null`) is a user
// pointing a scope selector (Settings "Applies to", Capabilities, Messaging)
// at another profile — a visible action whose cold dial may take the pool's
// reserved foreground slot (#111651). The ambient path and the deliberate
// `null` → primary path stay untagged (main's background default) so
// hydration cannot consume that slot. The tag rides on the scope helper itself
// so no api/ helper can carry a scope without it.
export function profileScoped(profile?: null | string): { priority?: 'foreground'; profile?: string } {
  const selected = profile === undefined ? $apiRequestScope.get().profile : profile

  return {
    ...(selected ? { profile: selected } : {}),
    ...(profile == null ? {} : { priority: 'foreground' as const })
  }
}

/** A session's OWNER as a request scope: a profile belongs to ONE gateway, so
 *  a Bot on another connection is (its connection, its profile) — never the
 *  active connection with the Bot's profile name. Missing halves fall back to
 *  the ambient scope; an explicit connection — `'local'` included — overrides
 *  the ambient tag `hermesApi` spreads underneath (as capabilityScoped does). */
export interface OwnerScope {
  connectionId?: null | string
  profile?: null | string
}

export function ownerScoped(owner?: OwnerScope): { connectionId?: string; priority?: 'foreground'; profile?: string } {
  return {
    ...profileScoped(owner?.profile || undefined),
    ...(owner?.connectionId ? { connectionId: owner.connectionId } : {})
  }
}

/** An owner resolved ONCE for one operation (a recording, a voice conversation).
 *  `null` halves mean "untagged": the primary profile / the connection an
 *  untagged request lands on. They are never re-read from the ambient scope
 *  later, so a gateway/profile switch mid-operation cannot move its tail
 *  (release, transcription) to another backend. */
export interface ResolvedOwner {
  connectionId: null | string
  profile: null | string
}

/** Fill an owner's missing halves from the ambient scope, now. */
export function resolveOwnerNow(owner?: OwnerScope): ResolvedOwner {
  const ambient = $apiRequestScope.get()

  return {
    connectionId: owner?.connectionId || ambient.connectionId || null,
    profile: owner?.profile || ambient.profile || null
  }
}

/** `hermesApi` for a resolved owner: its tags are sent verbatim, with no
 *  ambient connection spread underneath. An untagged half stays untagged. A
 *  named profile is always explicit here, so it carries the foreground
 *  priority `profileScoped` gives explicit profiles (voice is user-driven). */
export function forgetWorkspaceReadScope(connectionId: string): void {
  workspaceReadScopes.delete(connectionId)
}

export function hermesApiAs<T>(owner: ResolvedOwner, request: HermesApiRequest): Promise<T> {
  const tagged = {
    ...(owner.connectionId ? { connectionId: owner.connectionId } : {}),
    ...(owner.profile ? { priority: 'foreground' as const, profile: owner.profile } : {}),
    ...request
  }

  const marker = tagged.connectionId ? workspaceReadScopes.get(tagged.connectionId) : undefined
  const workspaceScope = marker?.scope
  const host = getRendererHost()

  if (!host) { throw new Error('Renderer API transport is unavailable.') }
  const response = host.api<T>({ ...tagged, ...(workspaceScope ? { workspaceScope } : {}) })

  if (!workspaceScope) { return response }

  return response.then(result => {
    if (workspaceReadScopes.get(tagged.connectionId!) !== marker) {
      throw new Error('The Semantier account or workspace changed during this read.')
    }

    return result
  })
}

/** Profile that profile-scoped REST/WS calls should target (null → primary).
 *  Read-only twin of setApiRequestProfile for modules (e.g. voice playback)
 *  that build their own connection URLs and must stay on the same backend. */
export function getApiRequestProfile(): null | string {
  return $apiRequestScope.get().profile
}

// Registry connection serving the active gateway (null → the local pool).
// Pushed from store/gateway's setActive — the single seam BOTH
// ensureGatewayProfile and ensureGatewayAgent funnel through — so WS calls
// that dial their own backend (pluginSocket) resolve it through the SAME
// source of truth those paths maintain for $connection. That makes the plugin
// socket follow registry-agent activations too, not just profile switches.
// Same no-store-import contract as profile scope (avoids a cycle).

export function setApiRequestConnection(connectionId: null | string): void {
  $apiRequestScope.setKey('connectionId', connectionId || null)
}

// Registry connection scope for a REST request. A registered remote gateway
// owns its own state.db — cron jobs and their run sessions live THERE — so
// requests for gateway-owned data must carry the connection id for the main
// process to route them to that host (hermes:api's registry branch). Null
// resolves to no tag, keeping single-source users byte-identical; explicit
// 'local' must remain tagged when the legacy primary points elsewhere.
export function connectionScoped(): { connectionId?: string } {
  const connectionId: string | null = $apiRequestScope.get().connectionId

  return connectionId ? { connectionId } : {}
}

// Whether the window's primary connection is the local pool. Pushed from
// store/session's setConnection (same no-store-import contract as profile scope)
// so api/ helpers can name the backend an UNTAGGED request lands on without
// importing the heavy session store — which would close a module cycle
// through @/hermes.
let _apiLocalMode = false

export function setApiRequestLocalMode(local: boolean): void {
  _apiLocalMode = local
}

/** The connection an ambient (untagged) request is served by: the registry
 *  tag when one is active, else `'local'` for the local pool. Identity only —
 *  never send this as a request pin (an explicit `'local'` bypasses Electron's
 *  legacy per-profile remote overrides). */
export function ambientOwnerConnectionId(): string | undefined {
  return $apiRequestScope.get().connectionId ?? (_apiLocalMode ? 'local' : undefined)
}

/** Send a REST request to the renderer's active registry source. Request-level
 *  routing may override the active source for an explicitly-owned resource.
 *
 *  Helpers under `api/` go through here rather than calling the preload bridge
 *  directly, so the connection tag cannot be forgotten on a new one.
 *  capabilityScoped() now emits an explicit `connectionId` for EVERY object
 *  pin — `'local'` included — so a pin always overrides the ambient tag spread
 *  underneath it. (It used to omit the key for 'local', which made the pin
 *  unable to beat the ambient tag; helpers then had to bypass this wrapper.) */
export function hermesApi<T>(request: HermesApiRequest): Promise<T> {
  const tagged = { ...connectionScoped(), ...request }
  const marker = tagged.connectionId ? workspaceReadScopes.get(tagged.connectionId) : undefined
  const workspaceScope = marker?.scope
  const host = getRendererHost()

  if (!host) { throw new Error('Renderer API transport is unavailable.') }
  const response = host.api<T>({ ...tagged, ...(workspaceScope ? { workspaceScope } : {}) })

  if (!workspaceScope) { return response }

  return response.then(result => {
    if (workspaceReadScopes.get(tagged.connectionId!) !== marker) {
      throw new Error('The Semantier account or workspace changed during this read.')
    }

    return result
  })
}

// ── Capability scope: (connection, profile) routing for the Capabilities
// surface (skills / toolsets / MCP / hub / env / toolset config) ────────────
//
// A profile is not a machine-global name — it belongs to ONE gateway. The
// Capabilities surface can be pointed at any (connection, profile) pair
// (CapabilitiesView's scope selector, Bot Mode's fixedProfile/fixedConnection), so
// its REST helpers accept either the legacy string form or an explicit scope
// object:
//
//   - `undefined` / string → the legacy profile path, PLUS the active registry
//     connection tag (connectionScoped, same contract the cron helpers adopted
//     in #87882). Without the tag, a window activated onto a registered remote
//     gateway read the LOCAL pool's skills/tools/MCP — the wrong machine.
//   - `{ connectionId, profile }` → explicit pin. A non-empty connection id —
//     `'local'` INCLUDED — is sent through so Electron's registry resolver
//     owns the routing. Dropping the `'local'` pin (the pre-#91564 behavior,
//     when an absent id always meant the local pool) silently re-routes a
//     "This device" pick to the registry PRIMARY once that primary is a
//     remote/cloud/ssh gateway: the v1 fallback route treats a remote registry
//     primary as global-remote, so the explicit pin is the ONLY way back to
//     this machine (see apiRequestRegistryConnectionId in Electron main).
export type ProfileScope = undefined | null | string | { connectionId?: null | string; profile?: null | string }

export function capabilityScoped(scope?: ProfileScope): {
  connectionId?: string
  priority?: 'foreground'
  profile?: string
} {
  if (scope && typeof scope === 'object') {
    const profile = (scope.profile ?? '').trim()
    const connectionId = (scope.connectionId ?? '').trim()

    return {
      ...(profile ? { profile } : {}),
      ...(connectionId ? { connectionId } : {}),
      priority: 'foreground'
    }
  }

  return { ...profileScoped(scope), ...connectionScoped() }
}

/** Stable cache-key for a capability scope: `profile` for the ambient/legacy
 *  path, `connectionId::profile` for ANY explicit pin — `local` included. An
 *  explicit "This device" pick and the ambient path are no longer guaranteed
 *  to hit the same backend (a remote registry PRIMARY makes the ambient path
 *  remote), so sharing the bare-profile cache row between them painted one
 *  machine's config under the other's scope (AGENTS.md scope-in-key rule). */
export function profileScopeKey(scope?: ProfileScope): string {
  if (scope && typeof scope === 'object') {
    const profile = (scope.profile ?? '').trim() || 'default'
    const connectionId = (scope.connectionId ?? '').trim()

    return connectionId ? `${connectionId}::${profile}` : profile
  }

  return (scope ?? '').trim() || 'default'
}

/** Registry connection id that connection-scoped WS calls should target
 *  (null → the local pool). Read-only twin of setApiRequestConnection. */
export function getApiRequestConnection(): null | string {
  return $apiRequestScope.get().connectionId
}

// ── Session-owner pin for session-scoped REST reads (#125372) ──────────────
//
// A read of /api/sessions/{id}[/messages|/timeline|/messages/around] only
// means anything on the backend that OWNS the row. The store already resolves
// that owner (knownOwnerForSession: tile route → persisted hint → tagged row)
// and pushes the resolver here — same no-store-import seam as
// setApiRequestProfile — so read helpers stop riding the WINDOW's ambient
// connection onto a host that answers 404 "Session not found".

export interface SessionReadOwnerRoute {
  connectionId?: null | string
  profile?: null | string
  targetProfile?: null | string
}

export type SessionOwnerResolver = (sessionId: string) => SessionReadOwnerRoute | null | string | undefined

let _sessionOwnerResolver: SessionOwnerResolver | null = null

export function setSessionOwnerResolver(resolver: SessionOwnerResolver | null): void {
  _sessionOwnerResolver = resolver
}

/** The connection pin a session-scoped READ must carry for `id`, or {} when
 *  the caller already pinned a connection, no exact owner is known, or the
 *  owner is the ambient connection. Pins 'local' too (the only way back to
 *  this device when the primary is a remote registry source). When the caller
 *  named no profile, the owner's backend-facing profile rides along: the
 *  answering host resolves ?profile= against ITS OWN profiles. */
export function sessionReadOwnerPin(id: string, profile?: ProfileScope): { connectionId?: string; profile?: string } {
  if (profile && typeof profile === 'object' && String(profile.connectionId ?? '').trim()) {
    return {}
  }

  const owner = _sessionOwnerResolver?.(id)

  if (!owner || typeof owner === 'string') {
    return {}
  }

  const connectionId = String(owner.connectionId ?? '').trim()

  if (!connectionId || connectionId === (ambientOwnerConnectionId() ?? 'local')) {
    return {}
  }

  const ownerProfile = String(owner.targetProfile || owner.profile || '').trim()

  return {
    connectionId,
    ...(profile == null && ownerProfile ? { profile: ownerProfile } : {})
  }
}

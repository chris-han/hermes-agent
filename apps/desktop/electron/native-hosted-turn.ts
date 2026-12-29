import { createHash } from 'node:crypto'

import type { WorkspaceHistory, WorkspaceIdentity, WorkspaceScope } from './semantier-workspace-client'

/** Read-only source anchor from the existing signed Workspace history.
 * It is explicitly not a permit, native registration, local user token or
 * evidence that an actual original-window gesture occurred. */
export type HostedTurnReceipt = Readonly<{
  canonicalSessionId: string
  renderedSessionId: string
  requestId: string
  requestHash: string
  userMessageId: string
  assistantMessageId: string
}>

type CurrentWorkspace = Readonly<{
  identity: () => Promise<WorkspaceIdentity>
  history: (sessionId: string) => Promise<WorkspaceHistory>
}>

function fail(): never { throw new Error('Current signed native turn unavailable.') }
const identifier = /^[A-Za-z0-9_.:-]{1,200}$/
const requestPattern = /^[A-Za-z0-9_-]{1,128}$/
const sha = /^[a-f0-9]{64}$/

function assertSignedScope(actor: WorkspaceIdentity, scope: WorkspaceScope): void {
  if (!actor.authenticated || !identifier.test(scope.userId) || !identifier.test(scope.workspaceId) ||
      !identifier.test(scope.organizationId) || scope.workspaceId.includes(':') ||
      actor.user?.user_id !== scope.userId || actor.workspace?.id !== scope.workspaceId ||
      actor.organization_id !== scope.organizationId) { fail() }
  const ownerMembership = actor.membership_status, userMembership = actor.user?.membership_status
  if ((ownerMembership !== 'active' && userMembership !== 'active') ||
      (ownerMembership != null && ownerMembership !== 'active') ||
      (userMembership != null && userMembership !== 'active')) { fail() }
}

export function nativeHostedRequestHash(message: string): string {
  if (typeof message !== 'string' || !message.trim() || Buffer.byteLength(message,'utf8') > 256 * 1024) { fail() }
  return createHash('sha256').update(message,'utf8').digest('hex')
}

/** Mirrors the existing exact scoped session ID normalization; the history
 * itself comes from the server's signed owner, never renderer/worker input. */
export function readHostedTurnReceipt(history: WorkspaceHistory, scope: WorkspaceScope, sessionId: string,
  requestId: string, requestHash: string): HostedTurnReceipt {
  if (!identifier.test(sessionId) || !requestPattern.test(requestId) || !sha.test(requestHash) ||
      !identifier.test(scope.workspaceId) || scope.workspaceId.includes(':') ||
      (sessionId.includes(':') && (!sessionId.startsWith(scope.workspaceId + ':') || sessionId === scope.workspaceId + ':')) ||
      history.sessionId !== sessionId || !Array.isArray(history.messages)) { fail() }
  const matches = history.messages.flatMap((row,index) =>
    row.role === 'user' && row.metadata?.durable_request_id === requestId ? [index] : [])
  if (matches.length !== 1) { fail() }
  const user = history.messages[matches[0]]
  if (user.metadata?.durable_request_hash !== requestHash || !identifier.test(user.messageId)) { fail() }
  // Never attach a protected action to an earlier turn after the user moved
  // on. Never treat model/text instructions as a native proposal.
  const tail = history.messages.slice(matches[0]+1)
  if (tail.some(row => row.role === 'user')) { fail() }
  const replies = tail.filter(row => row.role === 'assistant' &&
    typeof (row.text ?? row.content) === 'string' && String(row.text ?? row.content).trim())
  const assistant = replies.at(-1)
  if (!assistant || !identifier.test(assistant.messageId) || assistant.messageId === user.messageId) { fail() }
  return Object.freeze({
    canonicalSessionId: sessionId.startsWith(scope.workspaceId + ':') ? sessionId : scope.workspaceId + ':' + sessionId,
    renderedSessionId: sessionId, requestId, requestHash,
    userMessageId: user.messageId, assistantMessageId: assistant.messageId,
  })
}

/** Fresh verification is a function of the existing origin-owned signed
 * client and original active stream. No cookies, bearer grants or device
 * ticket are returned. It is safe to call again at the last native send. */
export async function observeHostedTurn(client: CurrentWorkspace, scope: WorkspaceScope,
  sessionId: string, requestId: string, requestHash: string, signal: AbortSignal,
  originalStreamCurrent: () => boolean): Promise<HostedTurnReceipt> {
  function current() {
    signal.throwIfAborted()
    if (!originalStreamCurrent()) { fail() }
  }
  current()
  assertSignedScope(await client.identity(), scope)
  current()
  const receipt = readHostedTurnReceipt(await client.history(sessionId), scope, sessionId, requestId, requestHash)
  current()
  assertSignedScope(await client.identity(), scope)
  current()
  return receipt
}

export function requireSameHostedTurn(current: HostedTurnReceipt, expected: HostedTurnReceipt): void {
  if (Object.keys(current).sort().join(',') !== Object.keys(expected).sort().join(',') ||
      Object.entries(expected).some(([key,value]) => current[key as keyof HostedTurnReceipt] !== value)) { fail() }
}

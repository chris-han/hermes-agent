import type { BrowserWorkspaceRouteProps } from '@/browser-main'
import type { RendererWorkspacePort } from '@/renderer-host'

import { agentSitrepAction } from '../../../../shared/src/workspace-session'

type Chat = NonNullable<BrowserWorkspaceRouteProps['operationsTaskChat']>
type BoundOwner = Parameters<RendererWorkspacePort['history']>
type SignedOwner = { origin: BoundOwner[0]; scope: BoundOwner[1] }
type ResolveOwner = (sessionId: string, signal: AbortSignal) =>
  Promise<SignedOwner> | SignedOwner

// Core Work retains a canonical workspace:session reference. The existing
// signed transport accepts the public key and returns that key, never another
// Workspace's prefix. Keep the canonical owner reference in the Work UI.
function signedMainKey(sessionRef: string, owner: SignedOwner) {
  const prefix = owner.scope.workspaceId + ':'
  const key = sessionRef.startsWith(prefix) ? sessionRef.slice(prefix.length) : sessionRef

  if (!/^[A-Za-z0-9_.-]{1,128}$/.test(key)) {throw new Error('The original Chat is outside this Workspace.')}

  return key
}

function sameOwner(expected: SignedOwner, actual: SignedOwner) {
  if (expected.origin !== actual.origin || expected.scope.userId !== actual.scope.userId ||
      expected.scope.workspaceId !== actual.scope.workspaceId || expected.scope.organizationId !== actual.scope.organizationId) {
    throw new Error('The signed Workspace changed.')
  }
}

/** Same native signed Main history/send owner; no separate conversation,
 * profile override, model route, or effect authority. Hosts bind the exact
 * current owner independently before and after every asynchronous call. */
export function signedOperationsTaskChat(port: RendererWorkspacePort, resolveOwner: ResolveOwner): Chat | undefined {
  const send = port.send

  if (!send) {return}

  const sendBound: Chat['send'] = async (sessionId, text, requestIdentity, signal) => {
      const owner = await resolveOwner(sessionId, signal)
      const key = signedMainKey(sessionId, owner)
      const retained = await send(owner.origin, owner.scope, key, text, requestIdentity)

      sameOwner(owner, await resolveOwner(sessionId, signal))

      if (retained.sessionId !== key || retained.messages.filter(row =>
        row.role === 'user' && row.metadata?.durable_request_id === requestIdentity).length !== 1) {
        throw new Error('The original Chat did not confirm this message.')
      }

      return { ...retained, sessionId, routeSessionId: key }
      }

  return {
    async history(sessionId, signal) {
      const owner = await resolveOwner(sessionId, signal)
      const key = signedMainKey(sessionId, owner)
      const retained = await port.history(owner.origin, owner.scope, key)

      sameOwner(owner, await resolveOwner(sessionId, signal))

      if (retained.sessionId !== key) {throw new Error('The signed Chat changed.')}

      return { ...retained, sessionId, routeSessionId: key }
    },
    send: sendBound,
    async sitrep(sessionId, text, requestIdentity, signal) {
      if (!agentSitrepAction(text)) {throw new Error('Invalid SITREP request.')}

      return sendBound(sessionId, text, requestIdentity, signal)
    }
  }
}

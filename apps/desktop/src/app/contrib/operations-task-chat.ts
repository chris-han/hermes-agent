import type { BrowserWorkspaceRouteProps } from '@/browser-main'
import type { RendererWorkspacePort } from '@/renderer-host'

type Chat = NonNullable<BrowserWorkspaceRouteProps['operationsTaskChat']>
type BoundOwner = Parameters<RendererWorkspacePort['history']>
type ResolveOwner = (sessionId: string, signal: AbortSignal) =>
  Promise<{ origin: BoundOwner[0]; scope: BoundOwner[1] }> | { origin: BoundOwner[0]; scope: BoundOwner[1] }

/** Same native signed Main history/send owner; no separate conversation,
 * profile override, model route, or effect authority. Hosts bind the exact
 * current owner independently before and after every asynchronous call. */
export function signedOperationsTaskChat(port: RendererWorkspacePort, resolveOwner: ResolveOwner): Chat | undefined {
  const send = port.send

  if (!send) {return}

  return {
    async history(sessionId, signal) {
      const { origin, scope } = await resolveOwner(sessionId, signal)
      const retained = await port.history(origin, scope, sessionId)
      await resolveOwner(sessionId, signal)

      if (retained.sessionId !== sessionId) {throw new Error('The signed Chat changed.')}

      return retained
    },
    async send(sessionId, text, requestIdentity, signal) {
      const { origin, scope } = await resolveOwner(sessionId, signal)
      const retained = await send(origin, scope, sessionId, text, requestIdentity)
      await resolveOwner(sessionId, signal)

      if (retained.sessionId !== sessionId || retained.messages.filter(row =>
        row.role === 'user' && row.metadata?.durable_request_id === requestIdentity).length !== 1) {
        throw new Error('The original Chat did not confirm this message.')
      }

      return retained
    }
  }
}

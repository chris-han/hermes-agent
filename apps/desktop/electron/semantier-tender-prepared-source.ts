import { readTenderPreparedSource as readPinnedSource } from '../../shared/src/tender-prepared-source'

import type { createSemantierWorkspaceClient, WorkspaceScope } from './semantier-workspace-client'

export function readTenderPreparedSource(
  address: string,
  body: unknown,
  tender: (address: string, verb: string) => Promise<unknown>,
  client: Pick<ReturnType<typeof createSemantierWorkspaceClient>, 'readPreparedSourceDocument'>,
  scope: WorkspaceScope
) {
  return readPinnedSource(address, body, tender, async (owner, session, source) =>
    (await client.readPreparedSourceDocument(owner, session, source)).toString('base64'), scope)
}

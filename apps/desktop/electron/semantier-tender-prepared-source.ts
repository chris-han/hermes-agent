import { readTenderPreparedSource as readBoundSource } from '../../shared/src/tender-prepared-source'

import type { createSemantierWorkspaceClient, WorkspaceScope } from './semantier-workspace-client'

export async function readTenderPreparedSource(
  address: string,
  body: unknown,
  tender: (address: string, verb: string, body?: unknown) => Promise<unknown>,
  client: Pick<ReturnType<typeof createSemantierWorkspaceClient>, 'readPreparedSourceDocument'>,
  scope: WorkspaceScope
) {
  return readBoundSource(address, body, tender, async (sourceScope, session, source) =>
    (await client.readPreparedSourceDocument(sourceScope, session, source)).toString('base64'), scope)
}

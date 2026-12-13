import type { WorkspaceScope } from './workspace-session'

type TenderContext = {
  session_ref: string
  material_context_revision: number
  source_identity_ref: string
  source_hash: string
  document_name: string
  media_type: string
}

export async function readTenderPreparedSource(
  address: string,
  body: unknown,
  tender: (address: string, verb: string) => Promise<unknown>,
  readContent: (scope: WorkspaceScope, session: string, source: {
    sourceIdentityRef: string
    sourceHash: string
    mediaType: string
  }) => Promise<string>,
  scope: WorkspaceScope
) {
  const session = new URL(address, 'https://desktop.invalid').searchParams.get('session_ref') ?? ''
  const expected = body as Partial<TenderContext> | null
  const contextAddress = '/api/plugins/tender_journey/context?' + new URLSearchParams({ session_ref: session })

  const readBoundContext = async () => {
    const { context } = await tender(contextAddress, 'GET') as { context: TenderContext }

    if (context.session_ref !== scope.workspaceId + ':' + session ||
        !context.source_identity_ref || !context.source_hash || !context.document_name || !context.media_type ||
        !expected || expected.material_context_revision !== context.material_context_revision ||
        expected.source_identity_ref !== context.source_identity_ref || expected.source_hash !== context.source_hash) {
      throw new Error('The selected Tender document changed. Reopen the current source.')
    }

    return context
  }

  const context = await readBoundContext()

  const content_base64 = await readContent(scope, session, {
    sourceIdentityRef: context.source_identity_ref,
    sourceHash: context.source_hash,
    mediaType: context.media_type
  })

  await readBoundContext()

  return {
    content_base64,
    source_hash: context.source_hash,
    filename: context.document_name,
    media_type: context.media_type
  }
}

import { tenderArtifactPin } from './tender-advisory'
import type { TenderArtifactPin } from './tender-advisory'
import type { WorkspaceScope } from './workspace-session'

type TenderContext = {
  session_ref: string
  material_context_revision: number
  source_identity_ref: string
  source_hash: string
  document_name: string
  media_type: string
  report_pin?: TenderArtifactPin
}

export async function readTenderPreparedSource(
  address: string,
  body: unknown,
  tender: (address: string, verb: string, body?: unknown) => Promise<unknown>,
  readContent: (scope: WorkspaceScope, session: string, source: {
    sourceIdentityRef: string
    sourceHash: string
    mediaType: string
  }) => Promise<string>,
  scope: WorkspaceScope
) {
  const session = new URL(address, 'https://desktop.invalid').searchParams.get('session_ref') ?? ''
  const expected = body as Partial<TenderContext> | null
  const query = new URLSearchParams({ session_ref: session })
  const reportPin = expected?.report_pin && tenderArtifactPin(expected.report_pin, ['tender_review_report'])

  const readBoundContext = async () => {
    const context = reportPin
      ? await tender('/api/plugins/tender_journey/report-source?' + query, 'POST', reportPin) as TenderContext
      : (await tender('/api/plugins/tender_journey/context?' + query, 'GET') as { context: TenderContext }).context

    const bound = reportPin
      ? context.report_pin?.artifact_ref === reportPin.artifact_ref &&
        context.report_pin?.artifact_hash === reportPin.artifact_hash &&
        context.report_pin?.artifact_kind === reportPin.artifact_kind
      : expected?.material_context_revision === context.material_context_revision

    if (context.session_ref !== scope.workspaceId + ':' + session ||
        !context.source_identity_ref || !context.source_hash || !context.document_name || !context.media_type ||
        !bound || !expected ||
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

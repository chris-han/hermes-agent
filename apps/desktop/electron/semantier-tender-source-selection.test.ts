import { expect, it, vi } from 'vitest'

import { tenderPluginPath, tenderWorkspaceOperation } from '../../shared/src/tender-workspace-operation'

it('passes only the exact selected authority and PDF occurrence into the signed clause conversation', async () => {
  const scope = { userId: 'test', workspaceId: 'workspace-owned', organizationId: 'org' }
  const hash = 'sha256:' + 'a'.repeat(64)
  const pin = (artifact_kind: string) => ({ artifact_kind, artifact_ref: 'artifact:' + artifact_kind, artifact_hash: hash })
  const preparation = pin('workspace_artifact_preparation')
  const sourceSet = pin('lifecycle_artifact_binding_set')

  const citation = { preparation_purpose: 'DESIGN_SOURCE', preparation_pin: preparation,
    subject: { evidence_ref: 'evidence:' + 'b'.repeat(64) } }

  const child = 'session_page'

  const context = {
    session_ref: scope.workspaceId + ':session_owned', material_context_revision: 3,
    target_artifact_pin: pin('workspace_artifact'), preparation_pin: preparation, media_type: 'application/pdf',
    source_scope_binding_set_pin: sourceSet,
    reference_materials: [{ access_state: 'AVAILABLE', relationship: 'BOUND_DESIGN_SOURCE', provisions: [citation] }]
  }

  const graph = { ...pin('context_graph'), state: 'ADMITTED', world: { source_graph: preparation },
    assertions: [{ assertion_id: 'page:42' }, { assertion_id: 'page:43' }, { assertion_id: 'support:1' }] }

  const requests: string[] = []

  const cloud = vi.fn(async (route: string, session?: string, body?: Record<string, unknown>) => {
    if (route.endsWith('/context')) {
      return Response.json(session === child ? { ...context, session_ref: scope.workspaceId + ':' + child,
        scoped_reviews: [{ preparation_pin: preparation, scope: { kind: 'PDF_PAGE_RANGE', start: 43, end: 43 } }]
      } : context)
    }

    requests.push(route)

    if (route.endsWith('/professional-reviews')) {
      expect(body?.scope).toEqual({ kind: 'PDF_PAGE_RANGE', start: 42, end: 43 })
      expect(body?.supporting_citations).toEqual([citation])
      expect(body?.expected_source_scope_binding_set_pin).toEqual(sourceSet)

      return Response.json(graph)
    }

    expect(route).toBe('/api/sessions/' + child + '/chat')
    expect(body?.decision_context).toMatchObject({ assertion_ids: ['page:43', 'support:1'] })

    return Response.json({ session_id: child, message: 'Evidence needed',
      continuation_basis: pin('semantic_continuation_basis') })
  })

  const invoke = (occurrence: string) => tenderWorkspaceOperation(
    tenderPluginPath + '/review-clause-conversation?session_ref=session_owned', 'POST', {
      session_key: child, material_context_revision: 3, document_scope: { start: 42, end: 43 },
      review_start: 43, review_end: 43, message: 'Check the requirement', request_id: 'a'.repeat(36),
      selected_source_occurrences: [occurrence]
    }, { scope, authorize: async () => 'DEVELOPMENT', cloud }, {
      equal: (left, right) => JSON.stringify(left) === JSON.stringify(right),
      newRequestId: () => 'a'.repeat(36),
      readExport: async () => { throw new Error('Unexpected export') }
    })

  await expect(invoke('removed-occurrence')).rejects.toThrow('A selected source is no longer available')
  expect(requests).toEqual([])
  await expect(invoke(hash + ':' + citation.subject.evidence_ref)).resolves.toMatchObject({ message: 'Evidence needed' })
})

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
    assertions: [32, 40, 41, 42, 43].map(n => ({ assertion_id: 'page:' + n })).concat({ assertion_id: 'support:1' }) }

  const requests: string[] = []
  let selection = ['page:43', 'support:1']

  const cloud = vi.fn(async (route: string, session?: string, body?: Record<string, unknown>) => {
    if (route.endsWith('/context')) {
      return Response.json(session === child ? { ...context, session_ref: scope.workspaceId + ':' + child,
        scoped_reviews: [{ preparation_pin: preparation, scope: { kind: 'PDF_PAGE_RANGE', start: 43, end: 43 } }]
      } : context)
    }

    requests.push(route)

    if (route.endsWith('/professional-reviews')) {
      expect(body?.scope).toEqual({ kind: 'PDF_PAGE_RANGE', start: 32, end: 43 })
      expect(body?.supporting_citations).toEqual([citation])
      expect(body?.expected_source_scope_binding_set_pin).toEqual(sourceSet)

      return Response.json(graph)
    }

    expect(route).toBe('/api/sessions/' + child + '/chat')
    expect(body?.decision_context).toMatchObject({ assertion_ids: selection })

    return Response.json({ session_id: child, message: 'Evidence needed',
      continuation_basis: pin('semantic_continuation_basis') })
  })

  const invoke = (occurrence: string, extra?: number[]) => tenderWorkspaceOperation(
    tenderPluginPath + '/review-clause-conversation?session_ref=session_owned', 'POST', {
      session_key: child, material_context_revision: 3, document_scope: { start: 32, end: 43 },
      review_start: 43, review_end: 43, message: 'Check the requirement', request_id: 'a'.repeat(36),
      selected_source_occurrences: [occurrence], ...(extra === undefined ? {} : { supporting_original_positions: extra })
    }, { scope, authorize: async () => 'DEVELOPMENT', cloud }, {
      equal: (left, right) => JSON.stringify(left) === JSON.stringify(right),
      newRequestId: () => 'a'.repeat(36),
      readExport: async () => { throw new Error('Unexpected export') }
    })

  await expect(invoke('removed-occurrence')).rejects.toThrow('A selected source is no longer available')
  expect(requests).toEqual([])
  const valid = hash + ':' + citation.subject.evidence_ref
  await expect(invoke(valid)).resolves.toMatchObject({ message: 'Evidence needed' })
  selection = ['page:32', 'page:41', 'page:42', 'page:43', 'support:1']
  await expect(invoke(valid, [32, 41, 42])).resolves.toMatchObject({ message: 'Evidence needed' })
  const priorCalls = requests.length
  await expect(invoke(valid, [31])).rejects.toThrow('within the document range')
  await expect(invoke(valid, [41, 41])).rejects.toThrow('distinct')
  expect(requests).toHaveLength(priorCalls)
})


it('reopens only the exact selected clause outcome using its retained signed message identity', async () => {
  const scope = { userId: 'test', workspaceId: 'workspace-owned', organizationId: 'org' }
  const hash = 'sha256:' + 'a'.repeat(64)
  const basis = { artifact_kind: 'semantic_continuation_basis', artifact_ref: 'basis:prior', artifact_hash: hash }
  const preparation = { artifact_kind: 'workspace_artifact_preparation', artifact_ref: 'preparation:doc', artifact_hash: hash }
  const child = 'session_clause'
  let returnedId = '7'
  const cloud = vi.fn(async (route: string, session?: string) => {
    if (route.endsWith('/context')) {
      return Response.json({
        preparation_pin: preparation, session_ref: scope.workspaceId + ':' + session,
        clause_decision_bases: [{ message_id: 7, basis }]
      })
    }
    expect(route).toBe('/api/sessions/session_clause/messages?after_id=6&limit=1&order=oldest')
    expect(session).toBe(child)
    return Response.json({ messages: [{ message_id: returnedId, role: 'assistant', content: 'Retained conditional wording' }] })
  })
  const invoke = (pick: typeof basis) => tenderWorkspaceOperation(
    tenderPluginPath + '/clause-decision-bases?session_ref=session_owned', 'POST', { session_key: child, basis_pin: pick },
    { scope, authorize: async () => 'DEVELOPMENT', cloud }, {
      equal: (left, right) => JSON.stringify(left) === JSON.stringify(right),
      newRequestId: () => 'a'.repeat(36),
      readExport: async () => { throw new Error('Unexpected export') }
    })
  await expect(invoke(basis)).resolves.toMatchObject({ result: { basis, message_id: 7, message: 'Retained conditional wording' } })
  await expect(invoke({ ...basis, artifact_hash: 'sha256:' + 'b'.repeat(64) })).rejects.toThrow('exact retained')
  returnedId = '8'
  await expect(invoke(basis)).rejects.toThrow('exact retained')
})

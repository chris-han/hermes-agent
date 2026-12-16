import { createHash } from 'node:crypto'

import { expect, it, vi } from 'vitest'

import { tenderPluginPath, tenderWorkspaceOperation } from './semantier-tender-review'

const scope = {userId: 'oa-test', workspaceId: 'workspace-owned', organizationId: 'organization-owned'}
const suffix = '?session_ref=session_owned'

const artifact = {
  artifact_kind: 'ontology_release_bundle', artifact_ref: 'ontology-release:published', artifact_hash: 'sha256:' + 'a'.repeat(64)
}

const occurrence = 'evidence:' + 'b'.repeat(64)

it.each([occurrence, 'evidence:' + 'c'.repeat(64)])(
  'binds hosted execution to the signed source occurrence (%s)',
  async returnedOccurrence => {
    const context = {
      session_ref: scope.workspaceId + ':session_owned',
      target_artifact_pin: { artifact_ref: 'target' },
      preparation_pin: { artifact_ref: 'prepared' },
      material_context_revision: 3
    }

    const report = {
      session_ref: context.session_ref,
      organization_id: scope.organizationId,
      workspace_id: scope.workspaceId,
      admitted_advisory: {
        release_pin: artifact,
        target_evidence: { subject: { evidence_ref: returnedOccurrence } },
        execution_epoch_pin: {
          artifact_kind: 'runtime_execution_epoch',
          artifact_ref: 'runtime-execution-epoch:hosted',
          artifact_hash: 'sha256:' + 'd'.repeat(64)
        },
        rule_evaluations: [{ rule_id: 'rule:exact', outcome: 'UNKNOWN' }],
        justifications: [{ reason_code: 'missing_inputs' }]
      }
    }

    const cloud = vi.fn(async (path: string, session?: string, body?: unknown) => {
      expect(session).toBe('session_owned')

      if (path === '/api/tender-review/context') {return Response.json(context)}

      expect(path).toBe('/api/tender-review/reports')
      expect(body).toMatchObject({
        admitted_advisory: { release_pin: artifact, target_evidence_ref: occurrence },
        expected_material_context_revision: 3
      })
      expect(body).not.toHaveProperty('admitted_advisory.execution_epoch_pin')

      return Response.json(report)
    })

    const result = tenderWorkspaceOperation(tenderPluginPath + '/execute-published-pack' + suffix, 'POST', {
      release_pin: artifact,
      target_evidence_ref: occurrence,
      package: { release_pin: artifact }
    }, { scope, cloud, authorize: async () => {} })

    if (returnedOccurrence === occurrence) {
      await expect(result).resolves.toEqual({ report, execution_locus: 'hosted' })
    } else {
      await expect(result).rejects.toThrow('HOSTED_TENDER_EXECUTION_MISMATCH')
    }

    expect(cloud).toHaveBeenCalledTimes(2)
  }
)

it.each([null, 'evidence', 'justification'])('checks complete rule evidence in signed Workspace scope (difference: %s)', async (difference) => {
  const target = { target_artifact_pin: { artifact_ref: 'target' }, preparation_pin: { artifact_ref: 'prepared' } }
  const outcomes = [{ rule_id: 'rule:exact', outcome: 'UNKNOWN' }]
  const evaluations = [{ ...outcomes[0], predicate_results: [{ evidence_refs: [occurrence] }] }]

  const hostedEvaluations = difference === 'evidence'
    ? [{ ...evaluations[0], predicate_results: [{ evidence_refs: ['evidence:' + 'c'.repeat(64)] }] }]
    : evaluations

  const justifications = [{
    schema_version: 'runtime_justification.v1', result: 'UNKNOWN', reason_code: 'missing_inputs',
    rule_refs: ['rule:exact'], ir_node_refs: [], competency_refs: [], source_evidence_refs: [occurrence]
  }]
  const hostedJustifications = difference === 'justification'
    ? [{ ...justifications[0], reason_code: 'different_reason' }]
    : justifications

  const executionEpoch = {
    artifact_kind: 'runtime_execution_epoch', artifact_ref: 'runtime-execution-epoch:test',
    artifact_hash: 'sha256:' + 'd'.repeat(64)
  }

  const factsProjection = {
    artifact_kind: 'tender_observed_facts_projection_receipt', artifact_ref: 'projection:test',
    artifact_hash: 'sha256:' + 'e'.repeat(64)
  }
  const documentRevision = {
    schema_version: 'tender_document_revision_link.v1',
    predecessor_report_pin: { artifact_kind: 'tender_review_report', artifact_ref: 'report:original', artifact_hash: 'sha256:' + 'f'.repeat(64) },
    proposal_record_pin: { artifact_kind: 'tender_review_record', artifact_ref: 'record:proposal', artifact_hash: 'sha256:' + '1'.repeat(64) }
  }

  const admission = { verified: true }
  const authorize = vi.fn(async () => {})

  const native = vi.fn(async () => ({
    rule_outcomes: outcomes, rule_evaluations: evaluations, justifications, execution_epoch_pin: executionEpoch,
    facts_projection_pin: factsProjection
  }))

  const cloud = vi.fn(async (path: string, session?: string, body?: unknown) => {
    if (path === '/api/sessions?limit=500') {
      return Response.json({sessions: [{id: 'session_owned', title: 'Tender review'}]})
    }

    expect(session).toBe('session_owned')

    if (path.endsWith('/published-packs/import')) { return Response.json(admission) }

    if (path.endsWith('/context')) {
      return Response.json({ ...target, session_ref: 'workspace-owned:session_owned', material_context_revision: 6 })
    }

    expect(path).toBe('/api/tender-review/reports')
    expect(body).toMatchObject({ ...target, expected_material_context_revision: 6,
      document_revision: documentRevision,
      admitted_advisory: {
        release_pin: artifact, target_evidence_ref: occurrence, execution_epoch_pin: executionEpoch,
        facts_projection_pin: factsProjection
      } })

    return Response.json({ organization_id: scope.organizationId, workspace_id: scope.workspaceId,
      session_ref: 'workspace-owned:session_owned',
      document_revision: documentRevision,
      admitted_advisory: {
        rule_evaluations: hostedEvaluations, justifications: hostedJustifications, execution_epoch_pin: executionEpoch
      } })
  })

  const owners = { scope, authorize, cloud, native }
  const managed = await tenderWorkspaceOperation(tenderPluginPath + '/managed-session', 'GET', undefined, owners)
  expect(managed).toMatchObject({sessions: [{key: 'session_owned'}]})

  const execution = tenderWorkspaceOperation(tenderPluginPath + '/execute-published-pack' + suffix, 'POST',
    { package: { package_hash: 'digest' }, release_pin: artifact, target_evidence_ref: occurrence,
      document_revision: documentRevision }, owners)

  if (difference) {
    await expect(execution).rejects.toThrow('NATIVE_TENDER_EXECUTION_PARITY_FAILED')
  } else {
    await expect(execution).resolves.toMatchObject({ native_execution: { parity: 'MATCH', rule_outcomes: outcomes } })
  }
  expect(native).toHaveBeenCalledExactlyOnceWith('native-pack-evaluate', {
    admission, package: { package_hash: 'digest' }, release_pin: artifact, target_evidence_ref: occurrence,
    scope: { workspace_id: scope.workspaceId, organization_id: scope.organizationId }
  })
})

it('requires the signed account before forwarding a protected Tender request', async () => {
  const owners = { scope,
    authorize: vi.fn(async () => { throw new Error('Workspace changed') }),
    cloud: vi.fn(), native: vi.fn()
  }

  await expect(tenderWorkspaceOperation(tenderPluginPath + '/export' + suffix, 'POST', artifact, owners))
    .rejects.toThrow('Workspace changed')
  expect(owners.cloud).not.toHaveBeenCalled()
  expect(owners.native).not.toHaveBeenCalled()
})

it('reads Tender’s included Law Pack in signed scope without a review session', async () => {
  const dependency = { release_pin: artifact, version: '2.0.0', status: 'AVAILABLE' }
  const owners = { scope, authorize: vi.fn(async () => {}),
    cloud: vi.fn(async () => Response.json(dependency)), native: vi.fn() }

  await expect(tenderWorkspaceOperation(tenderPluginPath + '/default-law-pack', 'GET', undefined, owners))
    .resolves.toEqual(dependency)
  expect(owners.cloud).toHaveBeenCalledExactlyOnceWith('/api/tender-review/default-law-pack')
  expect(owners.authorize).toHaveBeenCalledTimes(2)
  expect(owners.native).not.toHaveBeenCalled()
})

it('reads exact admitted packs without a review session and rechecks signed scope', async () => {
  const value = { items: [{ pin: artifact, jurisdiction: 'CN', rule_sections: ['Article 33'] }] }
  const authorize = vi.fn(async () => undefined)
  const cloud = vi.fn(async () => Response.json(value))
  const owners = { scope, authorize, cloud, native: vi.fn() }
  const read = () => tenderWorkspaceOperation(tenderPluginPath + '/admitted-law-packs', 'GET', undefined, owners)

  await expect(read()).resolves.toEqual(value)
  expect(cloud).toHaveBeenCalledExactlyOnceWith('/api/tender-review/admitted-law-packs')
  expect(authorize).toHaveBeenCalledTimes(2)
  expect(owners.native).not.toHaveBeenCalled()

  authorize.mockResolvedValueOnce(undefined).mockRejectedValueOnce(new Error('Workspace changed'))
  await expect(read()).rejects.toThrow('Workspace changed')
})

it('compares saved alternatives only through the signed DEVELOPMENT owner', async () => {
  const command = { alternatives: [artifact] }
  const comparison = { status: 'COMPARED', recommended: [] }
  const authorize = vi.fn(async () => 'REAL')
  const cloud = vi.fn(async () => Response.json(comparison))
  const owners = { scope, authorize, cloud, native: vi.fn() }
  const run = () => tenderWorkspaceOperation(tenderPluginPath + '/compare-scenarios' + suffix, 'POST', command, owners)

  await expect(run()).rejects.toThrow('signed DEVELOPMENT')
  expect(cloud).not.toHaveBeenCalled()
  authorize.mockResolvedValue('DEVELOPMENT')

  await expect(run()).resolves.toEqual(comparison)
  expect(cloud).toHaveBeenCalledExactlyOnceWith('/api/tender-review/dev-scenario-comparison', 'session_owned', command)
  expect(owners.native).not.toHaveBeenCalled()
})

it('saves and reopens a comparison through the scoped Workspace owner', async () => {
  const exact = { ...artifact, artifact_kind: 'tender_scenario_comparison', artifact_ref: 'tender-scenario-comparison:exact' }
  const cloud = vi.fn(async () => Response.json({ comparison_hash: exact.artifact_hash }))
  const owners = { scope, authorize: vi.fn(async () => 'DEVELOPMENT'), cloud, native: vi.fn() }
  const invoke = (action: string, method: string, body?: unknown) =>
    tenderWorkspaceOperation(tenderPluginPath + action + suffix, method, body, owners)

  await invoke('/save-comparison', 'POST', { selected: exact })
  await invoke('/saved-comparisons', 'GET')
  await invoke('/reopen-comparison', 'POST', exact)

  expect(cloud.mock.calls).toEqual([
    ['/api/tender-review/dev-scenario-comparison/save', 'session_owned', { selected: exact }],
    ['/api/tender-review/dev-scenario-comparison', 'session_owned', undefined],
    ['/api/tender-review/dev-scenario-comparison?comparison_ref=tender-scenario-comparison%3Aexact&hash=' + encodeURIComponent(exact.artifact_hash), 'session_owned', undefined],
  ])
  expect(owners.native).not.toHaveBeenCalled()
})

it('reads and reopens exact scenarios only in the signed DEVELOPMENT workspace', async () => {
  const preview = {
    organization_id: scope.organizationId, workspace_id: scope.workspaceId,
    session_ref: 'workspace-owned:session_owned', preview_ref: 'tender-dev-preview:scenario',
    preview_hash: 'sha256:' + 'c'.repeat(64),
  }
  const scenario = { artifact_kind: 'tender_dev_preview', artifact_ref: preview.preview_ref, artifact_hash: preview.preview_hash }
  const cloud = vi.fn(async (path: string) => {
    if (path === '/api/tender-review/context') { return Response.json({ session_ref: preview.session_ref }) }
    if (path === '/api/tender-review/dev-previews') { return Response.json([preview]) }
    expect(path).toBe('/api/tender-review/dev-previews?preview_ref=tender-dev-preview%3Ascenario&hash=sha256%3A' + 'c'.repeat(64))
    return Response.json(preview)
  })
  const owners = { scope, authorize: vi.fn(async () => 'DEVELOPMENT'), cloud, native: vi.fn() }
  const read = () => tenderWorkspaceOperation(tenderPluginPath + '/scenario-history' + suffix, 'GET', undefined, owners)
  const reopen = () => tenderWorkspaceOperation(tenderPluginPath + '/reopen' + suffix, 'POST', scenario, owners)
  await expect(read()).resolves.toEqual([preview])
  await expect(reopen()).resolves.toEqual(preview)
  preview.workspace_id = 'foreign-workspace'
  await expect(reopen()).rejects.toThrow('different Workspace session')
  owners.authorize.mockResolvedValue('REAL')
  await expect(read()).resolves.toEqual([])
  await expect(reopen()).rejects.toThrow('DEVELOPMENT')
  expect(owners.native).not.toHaveBeenCalled()
})

it('reads catalog observations through the signed managed Workspace without a Tender session', async () => {
  const observation = {
    catalog_key: 'catalog', source_mode: 'LIVE', attempted_at: '2026-12-10T00:00:00Z',
    organization_id: scope.organizationId, workspace_id: scope.workspaceId,
    observation_pin: artifact
  }
  const newer = {...observation, attempted_at: '2026-12-10T00:01:00Z'}
  const review = {work_id: 'revision:exact', observation_pin: artifact}
  const series = () => Response.json({ items: [{ occurrences: [
    {result: { schema_version: 'china_law_catalog_result.v1', catalogs: [newer] }},
    {result: { schema_version: 'china_law_catalog_result.v1', catalogs: [observation], revision_work: [review] }}
  ] }] })
  const owners = { scope, authorize: vi.fn(async () => {}), cloud: vi.fn(async () => series()), native: vi.fn() }
  const read = () => tenderWorkspaceOperation(tenderPluginPath + '/catalog-coverage', 'GET', undefined, owners)

  await expect(read()).resolves.toEqual({catalogs: [newer], revision_work: [review]})
  expect(owners.cloud).toHaveBeenCalledExactlyOnceWith('/api/scheduled-work')
  expect(owners.authorize).toHaveBeenCalledTimes(2)
  expect(owners.native).not.toHaveBeenCalled()

  observation.workspace_id = 'different-workspace'
  await expect(read()).rejects.toThrow('different Workspace')
})

it('submits an exact-source documentary proposal through the signed review owner', async () => {
  const target = { ...artifact, artifact_kind: 'workspace_artifact' }
  const preparation = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }
  const head = { ...artifact, artifact_kind: 'tender_review_record' }
  const subject = { kind: 'SOURCE_OCCURRENCE', evidence_ref: occurrence }
  const response = {
    organization_id: scope.organizationId, workspace_id: scope.workspaceId, session_ref: 'workspace-owned:session_owned',
  }
  const owners = { scope, authorize: vi.fn(async () => 'DEVELOPMENT'),
    cloud: vi.fn(async () => Response.json(response)), native: vi.fn() }
  const input = {
    subject, request_id: 'request:test', cursor_ref: 'cursor:test', expected_material_context_revision: 4,
    target_artifact_pin: target, preparation_pin: preparation, expected_head_pin: head,
    proposed_replacement: 'Make the reference explicit.', user_note: '', action: 'NO_CONCERN_RAISED_IN_SCOPE',
    professional_assessment_pin: artifact,
  }
  const submit = (value: unknown) =>
    tenderWorkspaceOperation(tenderPluginPath + '/propose-documentary-change' + suffix, 'POST', value, owners)

  await expect(submit({ ...input, proposed_replacement: ' ' })).rejects.toThrow('proposed text')
  expect(owners.cloud).not.toHaveBeenCalled()
  await expect(submit(input)).resolves.toEqual(response)
  expect(owners.cloud).toHaveBeenCalledExactlyOnceWith('/api/tender-review/records', 'session_owned', {
    subject, request_id: 'request:test', idempotency_key: 'request:test', cursor_ref: 'cursor:test',
    expected_material_context_revision: 4, target_artifact_pin: target, preparation_pin: preparation,
    expected_head_pin: head, proposed_replacement: 'Make the reference explicit.', user_note: '',
    action: 'PROPOSE_CHANGE', status: 'RECORDED', requested_material: '',
  })
  expect(owners.native).not.toHaveBeenCalled()
})

it('records an exact-scope reviewer disposition from the signed current context', async () => {
  const target = { ...artifact, artifact_kind: 'workspace_artifact' }
  const preparation = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }
  const head = { ...artifact, artifact_kind: 'tender_review_record' }
  const subject = { kind: 'SOURCE_OCCURRENCE', source_block_ref: 'block:one', evidence_ref: occurrence,
    selector_hash: 'sha256:' + 'b'.repeat(64) }
  const current = { session_ref: 'workspace-owned:session_owned', cursor_ref: 'cursor:current',
    material_context_revision: 7, target_artifact_pin: target, preparation_pin: preparation,
    source_items: [{ subject }],
    record_head_pins: [head], records: [{ record_ref: head.artifact_ref, record_hash: head.artifact_hash, subject }] }
  const record = { organization_id: scope.organizationId, workspace_id: scope.workspaceId,
    session_ref: current.session_ref, target_artifact_pin: target, subject, action: 'RECORD_CONCERN' }
  const cloud = vi.fn(async (path: string, session?: string, body?: unknown) => {
    expect(session).toBe('session_owned')
    if (path === '/api/tender-review/context') {
      return Response.json(current)
    }
    expect(path).toBe('/api/tender-review/records')
    expect(body).toEqual({
      request_id: 'review:one', idempotency_key: 'review:one', cursor_ref: current.cursor_ref,
      expected_material_context_revision: current.material_context_revision,
      target_artifact_pin: target, preparation_pin: preparation, subject, expected_head_pin: head,
      status: 'RECORDED', action: 'RECORD_CONCERN', user_note: 'Check this occurrence.',
      proposed_replacement: '', requested_material: ''
    })
    return Response.json(record)
  })
  const owners = { scope, authorize: vi.fn(async () => 'DEVELOPMENT'), cloud, native: vi.fn() }
  const input = { request_id: 'review:one', subject, expected_head_pin: head, action: 'RECORD_CONCERN',
    user_note: 'Check this occurrence.', proposed_replacement: '', requested_material: '' }

  await expect(tenderWorkspaceOperation(tenderPluginPath + '/save-review-record' + suffix, 'POST', input, owners))
    .resolves.toEqual(record)
  expect(cloud).toHaveBeenCalledTimes(2)
  expect(owners.native).not.toHaveBeenCalled()

  await expect(tenderWorkspaceOperation(tenderPluginPath + '/save-review-record' + suffix, 'POST',
    { ...input, action: 'APPROVE' }, owners)).rejects.toThrow('unsupported review action')
})

it('creates a documentary review report through the existing scoped report owner', async () => {
  const target = { ...artifact, artifact_kind: 'workspace_artifact' }
  const preparation = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }
  const recordPin = { ...artifact, artifact_kind: 'tender_review_record', artifact_ref: 'record:exact' }
  const secondPin = { ...recordPin, artifact_ref: 'record:second' }
  const subject = { kind: 'SOURCE_OCCURRENCE', source_block_ref: 'block:one', evidence_ref: occurrence,
    selector_hash: 'sha256:' + 'b'.repeat(64) }
  const current = { session_ref: 'workspace-owned:session_owned', material_context_revision: 7,
    target_artifact_pin: target, preparation_pin: preparation, documentary_report_head_pins: [recordPin, secondPin] }
  const record = { organization_id: scope.organizationId, workspace_id: scope.workspaceId,
    session_ref: current.session_ref, target_artifact_pin: target, preparation_pin: preparation, subject }
  const report = { organization_id: scope.organizationId, workspace_id: scope.workspaceId,
    session_ref: current.session_ref, target_artifact_pin: target, preparation_pin: preparation,
    review_record_pins: [recordPin, secondPin] }
  const cloud = vi.fn(async (path: string, session?: string, body?: unknown) => {
    expect(session).toBe('session_owned')
    if (path === '/api/tender-review/records/record%3Aexact?hash=' + recordPin.artifact_hash) {
      return Response.json(record)
    }
    if (path === '/api/tender-review/context') {
      return Response.json(current)
    }
    expect(path).toBe('/api/tender-review/reports')
    expect(body).toMatchObject({ target_artifact_pin: target, preparation_pin: preparation,
      review_record_pins: [recordPin, secondPin], expected_material_context_revision: 7, episode_pin: null })
    return Response.json(report)
  })
  const owners = { scope, authorize: vi.fn(async () => 'DEVELOPMENT'), cloud, native: vi.fn() }

  await expect(tenderWorkspaceOperation(tenderPluginPath + '/report' + suffix, 'POST', recordPin, owners))
    .resolves.toEqual(report)
  expect(cloud).toHaveBeenCalledTimes(3)
  expect(owners.native).not.toHaveBeenCalled()
})

it('saves a manual successor report without running the native evaluator', async () => {
  const target = { ...artifact, artifact_kind: 'workspace_artifact' }
  const preparation = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }
  const documentRevision = {
    schema_version: 'tender_document_revision_link.v1',
    predecessor_report_pin: { ...artifact, artifact_kind: 'tender_review_report' },
    proposal_record_pin: { ...artifact, artifact_kind: 'tender_review_record' }
  }
  const current = { session_ref: 'workspace-owned:session_owned', material_context_revision: 8,
    target_artifact_pin: target, preparation_pin: preparation, documentary_report_head_pins: [] }
  const status = 'UNAVAILABLE_NO_ELIGIBLE_LAW_PACK'
  const report = { schema_version: 'tender_review_report.v3', organization_id: scope.organizationId,
    workspace_id: scope.workspaceId, session_ref: current.session_ref,
    target_artifact_pin: target, preparation_pin: preparation, review_record_pins: [],
    document_revision: documentRevision, legal_verification_status: status,
    admitted_advisory: null, episode_pin: null }
  let response = report
  const cloud = vi.fn(async (path: string, session?: string, body?: unknown) => {
    expect(session).toBe('session_owned')
    if (path === '/api/tender-review/context') {
      return Response.json(current)
    }
    expect(path).toBe('/api/tender-review/reports')
    expect(body).toMatchObject({ target_artifact_pin: target, preparation_pin: preparation,
      review_record_pins: [], expected_material_context_revision: 8, episode_pin: null,
      document_revision: documentRevision, legal_verification_status: status })
    return Response.json(response)
  })
  const owners = { scope, authorize: vi.fn(async () => 'DEVELOPMENT'), cloud, native: vi.fn() }
  const path = tenderPluginPath + '/save-revision-report' + suffix
  const command = { document_revision: documentRevision, legal_verification_status: status }

  await expect(tenderWorkspaceOperation(path, 'POST', {
    ...command, legal_verification_status: 'EVALUATED',
  }, owners)).rejects.toThrow('non-evaluated legal status')
  expect(cloud).not.toHaveBeenCalled()
  await expect(tenderWorkspaceOperation(path, 'POST', command, owners)).resolves.toEqual(report)
  response = { ...report, legal_verification_status: 'EVALUATED' }
  await expect(tenderWorkspaceOperation(path, 'POST', command, owners))
    .rejects.toThrow('does not match the requested manual revision')
  expect(owners.native).not.toHaveBeenCalled()
})

it('starts a clause conversation using only an exact source and a session-only target', async () => {
  const child = 'session_1234567890ab'
  const childRef = scope.workspaceId + ':' + child
  const workspaceScope = { organization_id: scope.organizationId, workspace_id: scope.workspaceId }
  const target = { ...artifact, artifact_kind: 'workspace_artifact' }
  const preparation = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }
  const subject = { kind: 'SOURCE_OCCURRENCE', evidence_ref: occurrence }
  const nativeScope = { kind: 'DOCX_BODY_PARAGRAPH_RANGE', start: 4, end: 4 }
  const parent = {
    session_ref: scope.workspaceId + ':session_owned', material_context_revision: 7,
    target_artifact_pin: target, preparation_pin: preparation,
    source_items: [{ subject, native_scope: nativeScope }]
  }
  const head = { binding_set_ref: 'binding-set:shared', binding_set_hash: artifact.artifact_hash, revision: 6,
    entries: [{ artifact_pin: { ...target, artifact_ref: 'artifact:incumbent' }, preparation_pin: preparation }] }
  const childContext = { session_ref: childRef, cursor_ref: 'cursor:child', material_context_revision: 2, target_artifact_pin: target, preparation_pin: preparation }
  const requestId = '7b53fe5b-fbd9-44cf-bec2-180310b66c55'
  const cloud = vi.fn(async (path: string, session?: string, body?: unknown, method?: string) => {
    if (path === '/api/tender-review/context') { return Response.json(session === child ? childContext : parent) }
    if (path === '/api/sessions') {
      expect(body).toEqual({ friendlyId: 'session_desktop_' + requestId, label: 'Review paragraph 4' })
      return Response.json({ sessionKey: child })
    }
    expect(session).toBe(child)
    if (path === '/api/workbench/artifacts') {
      return Response.json({ ...workspaceScope, cursor_ref: 'cursor:child', material_context_revision: 1,
        material_projection_hash: artifact.artifact_hash, collection_revision: 3, runtime_target: head, workspace_runtime_target_head: head })
    }
    if (path === '/api/workbench/artifact-bindings/RUNTIME/TARGET') {
      expect(method).toBe('PUT')
      expect(body).toMatchObject({ binding_scope: 'SESSION', cursor_ref: 'cursor:child',
        expected_binding_set_revision: 6, artifact_pin: target, preparation_pin: preparation })
      return Response.json({})
    }
    expect(path).toBe('/api/tender-review/professional-reviews')
    expect(body).toMatchObject({ mode: 'SOURCE_CONTEXT_ONLY', scope: nativeScope, request_id: requestId })
    return Response.json({ ...workspaceScope, session_ref: childRef, preparation_pin: preparation })
  })
  const owners = { scope, authorize: vi.fn(async () => 'DEVELOPMENT'), cloud }
  const start = (material_context_revision: number) => tenderWorkspaceOperation(
    tenderPluginPath + '/start-clause-conversation' + suffix, 'POST',
    { subject, material_context_revision, request_id: requestId }, owners
  )
  await expect(start(6)).rejects.toThrow('document review changed')
  expect(cloud).toHaveBeenCalledTimes(1)
  await expect(start(7)).resolves.toMatchObject({ session_ref: child })
})

it('sends only selected independent retained clauses through protected Chat', async () => {
  const report = { ...artifact, artifact_kind: 'tender_review_report', artifact_ref: 'report:one' }
  const preparation = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }
  const parents = ['one', 'two'].map(id => ({
    ...artifact, artifact_kind: 'semantic_continuation_basis', artifact_ref: 'basis:' + id
  }))
  const formation = { ...artifact, artifact_kind: 'continuation_working_context_formation' }
  const signed = { organization_id: scope.organizationId, workspace_id: scope.workspaceId,
    session_ref: scope.workspaceId + ':session_owned' }
  const context = { ...signed, preparation_pin: preparation, material_context_revision: 3,
    document_decision_contributions: { [report.artifact_ref]: parents.map((basis, index) => ({ basis, session_key: 'clause_' + index })) } }
  const cloud = vi.fn(async (path: string, session?: string, body?: unknown) => {
    expect(session).toBe('session_owned')
    if (path === '/api/tender-review/context') {
      return Response.json(context)
    }
    if (path.startsWith('/api/tender-review/reports/')) {
      return Response.json({ ...signed, preparation_pin: preparation })
    }
    expect(path).toBe('/api/sessions/session_owned/chat')
    expect(body).toMatchObject({ message: 'Compare the obligations', decision_context: { parent_bases: parents } })
    return Response.json({ session_id: 'session_owned', message: 'Provisional.', continuation_basis: parents[0],
      decision_context_formation: formation })
  })
  const run = (parent_bases: typeof parents) => tenderWorkspaceOperation(
    tenderPluginPath + '/combine-clause-conversations' + suffix, 'POST',
    { report, parent_bases, material_context_revision: 3, message: 'Compare the obligations',
      request_id: '7b53fe5b-fbd9-44cf-bec2-180310b66c55' }, { scope, authorize: async () => 'DEVELOPMENT', cloud }
  )
  await expect(run([parents[0], parents[0]])).rejects.toThrow('independent')
  expect(cloud).toHaveBeenCalledTimes(2)
  await expect(run(parents)).resolves.toEqual({ message: 'Provisional.', continuation_basis: parents[0], formation })
})

it('selects first-review bases from exact signed clause conversations without requiring a report', async () => {
  const preparation = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }
  const parents = ['one', 'two'].map(id => ({
    ...artifact, artifact_kind: 'semantic_continuation_basis', artifact_ref: 'basis:' + id
  }))
  const keys = ['session_clause_a', 'session_clause_b']
  const cloud = vi.fn(async (path: string, session?: string, body?: unknown) => {
    if (path === '/api/tender-review/context') {
      const index = keys.indexOf(session ?? '')
      return Response.json({
        session_ref: scope.workspaceId + ':' + session,
        preparation_pin: preparation, material_context_revision: 3,
        clause_decision_bases: index < 0 ? [] : [{ basis: parents[index], message_id: index + 1 }]
      })
    }
    expect(path).toBe('/api/sessions/session_owned/chat')
    expect(body).toMatchObject({ decision_context: { parent_bases: parents } })
    return Response.json({ session_id: 'session_owned', message: 'Proposed review.',
      continuation_basis: parents[0],
      decision_context_formation: { ...artifact, artifact_kind: 'continuation_working_context_formation' } })
  })
  const run = (parent_bases: typeof parents) => tenderWorkspaceOperation(
    tenderPluginPath + '/combine-clause-conversations' + suffix, 'POST',
    { session_keys: keys, parent_bases, material_context_revision: 3, message: 'Compare the clauses',
      request_id: '7b53fe5b-fbd9-44cf-bec2-180310b66c55' }, { scope, authorize: async () => 'DEVELOPMENT', cloud }
  )
  await expect(run([...parents].reverse())).rejects.toThrow('no longer available')
  expect(cloud.mock.calls.every(([path]) => path === '/api/tender-review/context')).toBe(true)
  await expect(run(parents)).resolves.toMatchObject({ message: 'Proposed review.' })
})

it('uses the same prepared-document graph request for independent bounded clause reviews', async () => {
  const target = { ...artifact, artifact_kind: 'workspace_artifact' }
  const prep = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }
  const basis = { ...artifact, artifact_kind: 'semantic_continuation_basis' }
  const graph = { ...artifact, artifact_ref: 'context_graph:joint' }
  const parentKey = 'session_owned'
  const anchors: Record<string, number> = { session_clause_a: 4, session_clause_b: 6 }
  const bodies: unknown[] = []
  const cloud = vi.fn(async (path: string, key?: string, body?: unknown) => {
    if (path === '/api/tender-review/context') {
      const anchor = anchors[key ?? '']
      return Response.json({ session_ref: scope.workspaceId + ':' + key, target_artifact_pin: target,
        preparation_pin: prep, material_context_revision: 2, cursor_ref: 'cursor:parent',
        scoped_reviews: anchor ? [{ scope: { kind: 'DOCX_BODY_PARAGRAPH_RANGE', start: anchor, end: anchor },
          preparation_pin: prep }] : [] })
    }
    if (path === '/api/tender-review/professional-reviews') {
      expect(key).toBe(parentKey)
      bodies.push(body)
      return Response.json({ ...graph, state: 'ADMITTED', world: { source_graph: prep },
        assertions: [4, 6, 8].map(position => ({ assertion_id: 'paragraph:' + position })) })
    }
    expect(path).toBe('/api/sessions/' + key + '/chat')
    expect(body).toMatchObject({ decision_context: {
      context_graph: { artifact_kind: 'context_graph', artifact_ref: graph.artifact_ref, artifact_hash: graph.artifact_hash },
      assertion_ids: key === 'session_clause_a' ? ['paragraph:4'] : ['paragraph:6', 'paragraph:8']
    } })
    return Response.json({ session_id: key, message: 'Advisory review.', continuation_basis: basis })
  })
  const run = (session_key: string, review_start: number, review_end: number) =>
    tenderWorkspaceOperation(tenderPluginPath + '/review-clause-conversation' + suffix, 'POST', {
      session_key, review_start, review_end, material_context_revision: 2,
      document_scope: { start: 4, end: 9 }, message: 'Review these clauses',
      request_id: session_key === 'session_clause_a'
        ? '7b53fe5b-fbd9-44cf-bec2-180310b66c55'
        : '7b53fe5b-fbd9-44cf-bec2-180310b66c56'
    }, { scope, authorize: async () => 'DEVELOPMENT', cloud })
  await expect(run('session_clause_a', 5, 9)).rejects.toThrow('saved clause anchor')
  expect(bodies).toHaveLength(0)
  await expect(run('session_clause_a', 4, 4)).resolves.toMatchObject({ basis })
  await expect(run('session_clause_b', 6, 8)).resolves.toMatchObject({ basis })
  expect(bodies).toHaveLength(2)
  expect(bodies[0]).toEqual(bodies[1])
})

it.each(['exact', 'wrong pin', 'wrong scope', 'native automation'])(
  'preserves signed documentary report export bytes (%s)',
  async variant => {
    const reportPin = {
      artifact_kind: 'tender_review_report',
      artifact_ref: 'tender-review-report:retained',
      artifact_hash: 'sha256:' + 'a'.repeat(64)
    }
    const wire = JSON.stringify({
      schema_version: 'tender_review_report.v1',
      report_ref: reportPin.artifact_ref,
      report_hash: variant === 'wrong pin' ? 'sha256:' + 'b'.repeat(64) : reportPin.artifact_hash,
      coverage: variant === 'native automation' ? 'ADMITTED_SOURCE_SCOPED_ADVISORY' : 'SOURCE_GROUNDED_ADVICE_RECORDED_NATIVE_INSPECTION_NOT_RUN',
      workspace_id: variant === 'wrong scope' ? 'workspace-foreign' : scope.workspaceId,
      organization_id: scope.organizationId,
      session_ref: scope.workspaceId + ':session_owned',
      records: []
    }) + '\n'
    const cloud = vi.fn(async () => new Response(wire, { headers: { 'Content-Type': 'application/json' } }))
    const authorize = vi.fn(async () => 'DEVELOPMENT')
    const result = tenderWorkspaceOperation(tenderPluginPath + '/export-report-json' + suffix,
      'POST', reportPin, { scope, cloud, authorize })
    if (variant === 'exact') {
      await expect(result).resolves.toEqual({
        content_base64: Buffer.from(wire).toString('base64'),
        content_hash: 'sha256:' + createHash('sha256').update(wire).digest('hex'),
        media_type: 'application/json',
        filename: 'tender-review-' + 'a'.repeat(16) + '.json'
      })
      expect(authorize).toHaveBeenCalledTimes(2)
    } else {
      await expect(result).rejects.toThrow(/does not match|different Workspace/)
    }
    expect(cloud).toHaveBeenCalledExactlyOnceWith(
      '/api/tender-review/reports/' + encodeURIComponent(reportPin.artifact_ref) + '/export?hash=' + reportPin.artifact_hash,
      'session_owned'
    )
  }
)

it('admits the exact selected paragraph in its original session without submitting Chat', async () => {
  const target = { ...artifact, artifact_kind: 'workspace_artifact' }
  const prep = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }
  const ir = { ...artifact, artifact_kind: 'canonical_source_ir' }
  const paragraph = { kind: 'DOCX_BODY_PARAGRAPH_RANGE', start: 4, end: 4 }
  const subject = { kind: 'SOURCE_OCCURRENCE', evidence_ref: occurrence, selector_hash: artifact.artifact_hash }
  const context = {
    session_ref: scope.workspaceId + ':session_owned',
    cursor_ref: 'cursor:original', material_context_revision: 8,
    target_artifact_pin: target, preparation_pin: prep, canonical_source_ir_pin: ir,
    source_identity_ref: 'source:original', source_hash: 'd'.repeat(64), source_version: null,
    source_items: [{ subject, native_scope: paragraph }]
  }
  const graphPin = { ...artifact, artifact_kind: 'context_graph', artifact_ref: 'context_graph:original' }
  let returnedAssertion = 'paragraph:5'
  const cloud = vi.fn(async (path: string, key?: string, body?: unknown) => {
    expect(key).toBe('session_owned')
    if (path === '/api/tender-review/context') {return Response.json(context)}

    expect(path).toBe('/api/tender-review/professional-reviews')
    expect(body).toMatchObject({
      schema_version: 'tender_document_decision_context_command.v1', mode: 'DOCUMENT_DECISION_CONTEXT',
      cursor_ref: context.cursor_ref, expected_material_context_revision: 8,
      target_artifact_pin: target, preparation_pin: prep, canonical_source_ir_pin: ir,
      source_identity_ref: context.source_identity_ref, source_hash: context.source_hash,
      source_version: null, scope: paragraph
    })
    return Response.json({
      ...graphPin, organization_id: scope.organizationId, workspace_id: scope.workspaceId,
      state: 'ADMITTED', world: { source_graph: prep },
      assertions: [{ assertion_id: returnedAssertion }]
    })
  })
  const run = (selection = subject, revision = 8) => tenderWorkspaceOperation(
    tenderPluginPath + '/admit-clause-context' + suffix, 'POST',
    { subject: selection, material_context_revision: revision }, { scope, authorize: async () => {}, cloud }
  )

  await expect(run(subject, 7)).rejects.toThrow(/document review changed/i)
  await expect(run({ ...subject, evidence_ref: 'evidence:other' })).rejects.toThrow(/exact prepared DOCX paragraph/i)
  expect(cloud.mock.calls.map(([path]) => path)).toEqual(['/api/tender-review/context', '/api/tender-review/context'])
  await expect(run()).rejects.toThrow(/selected paragraph/i)

  cloud.mockClear()
  returnedAssertion = 'paragraph:4'
  await expect(run()).resolves.toEqual({
    decisionContext: {
      sessionId: 'session_owned', selection: {
        context_graph: graphPin, assertion_ids: ['paragraph:4'],
        bounds: {
          max_candidates: 2, max_items: 128, max_payload_bytes: 16384, max_context_tokens: 16384,
          max_event_steps: 64, max_closure_bytes: 65536, max_retrieval_latency_ms: 5000
        }
      }
    }
  })
  expect(cloud.mock.calls.map(([path]) => path)).toEqual([
    '/api/tender-review/context', '/api/tender-review/professional-reviews'
  ])
})

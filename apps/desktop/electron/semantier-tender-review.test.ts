import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, it, vi } from 'vitest'

import { tenderWorkspaceOperation as sharedTenderWorkspaceOperation } from '../../shared/src/tender-workspace-operation'

import { tenderPluginPath, tenderWorkspaceOperation, tenderWorkspaceRequest } from './semantier-tender-review'

const scope = {userId: 'oa-test', workspaceId: 'workspace-owned', organizationId: 'organization-owned'}
const suffix = '?session_ref=session_owned'

const artifact = {
  artifact_kind: 'ontology_release_bundle', artifact_ref: 'ontology-release:published', artifact_hash: 'sha256:' + 'a'.repeat(64)
}

const occurrence = 'evidence:' + 'b'.repeat(64)

it('passes the exact PDF page assertion into the signed clause conversation', async () => {
  const preparation = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }
  const pdf = { ...artifact, artifact_kind: 'workspace_artifact' }
  const child = 'session_page'

  const context = {
    session_ref: scope.workspaceId + ':session_owned', material_context_revision: 3,
    target_artifact_pin: pdf, preparation_pin: preparation, media_type: 'application/pdf'
  }

  const graph = { ...artifact, state: 'ADMITTED', world: { source_graph: preparation },
    assertions: [{ assertion_id: 'page:42' }, { assertion_id: 'page:43' }] }

  const cloud = vi.fn(async (path: string, session?: string, body?: Record<string, unknown>) => {
    if (path.endsWith('/context')) {
      return Response.json(session === child ? { ...context, session_ref: scope.workspaceId + ':' + child,
        scoped_reviews: [{ preparation_pin: preparation, scope: { kind: 'PDF_PAGE_RANGE', start: 43, end: 43 } }]
      } : context)
    }

    if (path.endsWith('/professional-reviews')) {
      expect(body?.scope).toEqual({ kind: 'PDF_PAGE_RANGE', start: 42, end: 43 })

      return Response.json(graph)
    }

    expect(path).toBe('/api/sessions/' + child + '/chat')
    expect(body?.decision_context).toMatchObject({ assertion_ids: ['page:43'] })

    return Response.json({ session_id: child, message: 'Evidence needed',
      continuation_basis: { ...artifact, artifact_kind: 'semantic_continuation_basis' } })
  })

  const result = await sharedTenderWorkspaceOperation(tenderPluginPath + '/review-clause-conversation' + suffix, 'POST', {
    session_key: child, material_context_revision: 3, document_scope: { start: 42, end: 43 },
    review_start: 43, review_end: 43, message: 'Check the requirement', request_id: 'a'.repeat(36)
  }, { scope, authorize: async () => 'DEVELOPMENT', cloud }, {
    equal: (left, right) => JSON.stringify(left) === JSON.stringify(right),
    newRequestId: () => 'a'.repeat(36),
    readExport: async () => { throw new Error('Unexpected export') }
  })

  expect(result).toMatchObject({ message: 'Evidence needed' })
})

it('keeps Tender UI requests within the scoped plugin path after shared sign-in', () => {
  const pluginDir = resolve(dirname(fileURLToPath(import.meta.url)),
    '../../../semantier-runtime/src/plugins/tender_journey/desktop')

  const plugin = readFileSync(resolve(pluginDir, 'plugin.js'), 'utf8')
  expect(plugin).not.toMatch(/from ['"]\.\//)

  expect(plugin).toContain('useTenderApi(cloudOrigin, managed, session, rest)')
  expect(plugin).toContain("new URL('/api/plugins/tender_journey' + path, cloudOrigin)")
  expect(plugin).toContain("if (managed && session) operation.searchParams.set('session_ref', session)")
  expect(plugin).toContain('if (token === generation.current) setBusy(false)')
})

it('routes Tender through the registered Cloud identity while deriving and rechecking its Workspace scope', async () => {
  const identity = { authenticated: true, organization_id: scope.organizationId,
    user: { user_id: scope.userId, workspace_id: scope.workspaceId }, workspace: { id: scope.workspaceId }, dataset_type: 'DEVELOPMENT' }

  const cloud = vi.fn(async (path: string, receivedScope: typeof scope) => {
    expect(receivedScope).toEqual(scope)
    expect(path).toBe('/api/sessions?limit=500')

    return Response.json({ sessions: [{ id: 'session_owned', title: 'Tender review' }] })
  })

  const client = { identity: vi.fn(async () => identity), readPreparedSourceDocument: vi.fn(), tender: cloud }

  const result = await tenderWorkspaceRequest({
    origin: 'https://cloud.semantier.cn/', path: tenderPluginPath + '/managed-session',
    isRegisteredOrigin: origin => origin === 'https://cloud.semantier.cn',
    client: vi.fn(() => client), native: vi.fn()
  })

  expect(result).toMatchObject({ scope: { user_id: scope.userId, workspace_id: scope.workspaceId,
    organization_id: scope.organizationId }, sessions: [{ key: 'session_owned' }] })
  expect(client.identity).toHaveBeenCalledTimes(4)
  expect(cloud).toHaveBeenCalledExactlyOnceWith('/api/sessions?limit=500', scope, undefined, undefined)
})

it('refuses unregistered origins and signed-out Cloud sessions before Tender reads', async () => {
  const client = vi.fn(() => ({
    identity: vi.fn(async () => ({ authenticated: false })), readPreparedSourceDocument: vi.fn(), tender: vi.fn()
  }))

  const request = (origin: string, isRegisteredOrigin: (value: string) => boolean) => tenderWorkspaceRequest({
    origin, path: tenderPluginPath + '/managed-session', isRegisteredOrigin, client, native: vi.fn()
  })

  await expect(request('https://attacker.example', () => false)).rejects.toThrow('registered Semantier Cloud account')
  expect(client).not.toHaveBeenCalled()
  await expect(request('https://cloud.semantier.cn', () => true)).rejects.toMatchObject({ code: 'SEMANTIER_CLOUD_AUTH_REQUIRED' })
})

it.each([null, 'evidence', 'justification', 'revision'])('checks signed Workspace rule evidence and revision pins (%s)', async (difference) => {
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

  const documentRevision = difference === 'revision' ? {
    schema_version: 'tender_document_revision_link.v1',
    predecessor_report_pin: { ...artifact, artifact_kind: 'tender_review_report' },
    proposal_record_pin: { ...artifact, artifact_kind: 'tender_review_record' },
  } : undefined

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
      admitted_advisory: {
        release_pin: artifact, target_evidence_ref: occurrence, execution_epoch_pin: executionEpoch,
        facts_projection_pin: factsProjection
      } })

    if (documentRevision) {
      expect(body).toMatchObject({ document_revision: documentRevision, legal_verification_status: 'EVALUATED' })
    }

    return Response.json({ organization_id: scope.organizationId, workspace_id: scope.workspaceId,
      session_ref: 'workspace-owned:session_owned',
      ...(documentRevision ? { document_revision: documentRevision, legal_verification_status: 'EVALUATED' } : {}),
      admitted_advisory: {
        rule_evaluations: hostedEvaluations, justifications: hostedJustifications, execution_epoch_pin: executionEpoch
      } })
  })

  const owners = { scope, authorize, cloud, native }
  const managed = await tenderWorkspaceOperation(tenderPluginPath + '/managed-session', 'GET', undefined, owners)
  expect(managed).toMatchObject({sessions: [{key: 'session_owned'}]})

  const execution = tenderWorkspaceOperation(tenderPluginPath + '/execute-published-pack' + suffix, 'POST',
    { package: { package_hash: 'digest' }, release_pin: artifact, target_evidence_ref: occurrence,
      ...(documentRevision ? { document_revision: documentRevision } : {}) }, owners)

  if (difference && difference !== 'revision') {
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
  const capabilities = () => tenderWorkspaceOperation(tenderPluginPath + '/context' + suffix, 'GET', undefined, owners)
  await expect(capabilities()).resolves.toMatchObject({ scenario_comparison: true })
  const reopen = () => tenderWorkspaceOperation(tenderPluginPath + '/reopen' + suffix, 'POST', scenario, owners)
  await expect(read()).resolves.toEqual([preview])
  await expect(reopen()).resolves.toEqual(preview)
  preview.workspace_id = 'foreign-workspace'
  await expect(reopen()).rejects.toThrow('different Workspace session')
  owners.authorize.mockResolvedValue('REAL')
  await expect(capabilities()).resolves.toMatchObject({ scenario_comparison: false })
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

it.each([false, true])('freezes a scoped documentary record only on the current target (changed=%s)', async (changed) => {
  const record = { ...artifact, artifact_kind: 'tender_review_record' }
  const target = { ...artifact, artifact_kind: 'workspace_artifact' }
  const preparation = { ...artifact, artifact_kind: 'workspace_artifact_preparation' }

  const scopeFields = {
    organization_id: scope.organizationId,
    workspace_id: scope.workspaceId,
    session_ref: 'workspace-owned:session_owned'
  }

  const context = {
    ...scopeFields, target_artifact_pin: target, preparation_pin: preparation, material_context_revision: 8
  }

  const report = { ...scopeFields, report_ref: 'tender-review-report:test' }

  const cloud = vi.fn(async (route: string) => {
    if (route.startsWith('/api/tender-review/records/')) {
      return Response.json({
        ...context, target_artifact_pin: changed ? { ...target, artifact_ref: 'artifact:changed' } : target
      })
    }

    if (route === '/api/tender-review/context') { return Response.json(context) }
    expect(route).toBe('/api/tender-review/reports')

    return Response.json(report)
  })

  const owners = { scope, cloud, native: vi.fn(), authorize: vi.fn(async () => 'DEVELOPMENT') }
  const request = tenderWorkspaceOperation(tenderPluginPath + '/report' + suffix, 'POST', record, owners)

  if (changed) {
    await expect(request).rejects.toThrow('current prepared Tender document')
    expect(cloud).toHaveBeenCalledTimes(2)
  } else {
    const operation = 'native-tender-record-report:' + record.artifact_hash.slice(7) + ':8'
    await expect(request).resolves.toEqual(report)
    expect(cloud).toHaveBeenLastCalledWith('/api/tender-review/reports', 'session_owned', {
      request_id: operation, idempotency_key: operation,
      target_artifact_pin: target, preparation_pin: preparation, review_record_pins: [record],
      episode_pin: null, predecessor_report_pin: null, expected_material_context_revision: 8
    })
  }

  expect(owners.native).not.toHaveBeenCalled()
})

it('records the scoped reviewer assessment without accepting a substituted action or proposal', async () => {
  const response = {
    organization_id: scope.organizationId,
    workspace_id: scope.workspaceId,
    session_ref: 'workspace-owned:session_owned'
  }

  const owners = { scope, cloud: vi.fn(async () => Response.json(response)),
    native: vi.fn(), authorize: vi.fn(async () => 'DEVELOPMENT') }

  const input = {
    request_id: 'reviewer-assessment', cursor_ref: 'cursor:test', expected_material_context_revision: 8,
    target_artifact_pin: { ...artifact, artifact_kind: 'workspace_artifact' },
    preparation_pin: { ...artifact, artifact_kind: 'workspace_artifact_preparation' },
    expected_head_pin: null, subject: { kind: 'SOURCE_OCCURRENCE', evidence_ref: occurrence },
    action: 'LEAVE_UNRESOLVED', user_note: 'The reviewed occurrence has revised wording.',
    proposed_replacement: 'Do not propagate this', requested_material: 'Unrequested'
  }

  const submit = (value: unknown) =>
    tenderWorkspaceOperation(tenderPluginPath + '/save-review-record' + suffix, 'POST', value, owners)

  await expect(submit({ ...input, action: 'PROPOSE_CHANGE' })).rejects.toThrow('supported disposition')
  await expect(submit({ ...input, action: 'REQUEST_MATERIAL', requested_material: ' ' })).rejects.toThrow('supported disposition')
  expect(owners.cloud).not.toHaveBeenCalled()

  await expect(submit(input)).resolves.toEqual(response)
  expect(owners.cloud).toHaveBeenCalledExactlyOnceWith('/api/tender-review/records', 'session_owned', {
    ...input, idempotency_key: input.request_id,
    status: 'RECORDED', proposed_replacement: '', requested_material: ''
  })
  expect(owners.native).not.toHaveBeenCalled()
})

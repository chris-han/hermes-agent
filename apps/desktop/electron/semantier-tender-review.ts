import { createHash, randomUUID } from 'node:crypto'
import { isDeepStrictEqual } from 'node:util'

import {
  buildTenderAdvisoryReportCommand, tenderObject as object,
  tenderArtifactPin as pin, readTenderPackExecution
} from '../../shared/src/tender-advisory'
import type {
  TenderArtifactPin as ArtifactPin, JsonObject, TenderPreparationContext
} from '../../shared/src/tender-advisory'

import { readTenderPreparedSource } from './semantier-tender-prepared-source'
import { assertWorkspaceScope, type createSemantierWorkspaceClient, normalizeSemantierWorkspaceOrigin, type WorkspaceIdentity, type WorkspaceScope } from './semantier-workspace-client'

type TenderContext = TenderPreparationContext & { session_ref: string }
type ScopedArtifact = { organization_id: string; workspace_id: string; session_ref: string }
type ScopedScenario = ScopedArtifact & { preview_ref: string; preview_hash: string }


type CatalogObservation = {
  organization_id: string
  workspace_id: string
  catalog_key: string
  source_mode: 'LIVE' | 'HISTORICAL_REPLAY'
  attempted_at: string
  observation_pin: ArtifactPin
}
type RevisionWork = { work_id: string; observation_pin: ArtifactPin }
type CatalogOccurrence = {
  result?: { schema_version: string; catalogs: CatalogObservation[]; revision_work?: RevisionWork[] }
}
type CatalogSeries = CatalogOccurrence & { occurrences?: CatalogOccurrence[] }

function currentCatalogCoverage(items: CatalogSeries[], scope: WorkspaceScope) {
  const latest = new Map<string, CatalogObservation>()
  const revisions = new Map<string, RevisionWork>()

  for (const series of items) {
    for (const occurrence of [series, ...(series.occurrences ?? [])]) {
      const result = occurrence.result

      if (result?.schema_version !== 'china_law_catalog_result.v1') { continue }

      for (const row of result.catalogs) {
        if (row.organization_id !== scope.organizationId || row.workspace_id !== scope.workspaceId) {
          throw new Error('The catalog observation belongs to a different Workspace.')
        }

        const key = row.source_mode + ':' + row.catalog_key
        const previous = latest.get(key)

        if (!previous || Date.parse(row.attempted_at) > Date.parse(previous.attempted_at)) {
          latest.set(key, row)
        }
      }

      for (const work of result.revision_work ?? []) {
        const { artifact_kind, artifact_ref, artifact_hash } = work.observation_pin

        if (result.catalogs.some(({ observation_pin: source }) => source.artifact_kind === artifact_kind &&
            source.artifact_ref === artifact_ref && source.artifact_hash === artifact_hash)) {
          revisions.set(work.work_id, work)
        }
      }
    }
  }

  return { catalogs: [...latest.values()], revision_work: [...revisions.values()] }
}

const review = '/api/tender-review'
export const tenderPluginPath = '/api/plugins/tender_journey'

type TenderWorkspaceClient = {
  identity: () => Promise<WorkspaceIdentity>
  readPreparedSourceDocument: ReturnType<typeof createSemantierWorkspaceClient>['readPreparedSourceDocument']
  tender: (path: string, scope: WorkspaceScope, session?: string, body?: Record<string, unknown>) => Promise<Response>
}

/** Execute Tender data access through the existing signed Workspace identity,
 * independently of the currently selected Local/Hosted execution connection. */
export async function tenderWorkspaceRequest(input: {
  origin: string
  path: string
  method?: string
  body?: unknown
  isRegisteredOrigin: (origin: string) => boolean
  client: (origin: string) => TenderWorkspaceClient
  native: (operation: 'native-pack-verify' | 'native-pack-evaluate', body: JsonObject) => Promise<JsonObject>
}): Promise<unknown> {
  const origin = normalizeSemantierWorkspaceOrigin(input.origin)
  const method = String(input.method || 'GET').toUpperCase()

  if (typeof input.path !== 'string' || !input.path.startsWith(tenderPluginPath + '/') ||
      new URL(input.path, 'https://desktop.invalid').origin !== 'https://desktop.invalid' ||
      !['GET', 'POST'].includes(method)) {
    throw new Error('Unsupported Tender Workbench operation.')
  }

  if (!input.isRegisteredOrigin(origin)) {
    throw new Error('Select a registered Semantier Cloud account in Core Chat first.')
  }

  const client = input.client(origin)
  const identity = await client.identity()

  if (!identity.authenticated || !identity.user?.user_id || !identity.user.workspace_id ||
      !identity.workspace?.id || identity.user.workspace_id !== identity.workspace.id || !identity.organization_id) {
    throw Object.assign(new Error('Sign in to Semantier Cloud from Core Chat to open Tender Workbench.'), {
      code: 'SEMANTIER_CLOUD_AUTH_REQUIRED'
    })
  }

  const scope = { userId: identity.user.user_id, workspaceId: identity.workspace.id, organizationId: identity.organization_id }
  assertWorkspaceScope(identity, scope)

  const operations = {
    scope,
    authorize: async () => {
      const current = await client.identity()
      assertWorkspaceScope(current, scope)

      return current.dataset_type
    },
    cloud: (path, session, body) => client.tender(path, scope, session, body),
    native: input.native
  }

  const action = new URL(input.path, 'https://desktop.invalid').pathname

  const result = action === tenderPluginPath + '/prepared-source' && method === 'POST'
    ? await readTenderPreparedSource(input.path, input.body,
      (address, verb, body) => tenderWorkspaceOperation(address, verb, body, operations), client, scope)
    : await tenderWorkspaceOperation(input.path, method, input.body, operations)

  assertWorkspaceScope(await client.identity(), scope)

  return result
}

interface TenderOperations {
  scope: WorkspaceScope
  authorize: () => Promise<string | null | void>
  cloud: (path: string, sessionRef?: string, body?: JsonObject) => Promise<Response>
  native: (operation: 'native-pack-verify' | 'native-pack-evaluate', body: JsonObject) => Promise<JsonObject>
}

/**
 * Workspace owns signed custody. The native plugin receives only the pinned
 * package, selected evidence and the verified admission, without session credentials.
 */
export async function tenderWorkspaceOperation(
  address: string, method: string, body: unknown, owners: TenderOperations
): Promise<unknown> {
  const url = new URL(address, 'https://desktop.invalid')
  const action = url.pathname.slice(tenderPluginPath.length)
  const session = url.searchParams.get('session_ref') || ''
  const { scope, cloud, native, authorize } = owners
  const signedScope = {user_id: scope.userId, organization_id: scope.organizationId, workspace_id: scope.workspaceId}

  const development = await authorize() === 'DEVELOPMENT'

  if (action === '/catalog-coverage' && method === 'GET' && !url.search && body === undefined) {
    const { items } = await (await cloud('/api/scheduled-work')).json()
    const result = currentCatalogCoverage(items, scope)
    await authorize()

    return result
  }

  if (action === '/default-law-pack' && method === 'GET' && !url.search && body === undefined) {
    const dependency = object(await (await cloud(review + '/default-law-pack')).json())

    pin(dependency.release_pin, ['ontology_release_bundle'])
    await authorize()

    return dependency
  }

  if (action === '/admitted-law-packs' && method === 'GET' && !url.search && body === undefined) {
    const { items } = object(await (await cloud(review + '/admitted-law-packs')).json())

    if (!Array.isArray(items)) {
      throw new Error('Workspace returned an invalid Law Pack inventory.')
    }

    const inventory = items.map(item => {
      const row = object(item)

      if (typeof row.jurisdiction !== 'string' || !Array.isArray(row.rule_sections)
          || row.rule_sections.some(section => typeof section !== 'string')) {
        throw new Error('Workspace returned an invalid Law Pack inventory.')
      }

      return { pin: pin(row.pin, ['ontology_release_bundle']), jurisdiction: row.jurisdiction, rule_sections: row.rule_sections }
    })

    await authorize()

    return { items: inventory }
  }

  if (action === '/managed-session' && method === 'GET') {
    const { sessions } = await (await cloud('/api/sessions?limit=500')).json()

    if (!Array.isArray(sessions) || sessions.some(row => typeof row?.id !== 'string' || !row.id)) {
      throw new Error('Workspace returned an invalid Tender session list.')
    }

    await authorize()

    return { scope: signedScope, sessions: sessions.map(row => ({ key: row.id, title: row.title || row.id })) }
  }

  if (!/^[A-Za-z0-9_-]{1,500}$/.test(session)) { throw new Error('Select a Tender review session.') }

  const read = async <T>(path: string, value?: JsonObject): Promise<T> =>
    (await cloud(review + path, session, value)).json() as Promise<T>

  const canonicalSession = scope.workspaceId + ':' + session

  const verifyScope = (value: ScopedArtifact) => {
    if (value.organization_id !== scope.organizationId || value.workspace_id !== scope.workspaceId ||
        value.session_ref !== canonicalSession) {
      throw new Error('The Tender artifact belongs to a different Workspace session.')
    }
  }

  const context = async () => {
    const value = await read<TenderContext>('/context')

    if (value.session_ref !== canonicalSession) { throw new Error('The selected Tender review session changed.') }

    return value
  }

  const reopen = async (input: unknown, kinds = ['tender_review_report', 'tender_review_record']) => {
    const artifact = pin(input, kinds)
    const collection = artifact.artifact_kind === 'tender_review_report' ? '/reports/' : '/records/'
    const value = await read<ScopedArtifact>(collection + encodeURIComponent(artifact.artifact_ref) + '?hash=' + artifact.artifact_hash)

    verifyScope(value)

    return value
  }

  if (action === '/context' && method === 'GET') {
    const value = await context()
    await authorize()

    return { scope: signedScope, session_ref: session, context: value, models: [], previews: [], scenario_comparison: development }
  }

  if (action === '/prior-reports' && method === 'GET') {
    const value = await read<TenderContext & { prior_reports: JsonObject[] }>('/context?include_prior_reports=1')

    if (value.session_ref !== canonicalSession || !Array.isArray(value.prior_reports)) {
      throw new Error('The prior reports could not be read for this Tender review session.')
    }

    await authorize()

    return { items: value.prior_reports }
  }

  if (action === '/report-source' && method === 'POST') {
    const exact = pin(body, ['tender_review_report'])
    const query = new URLSearchParams({ hash: exact.artifact_hash, include_source: '1' })

    const value = await read<ScopedArtifact & { report_pin: ArtifactPin }>(
      '/reports/' + encodeURIComponent(exact.artifact_ref) + '?' + query
    )

    verifyScope(value)

    if (!isDeepStrictEqual(pin(value.report_pin, ['tender_review_report']), exact)) {
      throw new Error('The Tender source does not belong to the selected report.')
    }

    await authorize()

    return value
  }

  if (action === '/prior-proposals' && method === 'GET') {
    const value = await read<TenderContext & { prior_documentary_proposals: JsonObject[] }>(
      '/context?include_prior_proposals=1'
    )

    if (value.session_ref !== canonicalSession || !Array.isArray(value.prior_documentary_proposals)) {
      throw new Error('The prior proposals could not be read for this Tender review session.')
    }

    await authorize()

    return { items: value.prior_documentary_proposals }
  }

  if ((action === '/saved-comparisons' && method === 'GET') ||
      (['/save-comparison', '/reopen-comparison'].includes(action) && method === 'POST')) {
    if (!development) { throw new Error('Tender scenario comparison requires a signed DEVELOPMENT workspace.') }
    const base = '/dev-scenario-comparison'
    const exact = action === '/reopen-comparison' ? pin(body, ['tender_scenario_comparison']) : undefined

    const target = exact ? base + '?' + new URLSearchParams({
      comparison_ref: exact.artifact_ref, hash: exact.artifact_hash,
    }) : action === '/save-comparison' ? base + '/save' : base

    const comparison = await read<JsonObject>(target, action === '/save-comparison' ? object(body) : undefined)

    await authorize()

    return comparison
  }

  if (action === '/compare-scenarios' && method === 'POST') {
    if (!development) { throw new Error('Tender scenario comparison requires a signed DEVELOPMENT workspace.') }
    const comparison = await read<JsonObject>('/dev-scenario-comparison', object(body))

    await authorize()

    return comparison
  }

  if (action === '/scenario-history' && method === 'GET') {
    const previews = development ? await read<ScopedScenario[]>('/dev-previews') : []

    if (!Array.isArray(previews)) { throw new Error('Workspace returned an invalid Tender scenario history.') }
    previews.forEach(verifyScope)
    await authorize()

    return previews
  }

  if (method !== 'POST') { throw new Error('Unsupported Tender review operation.') }

  if (action === '/download-published-pack') {
    const release_pin = pin(object(body).release_pin, ['ontology_release_bundle'])

    const packageData = await read<JsonObject>(
      '/published-packs/' + encodeURIComponent(release_pin.artifact_ref) + '/download?hash=' + release_pin.artifact_hash
    )

    await native('native-pack-verify', { release_pin, package: packageData })
    await authorize()

    return { release_pin, package: packageData }
  }

  if (action === '/execute-published-pack') {
    const { release_pin, package: packageData, target_evidence_ref } = readTenderPackExecution(body)
    const revisionInput = object(body).document_revision
    let documentRevision

    if (revisionInput !== undefined) {
      const link = object(revisionInput)

      if (link.schema_version !== 'tender_document_revision_link.v1') {
        throw new Error('Select an exact Tender document revision.')
      }

      documentRevision = {
        schema_version: link.schema_version,
        predecessor_report_pin: pin(link.predecessor_report_pin, ['tender_review_report']),
        proposal_record_pin: pin(link.proposal_record_pin, ['tender_review_record'])
      }
    }

    const admission = await read<JsonObject>('/published-packs/import', packageData)

    const evaluation = await native('native-pack-evaluate', {
      admission, package: packageData, release_pin, target_evidence_ref,
      scope: {organization_id: scope.organizationId, workspace_id: scope.workspaceId}
    })

    if (!Array.isArray(evaluation.rule_evaluations) || evaluation.rule_evaluations.length === 0 ||
        !Array.isArray(evaluation.justifications) || evaluation.justifications.length !== evaluation.rule_evaluations.length) {
      throw new Error('NATIVE_TENDER_EXECUTION_PARITY_FAILED')
    }

    const execution_epoch_pin = pin(evaluation.execution_epoch_pin, ['runtime_execution_epoch'])
    const current = await context()
    const operation = 'native-published-tender:' + randomUUID()

    const command = buildTenderAdvisoryReportCommand(current, operation, {
      release_pin, target_evidence_ref, execution_epoch_pin,
      ...(evaluation.facts_projection_pin
        ? { facts_projection_pin: pin(evaluation.facts_projection_pin, ['tender_observed_facts_projection_receipt']) }
        : {})
    })

    await authorize()

    const report = await read<ScopedArtifact & {
      document_revision?: typeof documentRevision
      legal_verification_status?: string
      admitted_advisory: {
        rule_evaluations: JsonObject[]
        justifications: JsonObject[]
        execution_epoch_pin: ArtifactPin
      }
    }>('/reports', {
      ...command,
      ...(documentRevision ? { document_revision: documentRevision, legal_verification_status: 'EVALUATED' } : {})
    })

    verifyScope(report)

    if (documentRevision && (!isDeepStrictEqual(documentRevision, report.document_revision) ||
        report.legal_verification_status !== 'EVALUATED')) {
      throw new Error('The saved report does not retain the selected Tender revision.')
    }

    if (!isDeepStrictEqual(execution_epoch_pin, report.admitted_advisory?.execution_epoch_pin) ||
        !isDeepStrictEqual(evaluation.rule_evaluations, report.admitted_advisory?.rule_evaluations) ||
        !isDeepStrictEqual(evaluation.justifications, report.admitted_advisory?.justifications)) {
      throw new Error('NATIVE_TENDER_EXECUTION_PARITY_FAILED')
    }

    await authorize()

    return { report, native_execution: {...evaluation, parity: 'MATCH'} }
  }

  if (action === '/propose-documentary-change' || action === '/save-review-record') {
    const input = object(body)
    const subject = object(input.subject)
    const proposal = action === '/propose-documentary-change'
    const disposition = proposal ? 'PROPOSE_CHANGE' : input.action

    if (subject.kind !== 'SOURCE_OCCURRENCE') {
      throw new Error('A documentary review requires exact source evidence.')
    }

    if (proposal) {
      if (typeof input.proposed_replacement !== 'string' || !input.proposed_replacement.trim()) {
        throw new Error('A documentary change requires proposed text.')
      }
    } else if (typeof disposition !== 'string' || !['RECORD_CONCERN', 'LEAVE_UNRESOLVED', 'REQUEST_MATERIAL'].includes(disposition) ||
        typeof input.user_note !== 'string' || !input.user_note.trim() ||
        (disposition === 'REQUEST_MATERIAL' &&
          (typeof input.requested_material !== 'string' || !input.requested_material.trim()))) {
      throw new Error('A documentary assessment requires a supported disposition and note.')
    }

    const recorded = await read<ScopedArtifact>('/records', {
      request_id: input.request_id, idempotency_key: input.request_id,
      expected_material_context_revision: input.expected_material_context_revision,
      cursor_ref: input.cursor_ref, target_artifact_pin: pin(input.target_artifact_pin, ['workspace_artifact']),
      preparation_pin: pin(input.preparation_pin, ['workspace_artifact_preparation']),
      subject, expected_head_pin: input.expected_head_pin === null ? null : pin(input.expected_head_pin, ['tender_review_record']),
      status: 'RECORDED', action: disposition, user_note: input.user_note,
      proposed_replacement: proposal ? input.proposed_replacement : '',
      requested_material: disposition === 'REQUEST_MATERIAL' ? input.requested_material : ''
    })

    verifyScope(recorded)
    await authorize()

    return recorded
  }

  if (action === '/report') {
    const recordPin = pin(body, ['tender_review_record'])

    const record = await reopen(recordPin, ['tender_review_record']) as ScopedArtifact & {
      target_artifact_pin: ArtifactPin
      preparation_pin: ArtifactPin
    }

    const current = await context()

    if (!current.target_artifact_pin || !current.preparation_pin ||
        !isDeepStrictEqual(record.target_artifact_pin, current.target_artifact_pin) ||
        !isDeepStrictEqual(record.preparation_pin, current.preparation_pin)) {
      throw new Error('The review record does not belong to the current prepared Tender document.')
    }

    const operation = 'native-tender-record-report:' + recordPin.artifact_hash.slice(7) +
      ':' + current.material_context_revision

    await authorize()

    const report = await read<ScopedArtifact>('/reports', {
      request_id: operation,
      idempotency_key: operation,
      target_artifact_pin: current.target_artifact_pin,
      preparation_pin: current.preparation_pin,
      review_record_pins: [recordPin],
      episode_pin: null,
      predecessor_report_pin: null,
      expected_material_context_revision: current.material_context_revision
    })

    verifyScope(report)
    await authorize()

    return report
  }

  if (action === '/reopen') {
    if (object(body).artifact_kind === 'tender_dev_preview') {
      if (!development) { throw new Error('Tender scenario replay requires a signed DEVELOPMENT workspace.') }
      const scenario = pin(body, ['tender_dev_preview'])
      const query = new URLSearchParams({ preview_ref: scenario.artifact_ref, hash: scenario.artifact_hash })
      const value = await read<ScopedScenario>('/dev-previews?' + query)
      verifyScope(value)

      if (value.preview_ref !== scenario.artifact_ref || value.preview_hash !== scenario.artifact_hash) {
        throw new Error('The reopened Tender scenario does not match the selected version.')
      }

      await authorize()

      return value
    }

    const value = await reopen(body)
    await authorize()

    return value
  }

  if (action === '/export') {
    const reportPin = pin(body, ['tender_review_report'])
    await reopen(reportPin, ['tender_review_report'])
    await authorize()

    const derivative = await read<{derivative_ref: string; derivative_hash: string; content_hash: string}>('/docx', reportPin)

    const response = await cloud(review + '/docx/' + encodeURIComponent(derivative.derivative_ref) +
      '/download?hash=' + encodeURIComponent(derivative.derivative_hash), session)

    const bytes = Buffer.from(await response.arrayBuffer())
    const content_hash = 'sha256:' + createHash('sha256').update(bytes).digest('hex')

    if (content_hash !== derivative.content_hash) { throw new Error('NATIVE_DEV_DOCX_HASH_MISMATCH') }

    await authorize()

    return { derivative, content_hash, content_base64: bytes.toString('base64'),
      media_type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
      filename: 'tender-advisory-' + content_hash.slice(7, 23) + '.docx' }
  }

  throw new Error('Unsupported Tender review operation.')
}

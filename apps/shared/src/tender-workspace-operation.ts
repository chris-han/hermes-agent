import {
  buildTenderAdvisoryReportCommand, tenderObject as object,
  tenderArtifactPin as pin, readTenderPackExecution
} from './tender-advisory'
import type {
  TenderArtifactPin as ArtifactPin, JsonObject, TenderPreparationContext
} from './tender-advisory'
import type { WorkspaceScope } from './workspace-session'

type TenderContext = TenderPreparationContext & {
  session_ref: string
  cursor_ref: string
  source_items?: unknown[]
  record_head_pins?: unknown[]
  documentary_report_head_pins?: unknown[]
  records?: unknown[]
}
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

const documentDecisionBounds = {
  max_candidates: 2, max_items: 128, max_payload_bytes: 16384, max_context_tokens: 16384,
  max_event_steps: 64, max_closure_bytes: 65536, max_retrieval_latency_ms: 5000
}
const review = '/api/tender-review'
export const tenderPluginPath = '/api/plugins/tender_journey'

export interface TenderOperations {
  scope: WorkspaceScope
  authorize: () => Promise<string | null | void>
  cloud: (path: string, sessionRef?: string, body?: JsonObject, method?: 'PUT') => Promise<Response>
  native?: (operation: 'native-pack-verify' | 'native-pack-evaluate', body: JsonObject) => Promise<JsonObject>
}

/** Platform operations that preserve the wire representation on each host. */
export interface TenderOperationPlatform {
  equal(left: unknown, right: unknown): boolean
  newRequestId(): string
  readExport(response: Response): Promise<{ content_hash: string; content_base64: string }>
}

/**
 * Workspace owns signed custody. The native plugin receives only the pinned
 * package, selected evidence and the verified admission, without session credentials.
 */
export async function tenderWorkspaceOperation(
  address: string, method: string, body: unknown, owners: TenderOperations, platform: TenderOperationPlatform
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

  const reopen = async <T extends ScopedArtifact = ScopedArtifact>(
    input: unknown, kinds = ['tender_review_report', 'tender_review_record']
  ): Promise<T> => {
    const artifact = pin(input, kinds)
    const collection = artifact.artifact_kind === 'tender_review_report' ? '/reports/' : '/records/'
    const value = await read<T>(collection + encodeURIComponent(artifact.artifact_ref) + '?hash=' + artifact.artifact_hash)

    verifyScope(value)

    return value
  }

  if (action === '/start-clause-conversation' && method === 'POST') {
    const selection = object(body)
    const parent = await context()
    if (selection.material_context_revision !== parent.material_context_revision) {
      throw new Error('The document review changed. Reload it before starting a conversation.')
    }
    const clause = parent.source_items?.map(object).find(item =>
      platform.equal(item.subject, selection.subject) && item.native_scope)
    if (!clause) { throw new Error('Select an exact prepared document occurrence.') }

    const document = object(parent)
    const nativeScope = object(clause.native_scope)
    const target = pin(parent.target_artifact_pin, ['workspace_artifact'])
    const preparation = pin(parent.preparation_pin, ['workspace_artifact_preparation'])
    const requestId = selection.request_id
    if (typeof requestId !== 'string' || !/^[a-f0-9-]{36}$/.test(requestId)) {
      throw new Error('Invalid clause conversation request identity.')
    }
    const label = (nativeScope.kind === 'PDF_PAGE_RANGE' ? 'Review page ' : 'Review paragraph ') + nativeScope.start
    const created = object(await (await cloud('/api/sessions', undefined, {
      friendlyId: 'session_desktop_' + requestId, label
    })).json())
    const child = created.sessionKey
    if (typeof child !== 'string' || !/^session_[a-f0-9]{12}$/.test(child) || child === session) {
      throw new Error('The independent conversation could not be identified.')
    }

    const inventory = object(await (await cloud('/api/workbench/artifacts', child)).json())
    const binding = object(inventory.runtime_target)
    if (inventory.organization_id !== scope.organizationId || inventory.workspace_id !== scope.workspaceId) {
      throw new Error('The new conversation belongs to a different Workspace.')
    }
    if (!Array.isArray(binding.entries)) { throw new Error('The new conversation target is unavailable.') }
    const prior = binding.entries[0]
    const published = object(inventory.workspace_runtime_target_head)
    const inherited = binding.binding_set_ref === published.binding_set_ref &&
      binding.binding_set_hash === published.binding_set_hash
    if (!inherited && prior && (!platform.equal(prior.artifact_pin, target) || !platform.equal(prior.preparation_pin, preparation))) {
      throw new Error('The new conversation already has a different document target.')
    }
    if (inherited || !prior) {
      await cloud('/api/workbench/artifact-bindings/RUNTIME/TARGET', child, {
        schema_version: 'bind_lifecycle_artifact_command.v1',
        request_id: requestId, idempotency_key: requestId, ingress: 'DIRECT',
        lifecycle: 'RUNTIME', role: 'TARGET', binding_scope: 'SESSION',
        artifact_pin: target, preparation_pin: preparation,
        expected_collection_revision: inventory.collection_revision,
        expected_binding_set_pin: { artifact_kind: 'lifecycle_artifact_binding_set',
          artifact_ref: binding.binding_set_ref, artifact_hash: binding.binding_set_hash },
        expected_binding_set_revision: binding.revision,
        cursor_ref: inventory.cursor_ref, expected_projection_hash: inventory.material_projection_hash,
        expected_material_context_revision: inventory.material_context_revision,
        insert_at: null, select_after_bind: false, expected_selection_pin: null, expected_selection_revision: null
      }, 'PUT')
    }

    const bound = object(await (await cloud(review + '/context', child)).json())
    const childRef = scope.workspaceId + ':' + child
    if (bound.session_ref !== childRef || !platform.equal(bound.target_artifact_pin, target) ||
        !platform.equal(bound.preparation_pin, preparation)) {
      throw new Error('The exact document preparation is unavailable in the new conversation.')
    }
    const anchor = object(await (await cloud(review + '/professional-reviews', child, {
      schema_version: 'tender_scoped_review_command.v2', mode: 'SOURCE_CONTEXT_ONLY',
      request_id: requestId, cursor_ref: bound.cursor_ref,
      expected_material_context_revision: bound.material_context_revision,
      expected_source_scope_binding_set_pin: pin(bound.source_scope_binding_set_pin, ['lifecycle_artifact_binding_set']),
      expected_source_scope_binding_set_revision: bound.source_scope_binding_set_revision,
      target_artifact_pin: target, preparation_pin: preparation, intent: label, scope: nativeScope,
      source_identity_ref: document.source_identity_ref, source_hash: document.source_hash,
      source_version: document.source_version, canonical_source_ir_pin: document.canonical_source_ir_pin
    })).json())
    if (anchor.session_ref !== childRef || anchor.organization_id !== scope.organizationId ||
        anchor.workspace_id !== scope.workspaceId || !platform.equal(anchor.preparation_pin, preparation)) {
      throw new Error('The source anchor could not be verified.')
    }
    await authorize()
    return { scope: signedScope, session_ref: child, anchor }
  }

  const readClauseContext = async (key: unknown, current: TenderContext) => {
    if (typeof key !== 'string' || !/^session_[a-zA-Z0-9_-]{1,96}$/.test(key) || key === session) {
      throw new Error('Select an independent clause conversation.')
    }
    const child = object(await (await cloud(review + '/context', key)).json())
    if (child.session_ref !== scope.workspaceId + ':' + key ||
        !platform.equal(child.preparation_pin, current.preparation_pin)) {
      throw new Error('The clause conversation belongs to a different document preparation.')
    }
    return child
  }
  const readClauseBases = async (key: unknown, current: TenderContext) => {
    const child = await readClauseContext(key, current)
    return Array.isArray(child.clause_decision_bases) ? child.clause_decision_bases.map(object) : []
  }

  if (action === '/clause-decision-bases' && method === 'POST') {
    const current = await context()
    const input = object(body)
    const bases = await readClauseBases(input.session_key, current)
    if (input.basis_pin === undefined) {
      return { bases }
    }
    const selected = pin(input.basis_pin, ['semantic_continuation_basis'])
    const record = bases.find(entry => platform.equal(entry.basis, selected))
    const id = record?.message_id
    if (typeof id !== 'number' || !Number.isSafeInteger(id) || id < 1) {
      throw new Error('The exact retained clause result is unavailable.')
    }
    // Read one message, not a transcript or the latest result. The Tender
    // context already verified this basis against the native message boundary.
    const response = object(await (await cloud('/api/sessions/' + input.session_key +
      '/messages?after_id=' + (id - 1) + '&limit=1&order=oldest', input.session_key as string)).json())
    const rows = Array.isArray(response.messages) ? response.messages : []
    const row = rows.length === 1 ? object(rows[0]) : {}
    const content = row.content
    const block = Array.isArray(content) && content.length === 1 ? object(content[0]) : null
    const message = typeof content === 'string' ? content : block?.type === 'text' ? block.text : null
    if (String(row.message_id) !== String(id) || row.role !== 'assistant' ||
        typeof message !== 'string' || !message.trim()) {
      throw new Error('The exact retained clause result is unavailable.')
    }
    await authorize()
    return { result: { basis: selected, message_id: id, message } }
  }

  if (action === '/review-clause-conversation' && method === 'POST') {
    const selection = object(body)
    const current = await context()
    if (selection.material_context_revision !== current.material_context_revision) {
      throw new Error('The document review changed. Reload it before reviewing clauses.')
    }
    const child = await readClauseContext(selection.session_key, current)
    const document = object(current)
    const scopeKind = document.media_type === 'application/pdf' ? 'PDF_PAGE_RANGE' : 'DOCX_BODY_PARAGRAPH_RANGE'
    const assertionPrefix = scopeKind === 'PDF_PAGE_RANGE' ? 'page:' : 'paragraph:'
    const preparation = pin(current.preparation_pin, ['workspace_artifact_preparation'])
    const target = pin(current.target_artifact_pin, ['workspace_artifact'])
    const requested = object(selection.document_scope)
    const start = requested.start
    const end = requested.end
    const reviewStart = selection.review_start
    const reviewEnd = selection.review_end
    if (typeof start !== 'number' || typeof end !== 'number' || !Number.isInteger(start) ||
        !Number.isInteger(end) || start < 1 || end < start || end - start >= 32 ||
        typeof reviewStart !== 'number' || typeof reviewEnd !== 'number' ||
        !Number.isInteger(reviewStart) || !Number.isInteger(reviewEnd) ||
        reviewStart < start || reviewEnd > end || reviewStart > reviewEnd) {
      throw new Error('Select a clause range inside the bounded document range.')
    }
    const additional = selection.supporting_original_positions ?? []
    if (!Array.isArray(additional) || additional.length > 8 ||
        new Set(additional).size !== additional.length) {
      throw new Error('Select up to eight distinct supporting original occurrences.')
    }
    if (additional.some(position => typeof position !== 'number' || !Number.isSafeInteger(position) ||
        position < start || position > end || (position >= reviewStart && position <= reviewEnd))) {
      throw new Error('Select supporting original occurrences within the document range and outside the clause range.')
    }
    const anchored = Array.isArray(child.scoped_reviews) && child.scoped_reviews.map(object).some(anchor => {
      const range = object(anchor.scope)
      return platform.equal(anchor.preparation_pin, preparation) &&
        range.kind === scopeKind &&
        typeof range.start === 'number' && typeof range.end === 'number' &&
        range.start >= reviewStart && range.end <= reviewEnd
    })
    if (!anchored) { throw new Error('The review range must include the saved clause anchor.') }
    const message = typeof selection.message === 'string' ? selection.message.trim() : ''
    const requestIdentity = selection.request_id
    if (!message || message.startsWith('/') || message.length > 2000 ||
        typeof requestIdentity !== 'string' || !/^[a-f0-9-]{36}$/.test(requestIdentity)) {
      throw new Error('Enter a bounded question and a valid document review range.')
    }
    const requestedSources = selection.selected_source_occurrences ?? []
    if (!Array.isArray(requestedSources) || requestedSources.length > 8 ||
        requestedSources.some(value => typeof value !== 'string') ||
        new Set(requestedSources).size !== requestedSources.length) {
      throw new Error('Select up to eight distinct prepared source occurrences.')
    }
    const supporting = []
    if (requestedSources.length) {
      const materials = document.reference_materials
      const available = new Map<string, JsonObject>()
      for (const material of Array.isArray(materials) ? materials.map(object) : []) {
        if (material.access_state !== 'AVAILABLE' || material.relationship !== 'BOUND_DESIGN_SOURCE' ||
            !Array.isArray(material.provisions)) { continue }
        for (const citation of material.provisions.map(object)) {
          if (citation.preparation_purpose !== 'DESIGN_SOURCE') { continue }
          const preparationHash = object(citation.preparation_pin).artifact_hash
          const evidenceRef = object(citation.subject).evidence_ref
          if (typeof preparationHash === 'string' && typeof evidenceRef === 'string') {
            available.set(preparationHash + ':' + evidenceRef, citation)
          }
        }
      }
      for (const id of requestedSources) {
        const citation = available.get(id)
        if (!citation) { throw new Error('A selected source is no longer available in this review.') }
        supporting.push(citation)
      }
    }
    const graph = object(await read('/professional-reviews', {
      schema_version: 'tender_document_decision_context_command.v1', mode: 'DOCUMENT_DECISION_CONTEXT',
      cursor_ref: current.cursor_ref,
      expected_material_context_revision: current.material_context_revision,
      target_artifact_pin: target, preparation_pin: preparation,
      source_identity_ref: document.source_identity_ref, source_hash: document.source_hash,
      source_version: document.source_version, canonical_source_ir_pin: document.canonical_source_ir_pin,
      intent: 'Review exact prepared document occurrences',
      scope: { kind: scopeKind, start, end },
      ...(supporting.length ? {
        expected_source_scope_binding_set_pin: pin(current.source_scope_binding_set_pin, ['lifecycle_artifact_binding_set']),
        supporting_citations: supporting
      } : {})
    }))
    if (graph.state !== 'ADMITTED' || !platform.equal(object(graph.world).source_graph, preparation) ||
        !Array.isArray(graph.assertions)) {
      throw new Error('The shared prepared-document graph could not be verified.')
    }
    const contextGraph = pin({ artifact_kind: 'context_graph', artifact_ref: graph.artifact_ref,
      artifact_hash: graph.artifact_hash }, ['context_graph'])
    const selectedIds = new Set(Array.from({ length: reviewEnd - reviewStart + 1 },
      (_, index) => assertionPrefix + (reviewStart + index)))
    const admitted = graph.assertions.map(object).map(assertion => assertion.assertion_id)
    const requiredOriginal = additional.map(position => assertionPrefix + position)
    const assertions = admitted.filter(id => typeof id === 'string' &&
      (selectedIds.has(id) || requiredOriginal.includes(id)))
    const sourceAssertions = admitted.filter(id => typeof id === 'string' && id.startsWith('support:'))
    if (!assertions.some(id => selectedIds.has(id as string)) ||
        requiredOriginal.some(id => !assertions.includes(id)) || sourceAssertions.length !== supporting.length) {
      throw new Error('The admitted document graph does not match the selected evidence.')
    }
    const bounds = supporting.length ? {
      ...documentDecisionBounds, max_payload_bytes: 32768, max_context_tokens: 32768
    } : documentDecisionBounds
    const childKey = selection.session_key as string
    const result = object(await (await cloud('/api/sessions/' + childKey + '/chat', childKey, {
      message, requestIdentity,
      decision_context: { context_graph: contextGraph, assertion_ids: [...assertions, ...sourceAssertions], bounds }
    })).json())
    if (result.session_id !== childKey || typeof result.message !== 'string') {
      throw new Error('The result belongs to a different clause conversation.')
    }
    await authorize()
    return { message: result.message, basis: pin(result.continuation_basis, ['semantic_continuation_basis']) }
  }

  if (action === '/combine-clause-conversations' && method === 'POST') {
    const selection = object(body)
    const current = await context()
    if (selection.material_context_revision !== current.material_context_revision) {
      throw new Error('The document review changed. Reload it before combining conversations.')
    }
    if (!Array.isArray(selection.parent_bases) || selection.parent_bases.length !== 2) {
      throw new Error('Select two independent clause conversations.')
    }
    const parents = selection.parent_bases.map(value => pin(value, ['semantic_continuation_basis']))
    if (selection.report) {
      const reportPin = pin(selection.report, ['tender_review_report'])
      const report = object(await reopen(reportPin))
      const links = object(object(current).document_decision_contributions)[reportPin.artifact_ref]
      if (!platform.equal(report.preparation_pin, current.preparation_pin) || !Array.isArray(links)) {
        throw new Error('The saved contributions belong to a different document preparation.')
      }
      const selected = parents.map(parent => links.map(object).find(link => platform.equal(link.basis, parent)))
      if (selected.some(link => !link) || new Set(selected.map(link => link?.session_key)).size !== parents.length) {
        throw new Error('Select two independent clause conversations.')
      }
    } else {
      const keys = selection.session_keys
      if (!Array.isArray(keys) || keys.length !== 2 || new Set(keys).size !== 2) {
        throw new Error('Select two independent clause conversations.')
      }
      for (const [index, key] of keys.entries()) {
        const bases = await readClauseBases(key, current)
        if (!bases.some(entry => platform.equal(entry.basis, parents[index]))) {
          throw new Error('The selected clause result is no longer available.')
        }
      }
    }
    const message = typeof selection.message === 'string' ? selection.message.trim() : ''
    const requestIdentity = selection.request_id
    if (!message || message.startsWith('/') || message.length > 2000 ||
        typeof requestIdentity !== 'string' || !/^[a-f0-9-]{36}$/.test(requestIdentity)) {
      throw new Error('Enter a bounded question for the selected clauses.')
    }
    const result = object(await (await cloud('/api/sessions/' + session + '/chat', session, {
      message, requestIdentity,
      decision_context: { parent_bases: parents, bounds: documentDecisionBounds }
    })).json())
    if (result.session_id !== session || typeof result.message !== 'string') {
      throw new Error('The combined review belongs to a different conversation.')
    }
    const continuationBasis = pin(result.continuation_basis, ['semantic_continuation_basis'])
    const formation = pin(result.decision_context_formation, ['continuation_working_context_formation'])
    await authorize()
    return { message: result.message, continuation_basis: continuationBasis, formation }
  }

  if (action === '/save-combined-clause-review' && method === 'POST') {
    const selection = object(body)
    const current = await context()
    if (selection.material_context_revision !== current.material_context_revision) {
      throw new Error('The document review changed. Reload it before saving the combined review.')
    }
    const requestId = selection.request_id
    if (typeof requestId !== 'string' || !/^[a-f0-9-]{36}$/.test(requestId)) {
      throw new Error('Invalid review save request identity.')
    }
    const report = await read<ScopedArtifact>('/reports', {
      request_id: requestId, idempotency_key: requestId,
      expected_material_context_revision: current.material_context_revision,
      target_artifact_pin: pin(current.target_artifact_pin, ['workspace_artifact']),
      preparation_pin: pin(current.preparation_pin, ['workspace_artifact_preparation']),
      review_record_pins: (current.record_head_pins ?? []).map(value => pin(value, ['tender_review_record'])),
      episode_pin: null,
      predecessor_report_pin: selection.predecessor ? pin(selection.predecessor, ['tender_review_report']) : null,
      document_decision: {
        continuation_basis: pin(selection.continuation_basis, ['semantic_continuation_basis']),
        formation: pin(selection.formation, ['continuation_working_context_formation'])
      }
    })
    verifyScope(report)
    await authorize()
    return report
  }

  if (action === '/context' && method === 'GET') {
    const value = await context()
    await authorize()

    return { scope: signedScope, session_ref: session, context: value, models: [], previews: [], document_clause_start: true }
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
    if (!platform.equal(pin(value.report_pin, ['tender_review_report']), exact)) {
      throw new Error('The Tender source does not belong to the selected report.')
    }
    await authorize()
    return value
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

    if (native) {
      await native('native-pack-verify', { release_pin, package: packageData })
    } else if (!platform.equal(pin(packageData.release_pin, ['ontology_release_bundle']), release_pin)) {
      throw new Error('The downloaded Tender package does not match the selected release.')
    }

    await authorize()

    return { release_pin, package: packageData, ...(!native ? { execution_locus: 'hosted' } : {}) }
  }

  if (action === '/execute-published-pack') {
    const { release_pin, package: packageData, target_evidence_ref } = readTenderPackExecution(body)
    let evaluation: JsonObject | undefined

    if (native) {
      const admission = await read<JsonObject>('/published-packs/import', packageData)
      evaluation = await native('native-pack-evaluate', {
        admission, package: packageData, release_pin, target_evidence_ref,
        scope: {organization_id: scope.organizationId, workspace_id: scope.workspaceId}
      })

      if (!Array.isArray(evaluation.rule_evaluations) || evaluation.rule_evaluations.length === 0 ||
          !Array.isArray(evaluation.justifications) || evaluation.justifications.length !== evaluation.rule_evaluations.length) {
        throw new Error('NATIVE_TENDER_EXECUTION_PARITY_FAILED')
      }
    } else if (!platform.equal(pin(packageData.release_pin, ['ontology_release_bundle']), release_pin)) {
      throw new Error('The selected Tender package does not match the requested release.')
    }

    const execution_epoch_pin = evaluation && pin(evaluation.execution_epoch_pin, ['runtime_execution_epoch'])
    const current = await context()
    const operation = (native ? 'native-published-tender:' : 'hosted-published-tender:') + platform.newRequestId()

    const revisionInput = object(body).document_revision

    const documentRevision = revisionInput === undefined || revisionInput === null ? undefined : (() => {
      const revision = object(revisionInput)

      return {
        schema_version: 'tender_document_revision_link.v1',
        predecessor_report_pin: pin(revision.predecessor_report_pin, ['tender_review_report']),
        proposal_record_pin: pin(revision.proposal_record_pin, ['tender_review_record'])
      }
    })()

    const command = {
      ...buildTenderAdvisoryReportCommand(current, operation, {
      release_pin, target_evidence_ref,
      ...(execution_epoch_pin ? { execution_epoch_pin } : {}),
      ...(evaluation?.facts_projection_pin
        ? { facts_projection_pin: pin(evaluation.facts_projection_pin, ['tender_observed_facts_projection_receipt']) }
        : {})
      }),
      ...(documentRevision ? { document_revision: documentRevision } : {})
    }

    await authorize()

    const report = await read<ScopedArtifact & {
      document_revision?: unknown
      admitted_advisory: {
        release_pin?: ArtifactPin
        target_evidence?: { subject?: { evidence_ref?: string } }
        rule_evaluations: JsonObject[]
        justifications: JsonObject[]
        execution_epoch_pin: ArtifactPin
      }
    }>('/reports', command)

    verifyScope(report)

    if (documentRevision && !platform.equal(report.document_revision, documentRevision)) {
      throw new Error(native ? 'NATIVE_TENDER_DOCUMENT_REVISION_PARITY_FAILED' : 'HOSTED_TENDER_DOCUMENT_REVISION_MISMATCH')
    }

    if (!evaluation) {
      const advisory = report.admitted_advisory

      if (!platform.equal(advisory?.release_pin, release_pin) ||
          advisory?.target_evidence?.subject?.evidence_ref !== target_evidence_ref ||
          !Array.isArray(advisory?.rule_evaluations) || advisory.rule_evaluations.length === 0 ||
          !Array.isArray(advisory.justifications) || advisory.justifications.length !== advisory.rule_evaluations.length) {
        throw new Error('HOSTED_TENDER_EXECUTION_MISMATCH')
      }

      pin(advisory.execution_epoch_pin, ['runtime_execution_epoch'])
      await authorize()

      return { report, execution_locus: 'hosted' }
    }

    if (!platform.equal(execution_epoch_pin, report.admitted_advisory?.execution_epoch_pin) ||
        !platform.equal(evaluation.rule_evaluations, report.admitted_advisory?.rule_evaluations) ||
        !platform.equal(evaluation.justifications, report.admitted_advisory?.justifications)) {
      throw new Error('NATIVE_TENDER_EXECUTION_PARITY_FAILED')
    }

    await authorize()

    return { report, native_execution: {...evaluation, parity: 'MATCH'} }
  }

  if (action === '/propose-documentary-change' && method === 'POST') {
    const input = object(body)
    const subject = object(input.subject)

    if (subject.kind !== 'SOURCE_OCCURRENCE' || typeof input.proposed_replacement !== 'string'
        || !input.proposed_replacement.trim()) {
      throw new Error('A documentary change requires exact source evidence and proposed text.')
    }

    const recorded = await read<ScopedArtifact>('/records', {
      request_id: input.request_id, idempotency_key: input.request_id,
      expected_material_context_revision: input.expected_material_context_revision,
      cursor_ref: input.cursor_ref, target_artifact_pin: pin(input.target_artifact_pin, ['workspace_artifact']),
      preparation_pin: pin(input.preparation_pin, ['workspace_artifact_preparation']),
      subject, expected_head_pin: input.expected_head_pin === null ? null : pin(input.expected_head_pin, ['tender_review_record']),
      status: 'RECORDED', action: 'PROPOSE_CHANGE', user_note: input.user_note,
      proposed_replacement: input.proposed_replacement, requested_material: ''
    })

    verifyScope(recorded)
    await authorize()

    return recorded
  }

  if (action === '/save-review-record' && method === 'POST') {
    const input = object(body)

    const allowedActions = new Set([
      'RECORD_CONCERN', 'PROPOSE_CHANGE', 'REQUEST_MATERIAL',
      'LEAVE_UNRESOLVED', 'NO_CONCERN_RAISED_IN_SCOPE'
    ])

    const reviewAction = input.action
    const user_note = input.user_note ?? ''
    const proposed_replacement = input.proposed_replacement ?? ''
    const requested_material = input.requested_material ?? ''
    const request_id = input.request_id

    if (typeof reviewAction !== 'string' || !allowedActions.has(reviewAction)) {
      throw new Error('unsupported review action')
    }

    if (typeof request_id !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,499}$/.test(request_id)) {
      throw new Error('A review request id is required.')
    }

    if (typeof user_note !== 'string' || user_note.length > 20_000 ||
        typeof proposed_replacement !== 'string' || proposed_replacement.length > 20_000 ||
        typeof requested_material !== 'string' || requested_material.length > 2_000) {
      throw new Error('Review text exceeds its supported size.')
    }

    if (reviewAction === 'PROPOSE_CHANGE' && !proposed_replacement.trim()) {
      throw new Error('A proposed change needs replacement text.')
    }

    if (reviewAction === 'REQUEST_MATERIAL' && !requested_material.trim()) {
      throw new Error('A material request needs a named item.')
    }

    const subject = object(input.subject)
    const current = await context()

    if (!Array.isArray(current.source_items) || !current.source_items.some(row =>
      platform.equal(object(row).subject, subject))) {
      throw new Error('The selected source occurrence is no longer in the current document.')
    }

    const heads = current.record_head_pins ?? []

    const previous = (current.records ?? []).map(object).find(row =>
      platform.equal(row.subject, subject) && heads.some(value => {
        const head = object(value)

        return head.artifact_ref === row.record_ref && head.artifact_hash === row.record_hash
      }))

    const expectedHead = previous ? {
      artifact_kind: 'tender_review_record', artifact_ref: previous.record_ref, artifact_hash: previous.record_hash
    } : null

    const providedHead = input.expected_head_pin === null || input.expected_head_pin === undefined
      ? null : pin(input.expected_head_pin, ['tender_review_record'])

    if (!platform.equal(providedHead, expectedHead)) {
      throw new Error('This review changed since it was opened. Reload the current record.')
    }

    const command: JsonObject = {
      request_id, idempotency_key: request_id, cursor_ref: current.cursor_ref,
      expected_material_context_revision: current.material_context_revision,
      target_artifact_pin: pin(current.target_artifact_pin, ['workspace_artifact']),
      preparation_pin: pin(current.preparation_pin, ['workspace_artifact_preparation']),
      subject, expected_head_pin: expectedHead, status: 'RECORDED', action: reviewAction,
      user_note, proposed_replacement, requested_material
    }

    if (Array.isArray(input.supporting_citations) && input.supporting_citations.length <= 100) {
      command.supporting_citations = input.supporting_citations
    } else if (input.supporting_citations !== undefined && input.supporting_citations !== null) {
      throw new Error('Review citations are invalid.')
    }

    if (input.professional_assessment_pin !== undefined && input.professional_assessment_pin !== null) {
      command.professional_assessment_pin = pin(input.professional_assessment_pin, ['tender_professional_response'])
    }

    if (input.dev_preview_pin !== undefined && input.dev_preview_pin !== null) {
      command.dev_preview_pin = pin(input.dev_preview_pin, ['tender_dev_preview'])
    }

    await authorize()

    const recorded = await read<ScopedArtifact & { subject: unknown; target_artifact_pin: ArtifactPin }>(
      '/records', command
    )

    verifyScope(recorded)

    if (!platform.equal(recorded.subject, subject) ||
        !platform.equal(recorded.target_artifact_pin, command.target_artifact_pin)) {
      throw new Error('The saved review does not match the selected source occurrence.')
    }

    await authorize()

    return recorded
  }

  if ((action === '/report' || action === '/save-revision-report') && method === 'POST') {
    const revisionReport = action === '/save-revision-report'
    const input = object(body)
    const revision = revisionReport ? object(input.document_revision) : undefined
    const legalStatus = input.legal_verification_status

    if (revisionReport && (revision?.schema_version !== 'tender_document_revision_link.v1' ||
        !['UNAVAILABLE_NO_ELIGIBLE_LAW_PACK', 'UNSUPPORTED', 'NOT_RUN'].some(status => status === legalStatus))) {
      throw new Error('A revision link and non-evaluated legal status are required.')
    }

    const documentRevision = revision ? {
      schema_version: 'tender_document_revision_link.v1',
      predecessor_report_pin: pin(revision.predecessor_report_pin, ['tender_review_report']),
      proposal_record_pin: pin(revision.proposal_record_pin, ['tender_review_record'])
    } : undefined

    const recordPin = revisionReport && input.record_pin == null
      ? undefined : pin(revisionReport ? input.record_pin : body, ['tender_review_record'])

    const record = recordPin ? await reopen<ScopedArtifact & {
      target_artifact_pin: ArtifactPin; preparation_pin: ArtifactPin
    }>(recordPin, ['tender_review_record']) : undefined

    const current = await context()

    if (record && (!platform.equal(record.target_artifact_pin, current.target_artifact_pin) ||
        !platform.equal(record.preparation_pin, current.preparation_pin))) {
      throw new Error('This review record belongs to a different or stale Tender document.')
    }

    const operation = (revisionReport ? 'native-revision-report:' : 'native-report:') + platform.newRequestId()
    const target = pin(current.target_artifact_pin, ['workspace_artifact'])
    const preparation = pin(current.preparation_pin, ['workspace_artifact_preparation'])
    if (!Array.isArray(current.documentary_report_head_pins)) {
      throw new Error('The current Tender report manifest is unavailable.')
    }

    const records = current.documentary_report_head_pins.map(value => pin(value, ['tender_review_record']))

    if (recordPin && !records.some(head => platform.equal(head, recordPin))) {
      throw new Error('The selected Tender review is no longer current. Reopen the review.')
    }

    const report = await read<ScopedArtifact & {
      target_artifact_pin: ArtifactPin; preparation_pin: ArtifactPin; review_record_pins: ArtifactPin[]
      schema_version?: unknown; document_revision?: unknown; legal_verification_status?: unknown
      admitted_advisory?: unknown; episode_pin?: unknown
    }>('/reports', {
      request_id: operation, idempotency_key: operation,
      target_artifact_pin: target, preparation_pin: preparation,
      review_record_pins: records, episode_pin: null,
      expected_material_context_revision: current.material_context_revision, predecessor_report_pin: null,
      ...(documentRevision && { document_revision: documentRevision, legal_verification_status: legalStatus })
    })

    verifyScope(report)

    if (!platform.equal(report.target_artifact_pin, target) ||
        !platform.equal(report.preparation_pin, preparation) ||
        !platform.equal(report.review_record_pins, records)) {
      throw new Error('The saved Tender report does not match the selected review record.')
    }

    if (documentRevision && (report.schema_version !== 'tender_review_report.v3' ||
        !platform.equal(report.document_revision, documentRevision) ||
        report.legal_verification_status !== legalStatus || report.admitted_advisory != null ||
        report.episode_pin != null)) {
      throw new Error('The saved Tender report does not match the requested manual revision.')
    }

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

    const { content_hash, content_base64 } = await platform.readExport(response)

    if (content_hash !== derivative.content_hash) { throw new Error('NATIVE_DEV_DOCX_HASH_MISMATCH') }

    await authorize()

    return { derivative, content_hash, content_base64,
      media_type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
      filename: 'tender-advisory-' + content_hash.slice(7, 23) + '.docx' }
  }

  throw new Error('Unsupported Tender review operation.')
}

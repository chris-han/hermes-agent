/** Portable input and command construction for a pinned Tender advisory. */
export type JsonObject = Record<string, unknown>

export type TenderArtifactPin = {
  artifact_kind: string
  artifact_ref: string
  artifact_hash: string
}

export type TenderPreparationContext = {
  target_artifact_pin: TenderArtifactPin | null
  preparation_pin: TenderArtifactPin | null
  material_context_revision: number
}

export function tenderObject(value: unknown): JsonObject {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error('Invalid Tender operation.')
  }

  return value as JsonObject
}

export function tenderArtifactPin(value: unknown, kinds: string[]): TenderArtifactPin {
  const { artifact_kind, artifact_ref, artifact_hash } = tenderObject(value)

  if (typeof artifact_kind !== 'string' || !kinds.includes(artifact_kind) ||
      typeof artifact_ref !== 'string' || !/^[A-Za-z0-9:_-]{1,500}$/.test(artifact_ref) ||
      typeof artifact_hash !== 'string' || !/^sha256:[0-9a-f]{64}$/.test(artifact_hash)) {
    throw new Error('Select an exact Tender artifact.')
  }

  return { artifact_kind, artifact_ref, artifact_hash }
}

export function readTenderPackExecution(value: unknown) {
  const input = tenderObject(value)
  const release_pin = tenderArtifactPin(input.release_pin, ['ontology_release_bundle'])
  const packageData = tenderObject(input.package)
  const target_evidence_ref = input.target_evidence_ref

  if (typeof target_evidence_ref !== 'string' || !/^evidence:[0-9a-f]{64}$/.test(target_evidence_ref)) {
    throw new Error('Select an exact Tender source occurrence.')
  }

  return { release_pin, package: packageData, target_evidence_ref }
}

export function buildTenderAdvisoryReportCommand(
  context: TenderPreparationContext,
  operation: string,
  selection: {
    release_pin: TenderArtifactPin
    target_evidence_ref: string
    execution_epoch_pin?: TenderArtifactPin
    facts_projection_pin?: TenderArtifactPin
  }
) {
  if (!context.target_artifact_pin || !context.preparation_pin) {
    throw new Error('Choose a prepared Tender document.')
  }

  return {
    request_id: operation,
    idempotency_key: operation,
    target_artifact_pin: context.target_artifact_pin,
    preparation_pin: context.preparation_pin,
    review_record_pins: [],
    episode_pin: null,
    predecessor_report_pin: null,
    expected_material_context_revision: context.material_context_revision,
    admitted_advisory: selection
  }
}

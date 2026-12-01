"""Non-authoritative source-bound model preview, never a governed finding."""
from typing import Any, Literal
from pydantic import Field, model_validator
from contracts.ontology_building import ArtifactPinV1
from contracts.ontology_validation import RuntimeSemanticEvaluationBundleV1
from contracts.tender_review import _Artifact, _Contract, SourceOccurrenceSubjectV1


class AdditionalDevModelV1(_Contract):
    model_pin: ArtifactPinV1
    binding_hash: str = Field(pattern=r'^sha256:[0-9a-f]{64}$')
    observations: dict[str, Any]


class TenderDevPreviewCommandV1(_Contract):
    additional_models: tuple[AdditionalDevModelV1, ...] = Field(default=(), max_length=1)
    cursor_ref: str
    expected_material_context_revision: int
    target_artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    model_pin: ArtifactPinV1
    binding_hash: str = Field(pattern=r'^sha256:[0-9a-f]{64}$')
    subject: SourceOccurrenceSubjectV1
    supporting_subject: SourceOccurrenceSubjectV1 | None = None
    observations: dict[str, Any]
    observation_kind: Literal['MANUAL_SOURCE_OBSERVATIONS', 'COUNTERFACTUAL']
    observation_note: str = Field(min_length=1, max_length=4000)
    request_id: str = Field(min_length=1, max_length=200)


class TenderDevPreviewV1(_Artifact):
    schema_version: Literal['tender_dev_preview.v1'] = 'tender_dev_preview.v1'
    preview_ref: str
    preview_hash: str
    authority: Literal['DEVELOPMENT / NOT LEGALLY CERTIFIED'] = 'DEVELOPMENT / NOT LEGALLY CERTIFIED'
    model_binding: dict
    missing_basis: dict | None = Field(default=None, exclude_if=lambda v: v is None)
    combined_context: dict | None = Field(default=None, exclude_if=lambda v: v is None)
    subject: SourceOccurrenceSubjectV1
    observations: dict[str, Any]
    observation_kind: Literal['MANUAL_SOURCE_OBSERVATIONS', 'COUNTERFACTUAL']
    observation_note: str
    document_evidence: dict
    evaluation: RuntimeSemanticEvaluationBundleV1
    REF_FIELD = 'preview_ref'
    HASH_FIELD = 'preview_hash'
    KIND = 'tender_dev_preview'

    @property
    def target_evidence_refs(self) -> tuple[str, ...]:
        supporting = self.document_evidence.get('supporting_occurrence')
        if supporting is None:
            return (self.subject.evidence_ref,)
        if not isinstance(supporting, dict):
            raise ValueError('DEV_PREVIEW_BINDING_MISMATCH')
        subject = SourceOccurrenceSubjectV1.model_validate(supporting.get('subject'))
        if subject.evidence_ref == self.subject.evidence_ref:
            raise ValueError('DEV_PREVIEW_BINDING_MISMATCH')
        return (self.subject.evidence_ref, subject.evidence_ref)

    @model_validator(mode='after')
    def preview_is_bound_and_non_authoritative(self):
        binding = self.model_binding
        pin = binding.get('model_pin', {})
        if (binding.get('authority') != self.authority or
            (binding.get('organization_id'), binding.get('workspace_id')) != (self.organization_id, self.workspace_id) or
            binding.get('semantic_profile') != 'semantier_deterministic_v2' or
            not str(pin.get('artifact_ref', '')).startswith('compiled-rule-plan:dev-source-local:') or
            (pin.get('artifact_ref'), pin.get('artifact_hash')) != (self.evaluation.plan_ref, self.evaluation.plan_hash) or
            (self.evaluation.organization_id, self.evaluation.workspace_id) != (self.organization_id, self.workspace_id) or
            self.evaluation.observed_facts != self.observations or
            self.evaluation.target_evidence_refs != self.target_evidence_refs or
            self.document_evidence.get('subject') != self.subject.model_dump(mode='json') or
            not self.evaluation.execution_epoch_ref.startswith('tender-dev-preview:')):
            raise ValueError('DEV_PREVIEW_BINDING_MISMATCH')
        if self.combined_context is not None:
            from eos.artifact_hashing import content_hash
            combined = self.combined_context
            frozen = combined['binding']
            if (combined['context_hash'] != 'sha256:'+content_hash(frozen)
                or combined['context_ref'] != 'tender-dual-source-context:'+content_hash(frozen)
                or frozen['members'][0]['binding'] != binding
                or frozen['members'][0]['evaluation'] != self.evaluation.model_dump(mode='json')
                or frozen['target_artifact_pin'] != self.target_artifact_pin.model_dump(mode='json')
                or frozen['preparation_pin'] != self.preparation_pin.model_dump(mode='json')
                or frozen['subject'] != self.subject.model_dump(mode='json')
                or frozen['actor_ref'] != self.recorded_by
                or frozen['session_ref'] != self.session_ref):
                raise ValueError('DUAL_SOURCE_CONTEXT_BINDING_MISMATCH')
        if self.missing_basis is not None:
            from services.tender_missing_basis import project_missing_basis
            if self.missing_basis != project_missing_basis(self):
                raise ValueError('MISSING_BASIS_PROJECTION_MISMATCH')
        return self

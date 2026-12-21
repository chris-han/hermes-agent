"""Documentary review only: immutable opinions never confer semantic authority."""
from datetime import datetime, timedelta
from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator, field_serializer

from contracts.ontology_building import ArtifactPinV1
from contracts.ontology_validation import RuntimeJustificationV1
from contracts.tender_documentary_evidence import VerifiedDraftProofV1
from contracts.runtime_working_context import V2UtcDateTime
from eos.artifact_hashing import content_hash

Id = Annotated[str, Field(strict=True, min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/@+\-]*$")]
Hash = Annotated[str, Field(strict=True, pattern=r"^sha256:[0-9a-f]{64}$")]
Note = Annotated[str, Field(strict=True, max_length=20000)]
Material = Annotated[str, Field(strict=True, max_length=2000)]
Action = Literal["RECORD_CONCERN", "PROPOSE_CHANGE", "REQUEST_MATERIAL", "LEAVE_UNRESOLVED", "NO_CONCERN_RAISED_IN_SCOPE"]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def utc_only(self):
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, datetime) and (value.tzinfo is None or value.utcoffset() != timedelta(0)):
                raise ValueError("persisted times must be timezone-aware UTC")
        return self


class SourceOccurrenceSubjectV1(_Contract):
    kind: Literal["SOURCE_OCCURRENCE"]
    source_block_ref: Id
    evidence_ref: Id
    selector_hash: Hash


class GovernedFindingSubjectV1(_Contract):
    kind: Literal["GOVERNED_FINDING"]
    source_block_ref: Id
    evidence_ref: Id
    selector_hash: Hash
    journey_ref: Id
    episode_pin: ArtifactPinV1
    finding_pin: ArtifactPinV1


Subject = Annotated[SourceOccurrenceSubjectV1 | GovernedFindingSubjectV1, Field(discriminator="kind")]


class TenderSupportingCitationV1(_Contract):
    """Exact reviewer-selected source occurrence; the enclosing record owns attribution."""
    schema_version: Literal["tender_supporting_citation.v1"]
    artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    preparation_purpose: Literal["DESIGN_SOURCE", "RUNTIME_TARGET"]
    source_identity_ref: Id
    source_hash: Hash
    source_identity: dict
    canonical_source_ir_pin: ArtifactPinV1
    subject: SourceOccurrenceSubjectV1
    evidence: dict
    exact_quote: str = Field(strict=True, min_length=1)
    resolved_location: dict
    provision_label: str
    selection_origin: Literal["REVIEWER_SELECTED"]
    applicability: Literal["UNKNOWN"]


class _Opinion(_Contract):
    status: Literal["DRAFT", "RECORDED"]
    action: Action | None
    user_note: Note
    proposed_replacement: Note
    requested_material: Material
    supporting_citations: tuple[TenderSupportingCitationV1, ...] | None = Field(default=None, max_length=100, exclude_if=lambda value: value is None)

    dev_preview_pin: ArtifactPinV1 | None = Field(default=None, exclude_if=lambda value: value is None)
    professional_assessment_pin: ArtifactPinV1 | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def actionable_opinion(self):
        if self.dev_preview_pin is not None and (self.dev_preview_pin.artifact_kind != 'tender_dev_preview' or self.professional_assessment_pin is not None):
            raise ValueError('DEV_ADVISORY_PREVIEW_PIN_REQUIRED')
        if self.status == "RECORDED" and self.action is None:
            raise ValueError("recorded review requires an action")
        if self.action == "REQUEST_MATERIAL" and not self.requested_material.strip():
            raise ValueError("material request must name the material")
        return self


class TenderReviewRecordCommandV1(_Opinion):
    request_id: Id
    idempotency_key: Id
    expected_material_context_revision: Annotated[int, Field(strict=True, ge=0)]
    cursor_ref: Id
    target_artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    subject: Subject
    expected_head_pin: ArtifactPinV1 | None

    @model_validator(mode="after")
    def correct_kinds(self):
        for name, kind in (("target_artifact_pin", "workspace_artifact"), ("preparation_pin", "workspace_artifact_preparation"), ("expected_head_pin", "tender_review_record")):
            value = getattr(self, name)
            if value is not None and value.artifact_kind != kind:
                raise ValueError(f"{name} must pin {kind}")
        return self


class TenderAdmittedAdvisorySelectionV1(_Contract):
    release_pin: ArtifactPinV1
    execution_epoch_pin: ArtifactPinV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)
    target_evidence_ref: Id
    facts_projection_pin: ArtifactPinV1 | None = None

    @model_validator(mode="after")
    def exact_input_kinds(self):
        if self.release_pin.artifact_kind != "ontology_release_bundle":
            raise ValueError("ADVISORY_RELEASE_PIN_REQUIRED")
        if (self.facts_projection_pin is not None
                and self.facts_projection_pin.artifact_kind != "tender_observed_facts_projection_receipt"):
            raise ValueError("ADVISORY_FACT_PROJECTION_PIN_REQUIRED")
        if (self.execution_epoch_pin is not None
                and self.execution_epoch_pin.artifact_kind != "runtime_execution_epoch"):
            raise ValueError("ADVISORY_EXECUTION_EPOCH_PIN_REQUIRED")
        return self


class TenderDraftSuccessorCommandV1(_Contract):
    """Prepare or apply one scoped session draft; parsing this command grants no authority."""
    operation: Literal["PREPARE", "APPLY_VERIFIED", "CONTINUE_VERIFIED", "CAPTURE_OFFICIAL_AMENDMENT_DATE"]
    cursor_ref: Id
    expected_material_context_revision: int = Field(strict=True, ge=0)
    target_artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    proposal_record_pin: ArtifactPinV1
    draft_artifact_pin: ArtifactPinV1 | None = None
    draft_preparation_pin: ArtifactPinV1 | None = None
    admitted_advisory: TenderAdmittedAdvisorySelectionV1 | None = None
    predecessor_report_pin: ArtifactPinV1 | None = None
    decision_basis_pin: ArtifactPinV1 | None = None
    official_sources: Annotated[tuple[str, str, str, str], Field(max_length=4)] | None = None
    official_project_id: Id | None = None

    @model_validator(mode="after")
    def exact_draft_scope(self):
        common = ((self.target_artifact_pin, "workspace_artifact"),
                  (self.preparation_pin, "workspace_artifact_preparation"),
                  (self.proposal_record_pin, "tender_review_record"))
        successor = ((self.draft_artifact_pin, "workspace_artifact"),
                     (self.draft_preparation_pin, "workspace_artifact_preparation"),
                     (self.predecessor_report_pin, "tender_review_report"))
        if any(pin.artifact_kind != kind for pin, kind in common):
            raise ValueError("EXACT_DRAFT_INPUT_PINS_REQUIRED")
        if self.operation == "CAPTURE_OFFICIAL_AMENDMENT_DATE":
            if (self.official_sources is None or self.official_project_id is None or self.decision_basis_pin is not None
                    or self.admitted_advisory is not None or self.predecessor_report_pin is not None
                    or any(pin is None or pin.artifact_kind != kind for pin, kind in successor[:2])):
                raise ValueError("EXACT_OFFICIAL_AMENDMENT_INPUTS_REQUIRED")
            return self
        if self.official_sources is not None or self.official_project_id is not None:
            raise ValueError("UNEXPECTED_OFFICIAL_AMENDMENT_INPUTS")
        if self.operation == "CONTINUE_VERIFIED":
            basis = self.decision_basis_pin
            if (basis is None or basis.artifact_kind != "semantic_continuation_basis"
                    or self.admitted_advisory is not None or any(pin is not None for pin, _ in successor[:2])
                    or (self.predecessor_report_pin is not None
                        and self.predecessor_report_pin.artifact_kind != "tender_review_report")):
                raise ValueError("EXACT_SIGNED_DECISION_DRAFT_INPUTS_REQUIRED")
        elif self.decision_basis_pin is not None:
            raise ValueError("UNEXPECTED_SIGNED_DECISION_DRAFT_CONTEXT")
        elif self.operation == "PREPARE":
            if self.admitted_advisory is not None or any(pin is not None for pin, _ in successor):
                raise ValueError("DRAFT_PREPARE_HAS_APPLY_INPUTS")
        elif (self.admitted_advisory is None
              or any(pin is None or pin.artifact_kind != kind for pin, kind in successor)):
            raise ValueError("EXACT_VERIFIED_DRAFT_INPUT_PINS_REQUIRED")
        return self


class TenderDocumentRevisionLinkV1(_Contract):
    """Cross-target link from an original proposal to this report's successor recheck."""
    schema_version: Literal["tender_document_revision_link.v1"]
    predecessor_report_pin: ArtifactPinV1
    proposal_record_pin: ArtifactPinV1

    @model_validator(mode="after")
    def exact_pin_kinds(self):
        if self.predecessor_report_pin.artifact_kind != "tender_review_report":
            raise ValueError("document revision predecessor must pin tender_review_report")
        if self.proposal_record_pin.artifact_kind != "tender_review_record":
            raise ValueError("document revision proposal must pin tender_review_record")
        return self


class TenderDocumentDecisionSelectionV1(_Contract):
    continuation_basis: ArtifactPinV1
    formation: ArtifactPinV1 | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def exact_pin_kinds(self):
        if self.continuation_basis.artifact_kind != "semantic_continuation_basis":
            raise ValueError("DOCUMENT_DECISION_BASIS_PIN_REQUIRED")
        if self.formation is not None and self.formation.artifact_kind != "continuation_working_context_formation":
            raise ValueError("DOCUMENT_DECISION_FORMATION_PIN_REQUIRED")
        return self


class TenderClaimLinkV1(_Contract):
    assertion_id: Id
    quote: str
    status: Literal["EXACT", "MISSING", "MISMATCH"]
    reason: str


class TenderClaimChecksV1(_Contract):
    effect: str
    suggestion: str
    links: tuple[TenderClaimLinkV1, ...]
    exception_checked: bool
    exception_status: Literal["APPLIES", "DOES_NOT_APPLY", "UNKNOWN"]
    exception_reason: str
    questions: tuple[str, ...]
    issues: tuple[str, ...]


class TenderDocumentDecisionSnapshotV1(_Contract):
    claim_checks: TenderClaimChecksV1 | None = Field(default=None, exclude_if=lambda value: value is None)
    selection: TenderDocumentDecisionSelectionV1
    message_id: Annotated[int, Field(strict=True, gt=0)]
    answer: str
    evidence: tuple[ArtifactPinV1, ...]
    unresolved_questions: tuple[str, ...]


class TenderAmendmentFindingV1(_Contract):
    previous_record_pin: ArtifactPinV1
    evidence_record_pin: ArtifactPinV1
    disposition: Literal["RETAINED", "REASSESSED"]
    reason: Annotated[str, Field(strict=True, min_length=1, max_length=2000, pattern=r"\S")]


class TenderExternalAmendmentV1(_Contract):
    predecessor_report_pin: ArtifactPinV1
    effect: Literal["ISSUED_EFFECTIVE"]
    findings: tuple[TenderAmendmentFindingV1, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def exact_manifest(self):
        if self.predecessor_report_pin.artifact_kind != "tender_review_report":
            raise ValueError("AMENDMENT_REPORT_REQUIRED")
        previous = set()
        evidence = {}
        for finding in self.findings:
            source, target = finding.previous_record_pin, finding.evidence_record_pin
            if any(p.artifact_kind != "tender_review_record" for p in (source, target)):
                raise ValueError("AMENDMENT_RECORD_REQUIRED")
            if source in previous:
                raise ValueError("AMENDMENT_DUPLICATE_PREDECESSOR")
            previous.add(source)
            # One unchanged-terms clause may preserve multiple opinions.
            if target in evidence and (evidence[target], finding.disposition) != ("RETAINED", "RETAINED"):
                raise ValueError("AMENDMENT_AMBIGUOUS_REPLACEMENT")
            evidence[target] = finding.disposition
        return self


class TenderPositionCoverageV1(_Contract):
    source_block_ref: Id
    block_type: Literal["paragraph", "cell"]
    ordinal: int
    state: Literal["RECORDED", "UNRESOLVED", "UNREVIEWED", "EXCLUDED"]


class TenderActiveFindingV1(_Contract):
    record_pin: ArtifactPinV1
    action: Action
    opinion: Note
    exact_quote: str


class TenderReviewReportCommandV1(_Contract):
    include_document_coverage: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    external_amendment: TenderExternalAmendmentV1 | None = Field(default=None, exclude_if=lambda value: value is None)

    request_id: Id
    idempotency_key: Id
    target_artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    review_record_pins: tuple[ArtifactPinV1, ...]
    episode_pin: ArtifactPinV1 | None
    expected_material_context_revision: Annotated[int, Field(strict=True, ge=0)]
    predecessor_report_pin: ArtifactPinV1 | None
    historical_material_context_revision: Annotated[int, Field(strict=True, ge=0)] | None = Field(
        default=None, exclude_if=lambda value: value is None)
    admitted_advisory: TenderAdmittedAdvisorySelectionV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)
    document_revision: TenderDocumentRevisionLinkV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)
    legal_verification_status: Literal[
        "EVALUATED", "UNAVAILABLE_NO_ELIGIBLE_LAW_PACK", "UNSUPPORTED", "NOT_RUN",
    ] | None = Field(default=None, exclude_if=lambda value: value is None)

    document_decision: TenderDocumentDecisionSelectionV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def correct_kinds(self):
        for name, kind in (("target_artifact_pin", "workspace_artifact"), ("preparation_pin", "workspace_artifact_preparation"), ("predecessor_report_pin", "tender_review_report")):
            pin = getattr(self, name)
            if pin is not None and pin.artifact_kind != kind:
                raise ValueError(f"{name} must pin {kind}")
        return self

    @model_validator(mode="after")
    def unique_manifest(self):
        if self.external_amendment or self.include_document_coverage:
            if (type(self) is not TenderReviewReportCommandV1 or self.episode_pin or self.document_decision
                    or self.admitted_advisory or self.document_revision or self.historical_material_context_revision is not None
                    or (self.external_amendment and self.predecessor_report_pin)):
                raise ValueError("AMENDMENT_DOCUMENTARY_SCOPE_REQUIRED")
        refs = [pin.artifact_ref for pin in self.review_record_pins]
        if len(refs) != len(set(refs)) or any(pin.artifact_kind != "tender_review_record" for pin in self.review_record_pins):
            raise ValueError("report requires unique exact review record pins")
        if self.historical_material_context_revision is not None and (
                type(self) is not TenderReviewReportCommandV1 or not refs or self.predecessor_report_pin is None
                or self.episode_pin is not None or self.admitted_advisory is not None
                or self.document_decision is not None or self.document_revision is not None):
            raise ValueError("historical report requires a predecessor and an exact documentary record manifest")
        if self.document_revision is not None:
            if self.predecessor_report_pin is not None:
                raise ValueError("document revision already identifies its predecessor report")
            if self.episode_pin is not None:
                raise ValueError("document revision report cannot mix a native inspection episode")
            if self.legal_verification_status is None:
                raise ValueError("document revision requires an explicit legal verification status")
            if (self.admitted_advisory is not None) != (self.legal_verification_status == "EVALUATED"):
                raise ValueError("legal verification status must match the admitted advisory")
        elif self.legal_verification_status is not None:
            raise ValueError("legal verification status requires a document revision")
        if self.document_revision is not None and self.admitted_advisory is not None and (
                self.review_record_pins or self.episode_pin is not None):
            raise ValueError("admitted advisory successor cannot mix reviewer records or native findings")
        return self


class _Artifact(_Contract):
    organization_id: Id
    workspace_id: Id
    session_ref: Id
    task_key: Hash
    target_artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    source_identity_ref: Id
    source_hash: Hash
    canonical_source_ir_pin: ArtifactPinV1
    recorded_by: Id
    recorded_at: V2UtcDateTime
    request_id: Id
    idempotency_key: Id
    documentary_status: Literal["PROPOSED"] = "PROPOSED"
    REF_FIELD: ClassVar[str]
    HASH_FIELD: ClassVar[str]
    KIND: ClassVar[str]

    @model_validator(mode="after")
    def bound_identity(self):
        basis = self.model_dump(mode="json", exclude={self.REF_FIELD, self.HASH_FIELD})
        digest = content_hash(basis)
        if (getattr(self, self.REF_FIELD), getattr(self, self.HASH_FIELD)) != (self.KIND.replace("_", "-") + ":" + digest, "sha256:" + digest):
            raise ValueError("documentary artifact identity mismatch")
        expected_task = "sha256:" + content_hash({"session_ref": self.session_ref, "target_artifact_pin": self.target_artifact_pin.model_dump(mode="json")})
        if self.task_key != expected_task:
            raise ValueError("task identity mismatch")
        return self

    def pin(self):
        return ArtifactPinV1(artifact_kind=self.KIND, artifact_ref=getattr(self, self.REF_FIELD), artifact_hash=getattr(self, self.HASH_FIELD))

    @classmethod
    def create(cls, **values):
        for name, field in cls.model_fields.items():
            if name not in values and not field.is_required():
                values[name] = field.get_default(call_default_factory=True)
        # Absent optional citations preserve every legacy hash and wire shape.
        for optional in ("external_amendment", "document_coverage", "active_findings", "supporting_citations", "professional_assessment_pin", "dev_preview_pin", "dev_preview_snapshot", "combined_context", "missing_basis", "admitted_advisory", "weighted_scenario", "decision_intent", "document_revision", "document_decision"):
            if values.get(optional) is None:
                values.pop(optional, None)
        digest = content_hash(values)
        return cls.model_validate({**values, cls.REF_FIELD: cls.KIND.replace("_", "-") + ":" + digest, cls.HASH_FIELD: "sha256:" + digest})


class TenderReviewRecordV1(_Artifact, _Opinion):
    schema_version: Literal["tender_review_record.v1"]
    record_ref: Id
    record_hash: Hash
    subject: Subject
    predecessor_record_pin: ArtifactPinV1 | None
    expected_head_pin: ArtifactPinV1 | None
    exact_quote: str = Field(strict=True)
    resolved_location: dict
    input_qualification: Literal["SOURCE_DOCUMENTARY_ONLY", "NATIVE_FINDING_LIVE_UNQUALIFIED"]
    machine_status: str | None
    dev_preview_snapshot: dict | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode='after')
    def development_advisory_only(self):
        if (self.dev_preview_pin is None) != (self.dev_preview_snapshot is None):
            raise ValueError('DEV_ADVISORY_SNAPSHOT_REQUIRED')
        if self.dev_preview_snapshot is not None:
            from contracts.tender_dev_preview import TenderDevPreviewV1
            preview = TenderDevPreviewV1.model_validate(self.dev_preview_snapshot)
            if (preview.pin() != self.dev_preview_pin or preview.subject != self.subject
                or self.input_qualification != 'SOURCE_DOCUMENTARY_ONLY' or self.machine_status is not None
                or any(getattr(preview, name) != getattr(self, name) for name in
                    ('organization_id','workspace_id','session_ref','recorded_by','target_artifact_pin','preparation_pin',
                     'source_identity_ref','source_hash','canonical_source_ir_pin'))):
                raise ValueError('DEV_ADVISORY_BINDING_MISMATCH')
        return self

    REF_FIELD = "record_ref"
    HASH_FIELD = "record_hash"
    KIND = "tender_review_record"


ADMITTED_ADVISORY_DOCX_POLICY = 'tender_admitted_advisory_docx.v1'


class TenderAdmittedAdvisoryResultV1(_Contract):
    draft_proof: VerifiedDraftProofV1 | None = Field(default=None, exclude_if=lambda value: value is None)
    release_pin: ArtifactPinV1
    execution_epoch_pin: ArtifactPinV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)
    certified_execution_pin: ArtifactPinV1
    compiled_plan_pin: ArtifactPinV1
    target_evidence: dict
    legal_sections: tuple[dict, ...]
    facts_projection_pin: ArtifactPinV1 | None
    unknown_fact_refs: tuple[Id, ...]
    rule_evaluations: tuple[dict, ...]
    justifications: tuple[RuntimeJustificationV1, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None)
    diagnostic_summary: Literal["MATCH", "NO_MATCH", "UNKNOWN"]
    authority_scope: Literal["BOUNDED_INTERNAL_ADVISORY", "EXPERIMENTAL_ARTICLE33_ADVISORY"]
    experimental_reference_pin: ArtifactPinV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)
    experimental_source_hash: Hash | None = Field(default=None, exclude_if=lambda value: value is None)
    experimental_source_review_hash: Hash | None = Field(default=None, exclude_if=lambda value: value is None)
    platform_warning: Literal["ADVISORY_NOT_A_LEGAL_FINDING"]


class TenderReviewReportV1(_Artifact):
    external_amendment: TenderExternalAmendmentV1 | None = Field(default=None, exclude_if=lambda value: value is None)
    document_coverage: tuple[TenderPositionCoverageV1, ...] | None = Field(default=None, exclude_if=lambda value: value is None)
    active_findings: tuple[TenderActiveFindingV1, ...] | None = Field(default=None, exclude_if=lambda value: value is None)
    schema_version: Literal["tender_review_report.v1"]
    report_ref: Id
    report_hash: Hash
    review_record_pins: tuple[ArtifactPinV1, ...]
    records: tuple[TenderReviewRecordV1, ...]
    predecessor_report_pin: ArtifactPinV1 | None
    admitted_advisory: TenderAdmittedAdvisoryResultV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)
    document_decision: TenderDocumentDecisionSnapshotV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)
    episode_pin: ArtifactPinV1 | None
    native_context_pin: ArtifactPinV1 | None = None
    native_result_pin: ArtifactPinV1 | None = None
    native_basis_snapshot: dict | None = None
    native_finding_inventory: tuple[ArtifactPinV1, ...]
    unreviewed_finding_pins: tuple[ArtifactPinV1, ...]
    coverage: Literal["MANUAL_RECORDED_SCOPE_AUTOMATION_NOT_RUN", "SOURCE_GROUNDED_ADVICE_RECORDED_NATIVE_INSPECTION_NOT_RUN", "NATIVE_CANDIDATE_SCOPE_LIVE_UNQUALIFIED", "ADMITTED_SOURCE_SCOPED_ADVISORY", "DOCUMENT_DECISION_PROPOSED"]
    limitations: tuple[str, ...]
    projection_version: Literal["tender_review_report_projection.v1"]
    REF_FIELD = "report_ref"
    HASH_FIELD = "report_hash"
    KIND = "tender_review_report"

    @model_validator(mode="after")
    def frozen_manifest(self):
        if self.document_coverage is not None:
            refs = [p.source_block_ref for p in self.document_coverage]
            if (len(set(refs)) != len(refs) or self.episode_pin or self.document_decision or self.admitted_advisory
                    or self.schema_version != "tender_review_report.v1"):
                raise ValueError("INVALID_DOCUMENT_COVERAGE")
        if (self.external_amendment is None) != (self.active_findings is None):
            raise ValueError("AMENDMENT_SNAPSHOT_REQUIRED")
        if self.external_amendment:
            if self.predecessor_report_pin or self.document_coverage is None:
                raise ValueError("AMENDMENT_INVALID_MANIFEST")
            current = {r.pin() for r in self.records if r.status == "RECORDED"}
            for change in self.external_amendment.findings:
                if change.evidence_record_pin not in current:
                    raise ValueError("AMENDMENT_CURRENT_EVIDENCE_REQUIRED")
            retained = {change.previous_record_pin for change in self.external_amendment.findings
                        if change.disposition == "RETAINED"}
            anchors = {change.evidence_record_pin for change in self.external_amendment.findings
                       if change.disposition == "RETAINED"}
            active = {f.record_pin for f in self.active_findings}
            if active != (current - anchors) | retained or len(active) != len(self.active_findings):
                raise ValueError("AMENDMENT_FINDING_CONSERVATION")
        if (self.document_decision is not None) != (self.coverage == "DOCUMENT_DECISION_PROPOSED"):
            raise ValueError("DOCUMENT_DECISION_COVERAGE_MISMATCH")
        if self.document_decision is not None and (self.episode_pin is not None or self.admitted_advisory is not None):
            raise ValueError("DOCUMENT_DECISION_REPORT_SCOPE_MISMATCH")
        if (self.admitted_advisory is not None and self.admitted_advisory.draft_proof is not None
                and self.schema_version != "tender_review_report.v3"):
            raise ValueError("DOCUMENTARY_HYPOTHESIS_DRAFT_ONLY")
        if self.admitted_advisory is not None and (self.episode_pin is not None or self.records):
            raise ValueError("ADVISORY_CANNOT_ENTER_NATIVE_FINDINGS")
        if self.episode_pin is not None and any(record.dev_preview_pin for record in self.records):
            raise ValueError('DEV_ADVISORY_CANNOT_ENTER_NATIVE_FINDINGS')
        refs = [pin.artifact_ref for pin in self.review_record_pins]
        if len(refs) != len(set(refs)):
            raise ValueError("duplicate report records")
        if (self.admitted_advisory is not None) != (self.coverage == "ADMITTED_SOURCE_SCOPED_ADVISORY"):
            raise ValueError("report coverage must match its admitted advisory")
        if self.episode_pin is None and (self.native_finding_inventory or self.unreviewed_finding_pins or self.coverage not in {"MANUAL_RECORDED_SCOPE_AUTOMATION_NOT_RUN", "SOURCE_GROUNDED_ADVICE_RECORDED_NATIVE_INSPECTION_NOT_RUN", "ADMITTED_SOURCE_SCOPED_ADVISORY", "DOCUMENT_DECISION_PROPOSED"}):
            raise ValueError("manual report cannot claim an automated inventory")
        if self.episode_pin is None and self.admitted_advisory is None and self.document_decision is None and bool(any(r.professional_assessment_pin for r in self.records)) != (self.coverage == "SOURCE_GROUNDED_ADVICE_RECORDED_NATIVE_INSPECTION_NOT_RUN"):
            raise ValueError('report advice coverage must match its recorded suggestion pins')
        inventory = {(pin.artifact_ref, pin.artifact_hash) for pin in self.native_finding_inventory}
        if len(inventory) != len(self.native_finding_inventory):
            raise ValueError("duplicate native candidates")
        reviewed = {(record.subject.finding_pin.artifact_ref, record.subject.finding_pin.artifact_hash)
                    for record in self.records if isinstance(record.subject, GovernedFindingSubjectV1) and record.status == "RECORDED"}
        if not reviewed.issubset(inventory):
            raise ValueError("reviewed finding outside report inventory")
        expected = tuple(pin for pin in self.native_finding_inventory if (pin.artifact_ref, pin.artifact_hash) not in reviewed)
        if self.unreviewed_finding_pins != expected:
            raise ValueError("unreviewed candidate conservation mismatch")
        if self.native_basis_snapshot is not None:
            from contracts.tender_legal_compliance import TenderFrozenComplianceDecisionV1
            from contracts.evidence_location import SourceIdentity, EvidenceRef
            expected_originals = {}
            for raw in self.native_basis_snapshot.get("compliance_decisions", ()):
                attached = TenderFrozenComplianceDecisionV1.model_validate(raw)
                basis = attached.basis
                if (basis.episode != self.episode_pin or basis.inspection_result != self.native_result_pin
                    or (basis.organization_id, basis.workspace_id) != (self.organization_id, self.workspace_id)
                    or (basis.finding.finding_id, basis.finding.finding_hash) not in inventory):
                    raise ValueError("REPORT_COMPLIANCE_BINDING_MISMATCH")
                for evidence in basis.finding.model_dump(mode="json", by_alias=True)["evidenceRefs"]:
                    ref = EvidenceRef.model_validate(evidence)
                    expected_originals[(attached.decision.artifact_ref, "TENDER", ref.evidence_ref)] = (
                        attached.decision.pin(), self.source_identity_ref, self.source_hash,
                        basis.target_ir, ref, None)
                for identity, ir, evidence, citation in basis.original_provisions():
                    expected_originals[(attached.decision.artifact_ref, "NORMATIVE", evidence.evidence_ref)] = (
                        attached.decision.pin(), identity.source_identity_ref,
                        identity.source_hash, ir, evidence, citation)
            if "compliance_selection" in self.native_basis_snapshot:
                from contracts.tender_legal_compliance import freeze_assessment_selection, TenderAssessmentSelectionV1
                actual_selection = tuple(TenderAssessmentSelectionV1.model_validate(value) for value in self.native_basis_snapshot["compliance_selection"])
                expected_selection = freeze_assessment_selection(inventory=self.native_finding_inventory, entries=self.native_basis_snapshot.get("compliance_decisions", ()))
                if actual_selection != expected_selection:
                    raise ValueError("REPORT_ASSESSMENT_SELECTION_MISMATCH")
            if "compliance_originals" in self.native_basis_snapshot:
                seen = set()
                for original in self.native_basis_snapshot["compliance_originals"]:
                    decision = ArtifactPinV1.model_validate(original["decision"])
                    identity = SourceIdentity.model_validate(original["identity"])
                    evidence = EvidenceRef.model_validate(original["evidence"])
                    key = (decision.artifact_ref, original["role"], evidence.evidence_ref)
                    actual = (decision, identity.source_identity_ref, identity.source_hash,
                              ArtifactPinV1.model_validate(original["canonical_source_ir"]), evidence, original.get("citation"))
                    if (key in seen or expected_originals.get(key) != actual
                        or (identity.organization_id, identity.workspace_id) != (self.organization_id, self.workspace_id)
                        or bool(original["location"]) != (original["status"] in ("exact", "relocated_exact"))):
                        raise ValueError("REPORT_COMPLIANCE_ORIGINAL_MISMATCH")
                    seen.add(key)
                if seen != set(expected_originals):
                    raise ValueError("REPORT_COMPLIANCE_ORIGINAL_INVENTORY_MISMATCH")
        if tuple(record.pin() for record in self.records) != self.review_record_pins:
            raise ValueError("frozen report record manifest mismatch")
        for record in self.records:
            if (record.organization_id, record.workspace_id, record.session_ref, record.task_key, record.recorded_by) != (self.organization_id, self.workspace_id, self.session_ref, self.task_key, self.recorded_by):
                raise ValueError("foreign report record")
        return self


class TenderReviewDocxDerivativeV1(_Artifact):
    """Native report custody receipt; independent of legacy detection runs."""
    schema_version: Literal["tender_review_docx_derivative.v1"]
    derivative_ref: Id
    derivative_hash: Hash
    report_pin: ArtifactPinV1
    content_hash: Hash
    byte_size: Annotated[int, Field(strict=True, ge=0)]
    byte_owner_ref: str
    projection_manifest: dict
    REF_FIELD = "derivative_ref"
    HASH_FIELD = "derivative_hash"
    KIND = "tender_review_docx_derivative"

    @model_validator(mode="after")
    def report_custody(self):
        digest = self.content_hash[7:]
        if (self.report_pin.artifact_kind != "tender_review_report"
            or self.byte_owner_ref != f"artifacts/workspace-originals/sha256/{digest[:2]}/{digest}"
            or self.projection_manifest.get("report_pin") != self.report_pin.model_dump(mode="json")
            or self.projection_manifest.get("native_projection_policy") not in {"tender_native_report_docx.v1", "tender_native_report_docx.v2", "tender_documentary_opinion_docx.v1", "tender_native_report_docx.v3", "tender_documentary_opinion_docx.v2", "tender_documentary_opinion_docx.v3", ADMITTED_ADVISORY_DOCX_POLICY}):
            raise ValueError("NATIVE_DOCX_REPORT_BINDING_MISMATCH")
        return self


class DocumentaryOriginalV1(_Contract):
    """A selected original is documentary custody, never a normative provision."""
    logical_source_id: str
    artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    source_identity_ref: Id
    source_hash: Hash
    canonical_source_ir_pin: ArtifactPinV1


class TenderAuthoredQueryV1(_Contract):
    schema_version: Literal['tender_authored_query.v1']
    authorship: Literal['EXPLICIT_AI_NOMINATION', 'EXPLICIT_USER_NOMINATION']
    nomination: str = Field(min_length=1, max_length=2000)
    authored_spec_sha256: Hash
    request: 'SourceTextQueryRequest'
    originals: tuple[DocumentaryOriginalV1, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode='after')
    def source_manifest(self):
        if self.authored_spec_sha256 != 'sha256:' + content_hash(self.request.spec):
            raise ValueError('authored query hash mismatch')
        if len({p.logical_source_id for p in self.originals}) != len(self.originals):
            raise ValueError('duplicate documentary original')
        if {p.logical_source_id for p in self.originals} != {p.logical_source_id for p in self.request.sources}:
            raise ValueError('documentary original manifest mismatch')
        return self


class DocumentaryOccurrenceV1(_Contract):
    identity: 'SourceIdentity'
    canonical_source_ir_pin: ArtifactPinV1
    evidence: 'EvidenceRef | None'
    location: dict
    exact_quote: str = Field(min_length=1)
    quote_hash: Hash

    @field_serializer('identity', 'evidence')
    def source_wire(self, value):
        return None if value is None else value.model_dump(mode='json', by_alias=True)

    @model_validator(mode='after')
    def exact_binding(self):
        from hashlib import sha256
        from pydantic import TypeAdapter
        from contracts.evidence_location import PdfPageRect, HtmlTextRange, DocxStructuralRange
        TypeAdapter(PdfPageRect | HtmlTextRange | DocxStructuralRange).validate_python(self.location)
        if self.quote_hash != 'sha256:' + sha256(self.exact_quote.encode()).hexdigest():
            raise ValueError('documentary quote mismatch')
        if self.location.get('exactText') != self.exact_quote:
            raise ValueError('documentary location quote mismatch')
        if self.evidence is None:
            if self.location.get('kind') != 'html_text_range' or self.location.get('sourceHash') != self.identity.source_hash or self.location.get('quoteHash') != self.quote_hash:
                raise ValueError('documentary HTML occurrence mismatch')
        elif (self.evidence.source_identity_ref != self.identity.source_identity_ref
            or self.evidence.organization_id != self.identity.organization_id
            or self.evidence.workspace_id != self.identity.workspace_id
            or self.evidence.selector.exact_quote != self.exact_quote
            or self.evidence.selector_hash != self.evidence.selector.selector_hash()):
            raise ValueError('documentary occurrence mismatch')
        return self


class DocumentaryLawV1(_Contract):
    article: str
    logical_source_id: str
    edition: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    original: DocumentaryOriginalV1
    occurrence: DocumentaryOccurrenceV1


class TenderDocumentaryCandidateV1(_Contract):
    schema_version: Literal['tender_documentary_candidate.v1']
    query_artifact_pin: ArtifactPinV1
    authored_query: TenderAuthoredQueryV1
    tender: DocumentaryOccurrenceV1
    retrieval: dict
    laws: tuple[DocumentaryLawV1, ...]
    applicability: Literal['UNKNOWN']
    review_state: Literal['UNREVIEWED']
    association: Literal['EXPLICIT_NOMINATION_NOT_APPLICABILITY']

    @model_validator(mode='after')
    def frozen_retrieval(self):
        from services.source_text_query_service import verify_source_text_export
        from services.source_text_query_engine import digest
        verify_source_text_export(self.retrieval)
        if self.retrieval['start']['request'] != self.authored_query.request.model_dump(mode='json'):
            raise ValueError('documentary query mismatch')
        output = self.retrieval['output']
        if output['state'] not in ('COMPLETE_EMPTY', 'COMPLETE_NONEMPTY'):
            raise ValueError('incomplete retrieval cannot attach as complete')
        actual = []
        originals = {x.logical_source_id: x for x in self.authored_query.originals}
        pins = {x.logical_source_id: x for x in self.authored_query.request.sources}
        for law in self.laws:
            pin = pins[law.logical_source_id]
            identity = law.occurrence.identity
            if law.original != originals[law.logical_source_id] or (identity.organization_id, identity.workspace_id, identity.source_hash) != (
                    self.authored_query.request.organization_id, self.authored_query.request.workspace_id, 'sha256:' + pin.raw_sha256):
                raise ValueError('documentary law source mismatch')
            if (identity.source_identity_ref, identity.source_hash, law.occurrence.canonical_source_ir_pin) != (law.original.source_identity_ref, law.original.source_hash, law.original.canonical_source_ir_pin):
                raise ValueError('documentary exact original binding mismatch')
            if law.edition != pin.edition:
                raise ValueError('documentary edition mismatch')
            actual.append(dict(article=law.article, source_path=law.logical_source_id, source_hash=pin.text_sha256,
                raw_hash=pin.raw_sha256, edition=law.edition, text=law.occurrence.exact_quote,
                text_hash=law.occurrence.quote_hash.removeprefix('sha256:'), start=law.start, end=law.end))
        if digest(sorted(actual, key=lambda a:a['article'])) != digest(sorted(output['articles'], key=lambda a:a['article'])):
            raise ValueError('documentary article manifest mismatch')
        return self


class TenderReviewReportV2(TenderReviewReportV1):
    schema_version: Literal['tender_review_report.v2']
    projection_version: Literal['tender_review_report_projection.v2']
    documentary_candidates: tuple[TenderDocumentaryCandidateV1, ...] = Field(min_length=1, max_length=1)

    @model_validator(mode='after')
    def candidate_scope(self):
        for candidate in self.documentary_candidates:
            if (candidate.authored_query.request.organization_id, candidate.authored_query.request.workspace_id) != (self.organization_id, self.workspace_id):
                raise ValueError('documentary query scope mismatch')
            source = candidate.tender
            if (source.identity.organization_id, source.identity.workspace_id, source.identity.source_identity_ref,
                source.identity.source_hash, source.canonical_source_ir_pin) != (
                self.organization_id, self.workspace_id, self.source_identity_ref, self.source_hash, self.canonical_source_ir_pin):
                raise ValueError('documentary report-to-clause mismatch')
            if (candidate.retrieval['start']['actor_id'], candidate.retrieval['start']['session_id']) != (self.recorded_by, self.session_ref):
                raise ValueError('documentary retrieval owner mismatch')
        return self


class TenderReviewReportV3(TenderReviewReportV1):
    schema_version: Literal['tender_review_report.v3']
    projection_version: Literal['tender_review_report_projection.v3']
    document_revision: TenderDocumentRevisionLinkV1
    legal_verification_status: Literal[
        "EVALUATED", "UNAVAILABLE_NO_ELIGIBLE_LAW_PACK", "UNSUPPORTED", "NOT_RUN",
    ]

    @model_validator(mode='after')
    def revision_successor_scope(self):
        if self.predecessor_report_pin is not None:
            raise ValueError('document revision already identifies its predecessor report')
        if self.episode_pin is not None:
            raise ValueError('document revision report cannot mix a native inspection episode')
        if (self.admitted_advisory is not None) != (self.legal_verification_status == "EVALUATED"):
            raise ValueError('legal verification status must match the admitted advisory')
        if self.admitted_advisory and self.admitted_advisory.draft_proof:
            advisory = self.admitted_advisory
            proof = advisory.draft_proof
            evidence = proof.observation
            if ((evidence.organization_id, evidence.workspace_id, evidence.session_ref, evidence.actor_id) !=
                    (self.organization_id, self.workspace_id, self.session_ref, self.recorded_by)
                    or (evidence.target, evidence.preparation, evidence.subject.source_hash) !=
                       (self.target_artifact_pin, self.preparation_pin, self.source_hash)
                    or evidence.proposal != self.document_revision.proposal_record_pin
                    or evidence.review.release != advisory.release_pin or advisory.unknown_fact_refs
                    or proof.facts_projection != advisory.facts_projection_pin or advisory.authority_scope != "BOUNDED_INTERNAL_ADVISORY"
                    or tuple(d.rule_id for d in proof.dispositions) !=
                       tuple(rule["rule_id"] for rule in advisory.rule_evaluations)):
                raise ValueError("DRAFT_PROOF_REPORT_MISMATCH")
        return self


class TenderCandidateReportCommandV1(TenderReviewReportCommandV1):
    schema_version: Literal['tender_candidate_report_command.v1']
    cursor_ref: Id
    query_artifact_pin: ArtifactPinV1
    subject: SourceOccurrenceSubjectV1
    start_offset: int = Field(strict=True, ge=0)
    end_offset: int = Field(strict=True, gt=0)
    exact_quote: str = Field(min_length=1, max_length=20000)


from contracts.source_text_query import SourceTextQueryRequest
from contracts.evidence_location import SourceIdentity, EvidenceRef
TenderAuthoredQueryV1.model_rebuild()
DocumentaryOccurrenceV1.model_rebuild()
TenderDocumentaryCandidateV1.model_rebuild()
TenderReviewReportV2.model_rebuild()
TenderReviewReportV3.model_rebuild()


class TenderPocReviewCommandV1(_Contract):
    cursor_ref: Id
    expected_material_context_revision: int = Field(ge=0)
    target_artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    screening_artifact_pin: ArtifactPinV1
    screening_preparation_pin: ArtifactPinV1


class TenderPocFindingV1(_Contract):
    finding_id: Id
    title: str
    status: Literal['REVIEW_REQUIRED', 'NOT_ESTABLISHED']
    source: DocumentaryOccurrenceV1
    screening: DocumentaryOccurrenceV1
    supporting_context: tuple[DocumentaryOccurrenceV1, ...]
    why_this_matters: str
    conditions: tuple[str, ...]
    unknowns: tuple[str, ...]
    next_action: str
    source_support: Literal['SOURCE_QUOTE_SUPPORTED'] = 'SOURCE_QUOTE_SUPPORTED'
    screening_support: Literal['POC_RULE_CELL_MATCHED'] = 'POC_RULE_CELL_MATCHED'
    applicability: Literal['RULE_APPLICABILITY_NOT_ESTABLISHED'] = 'RULE_APPLICABILITY_NOT_ESTABLISHED'
    legal_validity: Literal['LEGAL_VALIDITY_UNKNOWN'] = 'LEGAL_VALIDITY_UNKNOWN'
    graph_artifact_id: Id
    graph_version: Id
    graph_hash: Hash
    selection_hash: str


class TenderPocReviewV1(_Artifact):
    schema_version: Literal['tender_poc_review.v1'] = 'tender_poc_review.v1'
    review_ref: Id
    review_hash: Hash
    screening_artifact_pin: ArtifactPinV1
    screening_preparation_pin: ArtifactPinV1
    findings: tuple[TenderPocFindingV1, ...]
    method: Literal['BOUNDED_SOURCE_SCREENING_NO_MODEL'] = 'BOUNDED_SOURCE_SCREENING_NO_MODEL'
    limitations: tuple[str, ...]
    REF_FIELD = 'review_ref'
    HASH_FIELD = 'review_hash'
    KIND = 'tender_poc_review'


class TenderProfessionalAssessmentV1(_Contract):
    classification: Literal['REVIEW_REQUIRED', 'NOT_ESTABLISHED', 'UNKNOWN']
    requirement_type: Literal['supplier_participation', 'technical_material', 'unknown']
    source_evidence_ref: str
    source_quote: str
    screening_evidence_ref: str
    screening_quote: str
    rationale: str = Field(min_length=1, max_length=4000)
    conditions: tuple[str, ...] = Field(min_length=1, max_length=12)
    uncertainties: tuple[str, ...] = Field(min_length=1, max_length=12)
    next_action: str = Field(min_length=1, max_length=2000)
    treatment_examples: tuple[str, ...] = Field(max_length=12)
    legal_validity: Literal['UNKNOWN']
    rule_applicability: Literal['NOT_ESTABLISHED']


from contracts.runtime_judgment_execution import _Artifact as _RequestArtifact


class TenderProfessionalRequestV1(_RequestArtifact):
    PREFIX = 'tender-professional-request:'
    schema_version: Literal['tender_professional_request.v1'] = 'tender_professional_request.v1'
    request_id: str
    actor_ref: str
    session_ref: str
    claim_token: str
    reserved_at: V2UtcDateTime
    reservation_usd: Literal[1] = 1
    wire: dict

    def pin(self):
        return ArtifactPinV1(artifact_kind='tender_professional_request', artifact_ref=self.artifact_ref, artifact_hash=self.artifact_hash)


class TenderScopedAdviceFindingV1(_Contract):
    source_position: int = Field(strict=True, ge=1)
    source_evidence_ref: Id
    source_quote: str = Field(min_length=1)
    legal_evidence_refs: tuple[Id, ...] = Field(min_length=1, max_length=3)
    classification: Literal['REVIEW_REQUIRED', 'NOT_ESTABLISHED', 'UNKNOWN']
    rationale: str = Field(min_length=1, max_length=4000)
    conditions: tuple[str, ...] = Field(min_length=1, max_length=12)
    uncertainties: tuple[str, ...] = Field(min_length=1, max_length=12)
    next_action: str = Field(min_length=1, max_length=2000)


class TenderScopedAdviceV1(_Contract):
    schema_version: Literal['tender_scoped_advice.v1']
    findings: tuple[TenderScopedAdviceFindingV1, ...] = Field(min_length=1, max_length=6)
    coverage: Literal['ONLY_SUPPLIED_SCOPE_NOT_WHOLE_DOCUMENT']
    legal_validity: Literal['UNKNOWN']
    rule_applicability: Literal['NOT_ESTABLISHED']


class TenderScopedAdviceWireFindingV1(_Contract):
    """Compact model-authored content; exact quotations and policy constants are server-bound."""
    source_position: int = Field(strict=True, ge=1)
    legal_evidence_refs: tuple[Id, ...] = Field(min_length=1, max_length=3)
    classification: Literal['REVIEW_REQUIRED', 'NOT_ESTABLISHED', 'UNKNOWN']
    rationale: str = Field(min_length=1, max_length=4000)
    conditions: tuple[str, ...] = Field(min_length=1, max_length=12)
    uncertainties: tuple[str, ...] = Field(min_length=1, max_length=12)
    next_action: str = Field(min_length=1, max_length=2000)

    @model_validator(mode='after')
    def nonempty_content(self):
        if (not self.rationale.strip() or not self.next_action.strip()
                or any(not item.strip() for item in (*self.conditions, *self.uncertainties))):
            raise ValueError('INCOMPLETE_PROFESSIONAL_FINDING')
        return self


class TenderScopedAdviceWireV1(_Contract):
    """One complete substantive finding, before deterministic evidence projection."""
    schema_version: Literal['tender_scoped_advice_wire.v1']
    finding: TenderScopedAdviceWireFindingV1


class TenderProfessionalResponseV1(_RequestArtifact):
    PREFIX = 'tender-professional-response:'
    schema_version: Literal['tender_professional_response.v1'] = 'tender_professional_response.v1'
    actor_ref: str
    session_ref: str
    request_pin: ArtifactPinV1
    review_pin: ArtifactPinV1
    completed_at: V2UtcDateTime
    outcome: Literal['COMPLETE', 'INVALID_OUTPUT', 'PROVIDER_FAILURE']
    assessment: TenderProfessionalAssessmentV1 | TenderScopedAdviceV1 | None
    provider: str
    model: str
    provider_request_id: str | None
    raw_response: dict
    usage: dict
    failure_type: str | None

    def pin(self):
        return ArtifactPinV1(artifact_kind='tender_professional_response', artifact_ref=self.artifact_ref, artifact_hash=self.artifact_hash)


class TenderProfessionalCommandV1(_Contract):
    review_pin: ArtifactPinV1
    cursor_ref: Id
    expected_material_context_revision: int = Field(strict=True, ge=0)


class TenderProfessionalCorrectionCommandV1(_Contract):
    parent_response_pin: ArtifactPinV1
    cursor_ref: Id
    expected_material_context_revision: int = Field(strict=True, ge=0)


class TenderProfessionalCorrectionRequestV1(_RequestArtifact):
    PREFIX = 'tender-professional-correction-request:'
    schema_version: Literal['tender_professional_correction_request.v1'] = 'tender_professional_correction_request.v1'
    run_id: Literal['tender-professional-correction-u41-v1-usd2-2']
    actor_ref: str
    session_ref: str
    case_id: Literal['case10', 'case01']
    parent_response_pin: ArtifactPinV1
    review_pin: ArtifactPinV1
    created_at: V2UtcDateTime
    mode: Literal['SOURCE_DERIVED'] = 'SOURCE_DERIVED'
    model_attempt: Literal['NOT_RUN'] = 'NOT_RUN'
    physical_model_sends: Literal[0] = 0
    reservation_usd: Literal[0] = 0

    def pin(self):
        return ArtifactPinV1(artifact_kind='tender_professional_correction_request', artifact_ref=self.artifact_ref, artifact_hash=self.artifact_hash)


class TenderProfessionalCorrectionV1(_RequestArtifact):
    PREFIX = 'tender-professional-correction:'
    schema_version: Literal['tender_professional_correction.v1'] = 'tender_professional_correction.v1'
    run_id: Literal['tender-professional-correction-u41-v1-usd2-2']
    actor_ref: str
    session_ref: str
    case_id: Literal['case10', 'case01']
    request_pin: ArtifactPinV1
    parent_response_pin: ArtifactPinV1
    review_pin: ArtifactPinV1
    recorded_at: V2UtcDateTime
    original_outcome: Literal['COMPLETE', 'INVALID_OUTPUT', 'PROVIDER_FAILURE']
    origin: Literal['SOURCE_DERIVED'] = 'SOURCE_DERIVED'
    model_attempt: Literal['NOT_RUN'] = 'NOT_RUN'
    classification: Literal['REVIEW_REQUIRED', 'NOT_ESTABLISHED']
    source: DocumentaryOccurrenceV1
    screening: DocumentaryOccurrenceV1
    supporting_context: tuple[DocumentaryOccurrenceV1, ...]
    rationale: str
    conditions: tuple[str, ...]
    uncertainties: tuple[str, ...]
    next_action: str
    legal_validity: Literal['UNKNOWN'] = 'UNKNOWN'
    rule_applicability: Literal['NOT_ESTABLISHED'] = 'NOT_ESTABLISHED'
    field_origins: dict[str, str]

    def pin(self):
        return ArtifactPinV1(artifact_kind='tender_professional_correction', artifact_ref=self.artifact_ref, artifact_hash=self.artifact_hash)


class TenderNativeScopeV1(_Contract):
    kind: Literal['DOCX_BODY_PARAGRAPH_RANGE', 'PDF_PAGE_RANGE']
    start: int = Field(strict=True, ge=1)
    end: int = Field(strict=True, ge=1)

    @model_validator(mode='after')
    def ordered(self):
        if self.end < self.start:
            raise ValueError('INVALID_NATIVE_SCOPE')
        return self


class _TenderPreparedScopeCommand(_Contract):
    cursor_ref: Id
    expected_material_context_revision: int = Field(strict=True, ge=0)
    target_artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    source_identity_ref: Id
    source_hash: Hash
    source_version: str | None
    canonical_source_ir_pin: ArtifactPinV1
    intent: str = Field(min_length=1, max_length=2000, pattern=r'\S')
    scope: TenderNativeScopeV1


class TenderScopedReviewCommandV2(_TenderPreparedScopeCommand):
    schema_version: Literal['tender_scoped_review_command.v2']
    mode: Literal['SOURCE_CONTEXT_ONLY']
    request_id: Id
    expected_source_scope_binding_set_pin: ArtifactPinV1
    expected_source_scope_binding_set_revision: int = Field(strict=True, ge=0)

    @model_validator(mode='after')
    def source_scope_pin_kind(self):
        if self.expected_source_scope_binding_set_pin.artifact_kind != 'lifecycle_artifact_binding_set':
            raise ValueError('INVALID_SOURCE_SCOPE_BINDING_SET_PIN')
        return self


def _require_single_docx(scope):
    if scope.kind != "DOCX_BODY_PARAGRAPH_RANGE" or scope.start != scope.end:
        raise ValueError("SINGLE_DOCX_OCCURRENCE_REQUIRED")


class TenderRelatedEvidenceCommandV1(_TenderPreparedScopeCommand):
    schema_version: Literal["tender_related_evidence_command.v1"]
    mode: Literal["RELATED_EVIDENCE_PREVIEW"]

    @model_validator(mode="after")
    def single_docx(self):
        _require_single_docx(self.scope)
        return self


class TenderDocumentDecisionContextCommandV1(_TenderPreparedScopeCommand):
    related_evidence_pin: Hash | None = Field(default=None, exclude_if=lambda value: value is None)
    schema_version: Literal['tender_document_decision_context_command.v1']
    mode: Literal['DOCUMENT_DECISION_CONTEXT']
    review_record_pin: ArtifactPinV1 | None = None
    expected_source_scope_binding_set_pin: ArtifactPinV1 | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    supporting_citations: tuple[TenderSupportingCitationV1, ...] = Field(
        default=(), max_length=8, exclude_if=lambda value: not value,
    )

    @model_validator(mode='after')
    def bounded_document(self):
        if self.related_evidence_pin is not None:
            _require_single_docx(self.scope)
            if self.review_record_pin or self.supporting_citations or self.expected_source_scope_binding_set_pin:
                raise ValueError("RELATED_EVIDENCE_SINGLE_DOCUMENT_REQUIRED")
        if self.scope.end - self.scope.start >= 32:
            raise ValueError('DOCUMENT_CONTEXT_SCOPE_LIMIT')
        if self.review_record_pin is not None and self.review_record_pin.artifact_kind != 'tender_review_record':
            raise ValueError('DOCUMENT_CONTEXT_REVIEW_RECORD_PIN_REQUIRED')
        source_set = self.expected_source_scope_binding_set_pin
        if bool(self.supporting_citations) != (source_set is not None):
            raise ValueError('DOCUMENT_CONTEXT_SUPPORTING_SOURCE_SET_REQUIRED')
        if source_set is not None and source_set.artifact_kind != 'lifecycle_artifact_binding_set':
            raise ValueError('INVALID_SOURCE_SCOPE_BINDING_SET_PIN')
        if any(citation.preparation_purpose != "DESIGN_SOURCE" or citation.artifact_pin == self.target_artifact_pin
               for citation in self.supporting_citations):
            raise ValueError('DOCUMENT_CONTEXT_DESIGN_SOURCE_REQUIRED')
        return self


class TenderScopedPositionV1(_Contract):
    position: int = Field(strict=True, ge=1)
    text: str
    occurrence: DocumentaryOccurrenceV1 | None


class TenderScopedReviewContextV1(_Artifact):
    schema_version: Literal['tender_scoped_review_context.v1'] = 'tender_scoped_review_context.v1'
    review_ref: Id
    review_hash: Hash
    intent: str
    scope: TenderNativeScopeV1
    source_version: str | None
    packet_hash: Hash
    positions: tuple[TenderScopedPositionV1, ...]
    status: Literal['SOURCE_CONTEXT_READY'] = 'SOURCE_CONTEXT_READY'
    analysis_status: Literal['NOT_RUN'] = 'NOT_RUN'
    findings: tuple[()] = ()
    model_sends: Literal[0] = 0
    supplier_reservations: Literal[0] = 0
    legal_validity: Literal['UNKNOWN'] = 'UNKNOWN'
    rule_applicability: Literal['NOT_ESTABLISHED'] = 'NOT_ESTABLISHED'
    REF_FIELD = 'review_ref'
    HASH_FIELD = 'review_hash'
    KIND = 'tender_scoped_review_context'

    @model_validator(mode='after')
    def scoped_packet(self):
        if [p.position for p in self.positions] != list(range(self.scope.start,self.scope.end+1)):
            raise ValueError('SCOPED_COVERAGE_MISMATCH')
        if self.packet_hash != 'sha256:'+content_hash([p.model_dump(mode='json') for p in self.positions]):
            raise ValueError('SCOPED_PACKET_HASH_MISMATCH')
        for p in self.positions:
            if bool(p.text) != (p.occurrence is not None):
                raise ValueError('SCOPED_OCCURRENCE_MISSING')
            if p.occurrence and (p.occurrence.exact_quote != p.text or p.occurrence.identity.source_hash != self.source_hash):
                raise ValueError('SCOPED_CITATION_MISMATCH')
        return self


class TenderScopedReviewContextV2(TenderScopedReviewContextV1):
    schema_version: Literal['tender_scoped_review_context.v2'] = 'tender_scoped_review_context.v2'
    cursor_ref: Id
    material_context_revision: int = Field(strict=True, ge=0)
    source_scope_binding_set_pin: ArtifactPinV1
    source_scope_binding_set_revision: int = Field(strict=True, ge=0)

    @model_validator(mode='after')
    def source_scope_pin_kind(self):
        if self.source_scope_binding_set_pin.artifact_kind != 'lifecycle_artifact_binding_set':
            raise ValueError('INVALID_SOURCE_SCOPE_BINDING_SET_PIN')
        return self


class TenderScopedProfessionalCommandV1(_Contract):
    schema_version: Literal['tender_scoped_professional_command.v1']
    mode: Literal['SOURCE_ADVISORY']
    review_pin: ArtifactPinV1
    supporting_citations: tuple[TenderSupportingCitationV1, ...] = Field(min_length=1, max_length=3)
    cursor_ref: Id
    expected_material_context_revision: int = Field(strict=True, ge=0)
    parent_response_pin: ArtifactPinV1 | None = None
    recheck_parent_response_pin: ArtifactPinV1 | None = None

    @model_validator(mode='after')
    def advisory_parent_pin_kind(self):
        if self.parent_response_pin is not None and self.parent_response_pin.artifact_kind != 'tender_professional_response':
            raise ValueError('INVALID_PROFESSIONAL_SUCCESSOR_PARENT')
        if self.recheck_parent_response_pin is not None:
            if self.recheck_parent_response_pin.artifact_kind != 'tender_professional_response':
                raise ValueError('INVALID_PROFESSIONAL_RECHECK_PARENT')
            if self.parent_response_pin is not None:
                raise ValueError('PROFESSIONAL_ADVISORY_PARENTS_ARE_MUTUALLY_EXCLUSIVE')
        return self


class TenderProfessionalEntryCommandV1(RootModel[
    TenderScopedProfessionalCommandV1 | TenderScopedReviewCommandV2
    | TenderRelatedEvidenceCommandV1 | TenderDocumentDecisionContextCommandV1 | TenderProfessionalCommandV1
]):
    pass

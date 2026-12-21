"""Attributable source observations for a proposed technical proof condition."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from contracts.artifact_pin import ArtifactPinV1
from contracts.tender_observed_facts_projection import TenderFactSubjectBindingV1
from eos.artifact_hashing import content_hash

Text = Annotated[str, Field(strict=True, min_length=1, max_length=4000, pattern=r"\S")]
Hash = Annotated[str, Field(strict=True, pattern=r"^sha256:[0-9a-f]{64}$")]
Position = Annotated[StrictInt, Field(gt=0)]


class _Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ProofRouteV1(_Contract):
    """A reviewed reading of one route, with a second, exact supporting span."""

    kind: Literal["SITE_PAIR", "MANUFACTURER_LITERATURE", "PRODUCT_CAPTURE", "TEST_REPORT"]
    quote: Text
    source: Literal["ORIGINAL", "ISSUER", "GUIDANCE"]
    corroboration: Text


class ProofComparisonV1(_Contract):
    objective: Text
    prior_proof: Text
    issuer_proof: Text
    candidate_proof: Text
    routes: tuple[ProofRouteV1, ...] = Field(min_length=1, max_length=16)
    joining_span: Text
    combination: Literal["INDEPENDENT_ALTERNATIVES", "CUMULATIVE", "UNCLEAR"]
    coverage: Text
    coverage_role: Literal["SAME_OFFERED_FUNCTIONS", "DIFFERENT_PRODUCT", "UNRESOLVED"]
    procurement_reason: Text
    contract_reason: Text
    limits: Text

    @model_validator(mode="after")
    def distinct_routes(self):
        if len({r.quote for r in self.routes}) != len(self.routes):
            raise ValueError("DUPLICATE_PROOF_ROUTE")
        return self


class DocumentarySourceV1(_Contract):
    """Pinned public material and the section inspected by the source reviewer."""

    artifact: ArtifactPinV1
    content_hash: Hash
    url: Text
    locator: Text
    observation: Text

    @model_validator(mode="after")
    def named_source(self):
        url = urlsplit(self.url)
        if (self.artifact.artifact_kind != "workspace_artifact" or url.scheme != "https"
                or not url.hostname or url.password or url.username or url.query):
            raise ValueError("DOCUMENTARY_SOURCE_REQUIRED")
        return self


class ProjectReadingV1(_Contract):
    """A source reviewer's factual reading, never a rule result."""

    fact_ref: Text
    value: Text | StrictBool
    paragraphs: tuple[Position, ...] = Field(min_length=1, max_length=16)
    sources: tuple[ArtifactPinV1, ...] = ()
    reason: Text


class ProofReviewV1(_Contract):
    """The issuer's amendment is a comparator only. No publication of the draft is inferred."""

    comparison: ProofComparisonV1
    project: tuple[ProjectReadingV1, ...]
    sources: tuple[DocumentarySourceV1, ...]
    demand: Position
    contract: Position
    guidance: Position
    scoring: Position
    interpretation: Literal["PROPOSED_ON_NOTICE_DAY"]
    issuer_binding: ArtifactPinV1
    original_decision: ArtifactPinV1
    release: ArtifactPinV1


class TenderProofObservationV1(_Contract):
    schema_version: Literal["tender_proof_observation.v1"] = "tender_proof_observation.v1"
    receipt_ref: Text
    receipt_hash: Hash
    organization_id: Text
    workspace_id: Text
    actor_id: Text
    session_ref: Text
    proposal: ArtifactPinV1
    target: ArtifactPinV1
    preparation: ArtifactPinV1
    subject: TenderFactSubjectBindingV1
    review: ProofReviewV1
    # Exact target-document paragraphs inspected, including project and contract terms.
    paragraphs: tuple[tuple[Position, Text], ...]
    assumed_day: date
    reviewed_at: datetime

    @model_validator(mode="after")
    def verify_identity(self):
        if self.reviewed_at.utcoffset() != timedelta(0):
            raise ValueError("REVIEW_TIME_MUST_BE_UTC")
        if (self.organization_id, self.workspace_id) != (self.subject.organization_id, self.subject.workspace_id):
            raise ValueError("DOCUMENTARY_SUBJECT_SCOPE_MISMATCH")
        payload = self.model_dump(mode="json", exclude={"receipt_ref", "receipt_hash"})
        digest = content_hash(payload)
        if (self.receipt_ref, self.receipt_hash) != ("tender-proof-observation:" + digest, "sha256:" + digest):
            raise ValueError("DOCUMENTARY_OBSERVATION_HASH_MISMATCH")
        return self

    @classmethod
    def create(cls, **values):
        digest = content_hash(cls.model_construct(**values).model_dump(mode="json"))
        return cls(**values, receipt_ref="tender-proof-observation:" + digest, receipt_hash="sha256:" + digest)

    def pin(self):
        return ArtifactPinV1(artifact_kind="tender_proof_observation", artifact_ref=self.receipt_ref,
                             artifact_hash=self.receipt_hash)


class ProofDispositionV1(_Contract):
    rule_id: Text
    proposed_outcome: Literal["NO_VIOLATION_IN_SCOPE"]
    reason_code: Text


class ChangedProofConditionV1(_Contract):
    assumption: Literal["PROJECT_SUPPORT_REMOVED", "PERFORMANCE_SUPPORT_REMOVED", "UNRELATED_PRODUCT", "NONFISCAL_ONLY"]
    rule_id: Text
    outcome: Literal["UNKNOWN", "VIOLATION", "NOT_APPLICABLE", "NO_VIOLATION_IN_SCOPE", "CONFLICT"]
    reason_code: Text


class VerifiedDraftProofV1(_Contract):
    """Frozen, conditional draft-only result after every applicable owner check."""

    observation: TenderProofObservationV1
    dispositions: tuple[ProofDispositionV1, ...] = Field(min_length=1)
    changes: tuple[ChangedProofConditionV1, ...]
    facts_projection: ArtifactPinV1


class TenderDraftCheckV1(_Contract):
    """Immutable Decision readback. Application always rechecks the current evidence."""

    schema_version: Literal["tender_draft_check.v1"] = "tender_draft_check.v1"
    check_ref: Text
    check_hash: Hash
    organization_id: Text
    workspace_id: Text
    execution_epoch: ArtifactPinV1
    proof: VerifiedDraftProofV1

    @model_validator(mode="after")
    def verify_identity(self):
        observation = self.proof.observation
        if ((observation.organization_id, observation.workspace_id) != (self.organization_id, self.workspace_id)
                or self.execution_epoch.artifact_kind != "runtime_execution_epoch"
                or self.proof.facts_projection.artifact_kind != "tender_observed_facts_projection_receipt"):
            raise ValueError("DRAFT_CHECK_SCOPE_MISMATCH")
        digest = content_hash(self.model_dump(mode="json", exclude={"check_ref", "check_hash"}))
        if (self.check_ref, self.check_hash) != ("tender-draft-check:" + digest, "sha256:" + digest):
            raise ValueError("DRAFT_CHECK_HASH_MISMATCH")
        return self

    @classmethod
    def create(cls, **values):
        digest = content_hash(cls.model_construct(**values).model_dump(mode="json"))
        return cls(**values, check_ref="tender-draft-check:" + digest, check_hash="sha256:" + digest)

    def pin(self):
        return ArtifactPinV1(artifact_kind="tender_draft_check", artifact_ref=self.check_ref, artifact_hash=self.check_hash)

"""Immutable contracts for the A0-to-certify ontology successor seam."""
from __future__ import annotations

from datetime import datetime, timedelta
from hashlib import sha256
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from contracts.artifact_pin import ArtifactPinV1
from eos.artifact_hashing import content_hash

SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def timestamps_are_utc(self) -> "_Contract":
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, datetime) and (
                value.tzinfo is None or value.utcoffset() != timedelta(0)
            ):
                raise ValueError(f"{name} must be timezone-aware UTC")
        return self


class TenderFormalReferenceChallengeV1(_Contract):
    schema_version: Literal["tender_formal_reference_challenge.v1"] = "tender_formal_reference_challenge.v1"
    challenge_ref: str
    challenge_hash: str = Field(pattern=SHA256_PATTERN)
    organization_id: str
    workspace_id: str
    reference_sha256: str = Field(pattern=SHA256_PATTERN)
    formal_cases: str
    review_hash: str = Field(pattern=SHA256_PATTERN)
    review: dict
    reviewed_at: datetime

    @model_validator(mode="after")
    def exact_challenged_reference(self):
        digest = content_hash(self.model_dump(mode="json", exclude={"challenge_ref", "challenge_hash"}))
        if (self.challenge_ref, self.challenge_hash) != ("tender-formal-reference-challenge:" + digest, "sha256:" + digest):
            raise ValueError("formal reference challenge hash mismatch")
        if (self.reference_sha256 != "sha256:" + sha256(self.formal_cases.encode()).hexdigest()
                or self.review_hash != "sha256:" + content_hash(self.review)):
            raise ValueError("formal reference challenge pins do not match")
        return self

    def qualified_outcomes(self):
        from agents.wingman_review_output import TENDER_MVL_REVIEW_MAX_TOKENS

        reference, comparison = self.review["reference"], self.review["comparison"]
        if (reference["bot_id"] != comparison["bot_id"] or not reference["bot_id"].startswith("bot_")
                or any(stage["context_policy"] != "ISOLATED_REVIEW"
                       or stage["wire_receipt"].get("max_output_tokens") != TENDER_MVL_REVIEW_MAX_TOKENS
                       for stage in (reference, comparison))):
            raise ValueError("formal reference needs exact isolated Wingman evidence")
        facets = {row["facet"]: row["verdict"] for row in comparison["findings"]}
        required = {"source_authority", "scope", "effectivity", "actor_action", "modality", "conditions_exceptions", "precedence"}
        if any(facets.get(facet) != "SUPPORTED" for facet in required) or "CONTRADICTED" in facets.values():
            raise ValueError("formal reference contains an unresolved material challenge")
        rows = re.findall(r"^\| (F[0-9]{2}) \| [^|]+\| (MATCH|NO_MATCH|UNKNOWN) \|", self.formal_cases, re.M)
        if len(rows) != 17 or len(dict(rows)) != len(rows):
            raise ValueError("formal reference requires the exact 17 unique case roles")
        return dict(rows)


class AuthoritySectionPinV1(_Contract):
    section_id: str = Field(min_length=1)
    stable_locator: str = Field(min_length=1)
    text_hash: str = Field(min_length=1)
    local_hash: str = Field(min_length=1)
    dependency_roles: tuple[
        Literal[
            "rule_authority",
            "scope_authority",
            "exception_authority",
            "qualification_authority",
            "effectivity_authority",
            "precedence_authority",
        ],
        ...,
    ] = Field(min_length=1)


class NormativeAuthorityDependencyV1(_Contract):
    source_id: str = Field(min_length=1)
    version_id: str = Field(min_length=1)
    authority_tier: str = Field(min_length=1)
    governance_state: str = Field(min_length=1)
    jurisdiction: str = Field(min_length=1)
    artifact_id: str = Field(min_length=1)
    artifact_hash: str = Field(pattern=SHA256_PATTERN)
    # Legal artifact identity hashes its envelope; source identity hashes raw bytes.
    source_content_hash: str | None = Field(default=None, pattern=SHA256_PATTERN,
        exclude_if=lambda value: value is None)
    experimental_review_hash: str | None = Field(default=None, pattern=SHA256_PATTERN,
        exclude_if=lambda value: value is None)
    storage_ref: str = Field(min_length=1)
    effective_from: datetime
    effective_to: datetime | None = None
    sections: tuple[AuthoritySectionPinV1, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def effective_window_is_valid(self) -> "NormativeAuthorityDependencyV1":
        if self.effective_to is not None and self.effective_to <= self.effective_from:
            raise ValueError("authority dependency effective_to must follow effective_from")
        return self


class NormativeAuthorityDependencySetV1(_Contract):
    schema_version: Literal["normative_authority_dependency_set.v1"] = (
        "normative_authority_dependency_set.v1"
    )
    set_ref: str = Field(min_length=1)
    set_hash: str = Field(pattern=SHA256_PATTERN)
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    origin_build_ref: str = Field(min_length=1)
    origin_build_hash: str = Field(pattern=SHA256_PATTERN)
    origin_snapshot_ref: str = Field(min_length=1)
    origin_snapshot_hash: str = Field(pattern=SHA256_PATTERN)
    boundary_ref: str = Field(min_length=1)
    boundary_hash: str = Field(pattern=SHA256_PATTERN)
    jurisdiction: str = Field(min_length=1)
    as_of_time: datetime
    dependencies: tuple[NormativeAuthorityDependencyV1, ...] = Field(min_length=1)
    search_coverage_ref: str = Field(min_length=1)
    search_coverage_hash: str = Field(pattern=SHA256_PATTERN)
    created_at: datetime

    @model_validator(mode="after")
    def dependencies_are_compatible(self) -> "NormativeAuthorityDependencySetV1":
        keys = [(item.source_id, item.version_id) for item in self.dependencies]
        if len(keys) != len(set(keys)):
            raise ValueError("authority dependencies must be unique")
        for dependency in self.dependencies:
            if dependency.jurisdiction != self.jurisdiction:
                raise ValueError("authority dependency jurisdiction mismatch")
            if self.as_of_time < dependency.effective_from:
                raise ValueError("authority dependency is not yet effective")
            if dependency.effective_to is not None and self.as_of_time > dependency.effective_to:
                raise ValueError("authority dependency is no longer effective")
        return self


class ReviewedIntentExceptionClosureV1(_Contract):
    """Signed DEVELOPMENT review of one exact exploratory exception question."""
    question_id: Literal["uq.article33.exception_review"]
    question: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    quality_run_hash: str = Field(pattern=SHA256_PATTERN)
    reviewer_kind: Literal["delegated_ai"]
    rationale: str = Field(min_length=1)


class OntologyCertificationCommandV1(_Contract):
    schema_version: Literal["ontology_certification_command.v1"] = (
        "ontology_certification_command.v1"
    )
    request_id: str = Field(min_length=1)
    origin_build_ref: str = Field(min_length=1)
    origin_build_hash: str = Field(pattern=SHA256_PATTERN)
    origin_snapshot_ref: str = Field(min_length=1)
    origin_snapshot_hash: str = Field(pattern=SHA256_PATTERN)
    reviewed_competency_contract_ref: str = Field(min_length=1)
    reviewed_competency_contract_hash: str = Field(pattern=SHA256_PATTERN)
    authority_dependency_set_ref: str = Field(min_length=1)
    authority_dependency_set_hash: str = Field(pattern=SHA256_PATTERN)
    intent_exception_closure: ReviewedIntentExceptionClosureV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)
    experimental_product_execution_v1: ArtifactPinV1 | None = Field(default=None, exclude_if=lambda value: value is None)
    experimental_formal_review: ArtifactPinV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)
    target_assurance_profile: Literal["A1_INTERNAL_POLICY_MVL"] = "A1_INTERNAL_POLICY_MVL"
    actor_ref: str = Field(min_length=1)


class RequalifyBoundedAdvisoryCommandV1(_Contract):
    request_id: str = Field(min_length=1, max_length=200)
    predecessor_release: ArtifactPinV1
    predecessor_certification: ArtifactPinV1


class OntologyCertificationReadinessV1(_Contract):
    schema_version: Literal["ontology_certification_readiness.v1"] = (
        "ontology_certification_readiness.v1"
    )
    readiness_ref: str = Field(min_length=1)
    readiness_hash: str = Field(pattern=SHA256_PATTERN)
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    origin_build_ref: str = Field(min_length=1)
    origin_build_hash: str = Field(pattern=SHA256_PATTERN)
    compile_certifiable_blockers: tuple[str, ...]
    certify_blockers: tuple[str, ...]
    admit_blockers: tuple[str, ...]
    activation_blockers: tuple[str, ...]
    evidence_refs: tuple[str, ...] = Field(min_length=1)
    assessed_at: datetime


class OntologyCertificationReceiptV1(_Contract):
    schema_version: Literal["ontology_certification_receipt.v1"] = (
        "ontology_certification_receipt.v1"
    )
    receipt_ref: str = Field(min_length=1)
    receipt_hash: str = Field(pattern=SHA256_PATTERN)
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    request_hash: str = Field(pattern=SHA256_PATTERN)
    origin_build_ref: str = Field(min_length=1)
    origin_build_hash: str = Field(pattern=SHA256_PATTERN)
    successor_build_ref: str | None = None
    successor_build_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    successor_snapshot_ref: str | None = None
    successor_snapshot_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    status: Literal["CERTIFIED_BOUNDED", "PAUSED", "FAILED"]
    blocker_refs: tuple[str, ...]
    closed_gap_ids: tuple[str, ...]
    intent_exception_closure: ReviewedIntentExceptionClosureV1 | None = Field(
        default=None, exclude_if=lambda value: value is None)
    closure_actor_ref: str | None = Field(default=None, exclude_if=lambda value: value is None)
    introduced_gap_ids: tuple[str, ...]
    target_assurance_profile: Literal["A1_INTERNAL_POLICY_MVL"]
    certified_scope: str = Field(min_length=1)
    prohibited_claims: tuple[str, ...] = Field(min_length=1)
    evidence_refs: tuple[str, ...] = Field(min_length=1)
    created_at: datetime

    @model_validator(mode="after")
    def successor_is_paired(self) -> "OntologyCertificationReceiptV1":
        if (self.intent_exception_closure is None) != (self.closure_actor_ref is None):
            raise ValueError("intent closure review requires its governed actor")
        if self.intent_exception_closure is not None and (
                self.status != "CERTIFIED_BOUNDED"
                or "gap:intent:" + self.intent_exception_closure.question_id not in self.closed_gap_ids):
            raise ValueError("intent closure review must bind the certified gap")
        pairs = (
            (self.successor_build_ref, self.successor_build_hash),
            (self.successor_snapshot_ref, self.successor_snapshot_hash),
        )
        if any((ref is None) != (digest is None) for ref, digest in pairs):
            raise ValueError("certification successor refs/hashes must be paired")
        if self.status == "CERTIFIED_BOUNDED" and any(ref is None for ref, _ in pairs):
            raise ValueError("certified receipt requires successor build and snapshot")
        return self


__all__ = [
    "AuthoritySectionPinV1",
    "NormativeAuthorityDependencyV1",
    "NormativeAuthorityDependencySetV1",
    "OntologyCertificationCommandV1",
    "OntologyCertificationReadinessV1",
    "OntologyCertificationReceiptV1",
]

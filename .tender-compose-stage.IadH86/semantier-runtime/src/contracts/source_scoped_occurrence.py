"""Exact retained inputs for multi-occurrence DEVELOPMENT assurance."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contracts.law_provision_witness import ProvisionSemanticCoverageV1
from contracts.ontology_validation import CompiledRuleV1
from contracts.source_semantic_witness import SHA256_PATTERN, SemanticExpectation
from contracts.validation_contract import SourceValidationCaseV1


class RegisteredOccurrenceSlice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    proposal_evidence_ref: str = Field(min_length=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)


class RegisteredOccurrence(RegisteredOccurrenceSlice):
    section_id: str = Field(min_length=1)
    continuations: tuple[RegisteredOccurrenceSlice, ...] = Field(default=(), strict=False)


class RegisteredOccurrenceAssessment(RegisteredOccurrence):
    intent_ref: str = Field(min_length=1)
    intent_hash: str = Field(pattern=SHA256_PATTERN)
    assessment_hash: str = Field(pattern=SHA256_PATTERN)
    review_ref: str = Field(min_length=1)


class SourceOccurrenceContrastV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario: str = Field(min_length=1)
    rejected_interpretation: str = Field(min_length=1)
    expected_distinction: str = Field(min_length=1)


class RegisteredOccurrenceDraft(RegisteredOccurrence):
    """Agent-authored source-local material for the incumbent deterministic probe."""

    material_dimensions: tuple[str, ...] = Field(strict=False)
    expectation: SemanticExpectation
    coverage: dict[str, ProvisionSemanticCoverageV1]
    contrasts: tuple[SourceOccurrenceContrastV1, ...] = Field(min_length=1, strict=False)
    rules: tuple[CompiledRuleV1, ...] = Field(min_length=1, strict=False)
    cases: tuple[SourceValidationCaseV1, ...] = Field(min_length=3, strict=False)


class DevelopmentOccurrenceAssuranceV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_ref: str | None = Field(default=None, min_length=1)
    proposal_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    profile_ref: str | None = Field(default=None, min_length=1)
    profile_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    occurrences: tuple[RegisteredOccurrenceAssessment | RegisteredOccurrenceDraft, ...] = Field(min_length=2)
    dimension_coverage: dict[str, dict[str, str]]
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def exact_proposal_or_profile(self):
        proposed = (self.proposal_ref is not None, self.proposal_hash is not None)
        profile = (self.profile_ref is not None, self.profile_hash is not None)
        if (len(set(proposed)) != 1 or len(set(profile)) != 1 or proposed[0] == profile[0]):
            raise ValueError("provide one retained proposal pin or one exact profile pin")
        return self

"""Documentary input vocabulary; never normative or observation authority."""

from typing import ClassVar, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from contracts.artifact_pin import ArtifactPinV1
from contracts.runtime_semantic_source_region import RuntimeSemanticSourceRegionV1
from eos.artifact_hashing import content_hash

SHA256 = r"^sha256:[0-9a-f]{64}$"


class _Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    KIND: ClassVar[str]
    artifact_ref: str
    artifact_hash: str = Field(pattern=SHA256)
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    authority_class: Literal["DOCUMENTARY_SOURCE"] = "DOCUMENTARY_SOURCE"
    normative_authority: Literal["NONE"] = "NONE"
    development_only: Literal[True] = True

    @model_validator(mode="after")
    def identity(self):
        digest = content_hash(
            self.model_dump(mode="json", exclude={"artifact_ref", "artifact_hash"})
        )
        if (self.artifact_ref, self.artifact_hash) != (
            f"{self.KIND}:{digest}",
            f"sha256:{digest}",
        ):
            raise ValueError("DOCUMENTARY_HASH_MISMATCH")
        return self

    @classmethod
    def create(cls, **values):
        draft = cls.model_construct(
            artifact_ref="pending", artifact_hash="sha256:" + "0" * 64, **values
        )
        body = draft.model_dump(mode="json", exclude={"artifact_ref", "artifact_hash"})
        digest = content_hash(body)
        return cls(
            **body,
            artifact_ref=f"{cls.KIND}:{digest}",
            artifact_hash=f"sha256:{digest}",
        )

    def pin(self):
        return ArtifactPinV1(
            artifact_kind=self.KIND,
            artifact_ref=self.artifact_ref,
            artifact_hash=self.artifact_hash,
        )


class SourceGroundedFactDefinitionV1(_Artifact):
    """One operator-authored documentary question, not an extracted answer.

    Exact selectors and original quotes are retained inside source_region.
    Conditional wording is quoted separately, never flattened into the question.
    """

    KIND: ClassVar[str] = "source_grounded_fact_definition"
    schema_version: Literal["source_grounded_fact_definition.v1"] = (
        "source_grounded_fact_definition.v1"
    )
    fact_ref: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/@+\-]*$")
    value_type: Literal["boolean"] = "boolean"
    source_meaning: str = Field(min_length=1)
    authored_by: str = Field(min_length=1)
    original_source_ref: str = Field(min_length=1)
    original_source_hash: str = Field(pattern=SHA256)
    canonical_source_ir_pin: ArtifactPinV1
    evidence_refs: tuple[str, ...] = Field(min_length=1)
    source_region: RuntimeSemanticSourceRegionV1
    conditional_wording: tuple[str, ...] = ()
    semantic_frontier: tuple[Literal["TRUE"], Literal["FALSE"], Literal["UNKNOWN"]] = (
        "TRUE",
        "FALSE",
        "UNKNOWN",
    )

    @property
    def definition_hash(self):
        return self.artifact_hash

    @model_validator(mode="after")
    def exact_source(self):
        region = self.source_region
        if (
            self.original_source_ref,
            self.original_source_hash,
            self.canonical_source_ir_pin,
        ) != (
            region.source_binding.source_identity_ref,
            region.source_binding.source_hash,
            region.source_binding.canonical_source_ir,
        ):
            raise ValueError("DOCUMENTARY_SOURCE_BINDING_MISMATCH")
        refs = tuple(a.evidence_ref.evidence_ref for a in region.evidence)
        if self.evidence_refs != tuple(sorted(set(refs))):
            raise ValueError("DOCUMENTARY_EXACT_EVIDENCE_REQUIRED")
        if any(
            (a.evidence_ref.organization_id, a.evidence_ref.workspace_id)
            != (self.organization_id, self.workspace_id)
            for a in region.evidence
        ):
            raise ValueError("DOCUMENTARY_SOURCE_SCOPE_MISMATCH")
        if any(
            not text.strip()
            or not any(
                text in a.evidence_ref.selector.exact_quote for a in region.evidence
            )
            for text in self.conditional_wording
        ):
            raise ValueError("DOCUMENTARY_CONDITION_MUST_BE_EXACT_QUOTE")
        return self


class SourceGroundedFactSensorV1(_Artifact):
    """Derived INPUT_ONLY sensor, deliberately disjoint from normative v1 pins."""

    KIND: ClassVar[str] = "source_grounded_fact_sensor"
    schema_version: Literal["source_grounded_fact_sensor.v1"] = (
        "source_grounded_fact_sensor.v1"
    )
    definition: ArtifactPinV1
    fact_ref: str = Field(min_length=1)
    value_type: Literal["boolean"] = "boolean"
    source_meaning: str = Field(min_length=1)
    original_source_ref: str = Field(min_length=1)
    original_source_hash: str = Field(pattern=SHA256)
    canonical_source_ir_pin: ArtifactPinV1
    evidence_refs: tuple[str, ...] = Field(min_length=1)
    semantic_frontier: tuple[Literal["TRUE"], Literal["FALSE"], Literal["UNKNOWN"]] = (
        "TRUE",
        "FALSE",
        "UNKNOWN",
    )
    composition_role: Literal["INPUT_ONLY"] = "INPUT_ONLY"

    @model_validator(mode="after")
    def pin_kinds(self):
        if (
            self.definition.artifact_kind != SourceGroundedFactDefinitionV1.KIND
            or self.canonical_source_ir_pin.artifact_kind != "canonical_source_ir"
        ):
            raise ValueError("DOCUMENTARY_PIN_KIND_MISMATCH")
        return self

    @classmethod
    def from_definition(cls, definition):
        definition = SourceGroundedFactDefinitionV1.model_validate(
            definition.model_dump(mode="json")
        )
        return cls.create(
            definition=definition.pin(),
            **{
                k: getattr(definition, k)
                for k in (
                    "organization_id",
                    "workspace_id",
                    "fact_ref",
                    "source_meaning",
                    "original_source_ref",
                    "original_source_hash",
                    "canonical_source_ir_pin",
                    "evidence_refs",
                )
            },
        )

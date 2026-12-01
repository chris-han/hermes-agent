"""Immutable scope and decision pins for the DEVELOPMENT Project lane."""

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from contracts.ontology_building import ArtifactPinV1
from contracts.semantic_kernel import _ContentAddressed


class ProjectSemanticHead(_ContentAddressed):
    ARTIFACT_KIND = "project_semantic_head"
    schema_version: Literal["semantier.project_semantic_head.v1"] = "semantier.project_semantic_head.v1"

    organization_id: str
    workspace_id: str
    project_ref: str
    owner_actor_id: str
    revision: int = Field(ge=1)
    parent: ArtifactPinV1 | None
    graph: ArtifactPinV1
    admission: ArtifactPinV1
    ontology: ArtifactPinV1
    evidence: tuple[ArtifactPinV1, ...]
    note: ArtifactPinV1
    decision: ArtifactPinV1
    goal: str = Field(min_length=1, max_length=2000)
    question: str = Field(min_length=1, max_length=2000)
    claim: str = Field(min_length=1, max_length=8000)
    rationale: str = Field(min_length=1, max_length=8000)
    transport_session_ref: str | None = Field(
        default=None, pattern=r"^project-session:[0-9a-f]{64}$", exclude_if=lambda value: value is None,
    )
    recorded_at: datetime

    @model_validator(mode="after")
    def validate_pins(self):
        if (self.revision == 1) != (self.parent is None):
            raise ValueError("PROJECT_PARENT_INVALID")
        pins = (
            (self.graph, "context_graph"), (self.ontology, "ontology"),
            (self.admission, "decision_record"), (self.decision, "decision_record"),
            (self.note, "workspace_artifact"), *((item, "evidence") for item in self.evidence),
        )
        if self.parent is not None:
            pins += ((self.parent, self.ARTIFACT_KIND),)
        if not self.evidence or any(pin.artifact_kind != kind for pin, kind in pins):
            raise ValueError("PROJECT_PIN_KIND_INVALID")
        return self

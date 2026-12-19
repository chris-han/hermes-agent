"""Non-authoritative, source-anchored knowledge formation artifacts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from contracts.canonical_source_ir import SourceLocator
from contracts.ontology_building import ArtifactPinV1


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SemanticKnowledgeStatementV1(_Contract):
    statement_id: str = Field(pattern=r"^statement:[0-9a-f]{64}$")
    text: str = Field(min_length=1)
    source_block_ids: list[str] = Field(min_length=1)
    source_locators: list[SourceLocator] = Field(min_length=1)
    epistemic_role: Literal["OBSERVATION"] = "OBSERVATION"
    interpretation_state: Literal["UNRESOLVED"] = "UNRESOLVED"


class SemanticKnowledgeCandidateV1(_Contract):
    schema_version: Literal["semantic_knowledge_candidate.v1"]
    candidate_ref: str = Field(pattern=r"^semantic-knowledge-candidate:[0-9a-f]{64}$")
    candidate_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    actor_ref: str = Field(min_length=1)
    session_ref: str = Field(min_length=1)
    authority_tier: Literal["NON_AUTHORITATIVE_DRAFT"] = "NON_AUTHORITATIVE_DRAFT"
    representation: Literal["SOURCE_ANCHORED_STATEMENTS"] = "SOURCE_ANCHORED_STATEMENTS"
    source_identity_pin: ArtifactPinV1
    canonical_source_ir_pin: ArtifactPinV1
    statements: list[SemanticKnowledgeStatementV1] = Field(min_length=1)
    unresolved_uncertainties: list[str] = Field(min_length=1)
    graph_intent_pin: None = None
    formed_at: datetime


__all__ = ["SemanticKnowledgeCandidateV1", "SemanticKnowledgeStatementV1"]

"""Persist source-anchored semantic drafts without requiring a graph workflow."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from contracts.canonical_source_ir import CanonicalSourceDocument
from contracts.ontology_building import ArtifactPinV1
from contracts.semantic_knowledge_candidate import (
    SemanticKnowledgeCandidateV1,
    SemanticKnowledgeStatementV1,
)
from eos.artifact_hashing import content_hash


_UNRESOLVED = (
    "Semantic interpretation, conditions, exceptions, and dependencies remain "
    "unresolved until explicitly formed from the anchored source."
)


class SemanticKnowledgeCandidateService:
    def __init__(self, workspace_root: str | Path):
        self._workspace_root = Path(workspace_root).resolve()

    @staticmethod
    def _statements(document: CanonicalSourceDocument):
        locators_by_block: dict[str, list] = {}
        for mapping in document.source_map.mappings:
            for block_id in mapping.block_ids:
                locators_by_block.setdefault(block_id, []).extend(
                    mapping.source_locators
                )
        statements = []
        for block in document.blocks:
            if not isinstance(block.content, str) or not block.content:
                continue
            locators = locators_by_block.get(block.block_id) or []
            if not locators:
                raise ValueError("SOURCE_ANCHOR_REQUIRED")
            statement_digest = content_hash(
                {
                    "block_id": block.block_id,
                    "content_hash": block.content_hash,
                    "locators": [
                        item.model_dump(mode="json", by_alias=True)
                        for item in locators
                    ],
                }
            )
            statements.append(
                SemanticKnowledgeStatementV1(
                    statement_id="statement:" + statement_digest,
                    text=block.content,
                    source_block_ids=[block.block_id],
                    source_locators=locators,
                )
            )
        if not statements:
            raise ValueError("SOURCE_TEXT_UNAVAILABLE")
        return statements

    def form(
        self,
        *,
        organization_id: str,
        workspace_id: str,
        actor_ref: str,
        session_ref: str,
        source_identity_pin: ArtifactPinV1 | dict,
        canonical_source_ir_pin: ArtifactPinV1 | dict,
        document: CanonicalSourceDocument,
        formed_at: datetime | None = None,
    ) -> SemanticKnowledgeCandidateV1:
        document = CanonicalSourceDocument.model_validate(
            document.model_dump(mode="json", by_alias=True)
        )
        source_pin = ArtifactPinV1.model_validate(source_identity_pin)
        ir_pin = ArtifactPinV1.model_validate(canonical_source_ir_pin)
        if (
            source_pin.artifact_kind != "source_identity"
            or source_pin.artifact_ref != document.source_identity_ref
            or ir_pin.artifact_kind != "canonical_source_ir"
        ):
            raise ValueError("SOURCE_PIN_MISMATCH")
        values = {
            "schema_version": "semantic_knowledge_candidate.v1",
            "organization_id": organization_id,
            "workspace_id": workspace_id,
            "actor_ref": actor_ref,
            "session_ref": session_ref,
            "authority_tier": "NON_AUTHORITATIVE_DRAFT",
            "representation": "SOURCE_ANCHORED_STATEMENTS",
            "source_identity_pin": source_pin.model_dump(mode="json"),
            "canonical_source_ir_pin": ir_pin.model_dump(mode="json"),
            "statements": [item.model_dump(mode="json") for item in self._statements(document)],
            "unresolved_uncertainties": [_UNRESOLVED],
            "graph_intent_pin": None,
            "formed_at": formed_at or datetime.now(timezone.utc),
        }
        return self._persist(values)

    def refine(
        self,
        *,
        organization_id: str,
        workspace_id: str,
        actor_ref: str,
        session_ref: str,
        source_candidate: SemanticKnowledgeCandidateV1 | dict,
        semantic_statements: list[dict],
        unresolved_uncertainties: list[str],
        formed_at: datetime | None = None,
    ) -> SemanticKnowledgeCandidateV1:
        source = SemanticKnowledgeCandidateV1.model_validate(source_candidate)
        if source.organization_id != organization_id or source.workspace_id != workspace_id:
            raise PermissionError("FORBIDDEN_SCOPE")
        anchors = {}
        for statement in source.statements:
            for block_id in statement.source_block_ids:
                anchors.setdefault(block_id, []).extend(statement.source_locators)
        formed = []
        for raw in semantic_statements:
            text = raw.get("text") if isinstance(raw, dict) else None
            block_ids = raw.get("source_block_ids") if isinstance(raw, dict) else None
            if not isinstance(text, str) or not text.strip() or not isinstance(block_ids, list) or not block_ids:
                raise ValueError("SEMANTIC_STATEMENT_INVALID")
            if any(not isinstance(block_id, str) or block_id not in anchors for block_id in block_ids):
                raise ValueError("SOURCE_ANCHOR_REQUIRED")
            locators = []
            for block_id in block_ids:
                for locator in anchors[block_id]:
                    if locator not in locators:
                        locators.append(locator)
            digest = content_hash({
                "text": text.strip(),
                "source_block_ids": block_ids,
                "source_locators": [item.model_dump(mode="json", by_alias=True) for item in locators],
            })
            formed.append(SemanticKnowledgeStatementV1(
                statement_id="statement:" + digest,
                text=text.strip(),
                source_block_ids=block_ids,
                source_locators=locators,
            ))
        if not formed or not unresolved_uncertainties or any(
            not isinstance(item, str) or not item.strip() for item in unresolved_uncertainties
        ):
            raise ValueError("UNRESOLVED_UNCERTAINTY_REQUIRED")
        values = {
            "schema_version": "semantic_knowledge_candidate.v1",
            "organization_id": organization_id,
            "workspace_id": workspace_id,
            "actor_ref": actor_ref,
            "session_ref": session_ref,
            "authority_tier": "NON_AUTHORITATIVE_DRAFT",
            "representation": "SOURCE_ANCHORED_STATEMENTS",
            "source_identity_pin": source.source_identity_pin.model_dump(mode="json"),
            "canonical_source_ir_pin": source.canonical_source_ir_pin.model_dump(mode="json"),
            "statements": [item.model_dump(mode="json") for item in formed],
            "unresolved_uncertainties": [item.strip() for item in unresolved_uncertainties],
            "graph_intent_pin": None,
            "formed_at": formed_at or datetime.now(timezone.utc),
        }
        return self._persist(values)

    def _persist(self, values: dict) -> SemanticKnowledgeCandidateV1:
        preliminary = SemanticKnowledgeCandidateV1.model_validate(
            {
                **values,
                "candidate_ref": "semantic-knowledge-candidate:" + "0" * 64,
                "candidate_hash": "sha256:" + "0" * 64,
            }
        )
        canonical_values = preliminary.model_dump(
            mode="json", exclude={"candidate_ref", "candidate_hash"}
        )
        digest = content_hash(canonical_values)
        candidate = preliminary.model_copy(
            update={
                "candidate_ref": "semantic-knowledge-candidate:" + digest,
                "candidate_hash": "sha256:" + digest,
            }
        )
        target = (
            self._workspace_root
            / "artifacts"
            / "semantic-knowledge-candidates"
            / digest
            / "candidate.v1.json"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(
            candidate.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if target.exists():
            if target.read_text(encoding="utf-8") != serialized:
                raise ValueError("CANDIDATE_ARTIFACT_CONFLICT")
        else:
            stage = target.with_name("." + target.name + ".tmp")
            stage.write_text(serialized, encoding="utf-8")
            os.replace(stage, target)
        return candidate

    def read(
        self,
        *,
        organization_id: str,
        workspace_id: str,
        candidate_ref: str,
        candidate_hash: str,
    ) -> SemanticKnowledgeCandidateV1:
        prefix = "semantic-knowledge-candidate:"
        if not candidate_ref.startswith(prefix):
            raise ValueError("CANDIDATE_REF_INVALID")
        digest = candidate_ref.removeprefix(prefix)
        if candidate_hash != "sha256:" + digest:
            raise ValueError("CANDIDATE_PIN_MISMATCH")
        path = (
            self._workspace_root
            / "artifacts"
            / "semantic-knowledge-candidates"
            / digest
            / "candidate.v1.json"
        )
        if not path.exists() or path.is_symlink():
            raise KeyError(candidate_ref)
        candidate = SemanticKnowledgeCandidateV1.model_validate_json(
            path.read_text(encoding="utf-8")
        )
        if (
            candidate.organization_id != organization_id
            or candidate.workspace_id != workspace_id
        ):
            raise PermissionError("FORBIDDEN_SCOPE")
        values = candidate.model_dump(
            mode="json", exclude={"candidate_ref", "candidate_hash"}
        )
        expected = content_hash(values)
        if digest != expected or candidate.candidate_hash != "sha256:" + expected:
            raise ValueError("CANDIDATE_PIN_MISMATCH")
        return candidate

"""Research evaluation retained by the semantic owner for one descriptive DEV graph."""

from datetime import datetime
from typing import Literal

from pydantic import JsonValue

from contracts.evidence_location import EvidenceRef
from contracts.semantic_kernel import _ContentAddressed

PROJECT_GRAPH_DEV_VERSION = "project-descriptive-dev.v1"


class ProjectGraphEvaluation(_ContentAddressed):
    ARTIFACT_KIND = "project_graph_evaluation"

    schema_version: Literal["semantier.project_graph_evaluation.v1"] = "semantier.project_graph_evaluation.v1"
    organization_id: str
    workspace_id: str
    actor_id: str
    source_receipt_ref: str
    evidence: EvidenceRef
    report: dict[str, JsonValue]
    recorded_at: datetime

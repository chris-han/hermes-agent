"""Exact descriptive associations of existing DEVELOPMENT Projects and managed Work.

A declaration in Work input grants no authority. Only actual signed owner replay
and a separately authorized persisted Work read can verify the association.
These embedded values are not a new Case store or execution receipt.
"""

from datetime import datetime
from hashlib import sha256
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contracts.artifact_pin import ArtifactPinV1
from contracts.project_continuity import ProjectSemanticHead
from contracts.semantic_kernel import DecisionRecord, Evidence
from eos.artifact_hashing import content_hash


MAX_CASE_CHAIN = 64
_CASE_INPUT = "project_case_binding"


def _pin_keys(pins):
    return {(pin.artifact_kind, pin.artifact_ref) for pin in pins}


class ProjectCaseWorkBindingV1(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_ref: Literal["semantier.project_case_work_binding.v1"]
    project_ref: str = Field(pattern=r"^project:[0-9a-f]{32}$")
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    owner_actor_id: str = Field(min_length=1)
    head: ArtifactPinV1
    head_chain: tuple[ArtifactPinV1, ...] = Field(min_length=1, max_length=MAX_CASE_CHAIN)
    decision: ArtifactPinV1
    graph: ArtifactPinV1
    evidence: tuple[ArtifactPinV1, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _pins(self):
        if (
            self.head_chain[-1] != self.head
            or any(item.artifact_kind != "project_semantic_head" for item in self.head_chain)
            or len(_pin_keys(self.head_chain)) != len(self.head_chain)
            or self.decision.artifact_kind != "decision_record"
            or self.graph.artifact_kind != "context_graph"
            or any(item.artifact_kind != "evidence" for item in self.evidence)
            or len(_pin_keys(self.evidence)) != len(self.evidence)
        ):
            raise ValueError("PROJECT_CASE_BINDING_PINS")
        return self

    @property
    def scope(self):
        return self.organization_id, self.workspace_id, self.owner_actor_id


def _exact(model, record):
    if not isinstance(record, model):
        raise ValueError("PROJECT_CASE_RECORD_REQUIRED")
    # Native frozen content addressed objects still require exact hash-on-read.
    return model.model_validate(record.model_dump(mode="json"))


def _aware(value):
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("PROJECT_CASE_TIMESTAMP")
    return value


def bind_replayed_project_case(history, *, scope, project_ref, selected_head, current_head):
    """Build a declaration from owner-resolved, ordered native replay records only.

    This pure validation is not authentication or graph admission. The actual
    Project owner supplies the full active chain and source evidence, not HTTP
    clients. Preserve the historical binding when subsequent heads advance.
    """
    if not 1 <= len(history) <= MAX_CASE_CHAIN:
        raise ValueError("PROJECT_CASE_CHAIN_BOUNDS")
    chain = []
    previous = None
    selected = None
    for values in history:
        head = _exact(ProjectSemanticHead, values[0])
        decision = _exact(DecisionRecord, values[1])
        evidence = tuple(_exact(Evidence, item) for item in values[2])
        if (
            (head.organization_id, head.workspace_id, head.owner_actor_id) != scope
            or head.project_ref != project_ref
            or (decision.organization_id, decision.workspace_id, decision.actor_id) != scope
        ):
            raise PermissionError("PROJECT_CASE_SCOPE")
        stamp = _aware(head.recorded_at)
        if (
            head.revision != len(chain) + 1
            or head.parent != (previous.pin() if previous is not None else None)
            or (previous is not None and (stamp < previous.recorded_at or head.graph != previous.graph))
            or head.pin() in chain
        ):
            raise ValueError("PROJECT_CASE_CHAIN")
        authored = head.model_dump(include={"goal", "question", "claim", "rationale"})
        if (
            decision.pin() != head.decision or decision.purpose != "EVALUATION"
            or decision.context != head.graph or decision.subject != head.note
            or decision.ontology != head.ontology or decision.evidence != head.evidence
            or decision.result_code != "PROJECT_DECISION:" + content_hash(authored)
            or _aware(decision.recorded_at) != stamp
            or decision.authorization is not None or decision.outcome_observation is not None
        ):
            raise ValueError("PROJECT_CASE_DECISION")
        if tuple(item.pin() for item in evidence) != head.evidence or len(
            _pin_keys(head.evidence)
        ) != len(head.evidence):
            raise ValueError("PROJECT_CASE_EVIDENCE_MEMBERSHIP")
        for source in evidence:
            if (source.organization_id, source.workspace_id) != scope[:2]:
                raise PermissionError("PROJECT_CASE_SOURCE_SCOPE")
            recorded = _aware(source.recorded_at)
            if (
                recorded > stamp
                or (source.observed_at is not None and _aware(source.observed_at) > recorded)
                or (source.source_time is not None and _aware(source.source_time) > stamp)
            ):
                raise ValueError("PROJECT_CASE_SOURCE_AS_OF")
        chain.append(head.pin())
        previous = head
        if head.pin() == selected_head:
            selected = ProjectCaseWorkBindingV1(
                schema_ref="semantier.project_case_work_binding.v1",
                project_ref=project_ref, organization_id=scope[0], workspace_id=scope[1],
                owner_actor_id=scope[2], head=head.pin(), head_chain=tuple(chain),
                decision=head.decision, graph=head.graph, evidence=head.evidence,
            )
    if previous.pin() != current_head or selected is None:
        raise ValueError("PROJECT_CASE_CURRENT_CHAIN")
    return selected


def declared_case_binding(work_input, scope):
    """Recognize the optional explicit Work-input declaration; no project authority."""
    if _CASE_INPUT not in work_input:
        return None
    value = ProjectCaseWorkBindingV1.model_validate(work_input[_CASE_INPUT])
    if value.scope != scope:
        raise PermissionError("PROJECT_CASE_DECLARATION_SCOPE")
    return value


def _work_request_digest(title, work_input):
    if not isinstance(title, str) or not title.strip() or not isinstance(work_input, dict):
        raise ValueError("PROJECT_CASE_WORK_REQUEST")
    # The existing CoreWorkService.create canonical request identity.
    encoded = json.dumps({"title": title, "input": work_input}, sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    if len(encoded) > 32768:
        raise ValueError("PROJECT_CASE_WORK_REQUEST")
    return sha256(encoded).hexdigest()


def verify_persisted_case_work_request(row, work_id):
    """Verify the original retained Work request; never repair or infer linkage."""
    if row.get("kind") != "managed_work.v1" or row.get("id") != work_id:
        raise ValueError("PROJECT_CASE_WORK_IDENTITY")
    work_input = row.get("input")
    actual = _work_request_digest(row.get("title"), work_input)
    if row.get("request_hash") != actual or _CASE_INPUT not in work_input:
        raise ValueError("PROJECT_CASE_WORK_REQUEST")
    ProjectCaseWorkBindingV1.model_validate(work_input[_CASE_INPUT])
    return actual


def case_work_observation(record, *, binding, work_id, selected_recorded_at, observed_at):
    """Project only the independently authorized *current* Work observation.

    Retained Work completion is not a measured effect or a Case outcome. No
    raw input, result, comments, reservations or execution capabilities leave
    this projection. The read is not a cross-store atomic snapshot.
    """
    if record.get("kind") != "managed" or record.get("id") != work_id:
        raise PermissionError("PROJECT_CASE_WORK_UNAVAILABLE")
    raw = {key: record.get(key) for key in ("id", "title", "input", "request_hash")}
    digest = verify_persisted_case_work_request({**raw, "kind": "managed_work.v1"}, work_id)
    declared = declared_case_binding(raw["input"], binding.scope)
    if declared != binding:
        raise PermissionError("PROJECT_CASE_WORK_UNAVAILABLE")
    raw_created = record.get("created_at")
    if not isinstance(raw_created, str):
        raise ValueError("PROJECT_CASE_TIMESTAMP")
    created = _aware(datetime.fromisoformat(raw_created.replace("Z", "+00:00")))
    if not _aware(selected_recorded_at) <= created <= _aware(observed_at):
        raise ValueError("PROJECT_CASE_WORK_AS_OF")
    checkpoint = record.get("checkpoint_version")
    status = record.get("status")
    if (
        type(checkpoint) is not int or checkpoint < 0
        or status not in ("scheduled", "paused", "waiting_for_owner", "waiting_for_peer",
                          "ready", "running", "completed", "cancelled", "failed")
    ):
        raise ValueError("PROJECT_CASE_WORK_STATE")
    return {
        "work_id": work_id, "request_hash": digest, "created_at": created.isoformat(),
        "observed_at": observed_at.isoformat(), "checkpoint_version": checkpoint,
        "status": status, "effect": "NOT_MEASURED", "goal_outcome": "UNKNOWN",
    }

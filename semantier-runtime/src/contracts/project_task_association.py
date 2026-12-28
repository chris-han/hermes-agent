"""Immutable descriptive association between existing native Project owners.

No new Case ledger and no permission or source admission. Current native task
and semantic Project authority must both be independently re-resolved.
"""
from datetime import datetime
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from contracts.artifact_pin import ArtifactPinV1
from contracts.project_continuity import ProjectSemanticHead
from eos.artifact_hashing import content_hash

_SCHEMA = "semantier.logical_project_task_association.v1"
_SEMANTIC = re.compile(r"^project:[0-9a-f]{32}$")


def _identifier(value):
    if (
        type(value) is not str or not 1 <= len(value) <= 512
        or value.strip() != value or any(ord(c) < 32 for c in value)
    ):
        raise ValueError("PROJECT_TASK_ASSOCIATION_IDENTITY")
    return value


def _scope(scope):
    if not isinstance(scope, tuple) or len(scope) != 3:
        raise ValueError("PROJECT_TASK_ASSOCIATION_SCOPE")
    return tuple(_identifier(value) for value in scope)


class LogicalProjectTaskV1(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    logical_project_id: str = Field(strict=True, min_length=1, max_length=512)
    session_ref: str = Field(strict=True, min_length=1, max_length=512)
    project_binding_revision: int = Field(strict=True, ge=1)
    task_revision: int = Field(strict=True, ge=1)

    @field_validator("logical_project_id", "session_ref")
    @classmethod
    def _exact_identifier(cls, value):
        return _identifier(value)


def _logical(logical):
    if not isinstance(logical, LogicalProjectTaskV1):
        raise ValueError("PROJECT_TASK_ASSOCIATION_IDENTITY")
    return LogicalProjectTaskV1.model_validate(logical.model_dump(mode="python"))


def assert_current_native_task(logical, current):
    """Compare the exact current result of native require_project_task.

    This comparison is not a substitute for the real signed native owner call.
    """
    logical = _logical(logical)
    if (
        not isinstance(current, dict)
        or set(current) != {"logical_project_id", "session_ref", "project_binding_revision", "revision"}
        or current["logical_project_id"] != logical.logical_project_id
        or current["session_ref"] != logical.session_ref
        or type(current["project_binding_revision"]) is not int
        or type(current["revision"]) is not int
        or current["project_binding_revision"] != logical.project_binding_revision
        or current["revision"] != logical.task_revision
    ):
        raise PermissionError("PROJECT_TASK_ASSOCIATION_CURRENT_BINDING_REQUIRED")


def _basis(scope, logical):
    scope, logical = _scope(scope), _logical(logical)
    return {
        "schema_ref": _SCHEMA,
        "organization_id": scope[0], "workspace_id": scope[1], "owner_actor_id": scope[2],
        "logical_task": logical.model_dump(mode="json"),
    }


def association_operation(scope, logical):
    """One native operation-index slot per exact scoped logical task revision."""
    scope = _scope(scope)
    digest = content_hash(_basis(scope, logical))
    return {
        "organization_id": scope[0], "workspace_id": scope[1], "actor_ref": scope[2],
        "operation": "PROJECT_LOGICAL_TASK_ASSOCIATION:" + digest,
        "request_id": "logical-project-task-association-v1",
    }


def _anchor(scope, head):
    scope = _scope(scope)
    if not isinstance(head, ProjectSemanticHead) or type(head.revision) is not int:
        raise ValueError("PROJECT_TASK_ASSOCIATION_HEAD")
    value = ProjectSemanticHead.model_validate(head.model_dump(mode="json"))
    if (
        (value.organization_id, value.workspace_id, value.owner_actor_id) != scope
        or not _SEMANTIC.fullmatch(value.project_ref)
    ):
        raise PermissionError("PROJECT_TASK_ASSOCIATION_SCOPE")
    return value


def association_request_hash(scope, logical, head):
    head = _anchor(scope, head)
    return "sha256:" + content_hash({
        **_basis(scope, logical), "semantic_project_ref": head.project_ref,
        "association_head": head.pin().model_dump(mode="json"),
    })


def verify_association_index(scope, logical, head, row):
    """Check previously retained exact operation request and native head receipt."""
    head = _anchor(scope, head)
    expected = (association_request_hash(scope, logical, head), head.artifact_ref, head.artifact_hash)
    if row is None or tuple(row) != expected:
        raise ValueError("PROJECT_TASK_ASSOCIATION_CONFLICT")
    return expected



def assert_current_project_replay(scope, anchor, readback):
    """Check incumbent complete owner replay before any new immutable slot.

    The service must invoke its real replay_case_work (without Work) first;
    this guard is not a replacement for historical source/chain validation.
    """
    from contracts.project_case_work_binding import ProjectCaseWorkBindingV1

    anchor = _anchor(scope, anchor)
    if (
        not isinstance(readback, dict)
        or readback.get("case_scope") != "DEVELOPMENT_PROJECT_ONLY"
        or readback.get("source_authority") != "HISTORICAL_OWNER_REPLAY"
        or readback.get("head") != anchor
        or readback.get("current_head") != anchor.pin()
        or "work_observation" in readback
    ):
        raise ValueError("PROJECT_TASK_ASSOCIATION_CURRENT_REPLAY")
    binding = readback.get("case_work_binding")
    if not isinstance(binding, ProjectCaseWorkBindingV1):
        raise ValueError("PROJECT_TASK_ASSOCIATION_CURRENT_REPLAY")
    binding = ProjectCaseWorkBindingV1.model_validate(binding.model_dump(mode="python"))
    if (
        binding.scope != scope or binding.project_ref != anchor.project_ref
        or binding.head != anchor.pin() or len(binding.head_chain) != anchor.revision
        or binding.decision != anchor.decision or binding.graph != anchor.graph or binding.evidence != anchor.evidence
    ):
        raise ValueError("PROJECT_TASK_ASSOCIATION_CURRENT_REPLAY")


class ProjectTaskAssociationV1(BaseModel):
    """Transient owner readback only, never a new persisted semantic artifact."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_ref: Literal["semantier.logical_project_task_association.v1"] = _SCHEMA
    logical_task: LogicalProjectTaskV1
    organization_id: str
    workspace_id: str
    owner_actor_id: str
    semantic_project_ref: str
    association_head: ArtifactPinV1
    current_head: ArtifactPinV1
    association_request_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    current_head_observed_at: datetime
    source_authority: Literal["HISTORICAL_OWNER_REPLAY"] = "HISTORICAL_OWNER_REPLAY"
    goal_outcome: Literal["UNKNOWN"] = "UNKNOWN"

    @model_validator(mode="after")
    def _exact_readback(self):
        _scope((self.organization_id, self.workspace_id, self.owner_actor_id))
        if (
            not _SEMANTIC.fullmatch(self.semantic_project_ref)
            or self.association_head.artifact_kind != "project_semantic_head"
            or self.current_head.artifact_kind != "project_semantic_head"
            or self.current_head_observed_at.utcoffset() is None
        ):
            raise ValueError("PROJECT_TASK_ASSOCIATION_HEAD")
        return self

    @classmethod
    def from_owner_replay(cls, *, scope, logical, anchor, current_head, current_head_observed_at):
        """Consumer only: actual owner must have verified published active chain."""
        scope = _scope(scope)
        anchor = _anchor(scope, anchor)
        if (
            not isinstance(current_head_observed_at, datetime)
            or current_head_observed_at.utcoffset() is None
            or anchor.recorded_at.utcoffset() is None
            or current_head_observed_at < anchor.recorded_at
        ):
            raise ValueError("PROJECT_TASK_ASSOCIATION_TIME")
        return cls(
            logical_task=_logical(logical), organization_id=scope[0], workspace_id=scope[1],
            owner_actor_id=scope[2], semantic_project_ref=anchor.project_ref,
            association_head=anchor.pin(), current_head=current_head,
            association_request_hash=association_request_hash(scope, logical, anchor),
            current_head_observed_at=current_head_observed_at,
        )

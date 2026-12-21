"""Addressed Workspace decisions for the advisory M&A application."""

from datetime import datetime, timedelta
from hashlib import sha256
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from contracts.artifact_pin import ArtifactPinV1
from eos.artifact_hashing import content_hash

Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
Note = Annotated[str, StringConstraints(min_length=1, max_length=1200, pattern=r"\S")]


class ReviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    answer: Literal["required", "unknown", "disputed"]
    finding: Note
    rationale: Note
    qualification: Note
    recommendation: Note
    rating: Literal["open", "high", "medium", "low"]

    @field_validator("*")
    @classmethod
    def printable(cls, value):
        if "\x00" in value:
            raise ValueError("INVALID_REVIEW_TEXT")
        return value


class DiligenceCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    action: Literal["open", "evaluate", "review", "save", "reopen", "resume"]
    selected: str | None = Field(default=None, max_length=40)
    terms: dict[str, str] | None = Field(default=None, max_length=50)
    pin: Digest | None = None
    basis: Digest | None = None
    against: Digest | None = None
    request_id: UUID | None = None
    review: ReviewInput | None = None
    evidence: Digest | None = None
    rationale: Note | None = None

    @model_validator(mode="after")
    def exact_operation(self):
        write = {"request_id", "selected", "terms", "basis"}
        required = {
            "open": set(),
            "evaluate": {"terms"},
            "review": write | {"review", "evidence"},
            "save": write | {"rationale"},
            "reopen": {"pin"},
            "resume": {"pin"},
        }[self.action]
        allowed = required | (
            {"selected", "basis"}
            if self.action == "evaluate"
            else {"basis"}
            if self.action in ("reopen", "resume")
            else set()
        )
        if self.action in ("evaluate", "review", "save"):
            allowed = allowed | {"against"}
        given = self.model_fields_set - {"action"}
        if (
            given - allowed
            or any(getattr(self, k) is None for k in required)
            or "\x00" in (self.rationale or "")
        ):
            raise ValueError("INVALID_DILIGENCE_OPERATION")
        return self


def pin(value) -> str:
    return "sha256:" + content_hash(value)


def question_basis(entity, question, support, missing, checks, route) -> str:
    return pin(
        dict(entity=entity, question=question, support=support, missing=missing, checks=checks, route=route)
    )


def comparison_basis(owner: dict, snapshot: dict) -> str:
    judgments = []
    for target in snapshot["targets"]:
        contract = target["contract"]
        review = contract["review"] or contract.get("previous")
        if review:
            judgments.append((target["id"], review["pin"]))
    return pin(
        dict(
            **owner,
            against=snapshot.get("comparison", {}).get("from_pin"),
            plan=snapshot["plan"],
            pack=snapshot["pack"],
            terms=snapshot["terms"],
            judgments=judgments,
        )
    )


def memo_snapshot(data: dict, rationale: str, at: str) -> dict:
    """Only resolved, still-supported, entity-specific judgments are report rows."""
    findings = [
        dict(entity=item["id"], review=item["contract"]["review"], support=item["contract"]["support"])
        for item in data["targets"]
        if item["contract"]["status"] == "reviewed"
    ]
    scenario = pin({key: data[key] for key in ("plan", "terms", "selected", "basis")})
    return dict(at=at, rationale=rationale, findings=findings, scenario=scenario)


def _check_review(target: dict, scope: dict, actor: str) -> None:
    """Verify the retained decision against its own excerpts without live retrieval."""
    entity, clause = target["id"], target["contract"]
    previous = clause.get("previous")
    current = clause["review"]
    review = current or previous
    factual = bool(current and current["answer"] == "required" and current["rating"] != "open")
    expected = "stale" if previous else "reviewed" if factual else "open"
    if clause["status"] != expected or (previous and current):
        raise ValueError("REVIEW_STATUS_MISMATCH")
    if not review:
        return
    body = {key: value for key, value in review.items() if key != "pin"}
    if (
        review["pin"] != pin(dict(scope=scope, review=body))
        or review["reviewer"] != actor
        or review["entity"] != entity
    ):
        raise ValueError("REVIEW_SCOPE_MISMATCH")
    if previous:
        if previous["basis"] == clause["basis"] and clause["can_review"]:
            raise ValueError("REVIEW_STATUS_MISMATCH")
        return
    basis = question_basis(
        entity, clause["question"], clause["support"], clause["missing"], clause["checks"], clause["route"]
    )
    if (
        not clause["can_review"]
        or clause["missing"]
        or basis != clause["basis"]
        or basis != current["basis"]
        or current["proposal"] != clause["proposal"]
        or not current["support"]
        or current["support"] != clause["support"]
    ):
        raise ValueError("REVIEW_BASIS_MISMATCH")

    # In this version both the operative clause and its exception belong to
    # the signed agreement. Drafts and pending amendments cannot supply either.
    active = [source for source in target["sources"] if source["id"] == clause["source"]]
    if len(active) != 1 or active[0]["entity"] != entity or not active[0]["version"].endswith("-signed"):
        raise ValueError("REVIEW_SOURCE_MISMATCH")
    source = active[0]
    spans = source["spans"]
    original = "\n".join(f"{s['locator']}\n{s['text']}" for s in spans).encode()
    if (
        len(spans) < 2
        or [s["evidence_ref"] for s in spans] != current["support"]
        or "sha256:" + sha256(original).hexdigest() != source["source_hash"]
    ):
        raise ValueError("REVIEW_SUPPORT_MISMATCH")


class DiligenceRecordV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["ma_diligence_record.v1"] = "ma_diligence_record.v1"
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    actor_ref: str = Field(min_length=1)
    action: Literal["review", "save"]
    ordinal: int = Field(ge=1)
    request_id: UUID
    created_at: datetime
    snapshot: dict
    record_ref: str
    record_hash: Digest

    @classmethod
    def create(cls, **payload) -> Self:
        draft = cls.model_construct(**payload)
        digest = content_hash(draft.model_dump(mode="json"))
        return cls(**payload, record_ref="ma-record:" + digest, record_hash="sha256:" + digest)

    def pin(self):
        return ArtifactPinV1(
            artifact_kind="ma_diligence_record", artifact_ref=self.record_ref, artifact_hash=self.record_hash
        )

    @model_validator(mode="after")
    def verify(self):
        expected = content_hash(self.model_dump(mode="json", exclude={"record_ref", "record_hash"}))
        if (self.record_ref, self.record_hash) != ("ma-record:" + expected, "sha256:" + expected):
            raise ValueError("DILIGENCE_DIGEST_MISMATCH")
        if self.created_at.utcoffset() != timedelta(0):
            raise ValueError("UTC_REQUIRED")
        entities = [item["id"] for item in self.snapshot["targets"]]
        if len(entities) != len(set(entities)) or self.snapshot["selected"] not in entities:
            raise ValueError("DILIGENCE_ENTITY_MISMATCH")
        if (self.action == "save") != ("memo" in self.snapshot):
            raise ValueError("DILIGENCE_RESULT_MISMATCH")
        scope = dict(organization_id=self.organization_id, workspace_id=self.workspace_id)
        owner = dict(**scope, actor_ref=self.actor_ref, operation="ma_diligence.v1")
        for target in self.snapshot["targets"]:
            _check_review(target, scope, self.actor_ref)
        if comparison_basis(owner, self.snapshot) != self.snapshot["basis"]:
            raise ValueError("COMPARISON_BASIS_MISMATCH")
        if self.action == "save":
            memo = self.snapshot["memo"]
            if memo != memo_snapshot(self.snapshot, memo["rationale"], self.created_at.isoformat()):
                raise ValueError("DILIGENCE_MEMO_MISMATCH")
        else:
            selected = self.snapshot["targets"][entities.index(self.snapshot["selected"])]
            review = selected["contract"]["review"]
            if not review or review["at"] != self.created_at.isoformat():
                raise ValueError("DILIGENCE_REVIEW_MISMATCH")
        return self

"""Authenticated workflow-learning adapter into the canonical ChangeCandidate lifecycle."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from agents.meeting_workflow_installation import assess as assess_meeting_installation, verify as verify_meeting_installation
from agents.webapi.deps import require_authenticated_context
from contracts.evidence_location import EvidenceSelector
from contracts.ontology_building import ArtifactPinV1
from contracts.workflow_execution import WorkflowNativeTrial
from contracts.semantic_kernel import Evidence
from eos.artifact_hashing import content_hash
from services.change_candidate_service import ChangeCandidateError, ChangeCandidateService
from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path


router = APIRouter(tags=["workflow-learning"])
ROUTE_WORKFLOW_LEARNING_CANDIDATE = "/api/workflow-learning/candidates"
ROUTE_WORKFLOW_LEARNING_CANDIDATE_VERIFY = "/api/workflow-learning/candidates/verify"
_SHA256 = r"^sha256:[0-9a-f]{64}$"


class WorkflowLearningCandidateRequest(BaseModel):
    workflow_id: str = Field(min_length=1)
    owner_ref: str = Field(min_length=1)
    source_workflow_ref: str = Field(min_length=1)
    source_workflow_version: str = Field(min_length=1)
    source_workflow_hash: str = Field(pattern=_SHA256)
    successor_workflow_ref: str = Field(min_length=1)
    successor_workflow_version: str = Field(min_length=1)
    successor_workflow_hash: str = Field(pattern=_SHA256)
    feedback_ref: str = Field(min_length=1)
    feedback_hash: str = Field(pattern=_SHA256)
    simulation_ref: str = ""
    simulation_hash: str | None = Field(default=None, pattern=_SHA256)
    comparison_ref: str = ""
    comparison_hash: str | None = Field(default=None, pattern=_SHA256)
    trial: WorkflowNativeTrial | None = None
    task_ref: str | None = None
    run_ref: str | None = None
    matched_case_ref: str = Field(min_length=1)
    holdout_case_ref: str = Field(min_length=1)
    recorded_at: datetime
    attribution: Literal["local_procedure"]
    candidate_owner: Literal["skill_workflow"]
    provider_calls: int = Field(ge=0)
    external_effects: int = Field(ge=0)
    matched_improved: bool
    independent_holdout_stable: bool
    unknown_preserved: bool

    @model_validator(mode="after")
    def validate_bounded_workflow_trial(self):
        if self.trial is not None and any((self.simulation_ref, self.simulation_hash,
                self.comparison_ref, self.comparison_hash, self.task_ref, self.run_ref)):
            raise ValueError("NATIVE_TRIAL_AND_RECEIPTS_MUTUALLY_EXCLUSIVE")
        if self.source_workflow_hash == self.successor_workflow_hash:
            raise ValueError("WORKFLOW_SUCCESSOR_MUST_DIFFER")
        if self.matched_case_ref == self.holdout_case_ref:
            raise ValueError("MATCHED_HOLDOUT_OVERLAP")
        if self.provider_calls != 0 or self.external_effects != 0:
            raise ValueError("SIMULATION_SIDE_EFFECT_BOUNDARY_VIOLATION")
        if self.recorded_at.tzinfo is None or self.recorded_at.utcoffset() is None:
            raise ValueError("RECORDED_AT_MUST_BE_TIMEZONE_AWARE")
        return self


class WorkflowLearningCandidateResponse(BaseModel):
    attribution: Literal["local_procedure"]
    candidate_owner: Literal["skill_workflow"]
    proposal: ArtifactPinV1
    observation: ArtifactPinV1
    assessment: ArtifactPinV1
    successor_input: ArtifactPinV1
    disposition: Literal["ACCEPTED_FOR_SUCCESSOR_INPUT", "NOT_YET_ADMISSIBLE"]
    qualification: Literal["QUALIFIED", "NOT_QUALIFIED"]
    qualification_reasons: tuple[str, ...]
    receipts: dict[str, ArtifactPinV1] | None = None
    task_ref: str | None = None
    run_ref: str | None = None


class WorkflowLearningCandidateVerifyRequest(BaseModel):
    assessment: ArtifactPinV1
    successor_input: ArtifactPinV1


class WorkflowLearningCandidateVerifyResponse(BaseModel):
    verified: Literal[True]
    assessment: ArtifactPinV1
    successor_input: ArtifactPinV1
    disposition: Literal["ACCEPTED_FOR_SUCCESSOR_INPUT"]


def _evidence(
    *,
    organization_id: str,
    workspace_id: str,
    source_ref: str,
    source_hash: str,
    role: str,
    recorded_at: datetime,
) -> Evidence:
    selector = EvidenceSelector(
        schema_version="semantier.evidence_selector.v1",
        selector_kind="structure",
        exact_quote=None,
        prefix=None,
        suffix=None,
        normalized_quote=None,
        structural_path=["workflow-learning", role],
        table=None,
        source_element_ref=source_ref,
    )
    return Evidence.create(
        schema_version="semantier.evidence.v1",
        organization_id=organization_id,
        workspace_id=workspace_id,
        source_ref=source_ref,
        source_hash=source_hash,
        selector=selector,
        selector_hash=selector.selector_hash(),
        evidence_role=role,
        provenance=(),
        observed_at=recorded_at,
        source_time=None,
        recorded_at=recorded_at,
    )


@router.post(
    ROUTE_WORKFLOW_LEARNING_CANDIDATE,
    response_model=WorkflowLearningCandidateResponse,
)
def post_workflow_learning_candidate(
    payload: WorkflowLearningCandidateRequest,
    request: Request,
) -> WorkflowLearningCandidateResponse:
    ctx = require_authenticated_context(request)
    if not ctx.organization_id or not ctx.workspace_id:
        raise HTTPException(status_code=409, detail="Workspace organization context is required")

    store = OntologyBuildStore(ontology_build_store_path(ctx.workspace_root))
    try:
        claim = payload.model_dump(mode="json")
        evidence = tuple(_evidence(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
            source_ref=ref or "workflow-claim:" + role + "-not-supplied",
            source_hash=digest or "sha256:" + content_hash({"ref": ref, "hash": digest}),
            role=role, recorded_at=payload.recorded_at) for ref, digest, role in (
                (payload.feedback_ref, payload.feedback_hash, "workflow_edit_feedback"),
                (payload.simulation_ref, payload.simulation_hash, "workflow_simulation_claim"),
                (payload.comparison_ref, payload.comparison_hash, "workflow_comparison_claim")))
        result = ChangeCandidateService(store=store).record_workflow_learning(
            organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
            actor_ref=ctx.user_id, claim=claim, evidence=evidence)
        return WorkflowLearningCandidateResponse(attribution="local_procedure", candidate_owner="skill_workflow", **result)
    except ChangeCandidateError as exc:
        raise HTTPException(status_code=409, detail=exc.code) from exc
    finally:
        store.close()


@router.post(
    ROUTE_WORKFLOW_LEARNING_CANDIDATE_VERIFY,
    response_model=WorkflowLearningCandidateVerifyResponse,
)
def post_workflow_learning_candidate_verify(
    payload: WorkflowLearningCandidateVerifyRequest,
    request: Request,
) -> WorkflowLearningCandidateVerifyResponse:
    ctx = require_authenticated_context(request)
    if not ctx.organization_id or not ctx.workspace_id:
        raise HTTPException(status_code=409, detail="Workspace organization context is required")
    if payload.assessment.artifact_kind != "change_candidate":
        raise HTTPException(status_code=409, detail="CHANGE_CANDIDATE_ASSESSMENT_REQUIRED")
    if payload.successor_input.artifact_kind != "workflow_definition":
        raise HTTPException(status_code=409, detail="WORKFLOW_SUCCESSOR_INPUT_REQUIRED")

    store = OntologyBuildStore(ontology_build_store_path(ctx.workspace_root))
    try:
        service = ChangeCandidateService(store=store)
        candidate = service.get(pin=payload.assessment)
        if (candidate.organization_id, candidate.workspace_id) != (
            ctx.organization_id,
            ctx.workspace_id,
        ):
            raise HTTPException(status_code=404, detail="Workflow candidate not found")
        if (
            candidate.stage != "ASSESSMENT"
            or candidate.target != "WORKFLOW"
            or candidate.assessment is None
            or candidate.assessment.disposition != "ACCEPTED_FOR_SUCCESSOR_INPUT"
            or candidate.successor_inputs != (payload.successor_input,)
        ):
            raise HTTPException(status_code=409, detail="WORKFLOW_CANDIDATE_NOT_ADMISSIBLE")
        service.require_workflow_qualification(candidate)
        return WorkflowLearningCandidateVerifyResponse(
            verified=True,
            assessment=candidate.pin(),
            successor_input=payload.successor_input,
            disposition="ACCEPTED_FOR_SUCCESSOR_INPUT",
        )
    except ChangeCandidateError as exc:
        raise HTTPException(status_code=409 if exc.code.startswith("WORKFLOW_") else 404, detail=exc.code) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail="WORKFLOW_PRODUCER_EVIDENCE_UNQUALIFIED") from exc
    finally:
        store.close()


__all__ = [
    "ROUTE_WORKFLOW_LEARNING_CANDIDATE",
    "ROUTE_WORKFLOW_LEARNING_CANDIDATE_VERIFY",
    "WorkflowLearningCandidateRequest",
    "WorkflowLearningCandidateResponse",
    "WorkflowLearningCandidateVerifyRequest",
    "WorkflowLearningCandidateVerifyResponse",
    "post_workflow_learning_candidate",
    "post_workflow_learning_candidate_verify",
    "router",
]


class MeetingWorkflowInstallationRequest(BaseModel):
    definition: dict
    assessment: ArtifactPinV1 | None = None


@router.post('/api/workflow-learning/meeting-installation')
def post_meeting_workflow_installation(payload: MeetingWorkflowInstallationRequest, request: Request):
    ctx = require_authenticated_context(request)
    try:
        if payload.assessment:
            return verify_meeting_installation(ctx, payload.definition, payload.assessment.model_dump(mode='json'))
        return assess_meeting_installation(ctx, payload.definition)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

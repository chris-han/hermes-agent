"""Authenticated workflow-learning adapter into the canonical ChangeCandidate lifecycle."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from agents.meeting_workflow_installation import assess as assess_meeting_installation, verify as verify_meeting_installation
from agents.webapi.deps import require_authenticated_context
from contracts.ontology_building import ArtifactPinV1
from contracts.workflow_learning import WorkflowLearningCandidateRequest
from services.change_candidate_service import ChangeCandidateError
from services.workflow_learning_application import record_workflow_learning, verify_workflow_successor
from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path


router = APIRouter(tags=["workflow-learning"])
ROUTE_WORKFLOW_LEARNING_CANDIDATE = "/api/workflow-learning/candidates"
ROUTE_WORKFLOW_LEARNING_CANDIDATE_VERIFY = "/api/workflow-learning/candidates/verify"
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
        result = record_workflow_learning(store=store,
            organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
            actor_ref=ctx.user_id, payload=payload)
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
        result = verify_workflow_successor(store=store, organization_id=ctx.organization_id,
            workspace_id=ctx.workspace_id, assessment=payload.assessment,
            successor=payload.successor_input)
        return WorkflowLearningCandidateVerifyResponse(
            verified=True,
            assessment=result["assessment"],
            successor_input=payload.successor_input,
            disposition=result["disposition"],
        )
    except ChangeCandidateError as exc:
        status = 404 if exc.code == "WORKFLOW_SCOPE_MISMATCH" else 409
        raise HTTPException(status_code=status, detail=exc.code) from exc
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

"""Callable local composition for the existing workflow learning owner."""

from __future__ import annotations

from contracts.evidence_location import EvidenceSelector
from contracts.ontology_building import ArtifactPinV1
from contracts.semantic_kernel import Evidence
from contracts.workflow_learning import WorkflowLearningCandidateRequest
from eos.artifact_hashing import content_hash
from services.change_candidate_service import ChangeCandidateError, ChangeCandidateService
from storage.ontology_build_store import OntologyBuildStore


def record_workflow_learning(*, store: OntologyBuildStore, organization_id: str,
        workspace_id: str, actor_ref: str, payload: WorkflowLearningCandidateRequest,
        consume: ArtifactPinV1 | None = None,
        consume_assessment: ArtifactPinV1 | None = None) -> dict:
    """Record through the native owner; optional consumption must be exact and qualified.

    The supplied scope and actor are local data attribution only. This function
    does not authenticate a user or grant managed/institutional authority.
    """
    if consume is not None:
        if consume_assessment is None:
            raise ChangeCandidateError("WORKFLOW_CONSUMPTION_ASSESSMENT_REQUIRED")
        if consume.artifact_kind != "workflow_definition":
            raise ChangeCandidateError("WORKFLOW_SUCCESSOR_INPUT_REQUIRED")
        verify_workflow_successor(store=store, organization_id=organization_id,
            workspace_id=workspace_id, assessment=consume_assessment, successor=consume)
        if (consume.artifact_ref != payload.source_workflow_ref or
                consume.artifact_hash != payload.source_workflow_hash):
            raise ChangeCandidateError("WORKFLOW_SOURCE_DOES_NOT_MATCH_CONSUMED_SUCCESSOR")

    evidence = tuple(_evidence(organization_id=organization_id,
        workspace_id=workspace_id, source_ref=ref, source_hash=digest, role=role,
        recorded_at=payload.recorded_at) for ref, digest, role in (
            (payload.feedback_ref, payload.feedback_hash, "workflow_edit_feedback"),
            (payload.simulation_ref or "workflow-claim:simulation-not-supplied",
                payload.simulation_hash, "workflow_simulation_claim"),
            (payload.comparison_ref or "workflow-claim:comparison-not-supplied",
                payload.comparison_hash, "workflow_comparison_claim")))
    return ChangeCandidateService(store=store).record_workflow_learning(
        organization_id=organization_id, workspace_id=workspace_id,
        actor_ref=actor_ref, claim=payload.model_dump(mode="json"), evidence=evidence)


def verify_workflow_successor(*, store: OntologyBuildStore, organization_id: str,
        workspace_id: str, assessment: ArtifactPinV1,
        successor: ArtifactPinV1) -> dict:
    if assessment.artifact_kind != "change_candidate":
        raise ChangeCandidateError("CHANGE_CANDIDATE_ASSESSMENT_REQUIRED")
    if successor.artifact_kind != "workflow_definition":
        raise ChangeCandidateError("WORKFLOW_SUCCESSOR_INPUT_REQUIRED")
    service = ChangeCandidateService(store=store)
    candidate = service.get(pin=assessment)
    if (candidate.organization_id, candidate.workspace_id) != (organization_id, workspace_id):
        raise ChangeCandidateError("WORKFLOW_SCOPE_MISMATCH")
    if (candidate.stage != "ASSESSMENT" or candidate.target != "WORKFLOW"
            or candidate.assessment is None
            or candidate.assessment.disposition != "ACCEPTED_FOR_SUCCESSOR_INPUT"
            or candidate.successor_inputs != (successor,)):
        raise ChangeCandidateError("WORKFLOW_CANDIDATE_NOT_ADMISSIBLE")
    service.require_workflow_qualification(candidate)
    projection = service.project_learning_context(organization_id=organization_id,
        workspace_id=workspace_id, origin_ref=candidate.origin.workflow.artifact_ref,
        origin_hash=candidate.origin.workflow.artifact_hash)
    if successor not in projection.accepted_successor_inputs:
        raise ChangeCandidateError("WORKFLOW_SUCCESSOR_NOT_QUALIFIED_FOR_SCOPE")
    return {"verified": True, "assessment": assessment,
        "successor_input": successor, "disposition": candidate.assessment.disposition}


def _evidence(*, organization_id: str, workspace_id: str, source_ref: str,
        source_hash: str | None, role: str, recorded_at) -> Evidence:
    digest = source_hash or "sha256:" + content_hash({"ref": source_ref, "hash": source_hash})
    selector = EvidenceSelector(schema_version="semantier.evidence_selector.v1",
        selector_kind="structure", exact_quote=None, prefix=None, suffix=None,
        normalized_quote=None, structural_path=["workflow-learning", role], table=None,
        source_element_ref=source_ref)
    return Evidence.create(schema_version="semantier.evidence.v1",
        organization_id=organization_id, workspace_id=workspace_id, source_ref=source_ref,
        source_hash=digest, selector=selector, selector_hash=selector.selector_hash(),
        evidence_role=role, provenance=(), observed_at=recorded_at,
        source_time=None, recorded_at=recorded_at)

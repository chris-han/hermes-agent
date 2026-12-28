"""Signed DEVELOPMENT Project continuation through the existing semantic owner."""

from contextlib import ExitStack, contextmanager, nullcontext
import os
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.route_policy import classify_authorization_class
from agents.webapi.deps import require_hosted_csrf, require_route_authorization
from contracts.ontology_building import ArtifactPinV1
from contracts.project_continuity import ProjectSemanticHead
from services.tutor_teaching_service import TutorTeach
from services.tutor_practice_service import TutorPractice
from services.tutor_submission_service import TutorKeyReview, TutorSubmission
from services.tutor_plan_service import TutorPlanCommand
from services.project_continuity_service import ProjectContinuityService
from storage.hosted_postgres import HostedStorageUnavailable, enabled as hosted_postgres_enabled
from storage.knowledge_builder_store import KnowledgeBuilderStore
from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path
from storage.project_continuity_fence import project_fence_enabled


router = APIRouter(prefix="/api/workbench/projects")


class ProjectCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph: ArtifactPinV1
    consent: bool

    @field_validator("consent", mode="before")
    @classmethod
    def require_explicit_consent(cls, value):
        if value is not True:
            raise ValueError("PROJECT_SHAREABLE_SOURCE_CONSENT_REQUIRED")
        return value


class ProjectCommit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    expected_head: ArtifactPinV1 | None
    note: ArtifactPinV1
    goal: str = Field(min_length=1, max_length=2000)
    question: str = Field(min_length=1, max_length=2000)
    claim: str = Field(min_length=1, max_length=8000)
    rationale: str = Field(min_length=1, max_length=8000)


@contextmanager
def _owner(request: Request, response: Response, *, read_only=False):
    response.headers["Cache-Control"] = "no-store"
    if os.environ.get("SEMANTIER_PROJECT_CONTINUITY_DEV") != "1" or not project_fence_enabled():
        raise HTTPException(404, "PROJECT_UNAVAILABLE")
    path = request.scope["route"].path
    authorization = classify_authorization_class(request.method, path)
    if authorization is None:
        raise HTTPException(500, "PROJECT_ROUTE_POLICY_REQUIRED")
    ctx = require_route_authorization(request, authorization_class=authorization, route_hint=path)
    if ctx.membership_status != "active":
        raise HTTPException(404, "PROJECT_UNAVAILABLE")
    if request.method == "POST":
        require_hosted_csrf(request)
    try:
        with ExitStack() as owners:
            source = KnowledgeBuilderStore(workspace_root=ctx.workspace_root)
            owners.callback(source.close)
            store = OntologyBuildStore(ontology_build_store_path(ctx.workspace_root))
            owners.callback(store.close)
            identity_reads = nullcontext()
            if read_only and hosted_postgres_enabled():
                from agents.auth_db_postgres import read_scope

                identity_reads = read_scope()
            with identity_reads:
                yield ProjectContinuityService(store=store, source_store=source)
    except (PermissionError, HostedStorageUnavailable) as error:
        raise HTTPException(404, "PROJECT_UNAVAILABLE") from error
    except FileNotFoundError as error:
        raise HTTPException(409, "PROJECT_DEPENDENCY_UNAVAILABLE") from error
    except ValueError as error:
        code = str(error)
        if code in {"REQUEST_CONFLICT", "PROJECT_HEAD_CONFLICT", "TUTOR_REVIEW_NO_CHANGE",
                    "TUTOR_REVIEW_KEY_UNSUPPORTED", "TUTOR_CURRENT_ASSESSMENT_REQUIRED", "TUTOR_PLAN_REVISION_CONFLICT"}:
            raise HTTPException(409, code) from error
        if code == "PROJECT_HEAD_INTEGRITY":
            raise HTTPException(404, "PROJECT_UNAVAILABLE") from error
        raise HTTPException(409, "PROJECT_DEPENDENCY_UNAVAILABLE") from error


@router.post("")
def create_project(body: ProjectCreate, request: Request, response: Response):
    with _owner(request, response) as projects:
        return projects.create(request, graph_pin=body.graph)


@router.get("")
def list_projects(request: Request, response: Response):
    with _owner(request, response, read_only=True) as projects:
        return projects.list(request)


@router.get("/materials")
def list_project_materials(request: Request, response: Response):
    with _owner(request, response, read_only=True) as projects:
        return projects.materials(request)


@router.get("/{project_ref}")
def continue_project(project_ref: str, request: Request, response: Response):
    with _owner(request, response, read_only=True) as projects:
        project, head, context, session = projects.continue_project(request, project_ref=project_ref)
        return {"project": project, "head": head, "working_context": context, "session_ref": session,
                "tutor_plans": projects.project_tutor_plans(project)}


@router.post("/{project_ref}/heads")
def commit_project_head(project_ref: str, body: ProjectCommit, request: Request, response: Response):
    with _owner(request, response) as projects:
        return projects.commit(
            request, project_ref=project_ref, request_id=body.request_id,
            expected_head=body.expected_head, note=body.note, goal=body.goal, question=body.question,
            claim=body.claim, rationale=body.rationale,
        )


@router.get("/{project_ref}/heads/{head_ref}")
def replay_project_head(
    project_ref: str, head_ref: str, request: Request, response: Response,
    head_hash: str = Query(alias="hash", pattern=r"^sha256:[0-9a-f]{64}$"),
    include_case_binding: bool = False,
    case_work_id: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")] = None,
):
    # A joint Work observation has its own lock-bearing Identity owner.
    # The service brackets both Project phases with read-only Identity scopes.
    with _owner(request, response, read_only=case_work_id is None) as projects:
        pin = ArtifactPinV1(
            artifact_kind=ProjectSemanticHead.ARTIFACT_KIND, artifact_ref=head_ref, artifact_hash=head_hash,
        )
        if include_case_binding or case_work_id is not None:
            return projects.replay_case_work(request, project_ref=project_ref, head_pin=pin, work_id=case_work_id)
        head, decision = projects.replay(request, project_ref=project_ref, head_pin=pin)
        return {"head": head, "decision": decision}

@router.get("/{project_ref}/tutor/progress")
def read_tutor_progress(project_ref: str, request: Request, response: Response,
                        plan_ref: str = Query(min_length=1, max_length=256)):
    with _owner(request, response, read_only=True) as projects:
        args = {"project_ref": project_ref, "plan_ref": plan_ref}
        return _invoke_tutor(request, "tutor_progress", args, lambda: projects.tutor_progress(request, **args))


def _invoke_tutor(request, operation, args, callback):
    from agents.auth_session import request_context_from_request
    from agents.webapi.tutor_invocation import invoke_installed_tutor

    ctx = request_context_from_request(request, include_dataset_context=False)
    if not ctx.authenticated or ctx.membership_status != "active":
        raise HTTPException(403, "Tutor requires an active learner")
    return invoke_installed_tutor(ctx.hermes_home, operation, args, callback)


@router.post("/{project_ref}/tutor/plan")
def apply_tutor_plan(project_ref: str, body: TutorPlanCommand, request: Request, response: Response):
    with _owner(request, response) as projects:
        args = {"project_ref": project_ref, **body.model_dump(mode="json", exclude_none=True)}
        return _invoke_tutor(request, "tutor_plan", args,
                             lambda: projects.apply_tutor_plan(request, project_ref=project_ref, command=body))

@router.post("/{project_ref}/tutor/submit")
def submit_tutor_answer(project_ref: str, body: TutorSubmission, request: Request, response: Response):
    with _owner(request, response) as projects:
        args = {"project_ref": project_ref, **body.model_dump(mode="json")}
        return _invoke_tutor(request, "tutor_submit", args, lambda grade, release: projects.submit_tutor_answer(
            request, project_ref=project_ref, command=body, grade=grade, release=release,
        ))

@router.post("/{project_ref}/tutor/practice")
def prepare_tutor_exercise(project_ref: str, body: TutorPractice, request: Request, response: Response):
    with _owner(request, response) as projects:
        args = {"project_ref": project_ref, **body.model_dump(mode="json")}
        return _invoke_tutor(request, "tutor_practice", args, lambda prepare: projects.prepare_tutor_exercise(
            request, project_ref=project_ref, command=body, prepare=prepare,
        ))

@router.post("/{project_ref}/tutor/teach")
def teach_tutor_objective(project_ref: str, body: TutorTeach, request: Request, response: Response):
    from anyio.from_thread import run
    from agents.auth_session import request_context_from_request
    from agents.chat_execution_transport import run_tutor_teaching_turn
    from agents.webapi.session_routes import _scoped_pg_session_id

    with _owner(request, response) as projects:
        ctx = request_context_from_request(request, include_dataset_context=False)

        def infer(session_id, messages, request_id):
            return run(run_tutor_teaching_turn, ctx, _scoped_pg_session_id(ctx, session_id), messages, request_id)

        args = {"project_ref": project_ref, **body.model_dump(mode="json", exclude_none=True)}
        return _invoke_tutor(request, "tutor_teach", args, lambda teach, release: projects.teach_tutor_objective(
            request, project_ref=project_ref, command=body, teach=teach, release=release, infer=infer,
        ))

class TutorMaterialSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    artifact: ArtifactPinV1
    preparation: ArtifactPinV1
    offset: int = Field(default=0, ge=0)


@router.post("/{project_ref}/tutor/passages")
def read_tutor_passages(project_ref: str, body: TutorMaterialSelection, request: Request, response: Response):
    with _owner(request, response) as projects:
        return projects.tutor_passages(request, project_ref=project_ref, command=body)

@router.post("/{project_ref}/tutor/review")
def review_tutor_key(project_ref: str, body: TutorKeyReview, request: Request, response: Response):
    with _owner(request, response) as projects:
        return projects.review_tutor_key(request, project_ref=project_ref, command=body,
            invoke=lambda args, evaluate: _invoke_tutor(request, "tutor_submit", args, evaluate))

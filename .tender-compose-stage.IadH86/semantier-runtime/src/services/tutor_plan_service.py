"""Create and edit learner-owned paths from verified material selections."""
from datetime import datetime, timezone

from pydantic import Field
from contracts.ontology_building import ArtifactPinV1
from contracts.semantic_kernel import _Contract
from contracts.tutor_learning import TutorObjective, TutorPlanRevision
from eos.artifact_hashing import content_hash


class ObjectiveSelection(_Contract):
    title: str = Field(min_length=1, max_length=500)
    block_ids: tuple[str, ...] = Field(min_length=1)


class TutorPlanCommand(_Contract):
    request_id: str = Field(min_length=1, max_length=128)
    plan_ref: str | None = Field(default=None, min_length=1, max_length=256)
    expected_revision: int = Field(ge=0)
    artifact: ArtifactPinV1
    preparation: ArtifactPinV1
    goal: str = Field(min_length=1, max_length=2000)
    language: str = Field(min_length=1, max_length=40)
    objectives: tuple[ObjectiveSelection, ...] = Field(min_length=1)


class TutorPlanService:
    def __init__(self, *, projects, plans, sources, preparation):
        self.projects = projects
        self.plans = plans
        self.sources = sources
        self.preparation = preparation

    def apply(self, request, *, project_ref, command: TutorPlanCommand):
        project = self.projects.get(request, project_ref=project_ref)
        scope = dict(organization_id=project.organization_id, workspace_id=project.workspace_id,
                     learner_id=project.owner_actor_id, project_ref=project.project_ref)
        plan_ref = command.plan_ref or "tutor_plan:" + content_hash([scope, command.request_id])
        binding = dict(**scope, plan_ref=plan_ref)
        request_hash = "sha256:" + content_hash(command.model_dump(mode="json"))
        block_ids = tuple(dict.fromkeys(key for item in command.objectives for key in item.block_ids))
        sources = self.sources.select_prepared(
            request, preparation_service=self.preparation, artifact_pin=command.artifact,
            preparation_pin=command.preparation, block_ids=block_ids,
        )
        by_block = {entry.source_block_id: entry for entry in sources}
        objectives = tuple(TutorObjective.create(title=item.title, sources=tuple(by_block[key] for key in item.block_ids))
                           for item in command.objectives)

        def verify():
            if self.projects.get(request, project_ref=project_ref) != project:
                raise PermissionError("TUTOR_PROJECT_CHANGED")
            for entry in sources:
                self.sources.require_current_entry(request, entry)

        prior = self.plans.result(**binding, request_id=command.request_id, request_hash=request_hash)
        if prior is not None:
            verify()
            return {"plan_ref": plan_ref, "revision_pin": prior.model_dump(mode="json")}
        head = self.plans.current(**binding)
        if (head.revision if head else 0) != command.expected_revision:
            raise ValueError("TUTOR_PLAN_REVISION_CONFLICT")
        used = {item.objective.artifact_ref for item in (*head.exercises, *head.lessons)} if head else set()
        active = {item.value_ref for item in objectives}
        archived = tuple(item for item in (*head.objectives, *head.archived_objectives)
                         if item.value_ref in used - active) if head else ()
        revision = TutorPlanRevision.create(
            **binding, revision=command.expected_revision + 1, predecessor=head.pin() if head else None,
            goal=command.goal, language=command.language, objectives=objectives,
            lessons=head.lessons if head else (), archived_objectives=archived,
            exercises=head.exercises if head else (), attempts=head.attempts if head else (),
            assessments=head.assessments if head else (), recorded_at=datetime.now(timezone.utc),
        )
        pin = self.plans.publish(revision, request_id=command.request_id, request_hash=request_hash,
                                 verify_current=verify)
        return {"plan_ref": plan_ref, "revision_pin": pin.model_dump(mode="json")}

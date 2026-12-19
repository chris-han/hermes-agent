"""Freeze a source-backed exercise before returning its learner view."""
from datetime import datetime, timezone

from pydantic import Field

from contracts.semantic_kernel import _Contract
from contracts.tutor_learning import TutorExercise, TutorPlanRevision, TutorRubric
from eos.artifact_hashing import content_hash


class TutorPractice(_Contract):
    request_id: str = Field(min_length=1, max_length=128)
    plan_ref: str = Field(min_length=1, max_length=256)
    expected_revision: int = Field(ge=1)
    objective_ref: str = Field(min_length=1)


class TutorPracticeService:
    def __init__(self, *, projects, plans, sources):
        self.projects = projects
        self.plans = plans
        self.sources = sources

    def prepare(self, request, *, project_ref, command, build_exercise):
        project = self.projects.get(request, project_ref=project_ref)
        scope = dict(organization_id=project.organization_id, workspace_id=project.workspace_id,
                     learner_id=project.owner_actor_id, project_ref=project_ref, plan_ref=command.plan_ref)
        digest = "sha256:" + content_hash(["practice", command.model_dump(mode="json")])
        prior = self.plans.result(**scope, request_id=command.request_id, request_hash=digest)
        head = self.plans.revision(prior, **scope) if prior else self.plans.current(**scope)
        objective = next((item for item in head.objectives if item.value_ref == command.objective_ref), None) if head else None
        if objective is None:
            raise ValueError("TUTOR_OBJECTIVE_UNAVAILABLE")

        def verify():
            if self.projects.get(request, project_ref=project_ref) != project:
                raise PermissionError("TUTOR_PROJECT_CHANGED")
            for source in objective.sources:
                self.sources.require_current_entry(request, source)

        verify()
        if prior is None:
            if head.revision != command.expected_revision:
                raise ValueError("TUTOR_PLAN_REVISION_CONFLICT")
            source = next((entry for entry in objective.sources if entry.locator.selector.exact_quote), None)
            if source is None:
                raise ValueError("TUTOR_TEXT_PASSAGE_REQUIRED")
            choice = build_exercise(source.locator.selector.exact_quote, evidence_ref=source.evidence.artifact_ref,
                                    language=head.language, seed=command.request_id)
            rubric = TutorRubric.create(key=choice.key, rationale=choice.rationale, sources=(source,))
            exercise = TutorExercise.create(request_id=command.request_id, objective=objective.pin(), question=choice.stem, choices=choice.options,
                                            rubric=rubric)
            fields = head.model_dump(exclude={"artifact_hash", "artifact_ref", "revision", "predecessor",
                                              "exercises", "recorded_at"})
            successor = TutorPlanRevision.create(**fields, revision=head.revision + 1, predecessor=head.pin(),
                                                exercises=(*head.exercises, exercise), recorded_at=datetime.now(timezone.utc))
            prior = self.plans.publish(successor, request_id=command.request_id, request_hash=digest, verify_current=verify)
            head = self.plans.revision(prior, **scope)
        return {"revision": head.revision, **head.exercises[-1].learner_view()}

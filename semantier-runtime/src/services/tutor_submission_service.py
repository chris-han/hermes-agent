"""Submit one learner response against a previously persisted exercise."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import Field

from contracts.semantic_kernel import _Contract, DecisionRecord, Evidence, ReasoningTrace
from contracts.tutor_learning import TutorAssessment, TutorAttempt, TutorPlanRevision, TutorRubric
from eos.artifact_hashing import content_hash


class TutorSubmission(_Contract):
    request_id: str = Field(min_length=1, max_length=128)
    plan_ref: str = Field(min_length=1, max_length=256)
    expected_revision: int = Field(ge=1)
    exercise_ref: str = Field(min_length=1)
    answer: str = Field(min_length=1, max_length=8000)
    learner_assistance: Literal["independent", "hinted"] | None = Field(default=None, exclude_if=lambda value: value is None)


class TutorKeyReview(_Contract):
    request_id: str = Field(min_length=1, max_length=128)
    plan_ref: str = Field(min_length=1, max_length=256)
    expected_revision: int = Field(ge=1)
    exercise_ref: str = Field(min_length=1)
    assessment_ref: str = Field(min_length=1)
    proposed_key: str = Field(min_length=1, max_length=32)


class ChoiceVerdict(_Contract):
    result: Literal["correct", "incorrect", "ungraded"]
    feedback: str = Field(min_length=1)


class TutorSubmissionService:
    def __init__(self, *, projects, plans, sources):
        self.projects = projects
        self.plans = plans
        self.sources = sources

    def submit(self, request, *, project_ref, command, grade, release):
        project = self.projects.get(request, project_ref=project_ref)
        tenant = dict(organization_id=project.organization_id, workspace_id=project.workspace_id)
        scope = dict(**tenant, learner_id=project.owner_actor_id, project_ref=project_ref, plan_ref=command.plan_ref)
        review = isinstance(command, TutorKeyReview)
        request_hash = "sha256:" + content_hash(["review" if review else "submit", command.model_dump(mode="json")])
        head = self.plans.current(**scope)
        exercise = next((item for item in head.exercises if item.value_ref == command.exercise_ref), None) if head else None
        if exercise is None:
            raise ValueError("TUTOR_EXERCISE_UNAVAILABLE")

        def verify():
            if self.projects.get(request, project_ref=project_ref) != project:
                raise PermissionError("TUTOR_PROJECT_CHANGED")
            for entry in exercise.rubric.sources:
                self.sources.require_current_entry(request, entry)

        verify()
        prior = self.plans.result(**scope, request_id=command.request_id, request_hash=request_hash)
        if prior is None:
            if head.revision != command.expected_revision:
                raise ValueError("TUTOR_PLAN_REVISION_CONFLICT")
            now = datetime.now(timezone.utc)
            previous = None
            corrected = None
            payload = exercise.model_dump(mode="json")
            if review:
                previous = next((a for a in head.assessments if a.value_ref == command.assessment_ref
                                 and a.exercise == exercise.pin()), None)
                if previous is None or any(a.supersedes == previous.pin() for a in head.assessments):
                    raise ValueError("TUTOR_CURRENT_ASSESSMENT_REQUIRED")
                attempt = next(a for a in head.attempts if a.pin() == previous.attempt)
                if command.proposed_key not in dict(exercise.choices):
                    raise ValueError("TUTOR_REVIEW_KEY_UNKNOWN")
                corrected = TutorRubric.create(key=command.proposed_key, sources=exercise.rubric.sources,
                    rationale=exercise.rubric.sources[0].locator.selector.exact_quote)
                payload["rubric"] = corrected.model_dump(mode="json")
                if ChoiceVerdict.model_validate(grade(payload, command.proposed_key)).result != "correct":
                    raise ValueError("TUTOR_REVIEW_KEY_UNSUPPORTED")
                attempts = head.attempts
            else:
                saw_hint = any(lesson.exercise == exercise.pin() and lesson.explanation for lesson in head.lessons)
                saw_feedback = any(item.exercise == exercise.pin() and item.result != "ungraded" for item in head.assessments)
                assistance = "hinted" if saw_hint or saw_feedback else command.learner_assistance or "unknown"
                attempt = TutorAttempt.create(exercise=exercise.pin(), learner_id=project.owner_actor_id,
                                              request_id=command.request_id, answer=command.answer,
                                              assistance=assistance, learner_assistance=command.learner_assistance, submitted_at=now)
                attempts = (*head.attempts, attempt)
            verdict = ChoiceVerdict.model_validate(grade(payload, attempt.answer))
            if previous and verdict.result == previous.result and corrected.key == (previous.corrected_rubric or exercise.rubric).key:
                raise ValueError("TUTOR_REVIEW_NO_CHANGE")
            facts = tuple(Evidence.create(
                **tenant, source_ref=entry.source_identity_ref, source_hash=entry.source_hash,
                selector=entry.locator.selector, selector_hash=entry.selector_hash, evidence_role="source",
                provenance=(entry.evidence,), recorded_at=now,
            ) for entry in exercise.rubric.sources)
            graph = self.projects.assessment_graph(request, project=project)
            decision = DecisionRecord.create(
                **tenant, purpose="EVALUATION", subject=attempt.pin(), context=graph.pin(), ontology=graph.ontology,
                result_code=verdict.result, epistemic_status="UNKNOWN" if verdict.result == "ungraded" else "KNOWN",
                evidence=tuple(fact.pin() for fact in facts), actor_id=project.owner_actor_id,
                reasoner_identity=f"{release['id']}@{release['package_ref']}",
                reasoning=ReasoningTrace(strategy="frozen-choice-review" if review else "frozen-choice", reasoning_version=release["content_hash"],
                                         invocations=(), diagnostics=("ambiguous_submission",) if verdict.result == "ungraded" else ()),
                recorded_at=now,
            )
            assessment = TutorAssessment.create(
                attempt=attempt.pin(), exercise=exercise.pin(), rubric=(corrected or exercise.rubric).pin(), decision=decision.pin(),
                supersedes=previous.pin() if previous else None, corrected_rubric=corrected,
                result=verdict.result, feedback=verdict.feedback, sources=exercise.rubric.sources,
            )
            fields = head.model_dump(exclude={"artifact_hash", "artifact_ref", "revision", "predecessor",
                                              "attempts", "assessments", "recorded_at"})
            successor = TutorPlanRevision.create(**fields, revision=head.revision + 1, predecessor=head.pin(),
                                                attempts=attempts, assessments=(*head.assessments, assessment),
                                                recorded_at=now)
            prior = self.plans.publish(successor, request_id=command.request_id, request_hash=request_hash,
                                       verify_current=verify, decisions=(decision,), evidence=facts)
        committed = self.plans.revision(prior, **scope)
        assessment = committed.assessments[-1]
        attempt = next(item for item in committed.attempts if item.pin() == assessment.attempt)
        return {"revision": committed.revision, "attempt_ref": attempt.value_ref, "assessment_ref": assessment.value_ref,
                "result": assessment.result, "feedback": assessment.feedback,
                "sources": [item.model_dump(mode="json") for item in assessment.sources]}

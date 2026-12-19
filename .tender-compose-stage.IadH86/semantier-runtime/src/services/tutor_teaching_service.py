"""Bind a teaching candidate to the passages available for one learner turn."""

from pydantic import Field

from contracts.semantic_kernel import _Contract
from contracts.tutor_learning import TutorEvidenceContext


class TeachingCandidate(_Contract):
    explanation: str = Field(min_length=1, max_length=16000)
    evidence: tuple[str, ...] = Field(max_length=64)


def prepare_teaching_turn(request, *, project, objective, invocation_ref, sources, teach, language, question):
    passages = {}
    entries = []
    for source in objective.sources:
        sources.require_current_entry(request, source)
        quote = source.locator.selector.exact_quote if source.locator else None
        if quote:
            entries.append(source)
            passages[f"E{len(entries)}"] = quote
    if not entries:
        raise ValueError("TUTOR_TEXT_PASSAGE_REQUIRED")
    context = TutorEvidenceContext.create(organization_id=project.organization_id, workspace_id=project.workspace_id,
                                          invocation_ref=invocation_ref, entries=tuple(entries))
    messages = teach(language=language, objective=objective.title, question=question, passages=passages)
    return context, messages


def resolve_teaching_candidate(request, *, context, context_pin, output, sources):
    candidate = TeachingCandidate.model_validate_json(output)
    if context.pin() != context_pin:
        raise ValueError("TUTOR_EVIDENCE_CONTEXT_MISMATCH")
    if not candidate.evidence:
        return {"status": "insufficient_evidence", "sources": []}
    cited = context.resolve(context_pin=context_pin, aliases=candidate.evidence)
    for source in cited:
        sources.require_current_entry(request, source)
    return {"status": "source_linked", "explanation": candidate.explanation,
            "sources": [entry.model_dump(mode="json") for entry in cited]}


class TutorTeach(_Contract):
    request_id: str = Field(min_length=1, max_length=128)
    session_id: str = Field(min_length=1, max_length=256)
    plan_ref: str = Field(min_length=1, max_length=256)
    expected_revision: int = Field(ge=1)
    objective_ref: str = Field(min_length=1)
    exercise_ref: str | None = None
    question: str | None = Field(default=None, max_length=4000)


def teach_objective(request, *, projects, plans, sources, project_ref, command, teach, release, infer):
    from datetime import datetime, timezone
    from contracts.tutor_learning import TutorLesson, TutorPlanRevision
    from eos.artifact_hashing import content_hash

    project = projects.get(request, project_ref=project_ref)
    scope = dict(organization_id=project.organization_id, workspace_id=project.workspace_id,
                 learner_id=project.owner_actor_id, project_ref=project_ref, plan_ref=command.plan_ref)
    digest = "sha256:" + content_hash(["teach", command.model_dump(mode="json"), release])
    prior = plans.result(**scope, request_id=command.request_id, request_hash=digest)
    head = plans.revision(prior, **scope) if prior else plans.current(**scope)
    objective = next((o for o in head.objectives if o.value_ref == command.objective_ref), None) if head else None
    if objective is None:
        raise ValueError("TUTOR_OBJECTIVE_UNAVAILABLE")

    def verify():
        if projects.get(request, project_ref=project_ref) != project:
            raise PermissionError("TUTOR_PROJECT_CHANGED")
        for entry in objective.sources:
            sources.require_current_entry(request, entry)

    verify()
    if prior is None:
        if head.revision != command.expected_revision:
            raise ValueError("TUTOR_PLAN_REVISION_CONFLICT")
        exercise = next((e for e in head.exercises if e.value_ref == command.exercise_ref), None)
        if command.exercise_ref and (exercise is None or exercise.objective != objective.pin()):
            raise ValueError("TUTOR_HINT_EXERCISE_MISMATCH")
        effect_key = "tutor-" + content_hash([scope, command.request_id])
        context, messages = prepare_teaching_turn(request, project=project, objective=objective,
            invocation_ref=effect_key, sources=sources, teach=teach, language=head.language,
            question={"request": command.question, "mode": "hint", "exercise": exercise.learner_view()}
            if exercise else command.question)
        completion = infer(command.session_id, messages, effect_key)
        result = resolve_teaching_candidate(request, context=context, context_pin=context.pin(),
            output=completion["choices"][0]["message"]["content"], sources=sources)
        lesson = TutorLesson.create(objective=objective.pin(), exercise=exercise.pin() if exercise else None,
            context=context, sources=result["sources"], explanation=result.get("explanation"),
            completion_id=completion["id"], session_id=command.session_id, request_id=command.request_id,
            prompt_hash="sha256:" + content_hash(messages), package_ref=release["package_ref"])
        fields = head.model_dump(exclude={"artifact_hash", "artifact_ref", "revision", "predecessor", "lessons", "recorded_at"})
        successor = TutorPlanRevision.create(**fields, revision=head.revision + 1, predecessor=head.pin(),
            lessons=(*head.lessons, lesson), recorded_at=datetime.now(timezone.utc))
        prior = plans.publish(successor, request_id=command.request_id, request_hash=digest, verify_current=verify)
        head = plans.revision(prior, **scope)
    return {"revision": head.revision, "lesson": head.lessons[-1].model_dump(mode="json")}

"""Learner-safe progress read through the current project and source owners."""


class TutorProgressService:
    def __init__(self, *, projects, plans, sources):
        self.projects = projects
        self.plans = plans
        self.sources = sources

    def read(self, request, *, project_ref, plan_ref):
        project = self.projects.active_for_tutor_progress(request, project_ref=project_ref)
        revision = self.plans.current(
            organization_id=project.organization_id, workspace_id=project.workspace_id,
            learner_id=project.owner_actor_id, project_ref=project.project_ref, plan_ref=plan_ref,
        )
        if revision is None:
            raise ValueError("TUTOR_PLAN_UNAVAILABLE")
        exercises = {item.value_ref: item for item in revision.exercises}
        # A corrected assessment supersedes the previous judgment of that attempt.
        latest = {item.attempt.artifact_ref: item for item in revision.assessments}
        objectives = []
        active = {item.value_ref for item in revision.objectives}
        for objective in (*revision.objectives, *revision.archived_objectives):
            row = {"objective_ref": objective.value_ref, "assessments": [], "lessons": [], "exercises": [],
                   "archived": objective.value_ref not in active}
            try:
                for source in objective.sources:
                    self.sources.require_current_entry(request, source)
            except (ValueError, FileNotFoundError, PermissionError):
                objectives.append({**row, "status": "evidence_unavailable"})
                continue
            row.update(title=objective.title, knowledge_type=objective.knowledge_type, status="current")
            row["lessons"] = [{"lesson": lesson.pin().model_dump(mode="json"),
                               "explanation": lesson.explanation,
                               "exercise_ref": lesson.exercise.artifact_ref if lesson.exercise else None,
                               "sources": [entry.model_dump(mode="json") for entry in lesson.sources]}
                              for lesson in revision.lessons if lesson.objective == objective.pin()]
            row["exercises"] = [item.learner_view() for item in revision.exercises if item.objective == objective.pin()]
            for attempt in revision.attempts:
                assessment = latest.get(attempt.value_ref)
                if assessment is None or exercises[attempt.exercise.artifact_ref].objective != objective.pin():
                    continue
                row["assessments"].append({
                    "assessment": assessment.pin().model_dump(mode="json"),
                    "attempt_ref": attempt.value_ref, "exercise_ref": attempt.exercise.artifact_ref,
                    "result": assessment.result, "assistance": attempt.assistance,
                    "learner_assistance": attempt.learner_assistance,
                    "submitted_at": attempt.submitted_at.isoformat(), "feedback": assessment.feedback,
                    "sources": [entry.model_dump(mode="json") for entry in assessment.sources],
                })
            objectives.append(row)
        return {"project_ref": project_ref, "plan_ref": plan_ref, "revision": revision.revision, "revision_pin": revision.pin().model_dump(mode="json"),
                "objectives": objectives}

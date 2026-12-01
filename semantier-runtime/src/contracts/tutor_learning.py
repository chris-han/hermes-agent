"""Versioned Tutor dependencies embedded in governed learning records."""
from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from contracts.evidence_location import EvidenceRef, SourceIdentity
from contracts.ontology_building import ArtifactPinV1
from contracts.semantic_kernel import _Contract, _ContentAddressed, _EmbeddedAddressed
from semantier.knowledge_feature_packs.evidence_selector_builder import (
    evidence_ref_pin,
    verify_version_evidence,
)


class TutorSourceEntry(_Contract):
    """Compact persistent dependency on an authorized, located source entry."""

    evidence: ArtifactPinV1
    source_identity_ref: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    source_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    selector_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_block_id: str = Field(min_length=1)
    locator: EvidenceRef | None = Field(default=None, exclude_if=lambda value: value is None)

    @classmethod
    def from_resolved(cls, ref: EvidenceRef, identity: SourceIdentity, document):
        """Inputs come from the scoped source owner after its access check."""
        if (ref.organization_id, ref.workspace_id, ref.source_identity_ref) != (
            identity.organization_id, identity.workspace_id, identity.source_identity_ref,
        ):
            raise ValueError("TUTOR_SOURCE_IDENTITY_MISMATCH")
        if ref.provenance.get("source_hash") != identity.source_hash:
            raise ValueError("TUTOR_SOURCE_HASH_MISMATCH")
        if ref.provenance.get("source_version", identity.source_version) != identity.source_version:
            raise ValueError("TUTOR_SOURCE_VERSION_MISMATCH")
        verify_version_evidence(ref, document, identity)
        return cls(
            evidence=evidence_ref_pin(ref), source_identity_ref=identity.source_identity_ref,
            source_version=identity.source_version, source_hash=identity.source_hash,
            selector_hash=ref.selector_hash, source_block_id=ref.provenance["source_block_id"], locator=ref,
        )

    @model_validator(mode="after")
    def require_entry(self):
        if self.evidence.artifact_kind != "evidence_ref":
            raise ValueError("TUTOR_EVIDENCE_ENTRY_REQUIRED")
        if self.locator is not None:
            ref = self.locator
            if (evidence_ref_pin(ref), ref.source_identity_ref, ref.selector_hash,
                ref.provenance.get("source_hash"), ref.provenance.get("source_block_id"),
                ref.provenance.get("source_version", self.source_version)) != (
                self.evidence, self.source_identity_ref, self.selector_hash,
                self.source_hash, self.source_block_id, self.source_version,
            ):
                raise ValueError("TUTOR_SOURCE_LOCATOR_MISMATCH")
        return self


class TutorEvidenceContext(_EmbeddedAddressed):
    """The ordered entries fix the meaning of short aliases for one invocation."""

    VALUE_KIND = "tutor_evidence_context"
    schema_version: Literal["semantier.tutor_evidence_context.v1"] = "semantier.tutor_evidence_context.v1"
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    invocation_ref: str = Field(min_length=1)
    entries: tuple[TutorSourceEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_entries(self):
        refs = [entry.evidence.artifact_ref for entry in self.entries]
        if len(set(refs)) != len(refs):
            raise ValueError("TUTOR_DUPLICATE_EVIDENCE_ENTRY")
        return self

    def resolve(self, *, context_pin: ArtifactPinV1, aliases: tuple[str, ...]):
        if context_pin != self.pin():
            raise ValueError("TUTOR_EVIDENCE_CONTEXT_MISMATCH")
        if not aliases or len(set(aliases)) != len(aliases):
            raise ValueError("TUTOR_DISTINCT_EVIDENCE_REQUIRED")
        allowed = {f"E{index}": entry for index, entry in enumerate(self.entries, 1)}
        try:
            return tuple(allowed[alias] for alias in aliases)
        except KeyError as exc:
            raise ValueError("TUTOR_EVIDENCE_ALIAS_UNKNOWN") from exc


class TutorObjective(_EmbeddedAddressed):
    VALUE_KIND = "tutor_objective"
    knowledge_type: Literal["concept", "memory", "procedure", "design"] = Field(
        default="concept", exclude_if=lambda value: value == "concept",
    )
    title: str = Field(min_length=1)
    sources: tuple[TutorSourceEntry, ...] = Field(min_length=1)


class TutorRubric(_EmbeddedAddressed):
    VALUE_KIND = "tutor_rubric"
    key: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    sources: tuple[TutorSourceEntry, ...] = Field(min_length=1)


class TutorExercise(_EmbeddedAddressed):
    VALUE_KIND = "tutor_exercise"
    request_id: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    objective: ArtifactPinV1
    question: str = Field(min_length=1)
    choices: tuple[tuple[str, str], ...] = Field(min_length=2)
    rubric: TutorRubric

    @model_validator(mode="after")
    def validate_key(self):
        labels = [label for label, _ in self.choices]
        if len(set(labels)) != len(labels) or self.rubric.key not in labels:
            raise ValueError("TUTOR_EXERCISE_KEY_INVALID")
        return self

    def learner_view(self):
        return {"exercise_ref": self.value_ref, "question": self.question, "choices": self.choices}


class TutorAttempt(_EmbeddedAddressed):
    VALUE_KIND = "tutor_attempt"
    exercise: ArtifactPinV1
    learner_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    assistance: Literal["independent", "hinted", "unknown"]
    learner_assistance: Literal["independent", "hinted"] | None = Field(default=None, exclude_if=lambda value: value is None)
    submitted_at: datetime


class TutorAssessment(_EmbeddedAddressed):
    VALUE_KIND = "tutor_assessment"
    attempt: ArtifactPinV1
    exercise: ArtifactPinV1
    rubric: ArtifactPinV1
    decision: ArtifactPinV1
    supersedes: ArtifactPinV1 | None = Field(default=None, exclude_if=lambda value: value is None)
    corrected_rubric: TutorRubric | None = Field(default=None, exclude_if=lambda value: value is None)
    result: Literal["correct", "incorrect", "ungraded"]
    feedback: str = Field(min_length=1)
    sources: tuple[TutorSourceEntry, ...] = Field(min_length=1)


class TutorLesson(_EmbeddedAddressed):
    VALUE_KIND = "tutor_lesson"
    objective: ArtifactPinV1
    exercise: ArtifactPinV1 | None = None
    context: TutorEvidenceContext
    sources: tuple[TutorSourceEntry, ...]
    explanation: str | None
    completion_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    prompt_hash: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    package_ref: str = Field(pattern=r"^[a-f0-9]{40}$")


class TutorPlanRevision(_ContentAddressed):
    """One immutable revision of an editable project learning path."""

    ARTIFACT_KIND = "tutor_plan_revision"
    schema_version: Literal["semantier.tutor_plan_revision.v1"] = "semantier.tutor_plan_revision.v1"
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    learner_id: str = Field(min_length=1)
    project_ref: str = Field(min_length=1)
    plan_ref: str = Field(min_length=1)
    revision: int = Field(ge=1)
    predecessor: ArtifactPinV1 | None
    goal: str = Field(min_length=1)
    language: str = Field(min_length=1)
    objectives: tuple[TutorObjective, ...] = Field(min_length=1)
    archived_objectives: tuple[TutorObjective, ...] = Field(default=(), exclude_if=lambda items: not items)
    exercises: tuple[TutorExercise, ...] = Field(default=(), exclude_if=lambda items: not items)
    attempts: tuple[TutorAttempt, ...] = Field(default=(), exclude_if=lambda items: not items)
    lessons: tuple[TutorLesson, ...] = Field(default=(), exclude_if=lambda items: not items)
    assessments: tuple[TutorAssessment, ...] = Field(default=(), exclude_if=lambda items: not items)
    recorded_at: datetime

    @model_validator(mode="after")
    def validate_path(self):
        if (self.predecessor is None) != (self.revision == 1):
            raise ValueError("TUTOR_PLAN_PARENT_REQUIRED")
        if self.predecessor and self.predecessor.artifact_kind != self.ARTIFACT_KIND:
            raise ValueError("TUTOR_PLAN_PARENT_KIND")
        all_objectives = (*self.objectives, *self.archived_objectives)
        if len({item.value_ref for item in all_objectives}) != len(all_objectives):
            raise ValueError("TUTOR_DUPLICATE_OBJECTIVE")
        objectives = {obj.value_ref: obj for obj in all_objectives}
        exercises = {item.value_ref: item for item in self.exercises}
        attempts = {item.value_ref: item for item in self.attempts}
        if len(exercises) != len(self.exercises) or len(attempts) != len(self.attempts):
            raise ValueError("TUTOR_DUPLICATE_ENTRY")
        if len({item.request_id for item in self.attempts}) != len(self.attempts):
            raise ValueError("TUTOR_DUPLICATE_ATTEMPT_REQUEST")
        for lesson in self.lessons:
            objective = objectives.get(lesson.objective.artifact_ref)
            if (objective is None or objective.pin() != lesson.objective
                    or (lesson.context.organization_id, lesson.context.workspace_id) != (self.organization_id, self.workspace_id)
                    or any(entry not in objective.sources for entry in lesson.context.entries)
                    or any(entry not in lesson.context.entries for entry in lesson.sources)
                    or bool(lesson.sources) != bool(lesson.explanation)):
                raise ValueError("TUTOR_LESSON_EVIDENCE_MISMATCH")
            if lesson.exercise is not None:
                exercise = exercises.get(lesson.exercise.artifact_ref)
                if exercise is None or exercise.pin() != lesson.exercise or exercise.objective != lesson.objective:
                    raise ValueError("TUTOR_HINT_EXERCISE_MISMATCH")
        for exercise in self.exercises:
            obj = objectives.get(exercise.objective.artifact_ref)
            if obj is None or obj.pin() != exercise.objective:
                raise ValueError("TUTOR_EXERCISE_OBJECTIVE_MISMATCH")
            if any(entry not in obj.sources for entry in exercise.rubric.sources):
                raise ValueError("TUTOR_RUBRIC_EVIDENCE_MISMATCH")
        for attempt in self.attempts:
            exercise = exercises.get(attempt.exercise.artifact_ref)
            if exercise is None or exercise.pin() != attempt.exercise or attempt.learner_id != self.learner_id:
                raise ValueError("TUTOR_ATTEMPT_BINDING_MISMATCH")
        latest_assessment = {}
        for assessment in self.assessments:
            attempt = attempts.get(assessment.attempt.artifact_ref)
            if attempt is None or attempt.pin() != assessment.attempt or attempt.exercise != assessment.exercise:
                raise ValueError("TUTOR_ASSESSMENT_ATTEMPT_MISMATCH")
            rubric = exercises[assessment.exercise.artifact_ref].rubric
            previous = latest_assessment.get(attempt.value_ref)
            if assessment.supersedes != (previous.pin() if previous else None):
                raise ValueError("TUTOR_ASSESSMENT_PREDECESSOR_MISMATCH")
            if assessment.corrected_rubric is not None:
                corrected = assessment.corrected_rubric
                labels = dict(exercises[assessment.exercise.artifact_ref].choices)
                if previous is None or corrected.sources != rubric.sources or corrected.key not in labels:
                    raise ValueError("TUTOR_CORRECTED_RUBRIC_MISMATCH")
                rubric = corrected
            latest_assessment[attempt.value_ref] = assessment
            if assessment.rubric != rubric.pin() or any(entry not in rubric.sources for entry in assessment.sources):
                raise ValueError("TUTOR_ASSESSMENT_RUBRIC_MISMATCH")
            if assessment.decision.artifact_kind != "decision_record":
                raise ValueError("TUTOR_ASSESSMENT_DECISION_REQUIRED")
        return self

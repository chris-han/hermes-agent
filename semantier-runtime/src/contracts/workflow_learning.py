"""Owner-neutral request contract for bounded workflow learning."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from contracts.workflow_execution import WorkflowNativeTrial


class WorkflowLearningCandidateRequest(BaseModel):
    workflow_id: str = Field(min_length=1)
    owner_ref: str = Field(min_length=1)
    source_workflow_ref: str = Field(min_length=1)
    source_workflow_version: str = Field(min_length=1)
    source_workflow_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    successor_workflow_ref: str = Field(min_length=1)
    successor_workflow_version: str = Field(min_length=1)
    successor_workflow_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    feedback_ref: str = Field(min_length=1)
    feedback_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    simulation_ref: str = ""
    simulation_hash: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    comparison_ref: str = ""
    comparison_hash: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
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

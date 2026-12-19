"""Non-authoritative source-bound model preview, never a governed finding."""
from typing import Any, Literal
from pydantic import Field, StrictInt, model_validator
from contracts.ontology_building import ArtifactPinV1
from contracts.ontology_admission import RuntimeExecutionEpochV1
from contracts.ontology_paired_evaluation import ObservedFactsV1
from contracts.ontology_validation import RuntimeRuleEvaluationSetV1
from contracts.tender_review import _Artifact, _Contract, SourceOccurrenceSubjectV1, TenderSupportingCitationV1


class AdditionalDevModelV1(_Contract):
    model_pin: ArtifactPinV1
    binding_hash: str = Field(pattern=r'^sha256:[0-9a-f]{64}$')
    observations: dict[str, Any]


class WeightedScenarioSelectionV1(_Contract):
    rule_id: str = Field(min_length=1)
    price_fact_ref: str = Field(min_length=1)
    second_fact_ref: str = Field(min_length=1)

    @model_validator(mode="after")
    def distinct_axes(self):
        if self.price_fact_ref == self.second_fact_ref:
            raise ValueError("weighted scenario axes must be distinct")
        return self


class DecisionIntentEntryV1(_Contract):
    role: Literal["OBJECTIVE", "PREFERENCE", "ASSUMPTION", "POTENTIAL_CONSTRAINT"]
    interpretation: str = Field(min_length=1, max_length=1000)
    citation: TenderSupportingCitationV1

    @model_validator(mode="after")
    def design_source_required(self):
        if self.citation.preparation_purpose != "DESIGN_SOURCE" or not self.interpretation.strip():
            raise ValueError("DECISION_INTENT_REQUIRES_PREPARED_DESIGN_SOURCE_AND_INTERPRETATION")
        return self


class TenderComparisonObjectiveV1(_Contract):
    evidence_ref: str = Field(min_length=1, max_length=500)
    unit: str = Field(min_length=1, max_length=80)
    assessment_basis: str = Field(min_length=1, max_length=1000)
    direction: Literal["MAXIMIZE", "MINIMIZE"]

    @model_validator(mode="after")
    def named_assessment_basis(self):
        if not self.unit.strip() or not self.assessment_basis.strip():
            raise ValueError("TENDER_OBJECTIVE_ASSESSMENT_BASIS_REQUIRED")
        return self


class TenderComparisonAlternativeV1(_Contract):
    scenario: ArtifactPinV1
    # Operator assessments of this counterfactual. None records missing evidence.
    values: dict[str, StrictInt | None] = Field(max_length=6)


class TenderComparisonPriorityV1(_Contract):
    preference_evidence_ref: str = Field(min_length=1, max_length=500)
    objective_evidence_ref: str = Field(min_length=1, max_length=500)


class TenderScenarioComparisonV1(_Contract):
    objectives: tuple[TenderComparisonObjectiveV1, ...] = Field(min_length=2, max_length=6)
    alternatives: tuple[TenderComparisonAlternativeV1, ...] = Field(min_length=2, max_length=24)
    priority: TenderComparisonPriorityV1 | None = None

    @model_validator(mode="after")
    def exact_distinct_inputs(self):
        axes = {objective.evidence_ref for objective in self.objectives}
        pins = [alternative.scenario for alternative in self.alternatives]
        if len(axes) != len(self.objectives):
            raise ValueError("TENDER_COMPARISON_DISTINCT_OBJECTIVES_REQUIRED")
        if (len({pin.artifact_ref for pin in pins}) != len(pins)
                or any(pin.artifact_kind != "tender_dev_preview" for pin in pins)):
            raise ValueError("TENDER_COMPARISON_DISTINCT_SCENARIOS_REQUIRED")
        if any(not alternative.values.keys() <= axes for alternative in self.alternatives):
            raise ValueError("TENDER_COMPARISON_UNKNOWN_OBJECTIVE")
        if self.priority is not None and self.priority.objective_evidence_ref not in axes:
            raise ValueError("TENDER_COMPARISON_UNKNOWN_PRIORITY")
        return self


class SaveTenderScenarioComparisonV1(_Contract):
    comparison: TenderScenarioComparisonV1
    expected_comparison_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    selected: ArtifactPinV1
    rationale: str = Field(min_length=1, max_length=2000)
    request_id: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def explicit_choice(self):
        if not self.rationale.strip() or self.selected not in [row.scenario for row in self.comparison.alternatives]:
            raise ValueError("TENDER_COMPARISON_EXPLICIT_CHOICE_REQUIRED")
        return self


class SavedTenderScenarioComparisonV1(_Artifact):
    schema_version: Literal["tender_scenario_comparison.v1"] = "tender_scenario_comparison.v1"
    comparison_ref: str
    comparison_hash: str
    choice: SaveTenderScenarioComparisonV1
    result: dict
    REF_FIELD = "comparison_ref"
    HASH_FIELD = "comparison_hash"
    KIND = "tender_scenario_comparison"


class TenderDevPreviewCommandV1(_Contract):
    weighted_scenario: WeightedScenarioSelectionV1 | None = None
    decision_intent: tuple[DecisionIntentEntryV1, ...] = Field(default=(), max_length=12)
    additional_models: tuple[AdditionalDevModelV1, ...] = Field(default=(), max_length=1)
    cursor_ref: str
    expected_material_context_revision: int
    target_artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    model_pin: ArtifactPinV1
    binding_hash: str = Field(pattern=r'^sha256:[0-9a-f]{64}$')
    observations: dict[str, Any]
    subject: SourceOccurrenceSubjectV1
    supporting_subject: SourceOccurrenceSubjectV1 | None = None
    observation_kind: Literal['MANUAL_SOURCE_OBSERVATIONS', 'COUNTERFACTUAL']
    observation_note: str = Field(min_length=1, max_length=4000)
    request_id: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def weighted_scenario_uses_one_counterfactual_plan(self):
        if self.weighted_scenario is not None and (
            self.observation_kind != "COUNTERFACTUAL" or self.additional_models
        ):
            raise ValueError("weighted scenario requires a single counterfactual plan")
        if self.decision_intent and self.weighted_scenario is None:
            raise ValueError("DECISION_INTENT_REQUIRES_WEIGHTED_COUNTERFACTUAL")
        return self


class WeightedScenarioSnapshotV1(_Contract):
    selection: WeightedScenarioSelectionV1
    evaluation_policy: Literal["source_rule_effect_disposition.v2"]
    outcome: str
    reason_code: str
    applicability: Literal["TRUE", "FALSE", "UNKNOWN", "STRUCTURAL_UNKNOWN", "NOT_APPLICABLE", "CONFLICT"]
    residual_bp: int
    vertices: tuple[tuple[int, int], ...] | None
    accepted: bool | None


class TenderDevPreviewV1(_Artifact):
    schema_version: Literal['tender_dev_preview.v1'] = 'tender_dev_preview.v1'
    preview_ref: str
    preview_hash: str
    authority: Literal['DEVELOPMENT / NOT LEGALLY CERTIFIED'] = 'DEVELOPMENT / NOT LEGALLY CERTIFIED'
    model_binding: dict
    decision_intent: tuple[DecisionIntentEntryV1, ...] | None = Field(default=None, min_length=1, max_length=12, exclude_if=lambda v: v is None)
    weighted_scenario: WeightedScenarioSnapshotV1 | None = Field(default=None, exclude_if=lambda v: v is None)
    missing_basis: dict | None = Field(default=None, exclude_if=lambda v: v is None)
    combined_context: dict | None = Field(default=None, exclude_if=lambda v: v is None)
    subject: SourceOccurrenceSubjectV1
    observation_kind: Literal['MANUAL_SOURCE_OBSERVATIONS', 'COUNTERFACTUAL']
    observation_note: str
    document_evidence: dict
    execution_epoch: RuntimeExecutionEpochV1
    observed_facts: ObservedFactsV1
    evaluation: RuntimeRuleEvaluationSetV1
    REF_FIELD = 'preview_ref'
    HASH_FIELD = 'preview_hash'
    KIND = 'tender_dev_preview'

    @property
    def target_evidence_refs(self) -> tuple[str, ...]:
        supporting = self.document_evidence.get('supporting_occurrence')
        if supporting is None:
            return (self.subject.evidence_ref,)
        if not isinstance(supporting, dict):
            raise ValueError('DEV_PREVIEW_BINDING_MISMATCH')
        subject = SourceOccurrenceSubjectV1.model_validate(supporting.get('subject'))
        if subject.evidence_ref == self.subject.evidence_ref:
            raise ValueError('DEV_PREVIEW_BINDING_MISMATCH')
        return (self.subject.evidence_ref, subject.evidence_ref)

    @model_validator(mode='after')
    def preview_is_bound_and_non_authoritative(self):
        if self.decision_intent and (self.weighted_scenario is None or self.observation_kind != "COUNTERFACTUAL"):
            raise ValueError("DECISION_INTENT_REQUIRES_WEIGHTED_COUNTERFACTUAL")
        binding = self.model_binding
        pin = binding.get('model_pin', {})
        if (binding.get('authority') != self.authority or
            (binding.get('organization_id'), binding.get('workspace_id')) != (self.organization_id, self.workspace_id) or
            binding.get('semantic_profile') != 'semantier_deterministic_v2' or
            not str(pin.get('artifact_ref', '')).startswith('compiled-rule-plan:dev-source-local:') or
            (pin.get('artifact_ref'), pin.get('artifact_hash')) != (self.evaluation.plan.artifact_ref, self.evaluation.plan.artifact_hash) or
            (self.evaluation.organization_id, self.evaluation.workspace_id) != (self.organization_id, self.workspace_id) or
            (self.execution_epoch.organization_id, self.execution_epoch.workspace_id) != (self.organization_id, self.workspace_id) or
            self.execution_epoch.pin() != self.evaluation.execution_epoch or
            (self.execution_epoch.plan_ref, self.execution_epoch.plan_version_hash) !=
                (self.evaluation.plan.artifact_ref, self.evaluation.plan.artifact_hash) or
            self.observed_facts.facts_ref != self.evaluation.observed_facts.artifact_ref or
            self.observed_facts.facts_hash != self.evaluation.observed_facts.artifact_hash or
            (self.observed_facts.organization_id, self.observed_facts.workspace_id) != (self.organization_id, self.workspace_id) or
            not set(self.evaluation.target_evidence_refs).issubset(self.observed_facts.evidence_refs) or
            self.evaluation.target_evidence_refs != self.target_evidence_refs or
            self.document_evidence.get('subject') != self.subject.model_dump(mode='json') or
            not self.execution_epoch.business_event_ref.startswith('tender-dev-preview:')):
            raise ValueError('DEV_PREVIEW_BINDING_MISMATCH')
        if self.weighted_scenario is not None:
            from services.governed_what_if_projection import project_weighted_allocation

            snapshot = self.weighted_scenario
            selection = snapshot.selection
            rules = [rule for rule in binding.get("rules", ()) if rule.get("rule_id") == selection.rule_id]
            if self.observation_kind != "COUNTERFACTUAL" or self.combined_context is not None or len(rules) != 1:
                raise ValueError("WEIGHTED_SCENARIO_BINDING_MISMATCH")
            rule = rules[0]
            effects = rule.get("disposition_effects") or ()
            if (rule.get("source_modality") != "obligation" or len(effects) != 1
                or effects[0].get("operator") != "GE" or effects[0].get("fact_ref") != selection.price_fact_ref):
                raise ValueError("WEIGHTED_SCENARIO_BINDING_MISMATCH")
            point = project_weighted_allocation(
                minimum_bp=effects[0].get("expected_value"),
                price_bp=self.observed_facts.facts.get(selection.price_fact_ref),
                second_bp=self.observed_facts.facts.get(selection.second_fact_ref),
                applicability=snapshot.applicability,
            )
            if (point.vertices, point.accepted, point.residual_bp) != (snapshot.vertices, snapshot.accepted, snapshot.residual_bp):
                raise ValueError("WEIGHTED_SCENARIO_PROJECTION_MISMATCH")
        if self.combined_context is not None:
            from eos.artifact_hashing import content_hash
            combined = self.combined_context
            frozen = combined['binding']
            if (combined['context_hash'] != 'sha256:'+content_hash(frozen)
                or combined['context_ref'] != 'tender-dual-source-context:'+content_hash(frozen)
                or frozen['members'][0]['binding'] != binding
                or frozen['members'][0]['evaluation'] != self.evaluation.model_dump(mode='json')
                or frozen['members'][0]['observed_facts'] != self.observed_facts.model_dump(mode='json')
                or frozen['target_artifact_pin'] != self.target_artifact_pin.model_dump(mode='json')
                or frozen['preparation_pin'] != self.preparation_pin.model_dump(mode='json')
                or frozen['subject'] != self.subject.model_dump(mode='json')
                or frozen['actor_ref'] != self.recorded_by
                or frozen['session_ref'] != self.session_ref):
                raise ValueError('DUAL_SOURCE_CONTEXT_BINDING_MISMATCH')
        if self.missing_basis is not None:
            from services.tender_missing_basis import project_missing_basis
            if self.missing_basis != project_missing_basis(self):
                raise ValueError('MISSING_BASIS_PROJECTION_MISMATCH')
        return self

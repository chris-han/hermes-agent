"""Execution inputs shared by local and hosted Tender advisory evaluation."""
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

from contracts.ontology_admission import RuntimeExecutionEpochV1
from contracts.ontology_paired_evaluation import ObservedFactsV1
from contracts.ontology_validation import CompiledRulePlanV1, RuntimeRuleEvaluationSetV1


TENDER_ADVISORY_EVENT_PREFIX = "tender-advisory:"


def tender_advisory_epoch(
    *,
    plan: CompiledRulePlanV1,
    release_ref: str,
    canonical_source_ir_hash: str,
    evaluated_at: datetime,
) -> RuntimeExecutionEpochV1:
    if evaluated_at.utcoffset() != timedelta(0):
        raise ValueError("TENDER_ADVISORY_EPOCH_UTC_REQUIRED")
    evaluator = Path(__file__).with_name("deterministic_rule_evaluator.py")
    return RuntimeExecutionEpochV1.create(
        organization_id=plan.organization_id,
        workspace_id=plan.workspace_id,
        business_event_ref=TENDER_ADVISORY_EVENT_PREFIX + release_ref,
        plan_ref=plan.plan_ref,
        plan_version_hash=plan.plan_hash,
        canonical_normative_ir_hash=canonical_source_ir_hash,
        effective_policy_ref=plan.plan_ref,
        effective_policy_hash=plan.plan_hash,
        runtime_program_hash="sha256:" + sha256(evaluator.read_bytes()).hexdigest(),
        intake_at=evaluated_at,
        business_effective_at=evaluated_at,
    )


def verify_tender_advisory_epoch(
    epoch: RuntimeExecutionEpochV1,
    *,
    plan: CompiledRulePlanV1,
    release_ref: str,
    canonical_source_ir_hash: str,
) -> None:
    expected = tender_advisory_epoch(
        plan=plan, release_ref=release_ref, canonical_source_ir_hash=canonical_source_ir_hash,
        evaluated_at=epoch.business_effective_at,
    )
    if epoch != expected:
        raise ValueError("TENDER_ADVISORY_EPOCH_MISMATCH")


def evaluate_tender_advisory(
    *, plan: CompiledRulePlanV1, epoch: RuntimeExecutionEpochV1, release_ref: str,
    canonical_source_ir_hash: str, observed: ObservedFactsV1, target_evidence_ref: str,
) -> RuntimeRuleEvaluationSetV1:
    """Apply the same pinned program, evidence and effective time on every host."""
    from services.deterministic_rule_evaluator import DeterministicRuleEvaluator

    verify_tender_advisory_epoch(
        epoch, plan=plan, release_ref=release_ref, canonical_source_ir_hash=canonical_source_ir_hash,
    )
    return DeterministicRuleEvaluator().evaluate_rules(
        plan=plan, execution_epoch=epoch, observed_facts=observed,
        target_evidence_refs=(target_evidence_ref,), evaluated_at=epoch.business_effective_at,
    )

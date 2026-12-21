"""Exact numeric slices and mandatory-condition assessments for hypothetical scenarios."""

from dataclasses import dataclass
from typing import Literal, get_args

Applicability = Literal["TRUE", "FALSE", "UNKNOWN", "STRUCTURAL_UNKNOWN", "NOT_APPLICABLE", "CONFLICT"]
NORMALIZED_BASIS_POINTS = 10000


@dataclass(frozen=True)
class WeightedAllocationSlice:
    applicability: Applicability
    residual_bp: int
    vertices: tuple[tuple[int, int], ...] | None
    accepted: bool | None


def project_weighted_allocation(
    *,
    minimum_bp: int,
    price_bp: int,
    second_bp: int,
    applicability: Applicability,
) -> WeightedAllocationSlice:
    """Project onto the price and second-weight axes, deriving the third weight.

    The caller supplies the floor and independently resolved applicability from
    the governed rule. Acceptance here concerns this numeric slice only.
    """
    if any(type(value) is not int for value in (minimum_bp, price_bp, second_bp)):
        raise ValueError("weights and floor must be integer basis points")
    total = NORMALIZED_BASIS_POINTS
    if not 0 <= minimum_bp <= total:
        raise ValueError("floor lies outside the normalized range")
    if applicability not in get_args(Applicability):
        raise ValueError("invalid applicability state")

    residual = total - price_bp - second_bp
    if applicability != "TRUE":
        return WeightedAllocationSlice(applicability, residual, None, None)

    vertices = ((minimum_bp, 0), (total, 0), (minimum_bp, total - minimum_bp))
    return WeightedAllocationSlice(
        applicability=applicability,
        residual_bp=residual,
        vertices=vertices,
        accepted=price_bp >= minimum_bp and second_bp >= 0 and residual >= 0,
    )


def evaluate_weighted_allocation(
    *,
    candidate,
    plan,
    rule_id: str,
    observed_facts,
    price_fact_ref: str,
    second_fact_ref: str,
    context_pin,
    execution_epoch,
    target_evidence_refs: tuple[str, ...],
    evaluated_at,
):
    """Evaluate one price-floor obligation and project its normalized weight space."""
    from services.deterministic_rule_evaluator import DeterministicRuleEvaluator

    disposition = DeterministicRuleEvaluator().evaluate_scoped_disposition(
        candidate=candidate,
        plan=plan,
        rule_id=rule_id,
        observed_facts=observed_facts,
        context_pin=context_pin,
        execution_epoch=execution_epoch,
        target_evidence_refs=target_evidence_refs,
        evaluated_at=evaluated_at,
    )
    return project_evaluated_allocation(
        plan=plan, disposition=disposition, observed_facts=observed_facts,
        price_fact_ref=price_fact_ref, second_fact_ref=second_fact_ref,
    ), disposition


def project_evaluated_allocation(*, plan, disposition, observed_facts, price_fact_ref, second_fact_ref):
    rule_id = disposition["rule_id"]
    rule = next(rule for rule in plan.rules if rule.rule_id == rule_id)
    effects = rule.disposition_effects or ()
    if (
        rule.source_modality != "obligation"
        or len(effects) != 1
        or effects[0].operator != "GE"
        or effects[0].fact_ref != price_fact_ref
        or price_fact_ref == second_fact_ref
    ):
        raise ValueError("projection requires one compiled price-floor obligation")

    outcome = disposition["proposed_outcome"]
    selected = disposition["selected_evaluation"]
    if outcome in {"UNKNOWN", "CONFLICT", "NOT_APPLICABLE"}:
        applicability = outcome
    elif selected.outcome == "NO_MATCH":
        applicability = "NOT_APPLICABLE"
    else:
        applicability = "TRUE"
    facts = observed_facts.facts
    projection = project_weighted_allocation(
        minimum_bp=effects[0].expected_value,
        price_bp=facts.get(price_fact_ref),
        second_bp=facts.get(second_fact_ref),
        applicability=applicability,
    )
    return projection


AssessmentStatus = Literal["outside", "satisfied", "required", "unknown", "conflict"]


def passes_assessment(
    *, complete: bool, current: bool, internal: AssessmentStatus, obligations: tuple[AssessmentStatus, ...]
) -> bool:
    """ClosingAssessment.lean, passes. This tests a bounded model and grants no authority.

    The caller resolves coverage, currency, evidence and applicability first.
    At least one external condition must be explicitly considered.
    """
    return (
        complete is True
        and current is True
        and internal == "satisfied"
        and bool(obligations)
        and all(item in ("outside", "satisfied") for item in obligations)
    )

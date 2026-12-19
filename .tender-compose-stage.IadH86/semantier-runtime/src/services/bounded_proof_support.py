"""Read-only finite proof projection for explicitly fictional source contracts.

No admission authority or production EvidenceRef resolution. AND is the native
rule body; OR is explicitly authored by the pinned conclusion source. Evaluation
and withdrawal use the existing deterministic evaluator, never a second engine.
"""
from __future__ import annotations

from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from contracts.ontology_admission import RuntimeExecutionEpochV1
from contracts.ontology_paired_evaluation import ObservedFactsV1
from contracts.ontology_validation import CompiledRulePlanV1
from contracts.ontology_validation import RuntimeRuleEvaluationSetV1
from eos.artifact_hashing import content_hash
from services.deterministic_rule_evaluator import DeterministicRuleEvaluator


class _Frozen(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class _Selector(_Frozen):
    start: int = Field(strict=True, ge=0)
    end: int = Field(strict=True, gt=0)
    quote: str


class FixturePremiseSourceV1(_Frozen):
    premise_ref: str
    evidence_ref: str
    source_id: str
    version: str
    text: str
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    selector: _Selector


class _PremiseBinding(_Frozen):
    premise_ref: str
    predicate_id: str
    evidence_ref: str


class _RouteBinding(_Frozen):
    rule_ref: str
    premises: tuple[_PremiseBinding, ...] = Field(min_length=1)


class FictionalConclusionSourceV1(_Frozen):
    schema_version: Literal['fictional_conclusion_source.v1']
    classification: Literal['SHAREABLE_SYNTHETIC_NOT_LEGAL_GOLD']
    source_id: str
    version: str
    conclusion_ref: str
    meaning: str
    organization_id: str
    workspace_id: str
    plan_payload_hash: str = Field(pattern=r'^sha256:[0-9a-f]{64}$')
    sources: tuple[FixturePremiseSourceV1, ...] = Field(min_length=1)
    routes: tuple[_RouteBinding, ...] = Field(min_length=1)


class ProofPremiseV1(_Frozen):
    premise_ref: str
    predicate_id: str
    fact_ref: str
    ir_node_ref: str
    source: FixturePremiseSourceV1
    source_resolved: bool
    result: Literal['SATISFIED', 'FAILED', 'UNKNOWN']


class ProofRouteV1(_Frozen):
    rule_ref: str
    status: Literal['SATISFIED', 'FAILED', 'UNKNOWN']
    premises: tuple[ProofPremiseV1, ...]


class _SupportResult(_Frozen):
    outcome: Literal['SUPPORTED', 'NOT_SUPPORTED', 'UNKNOWN']
    minimal_sufficient_support_sets: tuple[tuple[str, ...], ...]
    necessary_current_support: tuple[str, ...] | None
    unknown_dependencies: tuple[str, ...]


class ProofWithdrawalV1(_SupportResult):
    withdrawn_refs: tuple[str, ...]
    changed_routes: tuple[str, ...]
    evaluation_hash: str


class BoundedConclusionSupportV1(_SupportResult):
    schema_version: Literal['bounded_conclusion_support.v1'] = 'bounded_conclusion_support.v1'
    classification: Literal['SHAREABLE_SYNTHETIC_NOT_LEGAL_GOLD']
    organization_id: str
    workspace_id: str
    conclusion_ref: str
    conclusion_source_id: str
    conclusion_source_version: str
    conclusion_source_hash: str
    plan_ref: str
    plan_hash: str
    plan_payload_hash: str
    facts_ref: str
    facts_hash: str
    execution_epoch_ref: str
    execution_epoch_hash: str
    input_rule_evaluation_set_hash: str
    rule_evaluation_set_ref: str
    rule_evaluation_set_hash: str
    route_hyperedges: tuple[ProofRouteV1, ...]
    alternative_sufficient_supports: tuple[tuple[str, ...], ...]
    source_evidence_refs: tuple[str, ...]
    withdrawal_impact: tuple[ProofWithdrawalV1, ...]
    limitations: tuple[str, ...]


def _native(plan, facts, execution_epoch, observed_facts):
    if facts != observed_facts.facts:
        observed_facts = ObservedFactsV1.create(
            organization_id=plan.organization_id,
            workspace_id=plan.workspace_id,
            facts=dict(facts),
            evidence_refs=observed_facts.evidence_refs,
            frozen_at=observed_facts.frozen_at,
        )
        epoch_basis = execution_epoch.model_dump(mode="python", exclude={"epoch_ref", "epoch_hash"})
        execution_epoch = RuntimeExecutionEpochV1.create(**epoch_basis)
    return DeterministicRuleEvaluator().evaluate_rules(
        plan=plan, observed_facts=observed_facts,
        execution_epoch=execution_epoch,
        target_evidence_refs=observed_facts.evidence_refs,
        evaluated_at=observed_facts.frozen_at)


def _summarize(source, plan, evaluation, resolved):
    rules = {r.rule_id:r for r in plan.rules}
    results = {r.rule_id:r for r in evaluation.rule_evaluations}
    sources = {s.premise_ref:s for s in source.sources}
    routes = []
    for binding in source.routes:
        rule = rules[binding.rule_ref]
        result = results[binding.rule_ref]
        by_id = {p.predicate_id:p for p in result.predicate_results}
        predicates = {p.predicate_id:p for p in rule.predicates}
        premises = tuple(ProofPremiseV1(
            premise_ref=p.premise_ref, predicate_id=p.predicate_id,
            fact_ref=predicates[p.predicate_id].fact_ref,
            ir_node_ref=predicates[p.predicate_id].ir_node_ref,
            source=sources[p.premise_ref], source_resolved=p.premise_ref in resolved,
            result=by_id[p.predicate_id].result) for p in binding.premises)
        routes.append(ProofRouteV1(rule_ref=binding.rule_ref,
            status={'MATCH':'SATISFIED','NO_MATCH':'FAILED','UNKNOWN':'UNKNOWN'}[result.outcome],
            premises=premises))
    active = {frozenset(p.premise_ref for p in r.premises)
              for r in routes if r.status == 'SATISFIED'}
    minimal = tuple(sorted(tuple(sorted(s)) for s in active if not any(t < s for t in active)))
    necessary = tuple(sorted(set.intersection(*(set(s) for s in minimal)))) if minimal else None
    outcome = 'SUPPORTED' if minimal else 'UNKNOWN' if any(r.status == 'UNKNOWN' for r in routes) else 'NOT_SUPPORTED'
    unknown = tuple(sorted({p.premise_ref for r in routes for p in r.premises if p.result == 'UNKNOWN'}))
    return tuple(routes), _SupportResult(outcome=outcome,
        minimal_sufficient_support_sets=minimal, necessary_current_support=necessary,
        unknown_dependencies=unknown)


def project_conclusion_support(*, source_bytes: bytes, source_hash: str,
        plan: CompiledRulePlanV1, facts: dict, execution_epoch: RuntimeExecutionEpochV1,
        observed_facts: ObservedFactsV1, evaluation: RuntimeRuleEvaluationSetV1,
        evidence_context, withdrawals=()) -> BoundedConclusionSupportV1:
    """Project only a pinned fictional nonrecursive EQ-true conjunction/route union.

    The caller supplies the retained source hash, not a producer-generated truth
    label. Missing source observations become unresolved; explicit withdrawal is
    false under this source protocol. Malformed identities reject, never disappear.
    """
    if 'sha256:' + sha256(source_bytes).hexdigest() != source_hash:
        raise ValueError('SOURCE_HASH_MISMATCH')
    try:
        source = FictionalConclusionSourceV1.model_validate_json(source_bytes)
    except ValueError as exc:
        raise ValueError('SOURCE_CONTRACT_INVALID') from exc
    try:
        plan = CompiledRulePlanV1.model_validate_json(plan.model_dump_json())
    except ValueError as exc:
        raise ValueError('PLAN_CONTRACT_INVALID') from exc
    payload_hash = 'sha256:' + content_hash(plan.model_dump(mode='json'))
    if (source.organization_id,source.workspace_id,source.plan_payload_hash) != (
            plan.organization_id,plan.workspace_id,payload_hash):
        raise ValueError('PLAN_SOURCE_BINDING_MISMATCH')
    # Declared finite domain: do not flatten exceptions/precedence/effects into supports.
    if plan.precedences or any(r.exception_predicates or r.exception_groups or r.input_requirements
            or r.disposition_effects or r.interpretation_required for r in plan.rules):
        raise ValueError('NOT_EVALUABLE_UNSUPPORTED_RULE_SEMANTICS')
    rules = {r.rule_id:r for r in plan.rules}
    bindings = {r.rule_ref:r for r in source.routes}
    sources = {s.premise_ref:s for s in source.sources}
    if (len(rules) != len(plan.rules) or len(bindings) != len(source.routes)
            or set(bindings) != set(rules) or len(sources) != len(source.sources)
            or len({s.evidence_ref for s in source.sources}) != len(source.sources)
            or len({(s.source_id,s.version) for s in source.sources}) != len(source.sources)):
        raise ValueError('BINDING_SOURCE_IDENTITIES_NOT_UNIQUE_OR_COMPLETE')
    used = set()
    for ref, binding in bindings.items():
        predicates = {p.predicate_id:p for p in rules[ref].predicates}
        if (len(predicates) != len(rules[ref].predicates)
                or len({p.predicate_id for p in binding.premises}) != len(binding.premises)
                or {p.predicate_id for p in binding.premises} != set(predicates)):
            raise ValueError('BINDING_PREDICATE_PARTITION_MISMATCH')
        for premise in binding.premises:
            p = predicates[premise.predicate_id]
            s = sources.get(premise.premise_ref)
            if (s is None or p.operator != 'EQ' or p.expected_value is not True
                    or p.comparison_fact_ref is not None or p.fact_ref != premise.premise_ref
                    or p.evidence_refs != (premise.evidence_ref,)
                    or s.evidence_ref != premise.evidence_ref):
                raise ValueError('BINDING_EXACT_PREMISE_SOURCE_REQUIRED')
            used.add(premise.premise_ref)
    if used != set(sources):
        raise ValueError('BINDING_UNUSED_OR_MISSING_SOURCE')
    if any(k not in sources or type(v) is not bool for k,v in facts.items()):
        raise ValueError('FACT_BOOLEAN_PREMISE_REQUIRED')
    # Validate typed receipt identity even for callers using model_copy/construct.
    try:
        evaluation = RuntimeRuleEvaluationSetV1.model_validate_json(evaluation.model_dump_json())
    except ValueError as exc:
        raise ValueError('EVALUATION_IDENTITY_MISMATCH') from exc
    if facts != observed_facts.facts:
        raise ValueError('OBSERVED_FACTS_CONTENT_MISMATCH')
    expected = _native(plan, facts, execution_epoch, observed_facts)
    if expected != evaluation:
        raise ValueError('EVALUATION_NATIVE_REPLAY_MISMATCH')
    context = {}
    for raw in evidence_context:
        try:
            item = FixturePremiseSourceV1.model_validate(raw)
        except ValueError as exc:
            raise ValueError('SOURCE_CONTEXT_INVALID') from exc
        if item.premise_ref in context or sources.get(item.premise_ref) != item:
            raise ValueError('SOURCE_CONTEXT_IDENTITY_MISMATCH')
        context[item.premise_ref] = item
    for s in source.sources:
        selector = s.selector
        if (sha256(s.text.encode()).hexdigest() != s.sha256
                or not 0 <= selector.start < selector.end <= len(s.text)
                or s.text[selector.start:selector.end] != selector.quote):
            raise ValueError('SOURCE_HASH_OR_SELECTOR_MISMATCH')
    qualified = {k:v for k,v in facts.items() if k in context}
    native = _native(plan, qualified, execution_epoch, observed_facts)
    routes, summary = _summarize(source,plan,native,context)
    impacts = []
    aliases = {s.evidence_ref:s.premise_ref for s in source.sources}
    aliases.update({k:k for k in sources})
    for refs in withdrawals:
        if len(set(refs)) != len(refs) or any(ref not in aliases for ref in refs):
            raise ValueError('SOURCE_WITHDRAWAL_REFERENCE_INVALID')
        removed = {aliases[ref] for ref in refs}
        if len(removed) != len(refs):
            raise ValueError('SOURCE_WITHDRAWAL_ALIAS_DUPLICATE')
        counterfacts = dict(qualified, **{key:False for key in removed})
        counter = _native(plan,counterfacts,execution_epoch,observed_facts)
        after_routes, after = _summarize(source,plan,counter,context)
        impacts.append(ProofWithdrawalV1(**after.model_dump(), withdrawn_refs=tuple(refs),
            changed_routes=tuple(r.rule_ref for r,other in zip(routes,after_routes) if r != other),
            evaluation_hash=counter.evaluation_hash))
    return BoundedConclusionSupportV1(**summary.model_dump(), classification=source.classification,
        organization_id=plan.organization_id,workspace_id=plan.workspace_id,
        conclusion_ref=source.conclusion_ref, conclusion_source_id=source.source_id,
        conclusion_source_version=source.version, conclusion_source_hash=source_hash,
        plan_ref=plan.plan_ref,plan_hash=plan.plan_hash,plan_payload_hash=payload_hash,
        facts_ref=native.observed_facts.artifact_ref, facts_hash=native.observed_facts.artifact_hash,
        execution_epoch_ref=native.execution_epoch.artifact_ref,
        execution_epoch_hash=native.execution_epoch.artifact_hash,
        input_rule_evaluation_set_hash=evaluation.evaluation_hash,
        rule_evaluation_set_ref=native.evaluation_ref,rule_evaluation_set_hash=native.evaluation_hash,
        route_hyperedges=routes, alternative_sufficient_supports=summary.minimal_sufficient_support_sets,
        source_evidence_refs=tuple(sorted(s.evidence_ref for s in context.values())),
        withdrawal_impact=tuple(impacts), limitations=(
            'Fictional source contract only; no production EvidenceRef or legal authority claim.',
            'Nonrecursive EQ-true AND bodies / explicit OR routes only; NOT_SUPPORTED never proves NOT Q.',
            'Explicit withdrawal means false support; missing source/fact means unresolved.',))

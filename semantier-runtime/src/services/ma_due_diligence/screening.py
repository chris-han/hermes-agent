"""Bounded DEVELOPMENT compilation, intrinsic evaluation and per-entity Rete joins."""

from __future__ import annotations

from dataclasses import dataclass

from contracts.normative_semantics import NormativeSemanticCandidateSetV1, RuleFrameV1, SemanticPredicateV1
from contracts.ontology_validation import CompiledRulePlanV1
from services.deterministic_rule_evaluator import DeterministicRuleEvaluator
from services.governed_what_if_projection import project_weighted_allocation
from services.ontology_rule_plan_compiler import OntologyRulePlanCompiler

from .evidence import PACK, PACK_TIME, issuer_sources, pin, rule_sources
from .finance import bp, bridge


@dataclass(frozen=True)
class Program:
    plan: CompiledRulePlanV1
    sources: dict
    joins: list
    buyer: dict


def _frame(item, source):
    refs = tuple(source["spans"][index]["evidence_ref"] for index in item["spans"])
    name = item["id"]
    conditions = tuple(
        SemanticPredicateV1(
            predicate_id=f"{name}.{ordinal}",
            fact_ref=fact,
            operator=operator,
            expected_value=expected,
            comparison_fact_ref=other[0] if other else None,
            evidence_refs=refs,
        )
        for ordinal, (fact, operator, expected, *other) in enumerate(item["conditions"])
    )
    return RuleFrameV1(
        frame_id=name,
        frame_hash=pin([item, refs]),
        display_name=item["label"],
        evidence_refs=refs,
        source_region_refs=(source["pin"],),
        modality="obligation",
        actor_ref="buyer",
        object_ref="transaction",
        conditions=conditions,
        consequence=item["label"],
        exception_refs=(),
        scope_refs=(),
        qualification_refs=(),
        temporal_condition_refs=(),
        precedence_refs=(),
    )


def compile_program(pack: dict, *, organization_id: str, workspace_id: str) -> Program:
    """Complete predicates within the declared slice, never published or admitted law.

    Only the pinned application table can enter this intrinsic calculation.
    There is no schema proposal, teaching candidate or activation. The signed
    host binds the development scope before any Workspace reads or writes.
    """
    if pin(pack) != PACK:
        raise ValueError("PACK_DIGEST_MISMATCH")
    scope = dict(organization_id=organization_id, workspace_id=workspace_id)
    sources = rule_sources(pack["sources"], **scope)
    table = pack["rules"]
    frames = tuple(
        sorted(
            (_frame(row, sources[row["source"]]) for row in table["rules"]), key=lambda frame: frame.frame_id
        )
    )
    profile = "semantier_deterministic_v2"
    binding = dict(
        compiler_ref="ontology-rule-plan-compiler:v2",
        compiler_hash=pin([profile, CompiledRulePlanV1.model_json_schema()]),
    )
    attrs = dict(
        **scope,
        **binding,
        source_identity_ref="ma-pack:" + PACK[7:],
        source_hash=PACK,
        canonical_source_ir_ref="ma-regions:" + table["version"],
        canonical_source_ir_hash=pin(sources),
        competency_contract_ref="ma:review-and-finance",
        competency_contract_hash=pin(table["competency"]),
        normative_schema_ref="ma:predicate-table.v1",
        normative_schema_hash=pin(SemanticPredicateV1.model_json_schema()),
        profile_ref=profile,
        profile_hash=pin(profile),
        prompt_hash=pin(None),
        provider_ref="none:deterministic",
        model_ref="none:authored-predicates",
        config_hash=pin(table),
        frames=frames,
        completeness_state="COMPLETE",
        unresolved_slot_refs=(),
        compiled_at=PACK_TIME,
    )
    candidate_type = NormativeSemanticCandidateSetV1
    identity = pin(candidate_type.model_construct(**attrs).model_dump(mode="json"))
    candidate = candidate_type(
        **attrs, candidate_set_ref="ma-conditions:" + identity[7:], candidate_set_hash=identity
    )
    plan = OntologyRulePlanCompiler(**binding).compile(
        candidate=candidate,
        compiled_at=PACK_TIME,
        validation_contract_ref="ma:review-and-finance.v1",
        validation_contract_hash=pin(table),
        competency_refs=(candidate.competency_contract_ref,),
    )
    return Program(
        plan, sources, table["joins"], pack["sources"]["sources"]["mandate"]["starting_balance_millions"]
    )


def _join(joins, outcomes, entity):
    """Join proved matches for one acquisition. Preserve unknown alternatives explicitly."""
    from semantier.knowledge_feature_packs.semantica_adapter import _ensure_vendored_semantica_importable

    _ensure_vendored_semantica_importable()
    from semantica.reasoning.rete_engine import Fact, ReteEngine, Rule

    engine = ReteEngine()
    engine.build_network(
        [Rule(j["id"], j["then"], [f"{fact}(?entity)" for fact in j["all"]], j["then"]) for j in joins]
    )
    activations = engine.match_patterns(
        [Fact(fact, fact, [entity]) for fact, v in outcomes.items() if v == "MATCH"]
    )
    matches = {activation.rule.rule_id for activation in activations}
    result = {}
    for join in joins:
        key = join["then"]
        states = {outcomes[ref] for ref in join["all"]}
        if (join["id"] in matches) != (states == {"MATCH"}):
            raise ValueError("RETE_OUTCOME_MISMATCH")
        if join["id"] in matches:
            result[key] = "MATCH"
        elif "NO_MATCH" not in states and result.get(key) != "MATCH":
            result[key] = "UNKNOWN"
        else:
            result.setdefault(key, "NO_MATCH")
    return result, sorted(matches)


def _trigger(*outcomes):
    if "MATCH" in outcomes:
        return "required"
    return "unknown" if "UNKNOWN" in outcomes else "outside"


def _eu(outcomes):
    if outcomes["eu_prior"] == "MATCH":
        return "2019_early" if outcomes["eu_early"] == "MATCH" else "2019"
    if outcomes["eu_saved"] == "MATCH":
        return "2019_saved"
    return "2026" if outcomes["eu_general"] == "MATCH" else "unknown"


def evaluate(program: Program, issuer: dict, terms: dict[str, str]) -> dict:
    """Return review triggers, never an authorization or an instruction to transact."""
    plan = program.plan
    target, sources = issuer_sources(
        issuer, organization_id=plan.organization_id, workspace_id=plan.workspace_id
    )
    host = issuer["country"]
    votes = bp(terms["votes"])
    control = terms["control"]
    if votes > 5000 and control == "no":
        control = "conflict"
    money = bridge(terms, target, program.buyer, control)
    facts = dict(
        host=host,
        date=terms["date"],
        votes=votes,
        pre=bp(terms["pre"]),
        government=bp(terms["government"]),
        equity=bp(terms["equity"]),
        cash=bp(terms["cash"]),
    )
    # A negative net balance is net cash, so a positive-EBITDA ceiling
    # on net debt can compare zero for that case.
    for key in ("uses", "liquidity", "net_debt", "ebitda"):
        if key in money:
            facts[key] = max(0, money[key]) if key == "net_debt" else money[key]
    for key in ("rights", "transition"):
        if terms[key] != "unknown":
            facts[key] = terms[key]
    for key, value in (
        ("control", control),
        ("tid", terms["tid"]),
        ("technology", terms["technology"]),
        ("category", terms["category"]),
    ):
        if value in ("yes", "no"):
            facts[key] = value == "yes"
    evaluated = DeterministicRuleEvaluator().evaluate_rules_without_precedence(plan, facts)
    outcomes = {row.rule_id: row.outcome for row in evaluated}
    joined, matches = _join(program.joins, outcomes, issuer["id"])
    internal = {"MATCH": "satisfied", "NO_MATCH": "required", "UNKNOWN": "unknown"}[joined["mandate"]]
    if money["equity_value"] <= 0:
        internal = "required"
    (floor,) = next(rule for rule in plan.rules if rule.rule_id == "equity_floor").predicates
    if (floor.operator, floor.fact_ref) != ("GE", "equity"):
        raise ValueError("UNSUPPORTED_ALLOCATION_FLOOR")
    allocation = project_weighted_allocation(
        minimum_bp=floor.expected_value,
        price_bp=facts["equity"],
        second_bp=facts["cash"],
        applicability="TRUE",
    )
    if allocation.accepted != (outcomes["equity_floor"] == "MATCH"):
        raise ValueError("ALLOCATION_PREDICATE_MISMATCH")
    eu = None
    if host == "US":
        covered = _trigger(outcomes["us_control"], outcomes["us_investment"])
        filing = _trigger(joined["us_state"], joined["us_tech"])
        if control == "conflict" or terms["tid"] == "conflict":
            covered = filing = "conflict"
        if terms["technology"] == "conflict" or (terms["technology"] == "yes" and terms["tid"] == "no"):
            filing = "conflict"
    else:
        eu = _eu(outcomes)
        filing = _trigger(joined["de_report"])
        covered = filing
        if filing == "outside" and (terms["rights"] != "none" or control != "no"):
            covered = "unknown"
        if terms["category"] == "conflict":
            covered = filing = "conflict"
    # No historical reconstruction of US or German national law before this snapshot window.
    if terms["date"] < "2026-12-17":
        covered = filing = "unknown"
    if control == "conflict":
        covered = "conflict"
    # For this slice the only indirect purchase is through a wholly owned
    # corporate vehicle. There is no dilution or inferred beneficial owner.
    owner = "buyer"
    ownership = []
    if facts["government"]:
        ownership.append({"from": "state", "to": owner, "voting_bp": facts["government"]})
    if terms["path"] == "subsidiary":
        ownership.append({"from": owner, "to": "vehicle", "voting_bp": 10_000})
        owner = "vehicle"
    ownership.append({"from": owner, "to": issuer["id"], "voting_bp": votes})
    return dict(
        covered=covered,
        filing=filing,
        eu=eu,
        internal=internal,
        control=control,
        money=money,
        reported=target,
        sources=sources,
        allocation=allocation,
        trace=dict(
            plan=plan.plan_hash,
            ownership=ownership,
            outcomes=outcomes,
            observations=facts,
            matches=matches,
            evidence={
                rule.rule_id: list(rule.evidence_refs)
                for rule in plan.rules
                if rule.rule_id in outcomes and outcomes[rule.rule_id] != "NO_MATCH"
            },
            joined=sorted(key for key, value in joined.items() if value == "MATCH"),
        ),
    )

"""Produce assisted DEVELOPMENT proof with the existing provision owner."""

from contracts.canonical_source_ir import content_hash
from contracts.graph_intent_brief import GraphIntentBrief, GraphIntentReview
from contracts.ontology_validation import CompiledRulePlanV1, CompiledRuleV1
from contracts.source_scoped_occurrence import RegisteredOccurrenceAssessment
from semantier.knowledge_feature_packs.canonical_source_ir_adapter import persist_canonical_source_ir
from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_for_block
from services.law_provision_witness_service import LawProvisionWitnessService
from services.source_scoped_occurrence_bridge import _project_slices, _proposal_refs, _resolve_slices


def _rule_evidence(value, evidence_ref):
    if isinstance(value, list):
        return [_rule_evidence(item, evidence_ref) for item in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for key, item in value.items():
        if key == "evidence_refs":
            if item != ["occurrence:source"]:
                raise ValueError("probe rule citations must select the reviewed occurrence")
            out[key] = [evidence_ref]
        else:
            out[key] = _rule_evidence(item, evidence_ref)
    return out


def produce_occurrence_assessment(*, draft, source, parent, document, proposal, profile, intents,
                                  section, registration, context, outline_rationale, evaluated_at):
    """Persist the operator's submitted, source-grounded probe and replay its outcome."""
    refs = _proposal_refs(proposal)
    blocks = {block.block_id: block for block in document.blocks}
    slices, _ = _resolve_slices(document, refs, blocks, draft, source.source_hash)
    projected = _project_slices(document, section, registration, slices)
    root, = (block for block in projected.blocks if block.block_type == "legal_article")
    evidence = evidence_ref_for_block(projected, root, source_identity=source,
        evidence_role="law_provision:provision_text", created_at=source.created_at)
    ir = persist_canonical_source_ir(projected, context.workspace_root, organization_id=source.organization_id,
        workspace_id=source.workspace_id)
    binding = dict(parent.source_binding.as_dict(), canonical_source_ir_ref=ir,
        canonical_source_ir_hash=content_hash(projected.model_dump(mode="json", by_alias=True)))
    payload = parent.as_dict()
    dimensions = set(draft.material_dimensions)
    if len(dimensions) != len(draft.material_dimensions) or not dimensions.issubset(
            {item["type_id"] for item in payload["material_dimensions"]}):
        raise ValueError("occurrence draft material dimensions outside the parent intent")
    material = [dict(row, evidence_refs=[evidence.evidence_ref]) for row in payload["material_dimensions"]
                if row["type_id"] in dimensions]
    actor = "agent:semantier-development-source-assurance"
    proposed = GraphIntentReview("proposed", "system", actor, "assisted", None, None, (), None)
    accepted = GraphIntentReview("accepted", "system", actor, "assisted", None, None, (evidence.evidence_ref,),
        "Bounded DEVELOPMENT occurrence assessment submitted by the authenticated Workspace operator.")
    payload.update(source_binding=binding, material_dimensions=material, unresolved_questions=[],
        evidence_refs=[evidence.evidence_ref], predecessor_graph_intent_ref=None, successor_graph_intent_refs=[],
        review=proposed.as_dict())
    intent = intents.create(GraphIntentBrief.create(payload), source_identity=source)
    intent = intents.review(intent.graph_intent_id, source_identity=source, review=accepted)
    owner = LawProvisionWitnessService(context.workspace_root, source_identity=source, document=projected, graph_intent=intent,
        profile_id=profile.profile_id, profile_hash=profile.content_hash, grounding_db_path=intents.source_registry._db_path)
    span, = owner.propose_spans()
    reason = f"Signed user:{context.user_id} submitted an assisted DEVELOPMENT probe. {outline_rationale}"
    review_inputs = dict(actor_ref=actor, reviewer_kind="delegated_ai", justification=reason)
    span_review = owner.review_span(span.content_hash, **review_inputs)
    witness = owner.discover(span.content_hash, draft.expectation, span_review_ref=span_review["event_id"])
    witness_review = owner.review_witness(witness.content_hash, **review_inputs)
    contrasts = []
    for item in draft.contrasts:
        contrast = owner.propose_contrast(witness.content_hash, **item.model_dump())
        review = owner.review_contrast(contrast.content_hash, **review_inputs)
        contrasts.append((contrast.content_hash, review["event_id"]))
    rules = tuple(CompiledRuleV1.model_validate(_rule_evidence(rule.model_dump(mode="json"), evidence.evidence_ref))
                  for rule in draft.rules)
    payload = dict(organization_id=source.organization_id, workspace_id=source.workspace_id,
        candidate_set_ref="law-provision-witness:" + witness.content_hash[7:], candidate_set_hash=witness.content_hash,
        validation_contract_ref="source-local-validation:" + content_hash(draft.model_dump(mode="json"))[7:],
        validation_contract_hash=content_hash(draft.model_dump(mode="json")),
        semantic_profile="semantier_deterministic_v2", rules=[rule.model_dump(mode="json") for rule in rules],
        compiled_at=evaluated_at.isoformat(), compiler_ref="source-local-probe",
        compiler_hash=content_hash({"owner": "source-local-probe", "version": 1}))
    digest = content_hash(payload)
    probe = CompiledRulePlanV1.model_validate(dict(**payload, plan_ref="source-local-probe:" + digest[7:], plan_hash=digest))
    cases = []
    for case in draft.cases:
        if case.evidence_refs != ("occurrence:source",):
            raise ValueError("probe cases must cite the reviewed occurrence")
        cases.append(case.model_copy(update={"evidence_refs": (evidence.evidence_ref,)}))
    result = owner.assess_source_local(witness_hash=witness.content_hash, witness_review_ref=witness_review["event_id"],
        contrast_reviews=contrasts, observed_semantics=draft.expectation, coverage=draft.coverage,
        unresolved_states={"legal_applicability": "UNKNOWN"}, probe_plan=probe, cases=cases, evaluated_at=evaluated_at)
    if result.outcome != "PASS":
        raise ValueError("source-local occurrence probe did not qualify")
    review = owner.review_source_local(result.content_hash, **review_inputs)
    return RegisteredOccurrenceAssessment(**draft.model_dump(include={
        "section_id", "proposal_evidence_ref", "start_offset", "end_offset", "continuations"}),
        intent_ref=intent.graph_intent_id, intent_hash=intent.graph_intent_hash, assessment_hash=result.content_hash,
        review_ref=review["event_id"])

"""Reproduce a Tender Law advisory from a published pack and its import receipt.

The caller supplies a lookup scope. Evaluation neither admits a release nor
authorizes a draft, and does not open a session, contact a model or write data.
"""
from __future__ import annotations

from contracts.artifact_pin import ArtifactPinV1
from contracts.normative_semantics import NormativeSemanticCandidateSetV1
from contracts.ontology_admission import RuntimeExecutionEpochV1
from contracts.ontology_paired_evaluation import ObservedFactsV1
from contracts.ontology_validation import CompiledRulePlanV1
from contracts.semantic_kernel import WorkspaceScope
from eos.artifact_hashing import canonical_json, content_hash
from services.tender_advisory_execution import evaluate_tender_advisory


def _published_observations(
    package: dict, *, plan: CompiledRulePlanV1, target_evidence_ref: str, scope: WorkspaceScope,
) -> tuple[ObservedFactsV1 | None, dict | None]:
    """Resolve only a projection receipt bound to this plan and selected source occurrence."""
    from contracts.tender_observed_facts_projection import TenderObservedFactsProjectionReceiptV1
    from services.tender_observed_facts_projection_service import TenderObservedFactsProjectionService

    plan_pin = ArtifactPinV1(artifact_kind='compiled_rule_plan', artifact_ref=plan.plan_ref,
        artifact_hash=plan.plan_hash)
    required = TenderObservedFactsProjectionService.required_fact_refs(plan)
    matches = []
    for entry in package['artifacts']:
        if entry.get('artifact_kind') != 'tender_observed_facts_projection_receipt':
            continue
        try:
            projection = TenderObservedFactsProjectionReceiptV1.model_validate(entry.get('payload'))
        except (TypeError, ValueError) as exc:
            raise ValueError('NATIVE_TENDER_FACT_PROJECTION_INVALID') from exc
        projection_pin = projection.pin()
        if (entry.get('artifact_ref'), entry.get('artifact_hash'), entry.get('schema_version')) != (
                projection_pin.artifact_ref, projection_pin.artifact_hash, projection.schema_version):
            raise ValueError('NATIVE_TENDER_FACT_PROJECTION_PIN_MISMATCH')
        selected = tuple(pin for pin in projection.target_evidence
            if pin.artifact_kind == 'evidence' and pin.artifact_ref == target_evidence_ref)
        if not selected:
            continue
        if (len(selected) != 1 or (projection.organization_id, projection.workspace_id) !=
                (scope.organization_id, scope.workspace_id) or projection.compiled_plan != plan_pin or
                projection.subject_binding is None or projection.subject_binding.occurrence_evidence != selected[0] or
                projection.required_fact_refs != required):
            raise ValueError('NATIVE_TENDER_FACT_PROJECTION_MISMATCH')
        facts_entries = [candidate for candidate in package['artifacts']
            if candidate.get('artifact_kind') == projection.observed_facts.artifact_kind
            and candidate.get('artifact_ref') == projection.observed_facts.artifact_ref
            and candidate.get('artifact_hash') == projection.observed_facts.artifact_hash]
        if len(facts_entries) != 1:
            raise ValueError('NATIVE_TENDER_OBSERVED_FACTS_ARTIFACT_MISMATCH')
        facts_entry = facts_entries[0]
        try:
            facts = ObservedFactsV1.model_validate(facts_entry.get('payload'))
        except (TypeError, ValueError) as exc:
            raise ValueError('NATIVE_TENDER_OBSERVED_FACTS_INVALID') from exc
        if (facts_entry.get('schema_version') != facts.schema_version or
                (facts.facts_ref, facts.facts_hash) !=
                (projection.observed_facts.artifact_ref, projection.observed_facts.artifact_hash) or
                (facts.organization_id, facts.workspace_id) !=
                (scope.organization_id, scope.workspace_id) or
                set(facts.facts) != set(required) - set(projection.unresolved_fact_refs) or
                tuple(facts.evidence_refs) != tuple(pin.artifact_ref for pin in projection.target_evidence)):
            raise ValueError('NATIVE_TENDER_OBSERVED_FACTS_MISMATCH')
        matches.append((facts, projection_pin))
    if len(matches) > 1:
        raise ValueError('NATIVE_TENDER_FACT_PROJECTION_AMBIGUOUS')
    if not matches:
        return None, None
    facts, projection_pin = matches[0]
    return facts, projection_pin.model_dump(mode='json')


def verify_published_tender_pack(package: dict, release_pin: dict) -> None:
    """Validate the downloaded package bytes against the selected release."""
    if not isinstance(package, dict) or set(package) != {'schema_version','release_pin','artifacts','package_hash'}:
        raise ValueError('NATIVE_TENDER_PACK_SCHEMA_INVALID')
    unsigned = {key: package[key] for key in ('schema_version','release_pin','artifacts')}
    if package.get('schema_version') != 'tender_knowledge_pack.v1' or package.get('package_hash') != content_hash(canonical_json(unsigned)):
        raise ValueError('NATIVE_TENDER_PACK_HASH_MISMATCH')
    if not isinstance(package['artifacts'], list) or not all(isinstance(item, dict) for item in package['artifacts']):
        raise ValueError('NATIVE_TENDER_PACK_SCHEMA_INVALID')
    pin = ArtifactPinV1.model_validate(release_pin)
    if package.get('release_pin') != release_pin or pin.artifact_kind != 'ontology_release_bundle':
        raise ValueError('NATIVE_TENDER_RELEASE_PIN_MISMATCH')


def evaluate_published_tender_pack(
    package: dict, *, release_pin: dict, imported: dict,
    target_evidence_ref: str, scope: WorkspaceScope,
) -> dict:
    """Evaluate the exact admitted plan and selected evidence in the local Runtime."""
    verify_published_tender_pack(package, release_pin)
    if not target_evidence_ref.strip() or len(target_evidence_ref) > 500:
        raise ValueError('NATIVE_TENDER_TARGET_EVIDENCE_REQUIRED')
    if (imported.get('verified') is not True or imported.get('release_pin') != release_pin
            or imported.get('package_hash') != package['package_hash']
            or imported.get('runtime') != 'shared-semantier-runtime'):
        raise ValueError('NATIVE_TENDER_PACK_ADMISSION_FAILED')
    compiled_pin = ArtifactPinV1.model_validate(imported.get('compiled_plan_pin'))
    if compiled_pin.artifact_kind != 'compiled_rule_plan':
        raise ValueError('NATIVE_TENDER_COMPILED_PLAN_PIN_MISMATCH')
    plan_entry, = (entry for entry in package['artifacts']
                   if entry.get('artifact_kind') == compiled_pin.artifact_kind
                   and entry.get('artifact_ref') == compiled_pin.artifact_ref
                   and entry.get('artifact_hash') == compiled_pin.artifact_hash)
    plan = CompiledRulePlanV1.model_validate(plan_entry['payload'])
    if (plan.plan_ref, plan.plan_hash) != (compiled_pin.artifact_ref,
                                           compiled_pin.artifact_hash):
        raise ValueError('NATIVE_TENDER_COMPILED_PLAN_PIN_MISMATCH')
    if (plan.organization_id, plan.workspace_id) != (scope.organization_id, scope.workspace_id):
        raise PermissionError('NATIVE_TENDER_COMPILED_PLAN_SCOPE_MISMATCH')
    candidate_entry, = (entry for entry in package['artifacts']
        if entry.get('artifact_kind') == 'normative_semantic_candidate_set'
        and entry.get('artifact_ref') == plan.candidate_set_ref
        and entry.get('artifact_hash') == plan.candidate_set_hash)
    candidate = NormativeSemanticCandidateSetV1.model_validate(candidate_entry['payload'])
    if ((candidate.candidate_set_ref, candidate.candidate_set_hash) !=
            (plan.candidate_set_ref, plan.candidate_set_hash)
            or (candidate.organization_id, candidate.workspace_id) != (scope.organization_id, scope.workspace_id)):
        raise ValueError('NATIVE_TENDER_CANDIDATE_PIN_MISMATCH')
    epoch = RuntimeExecutionEpochV1.model_validate(imported.get('execution_epoch'))
    evaluated_at = epoch.business_effective_at
    evidence_refs = (target_evidence_ref,)
    observed, facts_projection_pin = _published_observations(
        package, plan=plan, target_evidence_ref=target_evidence_ref, scope=scope)
    if observed is None:
        observed = ObservedFactsV1.create(organization_id=plan.organization_id,
            workspace_id=plan.workspace_id, facts={}, evidence_refs=evidence_refs,
            frozen_at=evaluated_at)
    native = evaluate_tender_advisory(
        plan=plan, epoch=epoch, release_ref=release_pin["artifact_ref"],
        canonical_source_ir_hash=candidate.canonical_source_ir_hash,
        observed=observed, target_evidence_ref=target_evidence_ref,
    )
    return dict(
        runtime='embedded-semantier', implementation='services.deterministic_rule_evaluator.DeterministicRuleEvaluator',
        release_pin=release_pin, compiled_plan_pin=imported['compiled_plan_pin'],
        package_hash=package['package_hash'], target_evidence_ref=target_evidence_ref,
        facts_projection_pin=facts_projection_pin,
        observed_facts_pin=native.observed_facts.model_dump(mode='json') if facts_projection_pin else None,
        evaluated_at=native.evaluated_at, execution_epoch_pin=epoch.pin().model_dump(mode='json'),
        rule_evaluations=[item.model_dump(mode='json') for item in native.rule_evaluations],
        justifications=[item.model_dump(mode='json') for item in native.justifications],
        rule_outcomes=[{'rule_id': item.rule_id, 'outcome': item.outcome}
                       for item in native.rule_evaluations],
    )

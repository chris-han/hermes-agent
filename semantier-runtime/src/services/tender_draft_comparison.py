"""Exact decision comparison on an authorized, retained draft proof."""
from contracts.artifact_pin import ArtifactPinV1
from contracts.ontology_paired_evaluation import ObservedFactsV1
from contracts.tender_documentary_evidence import TenderDraftCheckV1, VerifiedDraftProofV1
from eos.artifact_hashing import content_hash
from services.tender_advisory_execution import evaluate_tender_advisory
from services.tender_documentary_evidence import FIT, NEXUS


def evidence_changes(facts):
    """Vary one material premise at a time. Never insert these into observed case history."""
    yield "PROJECT_SUPPORT_REMOVED", {k: v for k, v in facts.items() if k != FIT}
    yield "PERFORMANCE_SUPPORT_REMOVED", {k: v for k, v in facts.items() if k != NEXUS}
    yield "UNRELATED_PRODUCT", {**facts, NEXUS: True}
    yield "NONFISCAL_ONLY", {**facts, "funding.examined_component": "NONFISCAL_ONLY"}


def changed_outcomes(*, epoch_inputs, epoch, observed, target_evidence_ref, candidate, context_pin, evaluator):
    """Return rule dispositions for hypothetical changes, using the same admitted plan and epoch."""
    plan = epoch_inputs["plan"]
    results = []
    for assumption, facts in evidence_changes(observed.facts):
        changed = ObservedFactsV1.create(
            organization_id=observed.organization_id, workspace_id=observed.workspace_id,
            facts=facts, evidence_refs=observed.evidence_refs, frozen_at=observed.frozen_at)
        evaluated = evaluate_tender_advisory(epoch=epoch, observed=changed, target_evidence_ref=target_evidence_ref,
                                              **epoch_inputs)
        for rule in plan.rules:
            result = evaluator._scoped_disposition_from_evaluation(
                candidate=candidate, plan=plan, rule_id=rule.rule_id, observed_facts=changed,
                context_pin=context_pin, evaluation=evaluated)
            if result["proposed_outcome"] != "NO_VIOLATION_IN_SCOPE":
                results.append(dict(assumption=assumption, rule_id=rule.rule_id,
                                    outcome=result["proposed_outcome"], reason_code=result["reason_code"]))
    return tuple(results)


def comparison_key(ctx, session, cursor, revision, proposal):
    digest = "sha256:" + content_hash(dict(
        session=session, cursor=cursor, revision=revision, proposal=proposal.model_dump(mode="json")))
    return dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, actor_ref=ctx.user_id,
                operation="VERIFY_TENDER_DRAFT", request_id=digest, request_hash=digest)


def retain_check(owner, inputs, advisory):
    """Remember the first verified comparison for this exact version. It never authorizes a write."""
    ctx = inputs["ctx"]
    key = comparison_key(ctx, owner._session, inputs["cursor_ref"], inputs["expected_material_context_revision"],
                         inputs["proposal_record_pin"])
    check = TenderDraftCheckV1.create(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
        execution_epoch=ArtifactPinV1.model_validate(advisory["execution_epoch_pin"]),
        proof=VerifiedDraftProofV1.model_validate(advisory["draft_proof"]))
    pin = owner._store.put_many_with_operation_result(
        **key, artifacts=(check,), result_pin=check.pin(),
        verify_before_commit=lambda: owner._current_draft_proposal(**inputs))
    if pin != check.pin():
        prior = owner._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
                                 artifact_ref=pin.artifact_ref, contract_type=TenderDraftCheckV1)
        if prior is None or prior.pin() != pin or prior.proof != check.proof:
            raise ValueError("DRAFT_RECHECK_EVIDENCE_CHANGED")


def project_checks(owner, ctx, result):
    """Read frozen comparisons only for current authorized proposals in this exact decision."""
    current = {p["artifact_hash"] for p in result["record_head_pins"]}
    releases = [item["pin"] for item in result["admitted_advisory_releases"]]
    for record in result["records"]:
        if record["record_hash"] not in current or record["action"] != "PROPOSE_CHANGE":
            continue
        proposal = ArtifactPinV1(artifact_kind="tender_review_record", artifact_ref=record["record_ref"],
                                 artifact_hash=record["record_hash"])
        key = comparison_key(ctx, owner._session, result["cursor_ref"], result["material_context_revision"], proposal)
        pin = owner._store.get_operation_result(**key, artifact_kind="tender_draft_check")
        if pin is None:
            continue
        check = owner._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
                                 artifact_ref=pin.artifact_ref, contract_type=TenderDraftCheckV1)
        if check is None or check.pin() != pin:
            raise ValueError("DRAFT_CHECK_PIN_MISMATCH")
        observation = check.proof.observation
        if (observation.actor_id, observation.session_ref, observation.proposal) != (ctx.user_id, owner._session, proposal):
            raise ValueError("DRAFT_CHECK_SCOPE_MISMATCH")
        if observation.review.release.model_dump(mode="json") not in releases:
            continue
        for row in result["clause_decision_bases"]:
            if (row.get("same_session_continuation")
                    and row["basis"] == observation.review.original_decision.model_dump(mode="json")):
                row["draft_check"] = check.model_dump(mode="json")

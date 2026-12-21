"""Review and replay an exact proof-format change for a hypothetical session draft."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from contracts.artifact_pin import ArtifactPinV1
from contracts.knowledge_classification import RuntimeContextDTO
from contracts.ontology_paired_evaluation import ObservedFactsV1
from contracts.tender_documentary_evidence import ProofComparisonV1, ProofReviewV1, TenderProofObservationV1
from contracts.tender_document_date_observation import TenderOfficialNoticeDateBindingV1
from contracts.tender_observed_facts_projection import (
    TenderFactSubjectBindingV1, TenderObservedFactsProjectionReceiptV1,
)
from contracts.tender_review import TenderDocumentDecisionContextCommandV1, TenderNativeScopeV1, TenderReviewRecordV1
from eos.artifact_hashing import content_hash
from services.tender_observed_facts_projection_service import TenderObservedFactsProjectionService as Projection
from services.tender_official_notice_date import _owner_bytes, replay_official_tender_pair
from services.tender_scoped_review import project

FIT = "condition.not_adapted_to_project"
NEXUS = "condition.unrelated_to_contract_performance"


def compare_proof(review: ProofComparisonV1, *, original: str, candidate: str, issuer: str,
                  guidance: str, demand: str, contract: str) -> dict[str, bool]:
    """Project the two independent readings. Missing positive or adverse support stays unknown."""
    if (len({original, candidate, issuer}) != 3 or (original, candidate, issuer) != tuple(
            review.objective + tail for tail in (review.prior_proof, review.candidate_proof, review.issuer_proof))):
        raise ValueError("EXACT_PROOF_COMPARISON_REQUIRED")
    support = {"ORIGINAL": review.prior_proof, "GUIDANCE": guidance, "ISSUER": review.issuer_proof}
    if review.coverage not in review.candidate_proof or review.joining_span not in review.candidate_proof or any(
        review.candidate_proof.count(r.quote) != 1 or r.corroboration not in support[r.source]
        for r in review.routes
    ):
        raise ValueError("PROOF_ROUTE_EVIDENCE_MISMATCH")
    facts = {}
    if review.coverage_role == "SAME_OFFERED_FUNCTIONS":
        if contract:
            facts[NEXUS] = False
        # An issuer-supported, independent manufacturer route is a positive
        # witness for this narrow relaxation. Its absence proves no defect.
        if (demand and review.combination == "INDEPENDENT_ALTERNATIVES"
                and any(r.kind == "SITE_PAIR" and r.source == "ORIGINAL" for r in review.routes)
                and any(r.kind == "MANUFACTURER_LITERATURE" and r.source == "ISSUER" for r in review.routes)):
            facts[FIT] = False
    elif review.coverage_role == "DIFFERENT_PRODUCT" and contract:
        facts[NEXUS] = True
    return facts


def _scope(ctx):
    return dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)


def _load(store, ctx, pin, model):
    value = store.get(**_scope(ctx), artifact_ref=pin.artifact_ref, contract_type=model)
    if value is None or value.pin() != pin:
        raise ValueError("DOCUMENTARY_RECEIPT_PIN_MISMATCH")
    return value


def _at(position):
    return TenderNativeScopeV1(kind="DOCX_BODY_PARAGRAPH_RANGE", start=position, end=position)


def _read(owner, ctx, proposal, review):
    """Read only immutable issuer attachments, never adopt a prior session's date decision."""
    binding = _load(owner._store, ctx, review.issuer_binding, TenderOfficialNoticeDateBindingV1)
    if (binding.actor_id != ctx.user_id or binding.publisher_hashes[1] != proposal.source_hash
            or binding.session_ref == owner._session):
        raise ValueError("ISSUER_COMPARATOR_SCOPE_MISMATCH")
    prior = _load(owner._store, ctx, binding.proposal_record, TenderReviewRecordV1)
    if (prior.session_ref != binding.session_ref or prior.recorded_by != binding.actor_id
            or prior.exact_quote != proposal.exact_quote):
        raise ValueError("ISSUER_COMPARATOR_RECORD_MISMATCH")
    notice = replay_official_tender_pair(
        urls=binding.publisher_urls,
        sources=_owner_bytes(owner, ctx, binding.publisher_artifacts, binding.publisher_hashes),
        previous=proposal.exact_quote, proposed=prior.proposed_replacement,
    )
    if notice.project_id != binding.project_id or notice.published_day != binding.publication_day.isoformat():
        raise ValueError("ISSUER_NOTICE_REPLAY_MISMATCH")

    sources = {s.artifact: s.content_hash for s in review.sources}
    cited = {pin for reading in review.project for pin in reading.sources}
    if not sources or len(sources) != len(review.sources) or set(sources) != cited:
        raise ValueError("DOCUMENTARY_SUPPORT_MISMATCH")
    _owner_bytes(owner, ctx, tuple(sources), tuple(sources.values()))
    return binding.publication_day, prior.proposed_replacement


def _paragraphs(review, identity, document, ir):
    positions = {review.demand, review.contract, review.guidance, review.scoring}
    if len(positions) != 4:
        raise ValueError("DISTINCT_PROOF_SOURCES_REQUIRED")
    for reading in review.project:
        positions.update(reading.paragraphs)
    result = {}
    for n in sorted(positions):
        row, = project(identity, document, ir, _at(n))
        if not row.occurrence or not row.text.strip():
            raise ValueError("DOCUMENTARY_PARAGRAPH_MISSING")
        result[n] = row.text
    return result


def _unchanged(review, rows, previous, position, proposal):
    if position in (review.demand, review.contract, review.guidance, review.scoring):
        raise ValueError("DISTINCT_PROOF_SOURCES_REQUIRED")
    if position in previous:
        if previous[position] != proposal.exact_quote or rows[position] != proposal.proposed_replacement:
            raise ValueError("DOCUMENTARY_OCCURRENCE_MISMATCH")
        previous = {**previous, position: rows[position]}
    if rows != previous:
        raise ValueError("DOCUMENTARY_PARAGRAPH_MISMATCH")


# Only the reviewed project attributes may be supplied. Both defects and the
# hypothetical setting are derived independently of the Actor and evaluator.
PROJECT_FIELDS = frozenset((
    "condition.kind", "condition.proof_basis", "condition.regime_subject", "condition.setter_role",
    "condition.tendering_procedure_used", "funding.examined_component", "project.actual_procurement_method",
    "project.construction_relationship", "project.public_purchase_record", "project.purchaser_institution_kind",
))


def _values(review, schema, plan, original, candidate, issuer, day, paragraphs):
    values = {r.fact_ref: r.value for r in review.project}
    if (len(values) != len(review.project) or set(values) != PROJECT_FIELDS
            or set(Projection.required_fact_refs(plan)) != PROJECT_FIELDS | {
                FIT, NEXUS, "condition.was_set", "condition.date_set"}):
        raise ValueError("DOCUMENTARY_PROFILE_MISMATCH")
    if (values["condition.kind"] != "TECHNICAL" or values["condition.proof_basis"] != "ADDED_CONDITION"
            or values["condition.setter_role"] != "PURCHASER"
            or values["condition.regime_subject"] != "ORDINARY_PURCHASE"
            or values["project.construction_relationship"] != "OTHER"):
        raise ValueError("DOCUMENTARY_CONDITION_OUT_OF_SCOPE")
    values.update(compare_proof(review.comparison, original=original, candidate=candidate, issuer=issuer,
        demand=paragraphs[review.demand], contract=paragraphs[review.contract], guidance=paragraphs[review.guidance]))
    values["condition.date_set"] = day.isoformat()
    values["condition.was_set"] = True
    definitions = {d.fact_ref: d for d in schema.fact_definitions}
    if any(k not in definitions or not definitions[k].accepts_value(v) for k, v in values.items()):
        raise ValueError("DOCUMENTARY_DEFINITION_MISMATCH")
    return values


def _resolve(owner, ctx, observation, proposal, prepared, identity, document, schema, plan):
    """Rebuild the input facts from signed custody and the two independent case readings."""
    review = observation.review
    preparation = ArtifactPinV1(artifact_kind="workspace_artifact_preparation",
        artifact_ref=prepared.preparation_ref, artifact_hash=prepared.preparation_hash)
    if ((observation.session_ref, observation.actor_id, observation.proposal, observation.preparation) !=
            (owner._session, ctx.user_id, proposal.pin(), preparation)
            or observation.target != prepared.artifact_pin
            or proposal.proposed_replacement != review.comparison.objective + review.comparison.candidate_proof):
        raise ValueError("DOCUMENTARY_DRAFT_BINDING_MISMATCH")
    graph, _, occurrence = Projection.resolve_subject(store=owner._store, subject_binding=observation.subject)
    if (graph.state != "ADMITTED" or graph.world.source_graph != observation.preparation
            or occurrence.selector.exact_quote != proposal.proposed_replacement
            or occurrence.source_hash != identity.source_hash
            or observation.subject.canonical_source_ir != prepared.canonical_source_ir_pin):
        raise ValueError("DOCUMENTARY_TARGET_MISMATCH")
    paragraphs = _paragraphs(review, identity, document, prepared.canonical_source_ir_pin)
    if tuple(paragraphs.items()) != observation.paragraphs:
        raise ValueError("DOCUMENTARY_PARAGRAPH_MISMATCH")
    day, issuer = _read(owner, ctx, proposal, review)
    if day != observation.assumed_day:
        raise ValueError("DOCUMENTARY_REVIEW_DAY_MISMATCH")
    values = _values(review, schema, plan, proposal.exact_quote, occurrence.selector.exact_quote, issuer, day, paragraphs)
    return _projection(observation, values, schema, plan)


def _projection(observation, values, schema, plan):
    scope = dict(organization_id=observation.organization_id, workspace_id=observation.workspace_id)
    evidence = observation.subject.occurrence_evidence
    facts = ObservedFactsV1.create(**scope, facts=values, evidence_refs=(evidence.artifact_ref,),
                                   frozen_at=observation.reviewed_at)
    required = Projection.required_fact_refs(plan)
    digest = sha256(Path(__file__).read_bytes()).hexdigest()
    receipt = TenderObservedFactsProjectionReceiptV1.create(
        **scope, compiled_plan=Projection._plan_pin(plan), normative_schema=Projection._schema_pin(schema),
        target_evidence=(evidence,), sensor_contracts=(), observation_receipts=(observation.pin(),),
        required_fact_refs=required, unresolved_fact_refs=tuple(set(required) - set(values)),
        observed_facts=Projection._facts_pin(facts), subject_binding=observation.subject,
        frozen_at=observation.reviewed_at, projector=ArtifactPinV1(
            artifact_kind="tender_proof_projector", artifact_ref="tender-proof-projector:v1:" + digest,
            artifact_hash="sha256:" + digest),
    )
    return facts, receipt


def _reviewer(owner, ctx):
    import os

    if os.environ.get("SEMANTIER_ENVIRONMENT") != "development":
        raise PermissionError("DOCUMENTARY_DEVELOPMENT_REVIEW_REQUIRED")
    owner._scope(ctx)
    actor = RuntimeContextDTO(**_scope(ctx), actor_id=ctx.user_id, session_id=owner._session)
    owner._artifacts._authority.require_current_actor(actor_context=actor, authorization_class="TENANT_ADMIN")
    return actor


def _operation(ctx, session, proposal, review):
    payload = dict(session=session, proposal=proposal.model_dump(mode="json"), review=review.model_dump(mode="json"))
    digest = "sha256:" + content_hash(payload)
    return dict(**_scope(ctx), actor_ref=ctx.user_id, operation="REVIEW_TENDER_PROOF",
                request_id=digest, request_hash=digest)


def _admit(owner, actor, command, identity, document, check):
    from services.tender_decision_context_formation_service import TenderDecisionContextFormationService

    positions = project(identity, document, command.canonical_source_ir_pin, command.scope, evidence_role="target")
    graph = TenderDecisionContextFormationService(
        build_store=owner._store, authority_resolver=owner._artifacts._authority,
    ).admit_document(actor_context=actor, command=command, positions=positions, verify_target=check)
    assertion, = graph.assertions
    witness, = assertion.evidence
    return TenderFactSubjectBindingV1(
        organization_id=actor.organization_id, workspace_id=actor.workspace_id,
        context_graph=graph.pin(), actor_node_ref=assertion.subject_ref, condition_node_ref=assertion.object_ref,
        association_assertion_ref=assertion.assertion_id,
        association_assertion_hash="sha256:" + content_hash(assertion.model_dump(mode="json")),
        occurrence_evidence=witness, source_ref=identity.source_identity_ref, source_hash=identity.source_hash,
        selector_hash=positions[0].occurrence.evidence.selector_hash, canonical_source_ir=command.canonical_source_ir_pin,
    )


def _authored_line(answer, replacement):
    return answer.count(replacement) == 1 and any(
        line.removeprefix("> ") == replacement for line in answer.splitlines())


def retain_proof_review(owner, *, ctx, review: ProofReviewV1, cursor_ref: str,
                        expected_material_context_revision: int, target_artifact_pin: ArtifactPinV1,
                        preparation_pin: ArtifactPinV1, proposal_record_pin: ArtifactPinV1) -> ArtifactPinV1:
    """Capture attributable DEV evidence for the existing proposal. Never bind or publish a draft."""
    from agents.core_decision_context import read_document_decision_result
    from services.normative_schema_production_service import NormativeSchemaProductionService
    from services.ontology_admission_service import OntologyAdmissionService

    actor = _reviewer(owner, ctx)
    review = ProofReviewV1.model_validate(review.model_dump(mode="json"))
    inputs = dict(ctx=ctx, cursor_ref=cursor_ref, expected_material_context_revision=expected_material_context_revision,
                  target_artifact_pin=target_artifact_pin, preparation_pin=preparation_pin,
                  proposal_record_pin=proposal_record_pin)
    _, original, proposal = owner._current_draft_proposal(**inputs)
    position = owner._proposal_position(original[3], original[2], proposal)
    result = read_document_decision_result(ctx, store=owner._store, session_id=owner._session,
        basis_pin=review.original_decision, preparation_pin=preparation_pin, formation_pin=None,
        continuation_cursor=(cursor_ref, expected_material_context_revision))
    if (result.continuation is None or result.continuation.assertion_ids != (f"paragraph:{position}",)
            or not _authored_line(result.answer, proposal.proposed_replacement)):
        raise ValueError("EXACT_DECISION_PROPOSAL_REQUIRED")
    release = dict(store=owner._store, **_scope(ctx), release_pin=review.release, permit_experimental_advisory=False)
    _, _, build, _, plan = OntologyAdmissionService.resolve_admitted_release(**release)
    schema_pin, = (p for p in build.child_artifacts if p.artifact_kind == "normative_schema_contract")
    schema, _ = NormativeSchemaProductionService.read_persisted(store=owner._store, **_scope(ctx), schema_pin=schema_pin)

    def check():
        _reviewer(owner, ctx)
        owner._current_draft_proposal(**inputs)
        OntologyAdmissionService.resolve_admitted_release(**release)

    staged = owner.prepare_exact_draft_successor(**inputs)
    target = staged["draft_artifact_pin"]
    preparation = staged["draft_preparation_pin"]
    prepared = owner._preparation.resolve(ctx=ctx, artifact_pin=target, preparation_pin=preparation,
                                          purpose="RUNTIME_TARGET")
    identity, document = owner._preparation.resolve_runtime_target(ctx=ctx, artifact_pin=target,
                                                                  preparation_pin=preparation)
    exact = owner._successor_item(original, proposal, identity, document, prepared)
    operation = _operation(ctx, owner._session, proposal_record_pin, review)
    prior = owner._store.get_operation_result(**operation, artifact_kind="tender_observed_facts_projection_receipt")
    if prior is not None:
        projection = _load(owner._store, ctx, prior, TenderObservedFactsProjectionReceiptV1)
        retained = owner._store.get(**_scope(ctx), artifact_ref=projection.observed_facts.artifact_ref,
                                    contract_type=ObservedFactsV1)
        replay_proof_review(owner, ctx, projection, retained, review.release, prepared, identity, document, schema, plan)
        check()
        return prior

    day, issuer = _read(owner, ctx, proposal, review)
    paragraphs = _paragraphs(review, identity, document, prepared.canonical_source_ir_pin)
    previous = _paragraphs(review, original[2], original[3], original[1].canonical_source_ir_pin)
    _unchanged(review, paragraphs, previous, position, proposal)
    values = _values(review, schema, plan, proposal.exact_quote, exact["exact_quote"], issuer, day, paragraphs)
    command = TenderDocumentDecisionContextCommandV1(
        schema_version="tender_document_decision_context_command.v1", mode="DOCUMENT_DECISION_CONTEXT",
        cursor_ref=cursor_ref, expected_material_context_revision=expected_material_context_revision,
        target_artifact_pin=target, preparation_pin=preparation, source_identity_ref=identity.source_identity_ref,
        source_hash=identity.source_hash, source_version=identity.source_version,
        canonical_source_ir_pin=prepared.canonical_source_ir_pin, scope=_at(position),
        intent="PROPOSED_ON_NOTICE_DAY",
    )
    subject = _admit(owner, actor, command, identity, document, check)
    if subject.selector_hash != exact["subject"]["selector_hash"]:
        raise ValueError("DOCUMENTARY_OCCURRENCE_MISMATCH")
    observation = TenderProofObservationV1.create(
        **_scope(ctx), actor_id=ctx.user_id, session_ref=owner._session, proposal=proposal.pin(),
        target=target, preparation=preparation, subject=subject, review=review, paragraphs=tuple(paragraphs.items()),
        assumed_day=day, reviewed_at=datetime.now(timezone.utc))
    Projection.resolve_subject(store=owner._store, subject_binding=subject)
    facts, projection = _projection(observation, values, schema, plan)
    return owner._store.put_many_with_operation_result(
        **operation, artifacts=(observation, facts, projection), result_pin=projection.pin(), verify_before_commit=check,
    )


def replay_proof_review(owner, ctx, projection, retained, release, prepared, identity, document, schema, plan):
    """Require the actual attributed operation and independently rebuild the exact projection."""
    _reviewer(owner, ctx)
    pin, = projection.observation_receipts
    observation = _load(owner._store, ctx, pin, TenderProofObservationV1)
    operation = _operation(ctx, owner._session, observation.proposal, observation.review)
    if (observation.review.release != release or owner._store.get_operation_result(
            **operation, artifact_kind="tender_observed_facts_projection_receipt") != projection.pin()):
        raise ValueError("DOCUMENTARY_REVIEW_OPERATION_MISMATCH")
    proposal = owner.get_record(ctx=ctx, pin=observation.proposal)
    if _resolve(owner, ctx, observation, proposal, prepared, identity, document, schema, plan) != (retained, projection):
        raise ValueError("DOCUMENTARY_REVIEW_REPLAY_MISMATCH")
    return observation

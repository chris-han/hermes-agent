"""Replay exact registered occurrences against the full proposal GraphIntent."""

import json
from datetime import datetime
import re

from contracts.canonical_source_ir import SourceBlock, SourceMap, SourceMapping, Transformation, content_hash, source_block_identity
from contracts.ontology_certification import NormativeAuthorityDependencySetV1
from contracts.profile_relation_type_proposal import ProfileRelationTypeProposalV1
from contracts.source_scoped_occurrence import RegisteredOccurrenceAssessment, RegisteredOccurrenceDraft
from eos.legal_text_normalization import generate_legal_section_anchors
from semantier.knowledge_feature_packs.canonical_source_ir_adapter import resolve_unique_mapping
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref
from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_for_block
from services.law_provision_witness_service import LawProvisionWitnessService


def _claim_rows(intent):
    for field in ("material_dimensions", "unresolved_questions"):
        for row in intent.as_dict()[field]:
            payload = {key: value for key, value in row.items() if key != "evidence_refs"}
            yield content_hash(dict(field=field, row=payload)), row


def _block_alias(block_id):
    return "evidence:canonical-block:" + block_id.removeprefix("sha256:")


def _relation_endpoints(primary):
    endpoints = {*primary.source_types, *primary.target_types}
    if len({name.lower() for name in endpoints}) != len(endpoints):
        raise ValueError("case-folding would merge two retained GraphIntent types")
    return tuple(sorted(name.lower() for name in primary.source_types)), tuple(sorted(name.lower() for name in primary.target_types))


def verify_bound_relation(intent, proposal, profile):
    primary = intent.primary_relationship
    relation = proposal.proposed_relation_type
    if proposal.required_lifecycle == "existing_profile_relation_source_qualification":
        binding = profile["graph_intent_catalog"]["relation_admission_bindings"].get(primary.type_id)
        if (binding != relation.relation_type_id or relation.lifecycle_state != "admitted"
                or relation.model_dump(mode="json", by_alias=True) not in profile["knowledge_relation_catalog"]["relationTypes"]):
            raise ValueError("registered occurrence proof does not reuse the exact admitted profile relation")
        return
    source, target = _relation_endpoints(primary)
    if (relation.relation_type_id != relation.namespace + "." + primary.type_id.lower()
            or relation.source_type_refs != source or relation.target_type_refs != target
            or relation.symmetric or relation.transitive is not False or relation.inverse_relation_type_id is not None):
        raise ValueError("scoped relation is outside the retained GraphIntent mapping")


def _proposal_refs(proposal):
    refs = {ref.evidence_ref: ref for ref in proposal.evidence_refs}
    refs.update({_block_alias(ref.provenance["source_block_id"]): ref for ref in proposal.evidence_refs})
    return refs


def _propose_exact_relation(*, request, context, competency, discovery, prepared_at):
    intents = discovery.graph_intent_store
    intent = intents.get(competency.graph_intent_brief_ref, graph_intent_hash=competency.graph_intent_brief_hash)
    registry = discovery.profile_registry
    profile = registry.resolve(request.profile_ref)
    if profile.content_hash != request.profile_hash:
        raise ValueError("registered occurrence profile pin mismatch")
    catalog = registry.knowledge_relation_catalog(profile.profile_id)
    binding = intent.source_binding
    source, document = intents.resolve_evidence_source(source_identity_ref=binding.source_identity_ref,
        canonical_source_ir_ref=binding.canonical_source_ir_ref, canonical_source_ir_hash=binding.canonical_source_ir_hash)
    primary = intent.primary_relationship
    kind = intent.preferred_representation.kind
    if kind not in {"frame", "binary_relation"}:
        raise ValueError("registered occurrence relation representation is unsupported")
    selected = {fragment.proposal_evidence_ref for item in request.occurrences for fragment in (item, *item.continuations)}
    by_alias = {_block_alias(block.block_id): block for block in document.blocks}
    if not selected.issubset(by_alias):
        raise ValueError("registered occurrence requires exact canonical block citations")
    refs = []
    for key in sorted(selected):
        ref = evidence_ref_for_block(document, by_alias[key], source_identity=source, created_at=source.created_at)
        refs.append(ref.model_copy(update={"provenance": {**ref.provenance,
            "canonical_source_ir_ref": binding.canonical_source_ir_ref, "canonical_source_ir_hash": binding.canonical_source_ir_hash}}))
    profile_data = registry.profile_payload(profile.profile_id, expected_profile_hash=profile.content_hash)
    bound = profile_data["graph_intent_catalog"]["relation_admission_bindings"].get(primary.type_id)
    if bound:
        proposal, = (relation for relation in catalog["relationTypes"] if relation["relationTypeId"] == bound)
    else:
        source_refs, target_refs = _relation_endpoints(primary)
        proposal = dict(relationTypeId=catalog["namespace"] + "." + primary.type_id.lower(),
            familyId="semantic", namespace=catalog["namespace"], definitionScope="profile_defined",
            displayName=primary.type_id, description=primary.semantic_description,
            representationKind="frame_role" if kind == "frame" else "binary_edge",
            projectionShape="frame" if kind == "frame" else "binary",
            sourceTypeRefs=source_refs, targetTypeRefs=target_refs, sourceRoleRefs=primary.source_role_refs,
            targetRoleRefs=primary.target_role_refs, directed=primary.direction != "undirected",
            symmetric=False, transitive=False, inverseRelationTypeId=None, aliases=(), lifecycleState="proposed")
    return discovery.propose_profile_relation_type(
        graph_intent_ref=intent.graph_intent_id, graph_intent_hash=intent.graph_intent_hash,
        profile_id=profile.profile_id, profile_hash=profile.content_hash,
        profile_relation_catalog_hash=profile.knowledge_relation_catalog_hash,
        taxonomy_ref=catalog["taxonomyRef"], taxonomy_hash=catalog["taxonomyHash"],
        relation_type_proposal=proposal, evidence_refs=tuple(sorted(refs, key=lambda ref: ref.evidence_ref)),
        proposal_origin="system", actor_ref=f"user:{context.user_id}",
        occurred_at=prepared_at.isoformat(), reuse_admitted_relation=bool(bound))["relation_type_proposal"]


def _anchors(parent, section, registration, block, locator, proof):
    if (section["version_id"] != registration["version_id"] or not locator.native_id
            or not isinstance(block.content, str)
            or not proof.start_offset < proof.end_offset <= len(block.content)):
        raise ValueError("registered occurrence offsets or version mismatch")
    anchor = json.loads(section["anchor_json"])
    raw = block.content[proof.start_offset:proof.end_offset]
    derived = dict(source_sha256=locator.source_hash, source_version_id=registration["version_id"],
        source_artifact_id=registration["artifact_id"], source_artifact_hash=registration["artifact_hash"][7:],
        native_locator={"native_id": locator.native_id}, start_offset=proof.start_offset,
        end_offset=proof.end_offset, exact_quote=raw)
    for key, value in derived.items():
        if key == "native_locator":
            retained_id = (anchor.get(key) or {}).get("native_id")
            if retained_id is not None and retained_id != locator.native_id:
                raise ValueError("registered occurrence native locator mismatch")
        elif key in anchor and anchor[key] is not None and anchor[key] != value:
            raise ValueError("registered occurrence retained anchor mismatch")
    # Projection checks normalized article text against the registry's text pin.
    # Offsets supplement the retained row in memory and do not mutate Legal Corpus.
    anchored = {**section, "anchor_json": json.dumps({**anchor, **derived})}
    return raw, LawProvisionWitnessService.project_registered_article(
        parent, parent_ir_hash=content_hash(parent.model_dump(mode="json", by_alias=True)), section=anchored)


def _project_slices(parent, section, registration, slices):
    """Project a registered provision spanning consecutive native PDF blocks."""
    block, locator, proof, _ = slices[0]
    if len(slices) == 1:
        return _anchors(parent, section, registration, block, locator, proof)[1]
    index = re.fullmatch(r"article_(\d{3,})", section["stable_locator"], re.ASCII)
    if section["version_id"] != registration["version_id"] or section["section_type"] != "article" or not index:
        raise ValueError("registered occurrence article/version mismatch")
    for (left, _, left_pin, _), (right, _, right_pin, _) in zip(slices, slices[1:]):
        if (right.ordinal != left.ordinal + 1 or left.content[left_pin.end_offset:].strip()
                or right.content[:right_pin.start_offset].strip()):
            raise ValueError("registered occurrence uses noncontiguous native slices")
    anchors = generate_legal_section_anchors("\n".join(row[3] for row in slices), preceding_articles=int(index[1]) - 1)
    articles = [item for item in anchors if item.section_type == "article"]
    registered_anchor = json.loads(section["anchor_json"])
    if (len(articles) != 1 or articles[0].stable_locator != section["stable_locator"]
            or articles[0].text_hash != section["text_hash"] or articles[0].local_hash != section["local_hash"]
            or registered_anchor.get("retained_text") != articles[0].text):
        raise ValueError("registered occurrence combined article text mismatch")
    native = [dict(block_id=b.block_id, start_offset=p.start_offset, end_offset=p.end_offset,
        locator=location.model_dump(mode="json", by_alias=True), exact_quote=raw) for b, location, p, raw in slices]
    if registered_anchor.get("native_locator") or registered_anchor.get("exact_quote"):
        raise ValueError("multi-slice occurrence conflicts with a retained single native anchor")
    provenance = dict(parent_ir_hash=content_hash(parent.model_dump(mode="json", by_alias=True)),
        registered_section_id=section["section_id"], registered_article_locator=section["stable_locator"],
        registered_native_slices=native)
    locators, blocks = [], []
    for ordinal, item in enumerate(anchors):
        kind = "legal_" + item.section_type
        projected = locator.model_copy(update={"format": None, "section_id": item.stable_locator,
            "native_id": "registered-occurrence:" + content_hash(native)[7:], "native_metadata": provenance})
        block_id = source_block_identity(locator.source_hash, projected, kind)
        blocks.append(SourceBlock(block_id=block_id, block_type=kind, content=item.text, ordinal=ordinal,
            content_hash=content_hash(item.text), structure={"sectionType": item.section_type, "stableLocator": item.stable_locator}))
        locators.append(SourceMapping(block_ids=[block_id], source_locators=[projected],
            transformation=Transformation(kind="structural_normalization", transform_ref="registered_legal_article_fragments.v1")))
    return parent.model_copy(update={"blocks": blocks, "source_map": SourceMap(mappings=locators), "assets": []})


def _resolve_slices(document, proposal_refs, canonical_blocks, proof, source_hash):
    slices, evidence = [], []
    for fragment in (proof, *proof.continuations):
        ref = proposal_refs.get(fragment.proposal_evidence_ref)
        if ref is None or resolve_evidence_ref(ref, document, selector_hash=ref.selector_hash).status != "exact":
            raise ValueError("registered occurrence requires an exact proposal citation")
        block = canonical_blocks[ref.provenance["source_block_id"]]
        locator = resolve_unique_mapping(document, block.block_id)
        if (locator.source_hash != source_hash or not locator.native_id or not isinstance(block.content, str)
                or not fragment.start_offset < fragment.end_offset <= len(block.content)):
            raise ValueError("registered occurrence slice offsets or source mismatch")
        raw = block.content[fragment.start_offset:fragment.end_offset]
        if raw not in ref.selector.exact_quote:
            raise ValueError("registered occurrence outside proposal quotation")
        slices.append((block, locator, fragment, raw))
        evidence.append(dict(proposal_evidence=ref.model_dump(mode="json"), source_block_hash=block.content_hash,
            start_offset=fragment.start_offset, end_offset=fragment.end_offset, exact_quote=raw,
            native_locator=locator.model_dump(mode="json", by_alias=True)))
    return slices, evidence


def replay_registered_occurrences(*, owner, proposal, intent, document, registration, chain, assessments):
    """Bind each material citation to an exact, reviewed provision from the same source."""
    proofs = [RegisteredOccurrenceAssessment.model_validate(item) for item in assessments]
    ids = [proof.section_id for proof in proofs]
    if (len(ids) < 2 or len(set(ids)) != len(ids)
            or ids != list(registration["section_ids"])
            or ids != [row["section_id"] for row in chain["sections"]]
            or len({p.assessment_hash for p in proofs}) != len(proofs)):
        raise ValueError("registered occurrence set must match all selected sections in order")
    canonical_blocks = {block.block_id: block for block in document.blocks}
    proposal_refs = _proposal_refs(proposal)
    aliases = {name: ref.provenance["source_block_id"] for name, ref in proposal_refs.items()}
    aliases.update({_block_alias(block_id): block_id for block_id in canonical_blocks})
    claims = dict(_claim_rows(intent))
    expected = {(claim, aliases[ref]) for claim, row in claims.items() for ref in row.get("evidence_refs", ())
                if ref in aliases}
    if sum(len(row.get("evidence_refs", ())) for row in claims.values()) != len(expected):
        raise ValueError("unresolved or duplicate parent material citation")
    # Each material row needs source evidence in a claimed multi-occurrence proof.
    if not claims or {claim for claim, _ in expected} != claims.keys():
        raise ValueError("full GraphIntent material evidence required")

    entries, reviews, covered = [], [], set()
    first = owner.witness
    for proof, section in zip(proofs, chain["sections"], strict=True):
        slices, evidence = _resolve_slices(document, proposal_refs, canonical_blocks, proof, first.source.source_hash)
        projected = _project_slices(document, section, registration, slices)
        local_intent = owner.intents.get(proof.intent_ref, graph_intent_hash=proof.intent_hash)
        if (local_intent.primary_relationship != intent.primary_relationship
                or local_intent.preferred_representation != intent.preferred_representation
                or local_intent.source_role_interpretation != intent.source_role_interpretation):
            raise ValueError("occurrence changes the parent relationship, representation or roles")
        binding = local_intent.source_binding
        source, native = owner.intents.resolve_evidence_source(source_identity_ref=binding.source_identity_ref,
            canonical_source_ir_ref=binding.canonical_source_ir_ref, canonical_source_ir_hash=binding.canonical_source_ir_hash)
        if (source != first.source or native != projected
                or any(value != intent.source_binding.as_dict()[key] for key, value in binding.as_dict().items()
                       if key not in {"canonical_source_ir_ref", "canonical_source_ir_hash"})):
            raise ValueError("occurrence projection outside the exact registered source")
        witness = LawProvisionWitnessService(first.root, source_identity=source, document=native,
            graph_intent=local_intent, profile_id=first.profile_id, profile_hash=first.profile_hash,
            grounding_db_path=first.grounding._db_path)
        assessment = witness.replay_source_local(proof.assessment_hash, review_event_ref=proof.review_ref)
        if assessment.outcome != "PASS" or assessment.material_mismatches or assessment.unresolved_coverage:
            raise ValueError("reviewed registered occurrence fidelity PASS required")
        span = witness._load("spans", assessment.span_hash)
        text = witness.reconstruct(span)
        if content_hash({"text": text})[7:] != section["text_hash"]:
            raise ValueError("registered occurrence span text mismatch")
        local_refs = {member.evidence.evidence_ref for member in span.members if member.use == "provision_text"}
        for claim, row in _claim_rows(local_intent):
            # A retained dimension is credited only where its own probe passed
            # and its citation resolves to the provision reconstructed above.
            dimension = row.get("type_id")
            support = {(claim, block.block_id) for block, _, _, _ in slices} & expected
            if (not support or not row.get("evidence_refs")
                    or not set(row["evidence_refs"]).issubset(local_refs)
                    or dimension not in assessment.coverage
                    or assessment.coverage[dimension].state != "COVERED"):
                raise ValueError("registered occurrence material coverage mismatch")
            covered.update(support)
        review = witness._verify_review("source-local", proof.assessment_hash, proof.review_ref)
        reviews.append(dict(event_ref=review["event_id"], event_hash=review["event_hash"],
            actor_ref=review["actor_ref"], reviewer_kind=review["downstream_outcome"]["reviewer_kind"]))
        entries.append(dict(section_id=proof.section_id, **evidence[0],
            **({"continuations": evidence[1:]} if len(evidence) > 1 else {}),
            normalized_text_hash=span.complete_text_hash, native_span=span.model_dump(mode="json"),
            unresolved_states=assessment.unresolved_states,
            observed_semantics=assessment.observed_semantics.model_dump(mode="json")))
    if covered != expected:
        raise ValueError("registered occurrences leave material citations uncovered")
    return entries, reviews


def qualify_retained_occurrences(*, request, context, competency, discovery, build_store,
                                authority_pin, legal_store, prepared_at):
    """Produce DEV assurance through the existing owners for the current journey."""
    from services.dev_source_local_schema_eligibility import DevSourceLocalSchemaEligibilityService
    from services.tender_experimental_scope import require_occurrence_assurance_scope

    scope = dict(organization_id=context.organization_id, workspace_id=context.workspace_id)
    authority = build_store.get(**scope, artifact_ref=authority_pin.artifact_ref,
        contract_type=NormativeAuthorityDependencySetV1)
    if (authority is None or authority.set_hash != authority_pin.artifact_hash
            or (authority.boundary_ref, authority.boundary_hash) != (competency.boundary_ref, competency.boundary_hash)):
        raise ValueError("registered occurrence authority binding mismatch")
    intents = discovery.graph_intent_store
    parent = intents.get(competency.graph_intent_brief_ref, graph_intent_hash=competency.graph_intent_brief_hash)
    parent_binding = parent.source_binding
    deps = [dep for dep in authority.dependencies if dep.source_content_hash == parent_binding.source_hash]
    if len(deps) != 1:
        raise ValueError("one exact registered occurrence source dependency required")
    dep, = deps
    registration = dict(source_id=dep.source_id, version_id=dep.version_id, artifact_id=dep.artifact_id,
        artifact_hash=dep.artifact_hash, section_ids=[row.section_id for row in request.occurrences])
    if dep.experimental_review_hash:
        registration["experimental_review_hash"] = dep.experimental_review_hash
    require_occurrence_assurance_scope(context, **scope, source_hash=parent_binding.source_hash, registration=registration)
    # Establish current same-scope registration before any proposal or assessment is persisted.
    chain = legal_store.resolve_certification_source_evidence(**scope, **registration)
    proposal = ProfileRelationTypeProposalV1.model_validate(discovery.profile_relation_type_proposal_store.get(
        organization_id=context.organization_id, proposal_ref=request.proposal_ref, proposal_hash=request.proposal_hash)
        if request.proposal_ref is not None else _propose_exact_relation(
            request=request, context=context, competency=competency, discovery=discovery, prepared_at=prepared_at))
    graph = proposal.graph_intent_binding
    if ((proposal.organization_id, proposal.workspace_id) != (context.organization_id, context.workspace_id)
            or (graph["graph_intent_ref"], graph["graph_intent_hash"]) !=
                (competency.graph_intent_brief_ref, competency.graph_intent_brief_hash)
            or proposal.source_binding != parent_binding.as_dict()):
        raise ValueError("registered occurrence proposal outside current competency")
    profile = discovery.profile_registry.resolve(proposal.predecessor_binding["profile_ref"])
    occurrences = request.occurrences
    if any(isinstance(item, RegisteredOccurrenceDraft) for item in occurrences):
        from services.source_scoped_occurrence_production import produce_occurrence_assessment

        source, document = intents.resolve_evidence_source(source_identity_ref=parent_binding.source_identity_ref,
            canonical_source_ir_ref=parent_binding.canonical_source_ir_ref,
            canonical_source_ir_hash=parent_binding.canonical_source_ir_hash)
        occurrences = tuple(produce_occurrence_assessment(draft=item, source=source, parent=parent,
            document=document, proposal=proposal, profile=profile, intents=intents, section=section,
            registration=registration, context=context, outline_rationale=request.rationale, evaluated_at=prepared_at)
            if isinstance(item, RegisteredOccurrenceDraft) else item
            for item, section in zip(occurrences, chain["sections"], strict=True))
    first = occurrences[0]
    intent = intents.get(first.intent_ref, graph_intent_hash=first.intent_hash)
    binding = intent.source_binding
    source, document = intents.resolve_evidence_source(source_identity_ref=binding.source_identity_ref,
        canonical_source_ir_ref=binding.canonical_source_ir_ref, canonical_source_ir_hash=binding.canonical_source_ir_hash)
    witness = LawProvisionWitnessService(context.workspace_root, source_identity=source, document=document,
        graph_intent=intent, profile_id=profile.profile_id, profile_hash=profile.content_hash,
        grounding_db_path=intents.source_registry._db_path)
    first_review = witness._verify_review("source-local", first.assessment_hash, first.review_ref)
    if (first_review["downstream_outcome"]["reviewer_kind"] != "delegated_ai"
            or not first_review["actor_ref"].startswith("agent:")):
        raise ValueError("attributed delegated occurrence assurance required")
    # The request and its immutable review are stable across retries.
    reviews = [witness.grounding.get_learning_event(item.review_ref) for item in occurrences]
    if any(event is None for event in reviews):
        raise ValueError("registered occurrence review unavailable")
    produced_at = max(prepared_at, *(datetime.fromisoformat(event["occurred_at"].replace("Z", "+00:00"))
                                    for event in reviews))
    owner = DevSourceLocalSchemaEligibilityService(discovery_service=discovery, assessment_owner=witness)
    return owner.qualify(context=context, proposal_ref=proposal.proposal_ref, proposal_hash=proposal.proposal_hash,
        assessment_hash=first.assessment_hash, assessment_review_ref=first.review_ref,
        legal_store=legal_store, registration=registration,
        occurrence_assessments=[item.model_dump(mode="json") for item in occurrences],
        author_ref=first_review["actor_ref"], produced_at=produced_at, reviewer_kind="delegated_ai",
        rationale=request.rationale, dimension_coverage=request.dimension_coverage).content_hash

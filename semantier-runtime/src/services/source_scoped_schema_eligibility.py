"""Bounded extension of existing law-provision/proposal governance owners.

Authenticated callers own authorization and authentic reviewer attribution, as in
LawProvisionWitnessService. No route accepts a caller-supplied eligibility record.
Historical source-local owner/contract bytes deliberately remain untouched.
"""
from datetime import datetime, timezone
import json
from pathlib import Path

from contracts.canonical_source_ir import content_hash as canonical_hash
from contracts.knowledge_feature_pack import HumanDecision, HumanLabel, LearningEventEnvelope, LearningEventType
from contracts.profile_relation_type_proposal import ProfileRelationTypeProposalV1
from contracts.source_scoped_schema_eligibility import SourceScopedSchemaEligibilityV1
import contracts.source_scoped_schema_eligibility as contract_module
from eos.legal_text_normalization import generate_legal_section_anchors
from services.law_provision_witness_service import LawProvisionWitnessService, _text_hash
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref
from storage.atomic_json_artifact import publish_immutable_json


# Exact deployed predecessor of the occurrence-set change. Replay still
# reconstructs every retained v1 field from its original inputs.
_SINGLE_OCCURRENCE_OWNER_HASHES = frozenset({
    "sha256:f1855ecf6cce204f12b97b9124e3885bbfbe68f9b1400e7e410de197544613aa",
    "sha256:20ef00f567eebf899a6e529cc86ebb57f97572b0b01cbc82b19c063a931aefc6",
})


_SAME_BRIDGE_PREDECESSOR = "sha256:c4facd6e75276398f8f656c76a859b046cd5a817a6f2465a4b4568fe6b635dd2"


def _unchanged_bridge_replay_owner(pins, owner_hash):
    """Historical bytes are accepted only after all original proof checks replay."""
    if owner_hash == "sha256:05791ef36c6ac9ba83308f6bd748572068f604b43dc4736a04fdebf270248751":
        # This predecessor required an explicit native binding even for a
        # previously admitted relation. Never backdate a derived occurrence.
        if pins.get("ordinary_catalog_relation"):
            section, = pins["registration_snapshot"]["sections"]
            return "native_locator" in json.loads(section["anchor_json"])
        return True
    if pins.get("ordinary_catalog_relation"):
        return False
    return owner_hash == _SAME_BRIDGE_PREDECESSOR or (
        "occurrence_assessments" not in pins and owner_hash in _SINGLE_OCCURRENCE_OWNER_HASHES
    )


def _ordinary_article_anchor(*, section, version, registration, document, proposal, assessment):
    """Recover one whole-block occurrence from a text-only registered article.

    Keep the registry snapshot intact. A partial native binding is a conflict,
    never a reason to infer replacement offsets.
    """
    from semantier.knowledge_feature_packs.canonical_source_ir_adapter import resolve_unique_mapping

    anchor = json.loads(section["anchor_json"])
    native_fields = {"source_sha256", "source_version_id", "source_artifact_id", "source_artifact_hash",
                     "native_locator", "start_offset", "end_offset", "exact_quote"}
    if native_fields <= anchor.keys():
        return anchor
    binding = proposal.source_binding
    index = anchor.get("article_index")
    if (set(anchor) != {"article_index", "article_marker", "retained_text"}
            or type(index) is not int or section["stable_locator"] != f"article_{index:03d}"
            or anchor["article_marker"] != section.get("ordinal")
            or not anchor["article_marker"] or len(proposal.evidence_refs) != 1
            or version.get("content_hash") != binding["source_hash"][7:]):
        raise ValueError("registered source occurrence or version mismatch")
    ref, = proposal.evidence_refs
    matches = [block for block in document.blocks if block.content == ref.selector.exact_quote]
    if (len(matches) != 1 or not matches[0].content
            or matches[0].block_id != ref.provenance.get("source_block_id")):
        raise ValueError("registered source requires one exact complete block")
    block, = matches
    locator = resolve_unique_mapping(document, block.block_id)
    if not anchor["retained_text"].startswith(f"第{anchor['article_marker']}条\n"):
        raise ValueError("registered source article marker mismatch")
    anchor.update(source_sha256=locator.source_hash, source_version_id=registration["version_id"],
                  source_artifact_id=registration["artifact_id"], source_artifact_hash=registration["artifact_hash"][7:],
                  native_locator={"native_id": locator.native_id}, start_offset=0, end_offset=len(block.content),
                  exact_quote=block.content)
    projected = LawProvisionWitnessService.project_registered_article(
        document, parent_ir_hash=binding["canonical_source_ir_hash"],
        section={**section, "anchor_json": json.dumps(anchor)})
    if projected != assessment:
        raise ValueError("registered source assessment projection mismatch")
    return anchor


class SourceScopedSchemaEligibilityService:
    CONTRACT = 'source_scoped_schema_eligibility.v1'

    def __init__(self, *, discovery_service, assessment_owner):
        self.discovery = discovery_service
        self.witness = assessment_owner
        self.intents = discovery_service.graph_intent_store
        if self.intents is None:
            raise ValueError('governed intent/source owner required')

    @classmethod
    def for_retained_record(cls, digest, *, context, source_registry, discovery=None):
        """Reconstruct the existing witness and discovery owners from their pinned records."""
        from pathlib import Path
        import re

        from services.graph_schema_discovery_service import GraphSchemaDiscoveryService

        if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
            raise ValueError("source-scoped eligibility hash required")
        root = Path(context.workspace_root).resolve()
        path = (root / "artifacts/law-provision-witness/v1/source-scoped-schema" / (digest[7:] + ".json")).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("scoped eligibility record unavailable")
        record = SourceScopedSchemaEligibilityV1.model_validate_json(path.read_bytes())
        if record.content_hash != digest:
            raise ValueError("scoped eligibility identity mismatch")
        pins = record.pins
        if discovery is None:
            discovery = GraphSchemaDiscoveryService(root, workspace_id=context.workspace_id,
                organization_id=context.organization_id, source_registry=source_registry)
        intents = discovery.graph_intent_store
        intent = intents.get(pins["assessment_graph_intent_ref"], graph_intent_hash=pins["assessment_graph_intent_hash"])
        binding = intent.source_binding
        identity, document = intents.resolve_evidence_source(source_identity_ref=binding.source_identity_ref,
            canonical_source_ir_ref=binding.canonical_source_ir_ref, canonical_source_ir_hash=binding.canonical_source_ir_hash)
        profile = discovery.profile_registry.resolve(pins["profile"]["profile_ref"])
        witness = LawProvisionWitnessService(root, source_identity=identity, document=document, graph_intent=intent,
            profile_id=profile.profile_id, profile_hash=profile.content_hash, grounding_db_path=source_registry._db_path)
        return cls(discovery_service=discovery, assessment_owner=witness)

    @classmethod
    def for_development_record(cls, digest, *, context, source_registry, discovery=None):
        """Load one exact DEV assurance and qualify it through the current source owner."""
        import re
        from contracts.dev_source_local_schema_eligibility import DevSourceLocalSchemaEligibilityV1
        from services.graph_schema_discovery_service import GraphSchemaDiscoveryService

        if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
            raise ValueError('development source eligibility hash required')
        root = Path(context.workspace_root).resolve()
        path = (root / 'artifacts/law-provision-witness/v1/dev-source-local-schema' /
                (digest[7:] + '.json')).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('development source eligibility record unavailable')
        assurance = DevSourceLocalSchemaEligibilityV1.model_validate_json(path.read_bytes())
        if assurance.content_hash != digest or not assurance.development_only:
            raise ValueError('development source eligibility identity mismatch')
        pins = assurance.pins
        binding = pins['assessment_source_binding']
        if (binding['organization_id'], binding['workspace_id']) != (
                context.organization_id, context.workspace_id):
            raise PermissionError('development source eligibility scope mismatch')
        if discovery is None:
            discovery = GraphSchemaDiscoveryService(root, workspace_id=context.workspace_id,
                organization_id=context.organization_id, source_registry=source_registry)
        intent = discovery.graph_intent_store.get(
            pins['assessment_graph_intent_ref'], graph_intent_hash=pins['assessment_graph_intent_hash'])
        source, document = discovery.graph_intent_store.resolve_evidence_source(
            source_identity_ref=intent.source_binding.source_identity_ref,
            canonical_source_ir_ref=intent.source_binding.canonical_source_ir_ref,
            canonical_source_ir_hash=intent.source_binding.canonical_source_ir_hash)
        profile = discovery.profile_registry.resolve(pins['profile']['profile_ref'])
        witness = LawProvisionWitnessService(root, source_identity=source, document=document,
            graph_intent=intent, profile_id=profile.profile_id, profile_hash=profile.content_hash,
            grounding_db_path=source_registry._db_path)
        owner = cls(discovery_service=discovery, assessment_owner=witness)
        return owner, owner.qualify_development_from_record(digest, context=context)

    def _path(self, digest):
        return self.witness._path('source-scoped-schema', digest)

    def _put(self, artifact):
        publish_immutable_json(self._path(artifact.content_hash), artifact.model_dump(mode='json'),
                               conflict_error='SOURCE_SCOPED_SCHEMA_IMMUTABLE_CONFLICT')
        return artifact

    def _load(self, digest):
        value = SourceScopedSchemaEligibilityV1.model_validate_json(self._path(digest).read_text())
        if value.content_hash != digest:
            raise ValueError('eligibility artifact identity mismatch')
        return value

    def propose(self, *, proposal_ref, proposal_hash, assessment_hash, assessment_review_ref,
                legal_store, registration, author_ref, produced_at):
        """Snapshot an existing legal chain; it is provenance, never legal approval."""
        from eos.legal_corpus_store import LegalCorpusStore
        if not isinstance(legal_store, LegalCorpusStore):
            raise TypeError('production LegalCorpusStore required')
        source = self.witness.source
        chain = legal_store.resolve_certification_source_evidence(
            organization_id=source.organization_id, workspace_id=source.workspace_id, **registration)
        proof = self._basis(proposal_ref=proposal_ref, proposal_hash=proposal_hash,
            assessment_hash=assessment_hash, assessment_review_ref=assessment_review_ref,
            registration=registration, chain=chain, author_ref=author_ref,
            ordinary_catalog_relation=True)
        return self._put(SourceScopedSchemaEligibilityV1.create(dict(
            schema_version=self.CONTRACT, claim_scope='exact_model_source_section_relation',
            state='REVIEW_REQUIRED', predecessor_hash=None, review_event_ref=None, review_event_hash=None,
            independent_review_required=True, author_ref=author_ref, produced_at=produced_at,
            **proof, grants_global_vocabulary=False, grants_w1_acceptance=False,
            establishes_legal_authority=False, grants_release_admission=False)))

    def _basis(self, *, proposal_ref, proposal_hash, assessment_hash, assessment_review_ref,
               registration, chain, author_ref, occurrence_assessments=None,
               ordinary_catalog_relation=False):
        o = self.witness
        source = o.source
        persisted_intent = self.intents.get(o.intent.graph_intent_id, graph_intent_hash=o.intent.graph_intent_hash)
        if persisted_intent != o.intent:
            raise ValueError('assessment intent is not the exact persisted identity')
        native_identity, native_document = self.intents.resolve_evidence_source(
            source_identity_ref=o.intent.source_binding.source_identity_ref,
            canonical_source_ir_ref=o.intent.source_binding.canonical_source_ir_ref,
            canonical_source_ir_hash=o.intent.source_binding.canonical_source_ir_hash)
        if native_identity != source or native_document != o.document:
            raise ValueError('assessment native source/IR identity mismatch')
        assessment = o.replay_source_local(assessment_hash, review_event_ref=assessment_review_ref)
        if assessment.outcome != 'PASS' or assessment.material_mismatches or assessment.unresolved_coverage:
            raise ValueError('reviewed source-local fidelity PASS required')
        review = o._verify_review('source-local', assessment_hash, assessment_review_ref)
        proposal = ProfileRelationTypeProposalV1.model_validate(
            self.discovery.profile_relation_type_proposal_store.get(
                proposal_ref=proposal_ref, proposal_hash=proposal_hash,
                organization_id=source.organization_id))
        pb = proposal.graph_intent_binding
        intent = self.intents.get(pb['graph_intent_ref'], graph_intent_hash=pb['graph_intent_hash'])
        if (intent.source_binding.as_dict() != proposal.source_binding
            or not intent.compiler_eligible or proposal.workspace_id != source.workspace_id):
            raise ValueError('proposal/intent identity mismatch')
        identity, document = self.intents.resolve_evidence_source(
            source_identity_ref=intent.source_binding.source_identity_ref,
            canonical_source_ir_ref=intent.source_binding.canonical_source_ir_ref,
            canonical_source_ir_hash=intent.source_binding.canonical_source_ir_hash)
        self.intents.source_registry._verify_source_artifact(identity)
        self.intents.verify_source_binding(intent.source_binding, source_identity=identity)
        if identity != source:
            raise ValueError('cross-source identity/version mismatch')
        left, right = intent.source_binding.as_dict(), o.intent.source_binding.as_dict()
        for key in left:
            if key not in {'canonical_source_ir_ref', 'canonical_source_ir_hash'} and left[key] != right[key]:
                raise ValueError('cross-source binding mismatch')
        pred = proposal.predecessor_binding
        registry = self.discovery.profile_registry
        profile = registry.resolve(pred['profile_ref'])
        registry.knowledge_relation_catalog(profile.profile_id, expected_profile_hash=pred['profile_hash'],
            expected_catalog_hash=pred['profile_relation_catalog_hash'])
        if (o.profile_id, o.profile_hash) != (profile.profile_id, profile.content_hash):
            raise ValueError('assessment/proposal profile mismatch')
        if (pred['taxonomy_ref'], pred['taxonomy_hash']) != (o.taxonomy.taxonomy_ref, o.taxonomy.taxonomy_hash):
            raise ValueError('proposal taxonomy mismatch')
        primary = intent.primary_relationship
        relation = proposal.proposed_relation_type
        ordinary_relation = (
            ordinary_catalog_relation
            and occurrence_assessments is None
            and proposal.required_lifecycle == "existing_profile_relation_source_qualification"
        )
        if ordinary_relation:
            if registration.get("experimental_review_hash"):
                raise ValueError("experimental source cannot support ordinary relation qualification")
            # Catalog admission does not qualify this separately observed section.
            # Reuse the pinned vocabulary; keep the ordinary independent review.
            from services.source_scoped_occurrence_bridge import verify_bound_relation

            verify_bound_relation(intent, proposal, registry.profile_payload(
                profile.profile_id, expected_profile_hash=profile.content_hash))
        if occurrence_assessments is None and (
                (not ordinary_relation and (
                    proposal.required_lifecycle == "existing_profile_relation_source_qualification"
                    or relation.relation_type_id != relation.namespace + '.' + primary.type_id))
                or tuple(relation.source_type_refs) != tuple(primary.source_types)
                or tuple(relation.target_type_refs) != tuple(primary.target_types)):
            raise ValueError('relation endpoint/type identity mapping mismatch')
        expected = dict(graph_intent_ref=intent.graph_intent_id, graph_intent_hash=intent.graph_intent_hash,
            relationship_ref=primary.type_id, source_type_refs=list(primary.source_types),
            target_type_refs=list(primary.target_types), direction=primary.direction,
            semantic_description=primary.semantic_description,
            preferred_representation=intent.preferred_representation.kind)
        if primary.source_role_refs:
            expected.update(source_role_refs=list(primary.source_role_refs), target_role_refs=list(primary.target_role_refs))
        if expected != pb:
            raise ValueError('proposal relation/intent mapping mismatch')
        # v1 supports exact semantic/role preservation only. Arbitrary semantic
        # remappings need a new contract, not fuzzy similarity or an override.
        a, b = intent.as_dict(), o.intent.as_dict()
        identity_only = {'graph_intent_id', 'graph_intent_hash', 'source_binding', 'review',
                         'predecessor_graph_intent_ref', 'successor_graph_intent_refs',
                         'evidence_refs', 'material_dimensions', 'unresolved_questions'}
        if {k: v for k, v in a.items() if k not in identity_only} != {
                k: v for k, v in b.items() if k not in identity_only}:
            raise ValueError('role/semantic preservation mismatch')
        span = o._load('spans', assessment.span_hash)
        text = o.reconstruct(span)
        occurrence_reviews = []
        occurrence_pins = {}
        if occurrence_assessments is not None:
            from services import source_scoped_occurrence_bridge

            source_scoped_occurrence_bridge.verify_bound_relation(intent, proposal,
                registry.profile_payload(profile.profile_id, expected_profile_hash=profile.content_hash))
            first = occurrence_assessments[0] if occurrence_assessments else {}
            if (first.get("intent_ref"), first.get("intent_hash"), first.get("assessment_hash"),
                    first.get("review_ref")) != (o.intent.graph_intent_id, o.intent.graph_intent_hash,
                                                  assessment_hash, assessment_review_ref):
                raise ValueError("first registered occurrence must match the anchor assessment")
            if (chain["source"]["source_id"], chain["version"]["source_id"], chain["version"]["version_id"],
                    chain["artifact"]["version_id"], chain["artifact"]["artifact_id"],
                    "sha256:" + chain["artifact"]["content_hash"]) != (
                    registration["source_id"], registration["source_id"], registration["version_id"],
                    registration["version_id"], registration["artifact_id"], registration["artifact_hash"]):
                raise ValueError("registered occurrence source/version/artifact mismatch")
            evidence, occurrence_reviews = source_scoped_occurrence_bridge.replay_registered_occurrences(owner=self, proposal=proposal,
                intent=intent, document=document, registration=registration, chain=chain,
                assessments=occurrence_assessments)
            occurrence_pins = dict(occurrence_assessments=occurrence_assessments,
                occurrence_owner_hash=_text_hash(Path(source_scoped_occurrence_bridge.__file__).read_text()))
        else:
            if len(chain['sections']) != 1 or len(registration['section_ids']) != 1:
                raise ValueError('exact single registered section required')
            section = chain['sections'][0]
            anchor = (_ordinary_article_anchor(
                section=section, version=chain["version"], registration=registration,
                document=document, proposal=proposal, assessment=o.document)
                if ordinary_relation else json.loads(section["anchor_json"]))
            if (chain['source']['source_id'] != registration['source_id']
                or chain['version']['version_id'] != registration['version_id']
                or chain['version']['source_id'] != registration['source_id']
                or chain['artifact']['artifact_id'] != registration['artifact_id']
                or chain['artifact']['version_id'] != registration['version_id']
                or 'sha256:' + chain['artifact']['content_hash'] != registration['artifact_hash']
                or section['section_id'] != registration['section_ids'][0]
                or section['version_id'] != registration['version_id']
                or anchor['source_sha256'] != source.source_hash
                or anchor['source_version_id'] != registration['version_id']
                or anchor['source_artifact_id'] != registration['artifact_id']
                or 'sha256:' + anchor['source_artifact_hash'] != registration['artifact_hash']
                or anchor['retained_text'] != text
                or canonical_hash({'text': text})[7:] != section['text_hash']):
                raise ValueError('registered source/version/section/text mismatch')
            evidence = []
            for ref in proposal.evidence_refs:
                location = resolve_evidence_ref(ref, document, selector_hash=ref.selector_hash)
                if location.status != 'exact':
                    raise ValueError('proposal quotation/native location not exact')
                block = next(x for x in document.blocks if x.block_id == ref.provenance.get('source_block_id'))
                locator = ref.provenance.get('source_locator') or {}
                native = anchor['native_locator']
                if locator.get('nativeId') != native['native_id'] or locator.get('sourceHash') != source.source_hash:
                    raise ValueError('native source occurrence mismatch')
                start, end = anchor['start_offset'], anchor['end_offset']
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(block.content):
                    raise ValueError('native offsets invalid')
                raw = block.content[start:end]
                if raw != anchor['exact_quote'] or raw not in ref.selector.exact_quote:
                    raise ValueError('exact native source quotation mismatch')
                articles = [x for x in generate_legal_section_anchors(raw) if x.section_type == 'article']
                if len(articles) != 1 or articles[0].text != text or not text.startswith(span.article_label + '\n'):
                    raise ValueError('native span reconstruction mismatch')
                evidence.append(dict(proposal_evidence=ref.model_dump(mode='json'), source_block_hash=block.content_hash,
                    start_offset=start, end_offset=end, exact_quote=raw,
                    native_locator=locator, normalized_text_hash=span.complete_text_hash))
            for member in span.members:
                if member.use != 'provision_text':
                    continue
                ref = member.evidence
                location = resolve_evidence_ref(ref, o.document, selector_hash=ref.selector_hash)
                locator = ref.provenance.get('source_locator') or {}
                metadata = locator.get('nativeMetadata') or {}
                if (location.status != 'exact' or locator.get('nativeId') != anchor['native_locator']['native_id']
                    or metadata.get('original_quote') != anchor['exact_quote']
                    or metadata.get('parent_ir_hash') != left['canonical_source_ir_hash']
                    or metadata.get('registered_section_id') != section['section_id']
                    or metadata.get('registered_article_locator') != section['stable_locator']):
                    raise ValueError('native assessment occurrence/parent bridge mismatch')
            source_refs = {r.evidence_ref for r in proposal.evidence_refs}
            target_refs = {m.evidence.evidence_ref for m in span.members if m.use == 'provision_text'}
            # Evidence references may change only through the exact occurrence bridge.
            def semantic_rows(rows, refs):
                result = []
                for row in rows:
                    row = dict(row)
                    if 'evidence_refs' in row:
                        if not set(row['evidence_refs']).issubset(refs):
                            raise ValueError('unbridged semantic evidence')
                        row['evidence_refs'] = ['qualified_complete_section']
                    result.append(row)
                return result
            for key in ('material_dimensions', 'unresolved_questions'):
                if semantic_rows(a[key], source_refs) != semantic_rows(b[key], target_refs):
                    raise ValueError('semantic dimensions/unresolved states mismatch')
        events = [review, o._verify_review('witnesses', assessment.witness.witness_hash, assessment.witness.review_event_ref)]
        witness = o._load('witnesses', assessment.witness.witness_hash)
        events.append(o._verify_review('spans', witness.span_hash, witness.span_review_ref))
        events.extend(o._verify_review('contrasts', c.witness_hash, c.review_event_ref) for c in assessment.contrasts)
        actors = sorted({author_ref, proposal.actor_ref, intent.review.actor_ref, o.intent.review.actor_ref,
                         *(e['actor_ref'] for e in events), *(e['actor_ref'] for e in occurrence_reviews)})
        return dict(pins=dict(proposal_ref=proposal_ref, proposal_hash=proposal_hash,
            assessment_hash=assessment_hash, assessment_review_ref=assessment_review_ref,
            assessment_review_hash=review['event_hash'], proposal_source_binding=left,
            assessment_source_binding=right, proposal_graph_intent_ref=intent.graph_intent_id,
            proposal_graph_intent_hash=intent.graph_intent_hash, assessment_graph_intent_ref=o.intent.graph_intent_id,
            assessment_graph_intent_hash=o.intent.graph_intent_hash, profile=pred,
            relation=proposal.proposed_relation_type.model_dump(mode='json', by_alias=True),
            semantic_profile=assessment.probe_plan.semantic_profile, evaluator_hash=assessment.evaluator_hash,
            normalizer_hash=_text_hash(Path(__import__('eos.legal_text_normalization', fromlist=['x']).__file__).read_text()),
            resolver_hash=_text_hash(Path(__import__('semantier.knowledge_feature_packs.evidence_resolver', fromlist=['x']).__file__).read_text()),
            fidelity_owner_hash=assessment.qualification_owner_hash, fidelity_contract_hash=assessment.contract_hash,
            span_hash=span.content_hash, registration=registration, registration_snapshot=chain,
            **occurrence_pins, **({"ordinary_catalog_relation": True} if ordinary_relation else {})),
            identity_bridge=dict(occurrences=evidence, native_span=span.model_dump(mode='json'),
                primary_relationship=primary.as_dict(), source_roles=a['source_role_interpretation'],
                representation=a['preferred_representation'], material_dimensions=a['material_dimensions'],
                observed_semantics=assessment.observed_semantics.model_dump(mode='json'),
                original_reviews=[dict(event_ref=e['event_id'], event_hash=e['event_hash'], actor_ref=e['actor_ref'],
                    reviewer_kind=e['downstream_outcome']['reviewer_kind']) for e in events],
                **({'occurrence_reviews': occurrence_reviews} if occurrence_assessments is not None else {}),
                proposal_review=intent.review.as_dict(), assessment_intent_review=o.intent.review.as_dict(),
                same_agent_coupling=len(set(actors)) < len(events) + 3),
            coupled_actor_refs=actors, unresolved_states=assessment.unresolved_states,
            owner_hash=_text_hash(Path(__file__).read_text()),
            contract_hash=_text_hash(Path(contract_module.__file__).read_text()))

    def replay(self, digest):
        """Offline artifact replay; never consult live legal registry or inference."""
        artifact = self._load(digest)
        if artifact.state == 'ELIGIBLE':
            predecessor = self.replay(artifact.predecessor_hash)
            if predecessor.state != 'REVIEW_REQUIRED':
                raise ValueError('eligibility requires direct immutable proposal successor')
            if artifact.review_event_ref.startswith('dev-source-local-schema:'):
                assurance_hash = 'sha256:' + artifact.review_event_ref.removeprefix('dev-source-local-schema:')
                self._verify_development_assurance(predecessor, assurance_hash)
                if artifact.review_event_hash != assurance_hash:
                    raise ValueError('development eligibility assurance hash mismatch')
                assurance_time = self._development_assurance_time(assurance_hash)
            else:
                review = self._verify_independent_review(predecessor, artifact.review_event_ref)
                if artifact.review_event_hash != review['event_hash']:
                    raise ValueError('eligibility review event hash mismatch')
                assurance_time = datetime.fromisoformat(review['occurred_at'].replace('Z', '+00:00'))
            if artifact.produced_at < assurance_time:
                raise ValueError('eligibility successor predates its assurance')
            payload = predecessor.model_dump(mode='json', exclude={'content_hash'})
            payload.update(state='ELIGIBLE', predecessor_hash=predecessor.content_hash,
                review_event_ref=artifact.review_event_ref, review_event_hash=artifact.review_event_hash,
                produced_at=artifact.produced_at)
            if SourceScopedSchemaEligibilityV1.create(payload) != artifact:
                raise ValueError('eligibility successor mismatch')
            return artifact
        p = artifact.pins
        basis = self._basis(proposal_ref=p['proposal_ref'], proposal_hash=p['proposal_hash'],
            assessment_hash=p['assessment_hash'], assessment_review_ref=p['assessment_review_ref'],
            registration=p['registration'], chain=p['registration_snapshot'], author_ref=artifact.author_ref,
            occurrence_assessments=p.get('occurrence_assessments'),
            ordinary_catalog_relation=p.get("ordinary_catalog_relation") is True)
        if _unchanged_bridge_replay_owner(p, artifact.owner_hash):
            basis['owner_hash'] = artifact.owner_hash
        if any(getattr(artifact, key) != value for key, value in basis.items()):
            # JSON tuple/list normalization is handled by the contract constructor.
            payload = artifact.model_dump(mode='json', exclude={'content_hash'})
            payload.update(basis)
            if SourceScopedSchemaEligibilityV1.create(payload) != artifact:
                raise ValueError('source-scoped bridge replay/pin mismatch')
        return artifact

    def _development_assurance_time(self, digest):
        from services.dev_source_local_schema_eligibility import DevSourceLocalSchemaEligibilityService
        owner = DevSourceLocalSchemaEligibilityService(
            discovery_service=self.discovery, assessment_owner=self.witness)
        return owner.replay(digest).produced_at

    def _verify_development_assurance(self, proposal, digest, *, operator_ref=None):
        """Verify the existing source-local DEV assurance as the review basis.

        This removes only the second-actor requirement for a single-user DEV
        qualification. The retained artifact still replays every exact source,
        proposal, fidelity, occurrence, profile and dimension-coverage check.
        """
        from contracts.dev_source_local_schema_eligibility import DevSourceLocalSchemaEligibilityV1
        from services.dev_source_local_schema_eligibility import DevSourceLocalSchemaEligibilityService
        owner = DevSourceLocalSchemaEligibilityService(
            discovery_service=self.discovery, assessment_owner=self.witness)
        if proposal.pins.get("ordinary_catalog_relation"):
            raise ValueError("ordinary relation qualification requires independent review")
        assurance = owner.replay(digest)
        if not isinstance(assurance, DevSourceLocalSchemaEligibilityV1):
            raise ValueError('development qualification assurance contract mismatch')
        if operator_ref is not None and assurance.operator_ref != operator_ref:
            raise PermissionError('development qualification operator mismatch')
        flags = (assurance.development_only, assurance.independent_legal_review,
                 assurance.grants_w1_acceptance, assurance.establishes_legal_authority,
                 assurance.grants_release_admission)
        expected_flags = (True, False, False, False, False)
        if (flags != expected_flags
                or assurance.pins != proposal.pins
                or assurance.identity_bridge != proposal.identity_bridge
                or assurance.coupled_actor_refs != proposal.coupled_actor_refs
                or assurance.unresolved_states != proposal.unresolved_states
                or assurance.author_ref != proposal.author_ref
                or assurance.profile_successor_hash != canonical_hash(assurance.profile_successor)):
            raise ValueError('development assurance does not match exact eligibility proposal')
        return assurance

    def _require_current_development_actor(self, context, pins):
        from contracts.knowledge_classification import RuntimeContextDTO
        from services.runtime_context_transition_service import RuntimeAuthorityResolver
        from services.teaching_candidate_scope import require_teaching_scope

        source = self.witness.source
        if pins.get("occurrence_assessments") and pins["registration"].get("experimental_review_hash"):
            from services.tender_experimental_scope import require_occurrence_assurance_scope
            require_occurrence_assurance_scope(context, organization_id=source.organization_id,
                workspace_id=source.workspace_id, source_hash=source.source_hash, registration=pins["registration"])
            return
        require_teaching_scope(context, organization_id=source.organization_id,
                               workspace_id=source.workspace_id)
        RuntimeAuthorityResolver.require_current_actor(actor_context=RuntimeContextDTO(
            organization_id=source.organization_id, workspace_id=source.workspace_id,
            actor_id=context.user_id), authorization_class='TENANT_ADMIN')

    def qualify_development(self, digest, *, development_eligibility_hash, context, produced_at):
        """Create the normal ELIGIBLE successor from exact single-user DEV assurance."""
        proposal = self.replay(digest)
        if proposal.state != 'REVIEW_REQUIRED':
            raise ValueError('qualification requires proposed eligibility')
        self._require_current_development_actor(context, proposal.pins)
        operator_ref = 'user:' + context.user_id
        assurance = self._verify_development_assurance(
            proposal, development_eligibility_hash, operator_ref=operator_ref)
        if produced_at < assurance.produced_at:
            raise ValueError('eligibility successor predates development assurance')
        review_ref = 'dev-source-local-schema:' + assurance.content_hash.removeprefix('sha256:')
        payload = proposal.model_dump(mode='json', exclude={'content_hash'})
        payload.update(state='ELIGIBLE', predecessor_hash=digest, review_event_ref=review_ref,
                       review_event_hash=assurance.content_hash, produced_at=produced_at)
        return self._put(SourceScopedSchemaEligibilityV1.create(payload))

    def qualify_development_from_record(self, development_eligibility_hash, *, context):
        """Bridge an existing DEV assurance through the source-scoped schema lifecycle."""
        from eos.legal_corpus_store import LegalCorpusStore
        from services.dev_source_local_schema_eligibility import DevSourceLocalSchemaEligibilityService
        dev_owner = DevSourceLocalSchemaEligibilityService(
            discovery_service=self.discovery, assessment_owner=self.witness)
        assurance = dev_owner.replay(development_eligibility_hash)
        chain = LegalCorpusStore().resolve_certification_source_evidence(
            organization_id=self.witness.source.organization_id,
            workspace_id=self.witness.source.workspace_id, **assurance.pins['registration'])
        if canonical_hash(chain) != canonical_hash(assurance.pins['registration_snapshot']):
            raise ValueError('development source eligibility registration changed')
        if assurance.pins.get("occurrence_assessments"):
            self._require_current_development_actor(context, assurance.pins)
        proposal = self._put(SourceScopedSchemaEligibilityV1.create(dict(
            schema_version=self.CONTRACT, claim_scope='exact_model_source_section_relation',
            state='REVIEW_REQUIRED', predecessor_hash=None, review_event_ref=None,
            review_event_hash=None, independent_review_required=True,
            author_ref=assurance.author_ref, produced_at=assurance.produced_at,
            pins=assurance.pins, identity_bridge=assurance.identity_bridge,
            coupled_actor_refs=assurance.coupled_actor_refs,
            unresolved_states=assurance.unresolved_states,
            owner_hash=assurance.bridge_owner_hash, contract_hash=assurance.bridge_contract_hash,
            grants_global_vocabulary=False, grants_w1_acceptance=False,
            establishes_legal_authority=False, grants_release_admission=False)))
        return self.qualify_development(proposal.content_hash,
            development_eligibility_hash=development_eligibility_hash, context=context,
            produced_at=assurance.produced_at)

    def review(self, digest, *, actor_ref, reviewer_kind, justification, independence_basis_ref):
        """Authenticated caller supplies authentic principal, never an invented reviewer.

        Distinct principal is necessary, not sufficient: the reviewer explicitly
        attests independent authorship/decision with retained evidence provenance.
        """
        artifact = self.replay(digest)
        if artifact.state != 'REVIEW_REQUIRED':
            raise ValueError('review requires proposed eligibility')
        if 'occurrence_assessments' in artifact.pins:
            raise ValueError('registered occurrence set requires the DEVELOPMENT assurance chain')
        if (actor_ref in artifact.coupled_actor_refs or not actor_ref.isascii()
            or reviewer_kind not in {'human', 'delegated_ai'}
            or (reviewer_kind == 'human' and actor_ref.startswith('agent:'))
            or not justification.strip() or not independence_basis_ref.strip()):
            raise ValueError('independent attributed qualification review required')
        basis = self._independence_basis(artifact, actor_ref, reviewer_kind, independence_basis_ref)
        outcome = dict(contract=self.CONTRACT, artifact_hash=digest, reviewer_kind=reviewer_kind,
            independence_basis_ref=independence_basis_ref, independence_basis_hash=basis['event_hash'], independent_of=list(artifact.coupled_actor_refs),
            scope=['exact_identity_bridge', 'native_source_reconstruction', 'role_equivalence',
                   'semantic_preservation', 'source_scoped_schema_eligibility'],
            grants_global_vocabulary=False, grants_w1_acceptance=False,
            establishes_legal_authority=False, grants_release_admission=False)
        seed = canonical_hash(dict(actor_ref=actor_ref, justification=justification, outcome=outcome))
        event_id = 'event:source-scoped-schema-review:' + seed[7:]
        store = self.witness.grounding
        if store.get_learning_event(event_id) is None:
            history = store.list_events(digest)
            prior = store.get_learning_event(history[-1]['event_id'])['event_hash'] if history else None
            store.append_event(LearningEventEnvelope(event_id=event_id, case_id=digest,
                prior_event_hash=prior, event_type=LearningEventType.HUMAN_ACCEPT,
                occurred_at=datetime.now(timezone.utc), source_document_hash=self.witness.source.source_hash,
                source_anchor_refs=(artifact.pins['proposal_ref'], artifact.pins['assessment_hash']),
                graph_version=self.witness.intent.graph_intent_id, rule_version=self.CONTRACT,
                evaluation_corpus_version=self.CONTRACT, actor_ref=actor_ref,
                human_label=HumanLabel(decision=HumanDecision.ACCEPT, certainty='high',
                    reason_code='independent_source_scoped_schema_review', justification=justification),
                downstream_outcome=outcome))
        return self._verify_independent_review(artifact, event_id)

    def _independence_basis(self, artifact, actor_ref, reviewer_kind, event_ref):
        # Reuse an actual separately attributed fidelity review as the retained
        # basis, then require an explicit decision on the new bridge/claim.
        basis = self.witness._verify_review('source-local', artifact.pins['assessment_hash'], event_ref)
        if (basis['actor_ref'] != actor_ref or actor_ref in artifact.coupled_actor_refs
            or basis['downstream_outcome']['reviewer_kind'] != reviewer_kind):
            raise ValueError('independent review basis attribution mismatch')
        return basis

    def _verify_independent_review(self, artifact, event_ref):
        event = self.witness.grounding.get_learning_event(event_ref)
        if event is None:
            raise ValueError('independent qualification review missing')
        if datetime.fromisoformat(event['occurred_at'].replace('Z', '+00:00')) < artifact.produced_at:
            raise ValueError('qualification review predates proposal')
        outcome = event['downstream_outcome']
        if 'occurrence_assessments' in artifact.pins:
            raise ValueError('registered occurrence set requires the DEVELOPMENT assurance chain')
        basis = self._independence_basis(artifact, event['actor_ref'], outcome.get('reviewer_kind'),
                                        outcome.get('independence_basis_ref'))
        expected_scope = ['exact_identity_bridge', 'native_source_reconstruction', 'role_equivalence',
                          'semantic_preservation', 'source_scoped_schema_eligibility']
        label = event.get('human_label') or {}
        seed = canonical_hash(dict(actor_ref=event['actor_ref'], justification=label.get('justification'), outcome=outcome))
        if (event['case_id'] != artifact.content_hash or event['actor_ref'] in artifact.coupled_actor_refs
            or event_ref != 'event:source-scoped-schema-review:' + seed[7:]
            or event['event_type'] != LearningEventType.HUMAN_ACCEPT.value
            or label.get('decision') != HumanDecision.ACCEPT.value
            or event['source_document_hash'] != self.witness.source.source_hash
            or event['graph_version'] != self.witness.intent.graph_intent_id
            or event['rule_version'] != self.CONTRACT or event['evaluation_corpus_version'] != self.CONTRACT
            or event['source_anchor_refs'] != [artifact.pins['proposal_ref'], artifact.pins['assessment_hash']]
            or outcome != dict(contract=self.CONTRACT, artifact_hash=artifact.content_hash,
                reviewer_kind=outcome.get('reviewer_kind'), independence_basis_ref=outcome.get('independence_basis_ref'),
                independence_basis_hash=basis['event_hash'],
                independent_of=list(artifact.coupled_actor_refs), scope=expected_scope,
                grants_global_vocabulary=False, grants_w1_acceptance=False,
                establishes_legal_authority=False, grants_release_admission=False)
            or outcome.get('reviewer_kind') not in {'human', 'delegated_ai'}
            or not outcome.get('independence_basis_ref') or not label.get('justification')
            or (outcome.get('reviewer_kind') == 'human' and event['actor_ref'].startswith('agent:'))):
            raise ValueError('independent qualification review binding mismatch')
        return event

    def qualify(self, digest, *, review_event_ref, produced_at):
        proposal = self.replay(digest)
        if proposal.state != 'REVIEW_REQUIRED':
            raise ValueError('qualification requires proposed eligibility')
        review = self._verify_independent_review(proposal, review_event_ref)
        if produced_at < datetime.fromisoformat(review['occurred_at'].replace('Z', '+00:00')):
            raise ValueError('eligibility successor predates independent decision')
        payload = proposal.model_dump(mode='json', exclude={'content_hash'})
        payload.update(state='ELIGIBLE', predecessor_hash=digest, review_event_ref=review_event_ref,
                       review_event_hash=review['event_hash'], produced_at=produced_at)
        return self._put(SourceScopedSchemaEligibilityV1.create(payload))

    def resolve_relation(self, digest, *, model_graph_intent_ref, model_graph_intent_hash,
                         source_binding, registration, profile_hash, relation_type_id):
        """Read only eligibility binding; never adds profile new-write vocabulary."""
        artifact = self.replay(digest)
        p = artifact.pins
        if artifact.state != 'ELIGIBLE':
            raise ValueError('source-scoped qualification assurance required')
        if ((model_graph_intent_ref, model_graph_intent_hash) !=
            (p['proposal_graph_intent_ref'], p['proposal_graph_intent_hash'])
            or source_binding != p['proposal_source_binding'] or registration != p['registration']
            or profile_hash != p['profile']['profile_hash']
            or relation_type_id != p['relation']['relationTypeId']):
            raise ValueError('relation binding outside qualified model/source scope')
        return p['relation']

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
from services.law_provision_witness_service import _text_hash
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref
from storage.atomic_json_artifact import publish_immutable_json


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
        from services.law_provision_witness_service import LawProvisionWitnessService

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
            registration=registration, chain=chain, author_ref=author_ref)
        return self._put(SourceScopedSchemaEligibilityV1.create(dict(
            schema_version=self.CONTRACT, claim_scope='exact_model_source_section_relation',
            state='REVIEW_REQUIRED', predecessor_hash=None, review_event_ref=None, review_event_hash=None,
            independent_review_required=True, author_ref=author_ref, produced_at=produced_at,
            **proof, grants_global_vocabulary=False, grants_w1_acceptance=False,
            establishes_legal_authority=False, grants_release_admission=False)))

    def _basis(self, *, proposal_ref, proposal_hash, assessment_hash, assessment_review_ref,
               registration, chain, author_ref):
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
        if (relation.relation_type_id != relation.namespace + '.' + primary.type_id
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
        if len(chain['sections']) != 1 or len(registration['section_ids']) != 1:
            raise ValueError('exact single registered section required')
        section = chain['sections'][0]
        anchor = json.loads(section['anchor_json'])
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
                         *(e['actor_ref'] for e in events)})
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
            span_hash=span.content_hash, registration=registration, registration_snapshot=chain),
            identity_bridge=dict(occurrences=evidence, native_span=span.model_dump(mode='json'),
                primary_relationship=primary.as_dict(), source_roles=a['source_role_interpretation'],
                representation=a['preferred_representation'], material_dimensions=a['material_dimensions'],
                observed_semantics=assessment.observed_semantics.model_dump(mode='json'),
                original_reviews=[dict(event_ref=e['event_id'], event_hash=e['event_hash'], actor_ref=e['actor_ref'],
                    reviewer_kind=e['downstream_outcome']['reviewer_kind']) for e in events],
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
            review = self._verify_independent_review(predecessor, artifact.review_event_ref)
            if artifact.produced_at < datetime.fromisoformat(review['occurred_at'].replace('Z', '+00:00')):
                raise ValueError('eligibility successor predates independent decision')
            payload = predecessor.model_dump(mode='json', exclude={'content_hash'})
            payload.update(state='ELIGIBLE', predecessor_hash=predecessor.content_hash,
                review_event_ref=review['event_id'], review_event_hash=review['event_hash'],
                produced_at=artifact.produced_at)
            if SourceScopedSchemaEligibilityV1.create(payload) != artifact:
                raise ValueError('eligibility successor mismatch')
            return artifact
        p = artifact.pins
        basis = self._basis(proposal_ref=p['proposal_ref'], proposal_hash=p['proposal_hash'],
            assessment_hash=p['assessment_hash'], assessment_review_ref=p['assessment_review_ref'],
            registration=p['registration'], chain=p['registration_snapshot'], author_ref=artifact.author_ref)
        if any(getattr(artifact, key) != value for key, value in basis.items()):
            # JSON tuple/list normalization is handled by the contract constructor.
            payload = artifact.model_dump(mode='json', exclude={'content_hash'})
            payload.update(basis)
            if SourceScopedSchemaEligibilityV1.create(payload) != artifact:
                raise ValueError('source-scoped bridge replay/pin mismatch')
        return artifact

    def review(self, digest, *, actor_ref, reviewer_kind, justification, independence_basis_ref):
        """Authenticated caller supplies authentic principal, never an invented reviewer.

        Distinct principal is necessary, not sufficient: the reviewer explicitly
        attests independent authorship/decision with retained evidence provenance.
        """
        artifact = self.replay(digest)
        if artifact.state != 'REVIEW_REQUIRED':
            raise ValueError('review requires proposed eligibility')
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
            raise ValueError('independent qualification review required')
        if ((model_graph_intent_ref, model_graph_intent_hash) !=
            (p['proposal_graph_intent_ref'], p['proposal_graph_intent_hash'])
            or source_binding != p['proposal_source_binding'] or registration != p['registration']
            or profile_hash != p['profile']['profile_hash']
            or relation_type_id != p['relation']['relationTypeId']):
            raise ValueError('relation binding outside qualified model/source scope')
        return p['relation']

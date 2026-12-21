"""DEV extension of exact source bridge; historical qualification bytes stay pinned."""
from copy import deepcopy
from pathlib import Path
from contracts.canonical_source_ir import content_hash
from contracts.dev_source_local_schema_eligibility import DevSourceLocalSchemaEligibilityV1
import contracts.dev_source_local_schema_eligibility as contract_module
from services.law_provision_witness_service import _text_hash
from services.source_scoped_schema_eligibility import (
    SourceScopedSchemaEligibilityService, _unchanged_bridge_replay_owner,
)


_SAME_DEV_OWNER_PREDECESSOR = "sha256:fdce3d4debdc71b37edd78bfad1f6a9f7636590bb1732501c4d4fbed2fb5b285"
_SINGLE_OCCURRENCE_DEV_OWNER_HASHES = frozenset({
    "sha256:5b6dbeffc1156c2ddf5fb1e370046ab71a7390b986a5fce72fc71f5b4d3d0548",
    "sha256:89236bb31a4c62619bc99a848473c44b2961e20673a19758398162a2f08dafe1",
})
from services.teaching_candidate_scope import require_teaching_scope
from storage.atomic_json_artifact import publish_immutable_json


class DevSourceLocalSchemaEligibilityService(SourceScopedSchemaEligibilityService):
    CONTRACT = 'dev_source_local_schema_eligibility.v1'

    def _path(self, digest):
        return self.witness._path('dev-source-local-schema', digest)

    def profile_successor(self, pins):
        """Scoped immutable catalog snapshot, never global new-write vocabulary."""
        pred = pins['profile']
        old = self.discovery.profile_registry.profile_payload(pred['profile_ref'], expected_profile_hash=pred['profile_hash'])
        new = deepcopy(old)
        new['profile_id'] = pred['profile_ref'] + '.dev_source_local_v1'
        new['predecessor_profile'] = deepcopy(pred)
        new['eligibility_contract'] = self.CONTRACT
        new['development_only'] = True
        relation = deepcopy(pins['relation'])
        catalog = new['graph_intent_catalog']
        relation_id = pins['relation']['relationTypeId']
        intent_id = self.intents.get(pins['proposal_graph_intent_ref'], graph_intent_hash=pins['proposal_graph_intent_hash']).primary_relationship.type_id
        if relation['lifecycleState'] == 'admitted':
            if ('occurrence_assessments' not in pins or catalog['relation_admission_bindings'].get(intent_id) != relation_id
                    or relation not in old['knowledge_relation_catalog']['relationTypes']):
                raise ValueError('DEV assurance requires the exact admitted predecessor relation')
        else:
            if relation['lifecycleState'] != 'proposed':
                raise ValueError('DEV successor requires proposed relation')
            if relation_id in {r['relationTypeId'] for r in old['knowledge_relation_catalog']['relationTypes']}:
                raise ValueError('DEV successor cannot reinterpret predecessor relation')
            if intent_id in catalog['relation_admission_bindings'] or intent_id in catalog['admitted_relation_ids']:
                raise ValueError('DEV successor cannot reinterpret predecessor intent')
            new['knowledge_relation_catalog']['relationTypes'].append(relation)
        # These declarations are local representation eligibility, not admission.
        new['source_local_relation_binding'] = {intent_id: relation_id}
        return new

    def verify_profile(self, pins, profile):
        if profile != self.profile_successor(pins):
            raise ValueError('DEV profile successor changes unrelated definitions')

    def qualify(self, *, context, reviewer_kind, rationale, dimension_coverage, **args):
        source = self.witness.source
        if args.get("occurrence_assessments") is not None and args["registration"].get("experimental_review_hash"):
            from services.tender_experimental_scope import require_occurrence_assurance_scope
            require_occurrence_assurance_scope(context, organization_id=source.organization_id,
                workspace_id=source.workspace_id, source_hash=source.source_hash, registration=args["registration"])
        else:
            require_teaching_scope(context, organization_id=source.organization_id, workspace_id=source.workspace_id)
        from eos.legal_corpus_store import LegalCorpusStore
        legal_store = args.pop('legal_store')
        if not isinstance(legal_store, LegalCorpusStore):
            raise TypeError('production legal source owner required')
        if reviewer_kind != 'delegated_ai' or not rationale.strip():
            raise ValueError('attributed DEV review required')
        produced_at = args.pop('produced_at')
        chain = legal_store.resolve_certification_source_evidence(organization_id=source.organization_id,
            workspace_id=source.workspace_id, **args['registration'])
        basis = self._basis(**args, chain=chain)
        successor = self.profile_successor(basis['pins'])
        record = DevSourceLocalSchemaEligibilityV1.create(dict(
            schema_version=self.CONTRACT, state='DEV_ELIGIBLE', development_only=True,
            independent_legal_review=False, grants_w1_acceptance=False,
            establishes_legal_authority=False, grants_release_admission=False,
            author_ref=args['author_ref'], operator_ref='user:'+context.user_id,
            reviewer_kind=reviewer_kind, rationale=rationale, produced_at=produced_at,
            **{k:v for k,v in basis.items() if k not in {'owner_hash','contract_hash'}},
            bridge_owner_hash=basis['owner_hash'], bridge_contract_hash=basis['contract_hash'],
            owner_hash=_text_hash(Path(__file__).read_text()), contract_hash=_text_hash(Path(contract_module.__file__).read_text()),
            profile_successor=successor, profile_successor_hash=content_hash(successor),
            dimension_coverage=dimension_coverage))
        self._verify_coverage(record)
        publish_immutable_json(self._path(record.content_hash), record.model_dump(mode='json'),
            conflict_error='DEV_SOURCE_LOCAL_SCHEMA_IMMUTABLE_CONFLICT')
        return record

    def _verify_coverage(self, record):
        span = self.witness._load('spans', record.pins['span_hash'])
        text = self.witness.reconstruct(span)
        occurrences = record.identity_bridge['occurrences'] if 'occurrence_assessments' in record.pins else ()
        quotes = tuple('\n'.join(part['exact_quote'] for part in (row, *row.get('continuations', ())))
                       for row in occurrences) or (text,)
        complete = '\n'.join(quotes)
        from contracts.normative_schema import NormativeSchemaContractV1
        if (set(record.dimension_coverage) != set(NormativeSchemaContractV1.REQUIRED_DIMENSIONS)
            or any(row.get('state') == 'UNRESOLVED' for row in record.dimension_coverage.values())):
            raise ValueError('DEV_SOURCE_LOCAL_MATERIAL_COVERAGE_INCOMPLETE')
        for row in record.dimension_coverage.values():
            if (set(row) != {'state','quote','rationale'} or row['state'] not in {'FOUND','NONE_EVIDENCED','UNRESOLVED'}
                or not row['quote'] or not row['rationale'].strip()
                or (row['state'] == 'FOUND' and not any(row['quote'] in quote for quote in quotes))):
                raise ValueError('DEV dimension requires exact source evidence and rationale')
            if row['state'] == 'NONE_EVIDENCED' and row['quote'] != complete:
                raise ValueError('DEV absence review requires complete provision, not a fragment')

    def replay(self, digest):
        record = DevSourceLocalSchemaEligibilityV1.model_validate_json(self._path(digest).read_text())
        if record.content_hash != digest:
            raise ValueError('DEV eligibility identity mismatch')
        p = record.pins
        basis = self._basis(proposal_ref=p['proposal_ref'], proposal_hash=p['proposal_hash'],
            assessment_hash=p['assessment_hash'], assessment_review_ref=p['assessment_review_ref'],
            registration=p['registration'], chain=p['registration_snapshot'], author_ref=record.author_ref,
            occurrence_assessments=p.get('occurrence_assessments'))
        if _unchanged_bridge_replay_owner(p, record.bridge_owner_hash):
            basis['owner_hash'] = record.bridge_owner_hash
        expected = dict(basis)
        expected['bridge_owner_hash'] = expected.pop('owner_hash')
        expected['bridge_contract_hash'] = expected.pop('contract_hash')
        expected.update(owner_hash=_text_hash(Path(__file__).read_text()), contract_hash=_text_hash(Path(contract_module.__file__).read_text()))
        if record.owner_hash == _SAME_DEV_OWNER_PREDECESSOR or (
                'occurrence_assessments' not in p and record.owner_hash in _SINGLE_OCCURRENCE_DEV_OWNER_HASHES):
            expected['owner_hash'] = record.owner_hash
        raw = record.model_dump(mode='json', exclude={'content_hash'})
        if DevSourceLocalSchemaEligibilityV1.create({**raw, **expected}) != record:
            raise ValueError('DEV source bridge replay/pin mismatch')
        self.verify_profile(p, record.profile_successor)
        if content_hash(record.profile_successor) != record.profile_successor_hash:
            raise ValueError('DEV profile successor hash mismatch')
        self._verify_coverage(record)
        return record

    def require_candidate(self, digest, candidate):
        record = self.replay(digest)
        p = record.pins
        binding = p['proposal_source_binding']
        if (not candidate.teaching_candidate or candidate.development_eligibility_hash != digest
            or (candidate.organization_id, candidate.workspace_id) != (binding['organization_id'], binding['workspace_id'])
            or any(getattr(candidate, k) != binding[k] for k in ('source_identity_ref','source_hash','canonical_source_ir_ref','canonical_source_ir_hash'))
            or (candidate.profile_ref, candidate.profile_hash) != (record.profile_successor['profile_id'], record.profile_successor_hash)):
            raise ValueError('DEV candidate outside exact eligible source/profile scope')
        from contracts.ontology_building import ArtifactPinV1
        from services.normative_semantic_production_service import NormativeSemanticProductionService
        from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path
        produced = NormativeSemanticProductionService.read_persisted(
            store=OntologyBuildStore(ontology_build_store_path(self.intents.workspace_path)),
            organization_id=candidate.organization_id, workspace_id=candidate.workspace_id,
            candidate_pin=ArtifactPinV1(artifact_kind='normative_semantic_candidate_set',
                artifact_ref=candidate.candidate_set_ref, artifact_hash=candidate.candidate_set_hash))
        if produced != candidate:
            raise ValueError('DEV candidate differs from production receipt')
        return record

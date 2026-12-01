"""Native uploaded-reference eligibility; no legal registry or institutional adoption.

A delegated semantic review is pinned to the complete selected native rows and an
accepted GraphIntent. This is a separate DEV representation contract, not the
law-provision fidelity/generalization gate.
"""
from pathlib import Path
from contracts.dev_source_local_schema_eligibility import DevSourceLocalSchemaEligibilityV1
from contracts.normative_schema import NormativeSchemaContractV1
from contracts.evidence_location import EvidenceRef
from eos.artifact_hashing import content_hash
from services.dev_source_local_schema_eligibility import DevSourceLocalSchemaEligibilityService
from services.teaching_candidate_scope import require_teaching_scope
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref
from storage.atomic_json_artifact import publish_immutable_json


class UploadedPolicyDevEligibilityService(DevSourceLocalSchemaEligibilityService):
    CONTRACT = 'uploaded_policy_dev_eligibility.v1'

    def __init__(self, *, intent_store, profile_registry):
        self.intents = intent_store
        self.registry = profile_registry

    def _path(self, digest):
        return self.intents.artifact_root / 'uploaded-policy-dev' / (digest.removeprefix('sha256:')+'.json')

    def qualify(self, *, context, graph_intent_ref, graph_intent_hash, profile_ref,
                source_role, evidence_refs, dimension_coverage, author_ref, rationale, produced_at):
        require_teaching_scope(context, organization_id=self.intents.organization_id, workspace_id=self.intents.workspace_id)
        if source_role not in {'screening_reference', 'proposed_institutional_policy'}:
            raise ValueError('UPLOADED_POLICY_UNADOPTED_ROLE_REQUIRED')
        brief = self.intents.get(graph_intent_ref, graph_intent_hash=graph_intent_hash)
        self.intents.require_compiler_eligible(brief.graph_intent_id)
        identity, document = self.intents.resolve_evidence_source(
            source_identity_ref=brief.source_binding.source_identity_ref,
            canonical_source_ir_ref=brief.source_binding.canonical_source_ir_ref,
            canonical_source_ir_hash=brief.source_binding.canonical_source_ir_hash)
        self.intents.source_registry._verify_source_artifact(identity)
        refs = tuple(EvidenceRef.model_validate(r) for r in evidence_refs)
        if not refs or len({r.evidence_ref for r in refs}) != len(refs):
            raise ValueError('UPLOADED_POLICY_EXACT_ROWS_REQUIRED')
        selected = []
        for ref in refs:
            resolved = resolve_evidence_ref(ref, document, artifact_ref=brief.source_binding.canonical_source_ir_ref, selector_hash=ref.selector_hash)
            block = next((b for b in document.blocks if b.block_id == ref.provenance.get('source_block_id')), None)
            if resolved.status != 'exact' or block is None or block.block_type != 'cell' or ref.selector.exact_quote != block.content:
                raise ValueError('UPLOADED_POLICY_EXACT_CELL_REQUIRED')
            selected.append(block)
        # Freeze every cell of every selected row, including its header row. No
        # omission of example/remediation/classification cells is allowed.
        rows = {(b.structure['tableOrdinal'], b.structure['rowOrdinal']) for b in selected}
        tables = {t for t, _ in rows}
        headers={t:min(b.structure['rowOrdinal'] for b in document.blocks if b.block_type=='cell' and b.structure['tableOrdinal']==t) for t in tables}
        expected = {b.block_id for b in document.blocks if b.block_type == 'cell' and
            ((b.structure['tableOrdinal'], b.structure['rowOrdinal']) in rows or
             (b.structure['tableOrdinal'] in tables and b.structure['rowOrdinal'] == headers[b.structure['tableOrdinal']]))}
        if {b.block_id for b in selected} != expected:
            raise ValueError('UPLOADED_POLICY_COMPLETE_ROW_AND_HEADERS_REQUIRED')
        text = '\n'.join(str(b.content) for b in sorted(selected, key=lambda b:b.ordinal))
        if set(dimension_coverage) != set(NormativeSchemaContractV1.REQUIRED_DIMENSIONS):
            raise ValueError('UPLOADED_POLICY_MATERIAL_COVERAGE_REQUIRED')
        for row in dimension_coverage.values():
            if (set(row) != {'state','quote','rationale'} or row['state'] not in {'FOUND','NONE_EVIDENCED'}
                or not row['quote'] or row['quote'] not in text or not row['rationale'].strip()
                or (row['state']=='NONE_EVIDENCED' and row['quote']!=text)):
                raise ValueError('UPLOADED_POLICY_SOURCE_COVERAGE_MISMATCH')
        profile = self.registry.profile_payload(profile_ref)
        profile = dict(profile, profile_id=profile_ref+'.uploaded_policy_dev_v1',
            eligibility_contract=self.CONTRACT, development_only=True)
        # Existing catalog objects are representation vocabulary, not adoption.
        relation = profile['knowledge_relation_catalog']['relationTypes'][0]
        pins = dict(eligibility_contract=self.CONTRACT, source_role=source_role,
            source_authority='UNADOPTED_REFERENCE', proposal_graph_intent_ref=brief.graph_intent_id,
            proposal_graph_intent_hash=brief.graph_intent_hash, proposal_source_binding=brief.source_binding.as_dict(),
            proposal_ref=brief.graph_intent_id, proposal_hash=brief.graph_intent_hash, relation=relation,
            source_version=identity.source_version, complete_row_text=text)
        owner_hash='sha256:'+content_hash(Path(__file__).read_text())
        record = DevSourceLocalSchemaEligibilityV1.create(dict(schema_version='dev_source_local_schema_eligibility.v1',
            state='DEV_ELIGIBLE', development_only=True, independent_legal_review=False, grants_w1_acceptance=False,
            establishes_legal_authority=False, grants_release_admission=False, author_ref=author_ref,
            operator_ref='user:'+context.user_id, reviewer_kind='delegated_ai', rationale=rationale, produced_at=produced_at,
            pins=pins, identity_bridge=dict(occurrences=[dict(proposal_evidence=r.model_dump(mode='json'),
                structure=b.structure) for r,b in zip(refs,selected,strict=True)]),
            coupled_actor_refs=(author_ref,'user:'+context.user_id), unresolved_states=dict(
                institutional_adoption='NOT_ADOPTED',legal_effectivity='UNKNOWN',independent_legal_review='NOT_ESTABLISHED'),
            profile_successor=profile, profile_successor_hash='sha256:'+content_hash(profile), dimension_coverage=dimension_coverage,
            bridge_owner_hash=owner_hash, bridge_contract_hash=owner_hash, owner_hash=owner_hash, contract_hash=owner_hash))
        publish_immutable_json(self._path(record.content_hash),record.model_dump(mode='json'),conflict_error='UPLOADED_POLICY_IMMUTABLE_CONFLICT')
        return record

    def replay(self, digest):
        record=DevSourceLocalSchemaEligibilityV1.model_validate_json(self._path(digest).read_text())
        p=record.pins
        if (record.content_hash != digest or p.get('eligibility_contract') != self.CONTRACT
            or record.profile_successor_hash != 'sha256:'+content_hash(record.profile_successor)):
            raise ValueError('UPLOADED_POLICY_ELIGIBILITY_PIN_MISMATCH')
        brief=self.intents.get(p['proposal_graph_intent_ref'],graph_intent_hash=p['proposal_graph_intent_hash'])
        self.intents.require_compiler_eligible(brief.graph_intent_id)
        if brief.source_binding.as_dict()!=p['proposal_source_binding']:
            raise ValueError('UPLOADED_POLICY_STALE_SOURCE')
        identity,document=self.intents.resolve_evidence_source(source_identity_ref=brief.source_binding.source_identity_ref,
            canonical_source_ir_ref=brief.source_binding.canonical_source_ir_ref,canonical_source_ir_hash=brief.source_binding.canonical_source_ir_hash)
        self.intents.source_registry._verify_source_artifact(identity)
        if identity.source_version!=p['source_version'] or identity.source_hash!=p['proposal_source_binding']['source_hash']:
            raise ValueError('UPLOADED_POLICY_STALE_SOURCE')
        for item in record.identity_bridge['occurrences']:
            ref=EvidenceRef.model_validate(item['proposal_evidence'])
            if resolve_evidence_ref(ref,document,artifact_ref=brief.source_binding.canonical_source_ir_ref,selector_hash=ref.selector_hash).status!='exact':
                raise ValueError('UPLOADED_POLICY_EXACT_CELL_REQUIRED')
        return record

    def require_candidate(self,digest,candidate):
        record=self.replay(digest); p=record.pins
        if (not candidate.teaching_candidate or candidate.development_eligibility_hash!=digest
            or (candidate.organization_id,candidate.workspace_id)!=(self.intents.organization_id,self.intents.workspace_id)
            or any(getattr(candidate,k)!=p['proposal_source_binding'][k] for k in
                ('source_identity_ref','source_hash','canonical_source_ir_ref','canonical_source_ir_hash'))
            or (candidate.profile_ref,candidate.profile_hash)!=(record.profile_successor['profile_id'],record.profile_successor_hash)):
            raise ValueError('UPLOADED_POLICY_CANDIDATE_SCOPE_MISMATCH')
        from contracts.ontology_building import ArtifactPinV1
        from services.normative_semantic_production_service import NormativeSemanticProductionService
        from storage.ontology_build_store import OntologyBuildStore,ontology_build_store_path
        store=OntologyBuildStore(ontology_build_store_path(self.intents.workspace_path))
        try:
            actual=NormativeSemanticProductionService.read_persisted(store=store,
                organization_id=candidate.organization_id,workspace_id=candidate.workspace_id,
                candidate_pin=ArtifactPinV1(artifact_kind='normative_semantic_candidate_set',artifact_ref=candidate.candidate_set_ref,artifact_hash=candidate.candidate_set_hash))
        finally:
            store.close()
        if actual!=candidate:raise ValueError('UPLOADED_POLICY_CANDIDATE_RECEIPT_MISMATCH')
        return record

"""Workspace consumption of source-reviewed uploaded-policy semantics."""
import json
from datetime import datetime, timezone
from pathlib import Path
from contracts.ontology_building import ArtifactPinV1
from contracts.normative_schema import NormativeSchemaProposalEvidenceV1
from services.normative_semantic_production_service import NormativeSemanticProductionService
from services.normative_schema_production_service import NormativeSchemaProductionService
from services.tender_dev_preview_service import TenderDevPreviewService
from services.uploaded_policy_dev_eligibility import UploadedPolicyDevEligibilityService
from services.corpus_graph_schema_profile_registry import CorpusGraphSchemaProfileRegistry
from services.ontology_rule_plan_compiler import OntologyRulePlanCompiler
from storage.graph_intent_brief_store import GraphIntentBriefStore
from eos.artifact_hashing import content_hash


class TenderPolicyDevService:
    def __init__(self, review):
        self.review=review
        self.preview=TenderDevPreviewService(review)

    @staticmethod
    def superseded_candidates(store,scope):
        from contracts.normative_semantics import NormativeSemanticCandidateSetV1
        superseded=set()
        for pin in store.list_artifact_pins(**scope,schema_version='normative_semantic_candidate_set.v1'):
            raw=store.get(**scope,artifact_ref=pin.artifact_ref,contract_type=NormativeSemanticCandidateSetV1)
            if raw.profile_ref.endswith('.uploaded_policy_dev_v1') and raw.predecessor_candidate_set_ref:
                successor=NormativeSemanticProductionService.read_persisted(store=store,**scope,
                    candidate_pin=pin.model_copy(update={'artifact_kind':'normative_semantic_candidate_set'}))
                superseded.add(successor.predecessor_candidate_set_ref)
        return superseded

    def candidate(self,ctx,pin):
        scope=self.preview._scope(ctx)
        if pin.artifact_ref in self.superseded_candidates(self.review._store,scope):
            raise ValueError('UPLOADED_POLICY_CANDIDATE_SUPERSEDED')
        candidate=NormativeSemanticProductionService.read_persisted(store=self.review._store,**scope,candidate_pin=pin)
        if not candidate.development_eligibility_hash or not candidate.teaching_candidate:
            raise ValueError('UPLOADED_POLICY_DEV_CANDIDATE_REQUIRED')
        schema,_=NormativeSchemaProductionService.read_persisted(store=self.review._store,**scope,
            schema_pin=ArtifactPinV1(artifact_kind='normative_schema_contract',artifact_ref=candidate.normative_schema_ref,artifact_hash=candidate.normative_schema_hash))
        receipt=self.review._store.get(**scope,artifact_ref=schema.proposal_evidence_ref,contract_type=NormativeSchemaProposalEvidenceV1)
        record=json.loads(receipt.input_text).get('development_eligibility',{})
        if record.get('pins',{}).get('eligibility_contract')!=UploadedPolicyDevEligibilityService.CONTRACT:
            raise ValueError('UPLOADED_POLICY_NATIVE_ELIGIBILITY_REQUIRED')
        intents=GraphIntentBriefStore(ctx.workspace_root,**scope,source_registry=self.review._preparation._design._knowledge)
        owner=UploadedPolicyDevEligibilityService(intent_store=intents,profile_registry=CorpusGraphSchemaProfileRegistry())
        actual=owner.require_candidate(candidate.development_eligibility_hash,candidate)
        # A policy knowledge source must be an accessible prepared reference in
        # this actual Workspace session, never the target tender itself.
        target=self.review._target(ctx,self.review._cursor(ctx))
        if target is None:raise ValueError('UPLOADED_POLICY_TENDER_TARGET_REQUIRED')
        references=self.review._reference_materials(ctx,target[0].artifact_pin)
        if not any(p['source_identity_ref']==candidate.source_identity_ref and p['source_hash']==candidate.source_hash
            for r in references for p in r['provisions']):
            raise ValueError('UPLOADED_POLICY_CURRENT_REFERENCE_REQUIRED')
        return candidate,owner,actual

    def catalog(self,ctx):
        scope=self.preview._scope(ctx);result=[]
        superseded=self.superseded_candidates(self.review._store,scope)
        for pin in self.review._store.list_artifact_pins(**scope,schema_version='normative_semantic_candidate_set.v1'):
            from contracts.normative_semantics import NormativeSemanticCandidateSetV1
            raw=self.review._store.get(**scope,artifact_ref=pin.artifact_ref,contract_type=NormativeSemanticCandidateSetV1)
            if raw.candidate_set_ref in superseded:
                continue
            if not raw.teaching_candidate or not raw.development_eligibility_hash or not raw.profile_ref.endswith('.uploaded_policy_dev_v1'):
                continue
            try:
                candidate,_,record=self.candidate(ctx,pin.model_copy(update={'artifact_kind':'normative_semantic_candidate_set'}))
            except ValueError as e:
                if str(e) in {'UPLOADED_POLICY_NATIVE_ELIGIBILITY_REQUIRED','UPLOADED_POLICY_DEV_CANDIDATE_REQUIRED'}:continue
                raise
            result.append(dict(candidate_pin=dict(artifact_kind='normative_semantic_candidate_set',artifact_ref=candidate.candidate_set_ref,
                artifact_hash=candidate.candidate_set_hash),source_role=record.pins['source_role'],source_authority='UNADOPTED_REFERENCE',
                eligibility_hash=record.content_hash,source_binding=record.pins['proposal_source_binding'],
                source_version=record.pins['source_version'],complete_row_text=record.pins['complete_row_text'],
                source_rows=record.identity_bridge['occurrences'],rules=[f.model_dump(mode='json') for f in candidate.frames],
                unresolved_states=record.unresolved_states,authority='DEVELOPMENT / NOT LEGALLY CERTIFIED'))
        return result

    @staticmethod
    def require_known_exception_inputs(candidate,schema):
        frames={f.frame_id:f for f in candidate.frames}
        facts={f.fact_ref:f for f in schema.fact_definitions}
        for rule in candidate.frames:
            if rule.frame_kind!='rule':continue
            required=set()
            for ref in rule.exception_refs:
                exception=frames[ref]
                for predicate in exception.conditions:
                    if (facts[predicate.fact_ref].value_type!='boolean' or predicate.operator!='EQ'
                        or type(predicate.expected_value) is not bool):
                        raise ValueError('UPLOADED_POLICY_UNSUPPORTED_EXCEPTION_INPUT')
                    required.add(predicate.fact_ref)
            known={p.fact_ref for ref in rule.qualification_refs for p in frames[ref].conditions if p.operator=='EXISTS'}
            if required-known:
                raise ValueError('UPLOADED_POLICY_EXCEPTION_EVIDENCE_REQUIREMENT_MISSING')

    def compile(self,ctx,command):
        candidate,owner,record=self.candidate(ctx,command.candidate_pin)
        if command.source_role!=record.pins['source_role']:
            raise ValueError('UPLOADED_POLICY_CLASSIFICATION_MISMATCH')
        schema,_=NormativeSchemaProductionService.read_persisted(store=self.review._store,**self.preview._scope(ctx),
            schema_pin=ArtifactPinV1(artifact_kind='normative_schema_contract',artifact_ref=candidate.normative_schema_ref,artifact_hash=candidate.normative_schema_hash))
        self.require_known_exception_inputs(candidate,schema)
        scope=self.preview._scope(ctx)
        for pin in self.review._store.list_artifact_pins(**scope,schema_version='compiled_rule_plan.v1'):
            from contracts.ontology_validation import CompiledRulePlanV1
            plan=self.review._store.get(**scope,artifact_ref=pin.artifact_ref,contract_type=CompiledRulePlanV1)
            if (plan.candidate_set_ref,plan.candidate_set_hash)==(candidate.candidate_set_ref,candidate.candidate_set_hash):
                return self.preview.model(ctx,pin.model_copy(update={'artifact_kind':'compiled_rule_plan'}))[1]
        compiler=OntologyRulePlanCompiler(compiler_ref='compiler:uploaded-policy-dev:v1',
            compiler_hash='sha256:'+content_hash(Path(__import__('services.ontology_rule_plan_compiler',fromlist=['x']).__file__).read_text()))
        plan=compiler.compile(candidate=candidate,validation_contract_ref=UploadedPolicyDevEligibilityService.CONTRACT,
            validation_contract_hash=record.content_hash,competency_refs=(candidate.competency_contract_ref,),
            compiled_at=datetime.now(timezone.utc),teaching_context=ctx,source_local_owner=owner,semantic_profile='semantier_deterministic_v2')
        self.preview._scope(ctx)
        self.review._store.put(plan)
        return self.preview.model(ctx,ArtifactPinV1(artifact_kind='compiled_rule_plan',artifact_ref=plan.plan_ref,artifact_hash=plan.plan_hash))[1]

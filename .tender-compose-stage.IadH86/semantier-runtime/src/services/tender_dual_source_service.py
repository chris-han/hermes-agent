"""Composition only: retain independent plans, namespaces and intrinsic evaluation."""
from contracts.normative_conflict import NormativeSetV1, NormativeDomainBasisV2, NormativeEffectV1
from contracts.normative_schema import NormativeFactDefinitionV1
from eos.artifact_hashing import content_hash
from services.normative_conflict_analysis import NormativeSetCompiler, NormativeCompatibilityEvaluator, ConflictResolver


class TenderDualSourceService:
    POLICY = 'tender_dual_source_dev.v1'

    @staticmethod
    def validate_fact_mappings(bindings, mappings):
        """Never equate similarly named facts. Shared slots require equal semantics."""
        expected={(b['model_pin']['artifact_ref'],f['fact_ref']) for b in bindings for f in b['fact_definitions']}
        actual={(m['model_ref'],m['fact_ref']) for m in mappings}
        if not expected or expected!=actual or len(actual)!=len(mappings):
            raise ValueError('EXPLICIT_FACT_MAPPING_REQUIRED')
        definitions={(b['model_pin']['artifact_ref'],f['fact_ref']):f for b in bindings for f in b['fact_definitions']}
        shared={}
        for m in mappings:
            semantic={k:definitions[(m['model_ref'],m['fact_ref'])].get(k) for k in ('definition','value_type','allowed_values')}
            if m['context_fact_ref'] in shared and shared[m['context_fact_ref']]!=semantic:
                raise ValueError('CROSS_SOURCE_FACT_MEANING_MISMATCH')
            shared[m['context_fact_ref']]=semantic

    def compose(self, *, inputs, context_basis, evaluated_at, fact_mappings=None):
        # Inputs have already passed the current source/model/tenant owner.
        if len(inputs)!=2 or {i['binding'].get('source_role','law') for i in inputs} not in (
            {'law','screening_reference'},{'law','proposed_institutional_policy'}):
            raise ValueError('DUAL_SOURCE_LAW_AND_UNADOPTED_POLICY_REQUIRED')
        if inputs[0]['binding'].get('source_role','law')!='law' or inputs[1]['binding'].get('source_role') not in {'screening_reference','proposed_institutional_policy'}:
            raise ValueError('DUAL_SOURCE_ORDER_MISMATCH')
        scope={(i['plan'].organization_id,i['plan'].workspace_id) for i in inputs}
        if len(scope)!=1:raise ValueError('DUAL_SOURCE_TENANT_MISMATCH')
        if len({i['candidate'].source_identity_ref for i in inputs})!=2:
            raise ValueError('DUAL_SOURCE_DISTINCT_IDENTITIES_REQUIRED')
        rules=[r.rule_id for i in inputs for r in i['plan'].rules]
        if len(set(rules))!=len(rules):raise ValueError('DUAL_SOURCE_RULE_ID_COLLISION')
        # Namespace is the exact compiled hash. No title/word/tier mapping exists.
        mappings=fact_mappings if fact_mappings is not None else [dict(model_ref=i['plan'].plan_ref,fact_ref=f['fact_ref'],
            context_fact_ref='fact:'+i['plan'].plan_hash[7:]+':'+f['fact_ref'])
            for i in inputs for f in i['binding']['fact_definitions']]
        self.validate_fact_mappings([i['binding'] for i in inputs],mappings)
        observed_slots={}
        for i in inputs:
            mapping={m['fact_ref']:m['context_fact_ref'] for m in mappings if m['model_ref']==i['plan'].plan_ref}
            for fact,value in i['observed_facts'].facts.items():
                if value is None:
                    continue
                slot=mapping[fact]
                if slot in observed_slots and content_hash(observed_slots[slot])!=content_hash(value):
                    raise ValueError('DUAL_SOURCE_FACT_VALUE_CONFLICT')
                observed_slots[slot]=value
        frozen=dict(policy_version=self.POLICY,authority='DEVELOPMENT / NOT LEGALLY CERTIFIED',
            members=[dict(binding=i['binding'],execution_epoch=i['execution_epoch'].model_dump(mode='json'),
                observed_facts=i['observed_facts'].model_dump(mode='json'),
                evaluation=i['evaluation'].model_dump(mode='json')) for i in inputs],
            fact_mappings=mappings,mapping_basis='EXPLICIT_EQUAL_SEMANTICS' if fact_mappings is not None else 'SOURCE_NAMESPACES_ONLY',**context_basis)
        digest=content_hash(frozen);context_ref='tender-dual-source-context:'+digest
        sets=[NormativeSetCompiler().compile(candidate=i['candidate'],plan=i['plan'],evaluation=i['evaluation'],
            observed_facts=i['observed_facts'],
            context_ref=context_ref,context_hash='sha256:'+digest,formed_at=evaluated_at) for i in inputs]
        effects=[];facts=[]
        for i,s in zip(inputs,sets,strict=True):
            mapping={m['fact_ref']:m['context_fact_ref'] for m in mappings if m['model_ref']==i['plan'].plan_ref}
            for effect in s.effects:
                payload=effect.model_dump(mode='json',exclude={'effect_ref','effect_hash'})
                payload['fact_ref']=mapping[effect.fact_ref];h=content_hash(payload)
                effects.append(NormativeEffectV1(effect_ref='normative-effect:'+h,effect_hash='sha256:'+h,**payload))
            facts.extend(NormativeFactDefinitionV1.model_validate({**f,'fact_ref':mapping[f['fact_ref']]}) for f in i['binding']['fact_definitions'])
        # Namespace isolation is intentional: equivalent regulated effect/action,
        # actor, scope, effectivity and exceptions need independent support before
        # any cross-source equivalence or legal precedence can be asserted.
        unresolved={r for s in sets for r in s.unresolved_refs}
        if fact_mappings is None:
            unresolved.add('evidence:cross-source-applicable-effect-equivalence-not-established')
        else:
            # An equal typed fact alone does not establish the same regulated actor/object.
            actors={(f.actor_ref,f.object_ref) for i in inputs for f in i['candidate'].frames if f.frame_kind=='rule'}
            if len(actors)!=1:
                raise ValueError('CROSS_SOURCE_REGULATED_SUBJECT_MISMATCH')
        merged_facts={}
        for fact in facts:
            previous=merged_facts.get(fact.fact_ref)
            if previous is None:
                merged_facts[fact.fact_ref]=fact
            else:
                merged_facts[fact.fact_ref]=fact.model_copy(update=dict(
                    schema_object_refs=tuple(sorted(set(previous.schema_object_refs)|set(fact.schema_object_refs))),
                    evidence_refs=tuple(sorted(set(previous.evidence_refs)|set(fact.evidence_refs)))))
        org,ws=next(iter(scope))
        basis=dict(schema_version='normative_set.v1',organization_id=org,workspace_id=ws,
            context_ref=context_ref,context_hash='sha256:'+digest,
            compiled_rule_plan_ref=context_ref,compiled_rule_plan_hash='sha256:'+digest,
            compiled_rule_plan_pins=tuple(i['binding']['model_pin'] for i in inputs),
            member_rule_refs=tuple(sorted({r for s in sets for r in s.member_rule_refs})),
            inactive_rule_refs=tuple(sorted({r for s in sets for r in s.inactive_rule_refs})),
            unknown_rule_refs=tuple(sorted({r for s in sets for r in s.unknown_rule_refs})),
            effects=tuple(sorted(effects,key=lambda e:e.effect_ref)),closure_state='INCOMPLETE' if unresolved else 'COMPLETE',
            unresolved_refs=tuple(sorted(unresolved)),domain_basis=NormativeDomainBasisV2(
                organization_id=org,workspace_id=ws,schema_ref=context_ref,schema_hash='sha256:'+digest,
                facts=tuple(merged_facts[k] for k in sorted(merged_facts))),formed_at=evaluated_at)
        from pydantic import TypeAdapter
        h=content_hash(TypeAdapter(dict).dump_python(basis,mode='json'))
        combined=NormativeSetV1(normative_set_ref='normative-set:'+h,normative_set_hash='sha256:'+h,**basis)
        evaluator=NormativeCompatibilityEvaluator(evaluator_ref=self.POLICY,
            evaluator_hash='sha256:'+content_hash(dict(policy=self.POLICY)))
        result=evaluator.evaluate(normative_set=combined,evaluated_at=evaluated_at)
        resolution=None
        if result.outcome=='CONFLICT':
            core=evaluator.extract_core(normative_set=combined,result=result)
            # No cross-source priority declaration is invented. Existing plan
            # precedence is consulted only after detection; it cannot silently
            # acquire authority over a rule in the other source.
            resolution=ConflictResolver().resolve(core=core,plan=inputs[0]['plan'],
                observed_facts=inputs[0]['observed_facts'].facts,resolved_at=evaluated_at).model_dump(mode='json')
        return dict(context_ref=context_ref,context_hash='sha256:'+digest,binding=frozen,
            normative_set=combined.model_dump(mode='json'),compatibility=result.model_dump(mode='json'),
            conflict_resolution=resolution,questions=dict(source_to_source=('NOT_APPLICABLE' if any(not s.member_rule_refs and not s.unknown_rule_refs for s in sets) else result.outcome),
                tender_to_law=inputs[0]['evaluation'].model_dump(mode='json'),
                tender_to_policy=inputs[1]['evaluation'].model_dump(mode='json')),
            unresolved_legal_evidence=[
                'Applicable higher-law provision governing this policy action, with verified source/version/scope/effectivity',
                'Equivalent regulated action, actors, objects and normative effects across the two sources',
                'Project applicability and special statutory reason/exception facts',
                'Lawful source-supported priority relation, only if an actual conflict is established'])

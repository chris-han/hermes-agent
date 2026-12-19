"""Scoped DEV consumption through existing review, source and evaluator owners."""
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from contracts.ontology_building import ArtifactPinV1
from contracts.ontology_admission import RuntimeExecutionEpochV1
from contracts.ontology_paired_evaluation import ObservedFactsV1
from contracts.ontology_validation import CompiledRulePlanV1
from contracts.normative_schema import NormativeSchemaProposalEvidenceV1
from contracts.evidence_location import EvidenceRef
from contracts.tender_dev_preview import TenderDevPreviewV1
from eos.artifact_hashing import content_hash
from services.teaching_candidate_scope import require_teaching_scope
from services.normative_semantic_production_service import NormativeSemanticProductionService
from services.normative_schema_production_service import NormativeSchemaProductionService
from services.deterministic_rule_evaluator import DeterministicRuleEvaluator
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref


class TenderDevPreviewService:
    def __init__(self, review):
        self.review = review
        self.store = review._store
        # One handler-owned instance: immutable model/source checks are reused
        # only within this request, never across tenant or authority refreshes.
        self._models = {}
        self._candidates = {}

    def _scope(self, ctx):
        self.review._scope(ctx)
        scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
        require_teaching_scope(ctx, **scope)
        return scope

    def model(self, ctx, pin):
        scope = self._scope(ctx)
        if pin.artifact_kind != 'compiled_rule_plan':
            raise ValueError('DEV_PREVIEW_MODEL_KIND_MISMATCH')
        key=(ctx.organization_id,ctx.workspace_id,ctx.user_id,pin.artifact_ref,pin.artifact_hash)
        if key in self._models:
            return self._models[key]
        plan = self.store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=CompiledRulePlanV1)
        if plan is None or plan.plan_hash != pin.artifact_hash:
            raise ValueError('DEV_PREVIEW_MODEL_PIN_MISMATCH')
        from services.tender_native_dev_execution import validate_dev_plan_identity
        validate_dev_plan_identity(plan)
        candidate_pin = ArtifactPinV1(artifact_kind='normative_semantic_candidate_set', artifact_ref=plan.candidate_set_ref, artifact_hash=plan.candidate_set_hash)
        candidate = NormativeSemanticProductionService.read_persisted(store=self.store, **scope, candidate_pin=candidate_pin)
        schema_pin = ArtifactPinV1(artifact_kind='normative_schema_contract', artifact_ref=candidate.normative_schema_ref, artifact_hash=candidate.normative_schema_hash)
        schema, _ = NormativeSchemaProductionService.read_persisted(store=self.store, **scope, schema_pin=schema_pin)
        if not (candidate.teaching_candidate and schema.teaching_candidate and
                plan.development_eligibility_hash == candidate.development_eligibility_hash == schema.development_eligibility_hash):
            raise ValueError('DEV_PREVIEW_ELIGIBILITY_MISMATCH')
        receipt = self.store.get(**scope, artifact_ref=schema.proposal_evidence_ref, contract_type=NormativeSchemaProposalEvidenceV1)
        source = json.loads(receipt.input_text)
        from storage.graph_intent_brief_store import GraphIntentBriefStore
        sources = GraphIntentBriefStore(ctx.workspace_root, **scope, source_registry=self.review._preparation._design._knowledge)
        identity, document = sources.resolve_evidence_source(source_identity_ref=candidate.source_identity_ref,
            canonical_source_ir_ref=candidate.canonical_source_ir_ref, canonical_source_ir_hash=candidate.canonical_source_ir_hash)
        if identity.source_hash != candidate.source_hash:
            raise ValueError('DEV_PREVIEW_SOURCE_HASH_MISMATCH')
        evidence = []
        required = plan.required_source_evidence_refs
        for raw in NormativeSchemaProductionService.source_evidence(source):
            if raw['evidenceRef'] not in required:
                continue
            ref = EvidenceRef.model_validate(raw)
            resolved = resolve_evidence_ref(ref, document, artifact_ref=candidate.canonical_source_ir_ref, selector_hash=ref.selector_hash)
            if resolved.status != 'exact':
                raise ValueError('DEV_PREVIEW_EXACT_SOURCE_REQUIRED')
            evidence.append(dict(identity=identity.model_dump(mode='json', by_alias=True),
                canonical_source_ir=dict(artifact_kind='canonical_source_ir', artifact_ref=candidate.canonical_source_ir_ref, artifact_hash=candidate.canonical_source_ir_hash),
                evidence=raw, status=resolved.status, location=resolved.location))
        if {e['evidence']['evidenceRef'] for e in evidence} != required:
            raise ValueError('DEV_PREVIEW_RULE_SOURCE_MISSING')
        eligibility_pins = source.get('development_eligibility', {}).get('pins', {})
        policy_role = eligibility_pins.get('source_role')
        binding = dict(authority='DEVELOPMENT / NOT LEGALLY CERTIFIED', organization_id=ctx.organization_id,
            workspace_id=ctx.workspace_id, model_pin=pin.model_dump(mode='json'), semantic_profile=plan.semantic_profile,
            eligibility_hash=plan.development_eligibility_hash, candidate_pin=candidate_pin.model_dump(mode='json'),
            schema_pin=schema_pin.model_dump(mode='json'), fact_definitions=[f.model_dump(mode='json') for f in schema.fact_definitions],
            source_version=identity.source_version, source_hash=identity.source_hash,
            legal_source_context=source.get('legal_source_context'),
            development_source_qualification=source.get('development_eligibility'), source_evidence=evidence,
            rules=[dict(**r.model_dump(mode='json'), rule_hash='sha256:'+content_hash(r.model_dump(mode='json')),
                        frame_hash=next(f.frame_hash for f in candidate.frames if f.frame_id==r.ir_node_ref)) for r in plan.rules])
        if policy_role is not None:
            binding.update(source_role=policy_role, source_authority='UNADOPTED_REFERENCE')
        elif eligibility_pins.get('source_authority') == 'UNREGISTERED_DEV_REFERENCE':
            binding['source_authority'] = 'UNREGISTERED_DEV_REFERENCE'
        result=plan, dict(binding, binding_hash='sha256:'+content_hash(binding))
        self._models[key]=result
        self._candidates[plan.plan_ref] = candidate
        return result

    def judge_candidate(self, plan, binding, rule, *, include_companions=False):
        """Bind selected execution predicates to their retained authored meaning."""
        candidate = self._candidates[plan.plan_ref]
        frame, = (item for item in candidate.frames if item.frame_id == rule["ir_node_ref"]
                  and item.frame_kind == "rule" and item.frame_hash == rule["frame_hash"])
        fact_refs = {
            predicate[key] for predicate in (*rule["predicates"], *rule["exception_predicates"])
            for key in ("fact_ref", "comparison_fact_ref") if predicate.get(key) is not None
        }
        fact_refs.update(effect.fact_ref for effect in frame.rule_effects or ())
        result = {
            "plan_ref": plan.plan_ref, "plan_hash": plan.plan_hash,
            "rule": rule,
            "normative_frame": frame.model_dump(mode="json", include={
                "frame_id", "frame_hash", "actor_ref", "object_ref", "modality",
                "consequence", "rule_effects", "interpretation_required", "evidence_refs",
            }),
            "fact_definitions": [row for row in binding["fact_definitions"] if row["fact_ref"] in fact_refs],
        }
        if include_companions:
            related = {
                sibling["ir_node_ref"] for sibling in binding["rules"]
                if sibling["rule_id"] != rule["rule_id"]
                and not set(sibling["evidence_refs"]).isdisjoint(rule["evidence_refs"])
            }
            result["companion_frames"] = [
                item.model_dump(mode="json", include={
                    "frame_id", "frame_hash", "actor_ref", "object_ref", "modality", "consequence",
                })
                for item in candidate.frames
                if item.frame_id in related and item.frame_kind == "rule"
                and item.actor_ref == frame.actor_ref and item.object_ref == frame.object_ref
            ]
        return result

    def catalog(self, ctx):
        scope = self._scope(ctx)
        models = []
        from services.tender_policy_dev_service import TenderPolicyDevService
        superseded=TenderPolicyDevService.superseded_candidates(self.store,scope)
        for pin in self.store.list_artifact_pins(**scope, schema_version='compiled_rule_plan.v1'):
            if pin.artifact_ref.startswith('compiled-rule-plan:dev-source-local:'):
                actual_pin = pin.model_copy(update={'artifact_kind':'compiled_rule_plan'})
                plan,binding=self.model(ctx, actual_pin)
                if plan.candidate_set_ref not in superseded:
                    models.append(binding)
        return models

    @staticmethod
    def validate_observations(binding, observations):
        """Validate supplied keys and return the observed facts for new previews."""
        definitions = {d['fact_ref']: d for d in binding['fact_definitions']}
        if set(observations) - definitions.keys():
            raise ValueError('DEV_PREVIEW_UNKNOWN_FACT')
        for key, value in observations.items():
            if value is None:
                continue
            d = definitions[key]
            kind = d['value_type']
            valid = ((kind == 'boolean' and type(value) is bool) or
                (kind == 'boolean_list' and isinstance(value, list) and all(v is None or type(v) is bool for v in value)) or
                (kind == 'string' and isinstance(value,str)) or
                (kind == 'integer' and type(value) is int) or
                (kind == 'number' and type(value) in {int,float}) or
                (kind == 'date' and isinstance(value,str)))
            if not valid or (d.get('allowed_values') and value not in d['allowed_values']):
                raise ValueError('DEV_PREVIEW_FACT_TYPE_MISMATCH')
        return {key: value for key, value in observations.items() if value is not None}

    @staticmethod
    def _evaluation_inputs(*, plan, candidate, facts, target_refs, evaluated_at, event_ref):
        observed = ObservedFactsV1.create(
            organization_id=plan.organization_id, workspace_id=plan.workspace_id,
            facts=facts, evidence_refs=target_refs, frozen_at=evaluated_at)
        evaluator_path = Path(__file__).with_name('deterministic_rule_evaluator.py')
        epoch = RuntimeExecutionEpochV1.create(
            organization_id=plan.organization_id, workspace_id=plan.workspace_id,
            business_event_ref=event_ref, plan_ref=plan.plan_ref,
            plan_version_hash=plan.plan_hash,
            canonical_normative_ir_hash=candidate.canonical_source_ir_hash,
            effective_policy_ref=plan.plan_ref, effective_policy_hash=plan.plan_hash,
            runtime_program_hash='sha256:' + sha256(evaluator_path.read_bytes()).hexdigest(),
            intake_at=evaluated_at, business_effective_at=evaluated_at)
        return epoch, observed

    @staticmethod
    def _require_weight_axes(binding, selection):
        from contracts.normative_schema import NormativeFactDefinitionV1

        definitions = {item["fact_ref"]: item for item in binding["fact_definitions"]}
        axes = []
        for ref, role in ((selection.price_fact_ref, "price"), (selection.second_fact_ref, "nonprice")):
            if ref not in definitions:
                raise ValueError("WEIGHTED_SCENARIO_AXIS_REQUIRED")
            axis = NormativeFactDefinitionV1.model_validate(definitions[ref]).weight_axis
            if axis is None or axis.role != role:
                raise ValueError("WEIGHTED_SCENARIO_AXIS_REQUIRED")
            axes.append(axis)
        if axes[0].allocation_ref != axes[1].allocation_ref:
            raise ValueError("WEIGHTED_SCENARIO_ALLOCATION_MISMATCH")

    @staticmethod
    def _weighted_snapshot(*, selection, plan, candidate, observed_facts, evaluation, context_pin):
        from dataclasses import asdict
        from contracts.tender_dev_preview import WeightedScenarioSnapshotV1
        from services.governed_what_if_projection import project_evaluated_allocation

        disposition = DeterministicRuleEvaluator()._scoped_disposition_from_evaluation(
            candidate=candidate, plan=plan, rule_id=selection.rule_id, observed_facts=observed_facts,
            context_pin=context_pin, evaluation=evaluation,
        )
        point = project_evaluated_allocation(
            plan=plan, disposition=disposition, observed_facts=observed_facts,
            price_fact_ref=selection.price_fact_ref, second_fact_ref=selection.second_fact_ref,
        )
        return WeightedScenarioSnapshotV1(
            selection=selection, evaluation_policy=disposition["policy_version"],
            outcome=disposition["proposed_outcome"], reason_code=disposition["reason_code"],
            **asdict(point),
        )

    def evaluate(self, ctx, command):
        self._scope(ctx)
        cursor = self.review._cursor(ctx, command.cursor_ref)
        if cursor.revision != command.expected_material_context_revision:
            raise ValueError('DEV_PREVIEW_STALE_CONTEXT')
        target = self.review._target(ctx, cursor, command.target_artifact_pin, command.preparation_pin)
        _, preparation, identity, document, _ = target
        items = {item['subject']['evidence_ref']: item for item in self.review._items(identity, document, preparation)}
        item = items.get(command.subject.evidence_ref)
        if item is None or item['subject'] != command.subject.model_dump(mode='json'):
            raise ValueError('DEV_PREVIEW_DOCUMENT_EVIDENCE_MISMATCH')
        if command.decision_intent:
            self.review._validate_supporting_citations(ctx, tuple(entry.citation for entry in command.decision_intent))
        intent = {"decision_intent": [entry.model_dump(mode="json") for entry in command.decision_intent]} if command.decision_intent else {}
        target_refs = (command.subject.evidence_ref,)
        if command.supporting_subject is not None:
            supporting = items.get(command.supporting_subject.evidence_ref)
            if (supporting is None or supporting is item
                or supporting['subject'] != command.supporting_subject.model_dump(mode='json')):
                raise ValueError('DEV_PREVIEW_SUPPORTING_OCCURRENCE_MISMATCH')
            evidence = EvidenceRef.model_validate(supporting['evidence'])
            resolved = resolve_evidence_ref(evidence, document, artifact_ref=preparation.canonical_source_ir_pin.artifact_ref,
                                            selector_hash=evidence.selector_hash)
            if resolved.status != 'exact':
                raise ValueError('DEV_PREVIEW_EXACT_SUPPORTING_OCCURRENCE_REQUIRED')
            item = dict(item, supporting_occurrence=dict(
                subject=supporting['subject'], identity=identity.model_dump(mode='json', by_alias=True),
                canonical_source_ir=preparation.canonical_source_ir_pin.model_dump(mode='json'),
                evidence=supporting['evidence'], status=resolved.status, location=resolved.location))
            target_refs += (command.supporting_subject.evidence_ref,)
        plan, binding = self.model(ctx, command.model_pin)
        if binding['binding_hash'] != command.binding_hash:
            raise ValueError('DEV_PREVIEW_STALE_BINDING')
        from services.tender_policy_dev_service import TenderPolicyDevService
        superseded=TenderPolicyDevService.superseded_candidates(self.store,self._scope(ctx))
        if plan.candidate_set_ref in superseded:
            raise ValueError('UPLOADED_POLICY_CANDIDATE_SUPERSEDED')
        observations = self.validate_observations(binding, command.observations)
        additional = []
        for member in command.additional_models:
            other_plan, other_binding = self.model(ctx, member.model_pin)
            if other_binding['binding_hash'] != member.binding_hash:
                raise ValueError('DEV_PREVIEW_STALE_BINDING')
            if other_plan.candidate_set_ref in superseded:
                raise ValueError('UPLOADED_POLICY_CANDIDATE_SUPERSEDED')
            facts = self.validate_observations(other_binding, member.observations)
            additional.append((other_plan, other_binding, facts))
        basis = self.review._basis(ctx, target)
        epoch = 'tender-dev-preview:'+content_hash(dict(session=self.review._session, actor=ctx.user_id,
            binding=binding['binding_hash'], target=basis['target_artifact_pin'], preparation=basis['preparation_pin'],
            subject=command.subject.model_dump(mode='json'), observations=observations,
            kind=command.observation_kind, note=command.observation_note, request_id=command.request_id,
            **intent,
            **({'supporting_subject':command.supporting_subject.model_dump(mode='json')} if command.supporting_subject else {}),
            **({'weighted_scenario': command.weighted_scenario.model_dump(mode='json')} if command.weighted_scenario else {}),
            **({'additional_models':[{**member.model_dump(mode='json'), 'observations': facts}
                                     for member, (_, _, facts) in zip(command.additional_models, additional)]} if additional else {})))
        evaluated_at = datetime.fromisoformat(basis['recorded_at'].replace('Z','+00:00'))
        candidate = self._candidates[plan.plan_ref]
        execution_epoch, observed_facts = self._evaluation_inputs(
            plan=plan, candidate=candidate, facts=observations, target_refs=target_refs,
            evaluated_at=evaluated_at, event_ref=epoch)
        result = DeterministicRuleEvaluator().evaluate_rules(plan=plan,
            execution_epoch=execution_epoch, observed_facts=observed_facts,
            target_evidence_refs=target_refs, evaluated_at=evaluated_at)
        combined = None
        if additional:
            from services.tender_dual_source_service import TenderDualSourceService
            inputs = []
            for member_plan, member_binding, facts in [(plan,binding,observations), *additional]:
                candidate = NormativeSemanticProductionService.read_persisted(store=self.store, **self._scope(ctx),
                    candidate_pin=ArtifactPinV1.model_validate(member_binding['candidate_pin']))
                member_epoch, member_observed = (execution_epoch, observed_facts) if member_plan == plan else self._evaluation_inputs(
                    plan=member_plan, candidate=candidate, facts=facts, target_refs=target_refs,
                    evaluated_at=result.evaluated_at, event_ref=epoch)
                evaluation = result if member_plan == plan else DeterministicRuleEvaluator().evaluate_rules(
                    plan=member_plan, execution_epoch=member_epoch, observed_facts=member_observed,
                    target_evidence_refs=target_refs, evaluated_at=result.evaluated_at)
                inputs.append(dict(plan=member_plan,binding=member_binding,candidate=candidate,
                    execution_epoch=member_epoch,observed_facts=member_observed,evaluation=evaluation))
            combined = TenderDualSourceService().compose(inputs=inputs,context_basis=dict(
                target_artifact_pin=basis['target_artifact_pin'],preparation_pin=basis['preparation_pin'],
                subject=command.subject.model_dump(mode='json'),actor_ref=ctx.user_id,session_ref=self.review._session,
                observation_kind=command.observation_kind,observation_note=command.observation_note),evaluated_at=result.evaluated_at)
        weighted_scenario = None
        if command.weighted_scenario is not None:
            self._require_weight_axes(binding, command.weighted_scenario)
            weighted_scenario = self._weighted_snapshot(
                selection=command.weighted_scenario, plan=plan, candidate=candidate,
                observed_facts=observed_facts, evaluation=result, context_pin=command.preparation_pin,
            )
        preview = TenderDevPreviewV1.create(**basis, **intent,
            **({"weighted_scenario": weighted_scenario.model_dump(mode="json")} if weighted_scenario else {}),
            **({'combined_context':combined} if combined else {}), request_id=command.request_id, idempotency_key=command.request_id,
            model_binding=binding, subject=command.subject.model_dump(mode='json'),
            execution_epoch=execution_epoch.model_dump(mode='json'),
            observed_facts=observed_facts.model_dump(mode='json'),
            observation_kind=command.observation_kind, observation_note=command.observation_note,
            document_evidence=item, evaluation=result.model_dump(mode='json'))
        from services.tender_missing_basis import project_missing_basis
        frozen = preview.model_dump(mode='json', exclude={'preview_ref', 'preview_hash'})
        preview = TenderDevPreviewV1.create(**frozen, missing_basis=project_missing_basis(preview))
        # This artifact kind cannot enter governed findings/report inventories.
        current = self.review._cursor(ctx, command.cursor_ref)
        if current.revision != cursor.revision:
            raise ValueError('DEV_PREVIEW_STALE_CONTEXT')
        self.review._target(ctx, current, command.target_artifact_pin, command.preparation_pin)
        self.store.put(preview)
        return preview

    def history(self, ctx):
        self._scope(ctx)
        target = self.review._target(ctx, self.review._cursor(ctx))
        if target is None:
            return []
        result = []
        for row in self.review._rows(ctx, target[0].artifact_pin, 'tender_dev_preview.v1', 100,
                                     preparation_pin=target[0].preparation_pin):
            preview = TenderDevPreviewV1.model_validate_json(row[0])
            if preview.preparation_pin != target[0].preparation_pin:
                continue
            self.validate_saved(ctx, preview)
            result.append(preview.model_dump(mode='json'))
        return result

    def validate_saved(self, ctx, preview):
        self._scope(ctx)
        if preview.decision_intent:
            self.review._validate_supporting_citations(ctx, tuple(entry.citation for entry in preview.decision_intent))
        plan, binding = self.model(ctx, ArtifactPinV1.model_validate(preview.model_binding['model_pin']))
        if binding != preview.model_binding:
            raise ValueError('DEV_PREVIEW_STALE_BINDING')
        # Replay uses the facts persisted at evaluation time, including historical nulls.
        replay = DeterministicRuleEvaluator().evaluate_rules(plan=plan,
            execution_epoch=preview.execution_epoch, observed_facts=preview.observed_facts,
            target_evidence_refs=preview.target_evidence_refs, evaluated_at=preview.evaluation.evaluated_at)
        if replay != preview.evaluation:
            raise ValueError('DEV_PREVIEW_REPLAY_MISMATCH')
        if preview.weighted_scenario is not None:
            self._require_weight_axes(binding, preview.weighted_scenario.selection)
            projected = self._weighted_snapshot(
                selection=preview.weighted_scenario.selection, plan=plan, candidate=self._candidates[plan.plan_ref],
                observed_facts=preview.observed_facts, evaluation=replay, context_pin=preview.preparation_pin,
            )
            if projected != preview.weighted_scenario:
                raise ValueError("WEIGHTED_SCENARIO_REPLAY_MISMATCH")
        if preview.combined_context is not None:
            from services.tender_dual_source_service import TenderDualSourceService
            saved = preview.combined_context
            inputs = []
            for member in saved['binding']['members']:
                member_plan, member_binding = self.model(ctx, ArtifactPinV1.model_validate(member['binding']['model_pin']))
                if member_binding != member['binding']:
                    raise ValueError('DEV_PREVIEW_STALE_BINDING')
                member_observed = ObservedFactsV1.model_validate(member['observed_facts'])
                self.validate_observations(member_binding, member_observed.facts)
                candidate = NormativeSemanticProductionService.read_persisted(store=self.store, **self._scope(ctx),
                    candidate_pin=ArtifactPinV1.model_validate(member_binding['candidate_pin']))
                member_epoch = RuntimeExecutionEpochV1.model_validate(member['execution_epoch'])
                result = DeterministicRuleEvaluator().evaluate_rules(plan=member_plan,
                    execution_epoch=member_epoch, observed_facts=member_observed,
                    target_evidence_refs=preview.target_evidence_refs, evaluated_at=preview.evaluation.evaluated_at)
                if result.model_dump(mode='json') != member['evaluation']:
                    raise ValueError('DUAL_SOURCE_REPLAY_MISMATCH')
                inputs.append(dict(plan=member_plan,binding=member_binding,candidate=candidate,
                    execution_epoch=member_epoch,observed_facts=member_observed,evaluation=result))
            frozen={k:v for k,v in saved['binding'].items() if k not in {'policy_version','authority','members','fact_mappings','mapping_basis'}}
            if TenderDualSourceService().compose(inputs=inputs,context_basis=frozen,evaluated_at=preview.evaluation.evaluated_at,
                fact_mappings=saved['binding']['fact_mappings'] if saved['binding']['mapping_basis']=='EXPLICIT_EQUAL_SEMANTICS' else None)!=saved:
                raise ValueError('DUAL_SOURCE_REPLAY_MISMATCH')
        return preview

    def reopen(self, ctx, pin):
        return self.validate_saved(ctx, self.review._get(ctx, pin, TenderDevPreviewV1))

    def advisory_snapshot(self, ctx, pin, command, target):
        preview = self.reopen(ctx, pin)
        if preview.weighted_scenario is not None:
            raise ValueError("WEIGHTED_SCENARIO_IS_COUNTERFACTUAL_ONLY")
        basis = self.review._basis(ctx, target)
        if (preview.subject != command.subject or
            any(preview.model_dump(mode='json')[name] != basis[name] for name in
                ('target_artifact_pin','preparation_pin','source_identity_ref','source_hash','canonical_source_ir_pin'))):
            raise ValueError('DEV_ADVISORY_SOURCE_MISMATCH')
        return preview.model_dump(mode='json')

"""Produce advisory semantic frames from replay-verified source/schema inputs."""
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from contracts.normative_schema import NormativeSchemaContractV1, NormativeSchemaProposalEvidenceV1
from contracts.normative_semantics import (
    ASCII_ID, NormativeFrameV1, NormativeSemanticCandidateSetV1,
    NormativeSemanticProposalEvidenceV1, NormativeSemanticCorrectionReviewV1, NormativeDiscoverySupportV1,
)
from contracts.ontology_building import ArtifactPinV1
from eos.artifact_hashing import canonical_json, content_hash
from services.normative_schema_production_service import NormativeSchemaProductionService
from services.normative_legal_source_context import LEGAL_SOURCE_CONTEXT_HASH
from services.normative_source_prompt_view import (
    provider_input_text, registered_calendar_window, verify_provider_input, PROMPT_VIEW_HASH,
)
from storage.ontology_build_store import OntologyBuildStore


class _Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frames: tuple[NormativeFrameV1, ...]
    unresolved_slot_refs: tuple[str, ...]


class NormativeSemanticProductionService:
    COMPILER_REF = "compiler:source-normative-semantics:v3"
    RUNTIME_COMPILER_REF = "compiler:source-normative-semantics:runtime-v1"

    def __init__(self, *, llm, provider: str, model: str, request_context=None, reexecution_control=None):
        self.llm, self.provider, self.model = llm, provider, model
        self.request_context, self.reexecution_control = request_context, reexecution_control
        self.instructions = (Path(__file__).resolve().parents[1] /
            "prompts/normative_semantic_production_v19.txt").read_text(encoding="utf-8")
        self.scoped_instructions = (Path(__file__).resolve().parents[1] /
            "prompts/normative_semantic_production_scoped_v2.txt").read_text(encoding="utf-8")
        self.compiler_hash = "sha256:" + sha256(Path(__file__).read_bytes() + PROMPT_VIEW_HASH.encode('ascii') + LEGAL_SOURCE_CONTEXT_HASH.encode('ascii')).hexdigest()
        self.output_schema = _Proposal.model_json_schema()
        for definition in self.output_schema.get("$defs", {}).values():
            properties = definition.get("properties", {})
            if "frame_hash" in properties:
                del properties["frame_hash"]
                definition["required"] = sorted((set(definition["required"]) - {"frame_hash"})
                    | {"frame_kind", "epistemic_status"})
            if properties.get("frame_kind", {}).get("const") in {"scope", "qualification"}:
                definition["required"] = sorted(set(definition["required"]) | {"conditions"})
            if properties.get("frame_kind", {}).get("const") == "entity_distinction":
                definition["required"] = sorted(set(definition["required"]) | {"rule_effects"})

    @staticmethod
    def _omit_schema_annotations(value):
        if isinstance(value, list):
            return [NormativeSemanticProductionService._omit_schema_annotations(item) for item in value]
        if not isinstance(value, dict):
            return value
        return {key: NormativeSemanticProductionService._omit_schema_annotations(item)
                for key, item in value.items() if key not in {"title", "description", "default"}}

    @classmethod
    def _scoped_output_schema(cls, schema, *, fact_refs):
        projected = cls._omit_schema_annotations(schema)
        projected["properties"]["unresolved_slot_refs"]["items"]["pattern"] = ASCII_ID.pattern
        definitions = projected["$defs"]
        # The generator and the compiler must use the same source vocabulary.
        # Specialize only the projected copy, never the next request's schema.
        if fact_refs:
            for name in ("SemanticPredicateV1", "RuleEffectV1"):
                definitions[name]["properties"]["fact_ref"]["enum"] = sorted(fact_refs)
            dates = sorted(ref for ref, kind in fact_refs.items() if kind == "date")
            if dates:
                definitions["TemporalConditionFrameV1"]["properties"]["event_time_ref"]["enum"] = dates
        frames = [definition for definition in definitions.values()
                  if "frame_kind" in definition.get("properties", {})]
        common = {name: value for name, value in frames[0]["properties"].items()
                  if all(frame["properties"].get(name) == value for frame in frames)}
        definitions["CommonFrameFields"] = {"type": "object", "properties": common}
        for frame in frames:
            frame.pop("additionalProperties", None)  # The native compiler verifies the complete frame.
            frame["allOf"] = [{"$ref": "#/$defs/CommonFrameFields"}]
            for name in common:
                frame["properties"].pop(name)
        return projected

    @classmethod
    def persist_authored_draft(cls, *, store, intent_store, authority_resolver, actor_context,
        origin_pin, competency_pin, schema_output, semantic_output, source_scope,
        agent_ref, rationale, request_id, reviewed_at, supporting_source_scopes=()):
        """Persist source-scoped authored frames, never compile/admit a draft.

        The schema reference deliberately pins the reviewed proposal receipt,
        not a SchemaDecision or admitted NormativeSchemaContract. Production
        consumers reject this explicit authoring state.
        """
        from services.runtime_context_transition_service import RuntimeAuthorityResolver
        from storage.graph_intent_brief_store import GraphIntentBriefStore
        if (not isinstance(store, OntologyBuildStore) or not isinstance(intent_store, GraphIntentBriefStore)
            or not isinstance(authority_resolver, RuntimeAuthorityResolver)):
            raise TypeError("authored semantic drafts require production owners")
        parsed = _Proposal.model_validate(semantic_output)
        if not parsed.frames or not parsed.unresolved_slot_refs:
            raise ValueError("authored semantic drafts require frames and unresolved dependencies")
        # Check the proposed frames before publishing the schema review.
        from services.graph_intent_discovery_service import GraphIntentDiscoveryService
        from contracts.ontology_building import CompetencyContractV1
        scope = dict(organization_id=actor_context.organization_id, workspace_id=actor_context.workspace_id)
        authority_resolver.require_current_actor(actor_context=actor_context)
        competency = store.get(**scope, artifact_ref=competency_pin.artifact_ref, contract_type=CompetencyContractV1)
        if competency is None or competency.competency_contract_hash != competency_pin.artifact_hash:
            raise ValueError("NORMATIVE_SEMANTIC_COMPETENCY_PIN_MISMATCH")
        brief = intent_store.get(competency.graph_intent_brief_ref, graph_intent_hash=competency.graph_intent_brief_hash)
        document = GraphIntentDiscoveryService(intent_store.workspace_path, intent_store=intent_store)._load_bound_canonical_source_ir(brief)
        binding = brief.source_binding
        identity = intent_store.source_registry.get_source_identity(**scope,
            source_identity_ref=binding.source_identity_ref, lineage_id=binding.lineage_id)
        from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_for_block
        evidence = [evidence_ref_for_block(document, block, source_identity=identity,
            created_at=reviewed_at).model_dump(mode="json", by_alias=True) for block in document.blocks]
        selected = NormativeSchemaProductionService._draft_source_evidence(
            document, evidence, (source_scope, *supporting_source_scopes),
        )
        parsed = parsed.model_copy(update=dict(frames=tuple(f.model_copy(update=dict(
            frame_hash="sha256:"+content_hash(f.model_dump(mode="json",exclude={"frame_hash"})))) for f in parsed.frames)))
        cls._validate_frames(parsed.frames, selected)
        facts = {fact["fact_ref"] for fact in schema_output.get("fact_definitions", [])}
        if any(p.fact_ref not in facts for f in parsed.frames for p in (getattr(f, "conditions", ()) or ())):
            raise ValueError("NORMATIVE_SEMANTIC_DRAFT_FACT_DEFINITION_REQUIRED")
        schema_receipt, decision = NormativeSchemaProductionService.review_authored_draft_persisted(
            store=store, intent_store=intent_store, authority_resolver=authority_resolver, actor_context=actor_context,
            origin_pin=origin_pin, competency_pin=competency_pin, output=schema_output, source_scope=source_scope,
            agent_ref=agent_ref, rationale=rationale, request_id=request_id+":schema", reviewed_at=reviewed_at,
            supporting_source_scopes=supporting_source_scopes)
        request = dict(authoring_status="UNADMITTED_DRAFT", source_context=json.loads(schema_receipt.input_text),
            schema_proposal_pin=dict(artifact_kind="normative_schema_proposal_evidence",
                artifact_ref=schema_receipt.evidence_ref, artifact_hash=schema_receipt.evidence_hash),
            schema_review_pin=dict(artifact_kind="conversation_decision", artifact_ref=decision.decision_ref,
                artifact_hash=decision.decision_hash))
        operation = dict(**scope, actor_ref="user:"+actor_context.actor_id, operation="PERSIST_AUTHORED_NORMATIVE_SEMANTIC_DRAFT",
            request_id=request_id, request_hash="sha256:"+content_hash(dict(input=request, output=semantic_output)))
        previous = store.get_operation_result(**operation, artifact_kind="normative_semantic_candidate_set")
        if previous is not None:
            return store.get(**scope, artifact_ref=previous.artifact_ref, contract_type=NormativeSemanticCandidateSetV1)
        instructions = (Path(__file__).resolve().parents[1]/"prompts/normative_semantic_production_v19.txt").read_text()
        compiler_hash = "sha256:"+sha256(Path(__file__).read_bytes()).hexdigest()
        basis = dict(schema_version="normative_semantic_proposal_evidence.v1", **scope, instructions=instructions,
            input_text=canonical_json(request), output_schema=_Proposal.model_json_schema(), output=semantic_output,
            provider="delegated_ai_authoring", model=agent_ref, compiler_ref="author:source-normative-semantics-draft:v1",
            compiler_hash=compiler_hash, created_at=reviewed_at.isoformat().replace("+00:00", "Z"))
        digest = content_hash(basis)
        receipt = NormativeSemanticProposalEvidenceV1(evidence_ref="normative-semantic-proposal:"+digest,
            evidence_hash="sha256:"+digest, **basis)
        payload = dict(authoring_status="UNADMITTED_DRAFT", **scope, source_identity_ref=binding.source_identity_ref,
            source_hash=binding.source_hash, canonical_source_ir_ref=binding.canonical_source_ir_ref,
            canonical_source_ir_hash=binding.canonical_source_ir_hash, competency_contract_ref=competency_pin.artifact_ref,
            competency_contract_hash=competency_pin.artifact_hash, normative_schema_ref=schema_receipt.evidence_ref,
            normative_schema_hash=schema_receipt.evidence_hash, profile_ref="draft:unadmitted-schema",
            profile_hash=schema_receipt.evidence_hash, compiler_ref=receipt.compiler_ref, compiler_hash=compiler_hash,
            prompt_hash="sha256:"+sha256(instructions.encode()).hexdigest(), provider_ref=receipt.provider, model_ref=agent_ref,
            config_hash="sha256:"+content_hash(request), proposal_evidence_ref=receipt.evidence_ref,
            proposal_evidence_hash=receipt.evidence_hash, source_review_ref=decision.decision_ref,
            source_review_hash=decision.decision_hash, frames=tuple(sorted(parsed.frames,key=lambda f:f.frame_id)),
            completeness_state="UNRESOLVED", unresolved_slot_refs=tuple(sorted(set(parsed.unresolved_slot_refs)|{
                "dependency:catalog_admission", "dependency:schema_decision", "dependency:legal_authority_qualification"})),
            compiled_at=reviewed_at)
        draft = NormativeSemanticCandidateSetV1.model_construct(candidate_set_ref="draft:pending",
            candidate_set_hash="sha256:"+"0"*64, **payload)
        digest = content_hash(draft.model_dump(mode="json", exclude={"candidate_set_ref", "candidate_set_hash"}))
        candidate = NormativeSemanticCandidateSetV1.model_validate({**draft.model_dump(mode="json"),
            "candidate_set_ref":"normative-semantic-candidates:"+digest, "candidate_set_hash":"sha256:"+digest})
        winner = store.put_many_with_operation_result(**operation, artifacts=(receipt,candidate), result_pin=cls._pin(candidate),
            verify_before_commit=lambda:authority_resolver.require_current_actor(actor_context=actor_context))
        return store.get(**scope, artifact_ref=winner.artifact_ref, contract_type=NormativeSemanticCandidateSetV1)

    @staticmethod
    def _pin(candidate):
        return ArtifactPinV1(artifact_kind="normative_semantic_candidate_set",
            artifact_ref=candidate.candidate_set_ref, artifact_hash=candidate.candidate_set_hash)

    @staticmethod
    def _runtime_source_context(store, scope, preparation, source):
        """Bind target bytes/IR through the published preparation, never policy text."""
        from contracts.canonical_source_ir import CanonicalSourceDocument
        from contracts.evidence_location import SourceIdentity
        from contracts.ontology_workbench_context import (
            WorkspaceArtifactPreparationV1,
            WorkspaceArtifactV1,
        )
        from semantier.knowledge_feature_packs.evidence_selector_builder import (
            evidence_ref_for_block,
        )
        from semantier.knowledge_feature_packs.evidence_resolver import (
            resolve_evidence_ref,
        )

        if (
            not isinstance(preparation, WorkspaceArtifactPreparationV1)
            or len(source) != 2
        ):
            raise TypeError(
                "runtime semantics require a published preparation and exact source pair"
            )
        identity, document = source
        if not isinstance(identity, SourceIdentity) or not isinstance(
            document, CanonicalSourceDocument
        ):
            raise TypeError("runtime semantics require the existing source contracts")
        saved = store.get(
            **scope,
            artifact_ref=preparation.preparation_ref,
            contract_type=WorkspaceArtifactPreparationV1,
        )
        artifact = store.get(
            **scope,
            artifact_ref=preparation.artifact_pin.artifact_ref,
            contract_type=WorkspaceArtifactV1,
        )
        identity_hash = "sha256:" + content_hash(
            identity.model_dump(mode="json", by_alias=True, exclude_none=False)
        )
        document_hash = "sha256:" + content_hash(
            document.model_dump(mode="json", by_alias=True, exclude_none=False)
        )
        if (
            saved != preparation
            or preparation.purpose != "RUNTIME_TARGET"
            or preparation.outcome != "READY"
            or (preparation.organization_id, preparation.workspace_id)
            != (scope["organization_id"], scope["workspace_id"])
            or artifact is None
            or artifact.artifact_hash != preparation.artifact_pin.artifact_hash
            or preparation.source_identity_pin is None
            or preparation.canonical_source_ir_pin is None
            or (identity.organization_id, identity.workspace_id)
            != (scope["organization_id"], scope["workspace_id"])
            or (identity.source_identity_ref, identity_hash)
            != (
                preparation.source_identity_pin.artifact_ref,
                preparation.source_identity_pin.artifact_hash,
            )
            or identity.source_hash != artifact.content_hash
            or document.source_identity_ref != identity.source_identity_ref
            or document_hash != preparation.canonical_source_ir_pin.artifact_hash
            or any(
                locator.source_identity_ref != identity.source_identity_ref
                or locator.source_hash != identity.source_hash
                for mapping in document.source_map.mappings
                for locator in mapping.source_locators
            )
        ):
            raise ValueError("NORMATIVE_RUNTIME_SOURCE_BINDING_MISMATCH")
        evidence = []
        for block in document.blocks:
            if not isinstance(block.content, str) or not block.content.strip():
                continue
            ref = evidence_ref_for_block(
                document,
                block,
                source_identity=identity,
                created_at=preparation.prepared_at,
            )
            provenance = {
                **ref.provenance,
                "canonical_source_ir_ref": preparation.canonical_source_ir_pin.artifact_ref,
                "canonical_source_ir_hash": document_hash,
            }
            resolved = resolve_evidence_ref(
                ref,
                document,
                artifact_ref=identity.artifact_ref,
                selector_hash=ref.selector_hash,
            )
            if resolved.status in {"exact", "relocated_exact"}:
                provenance.update(
                    presentation_location=resolved.location,
                    presentation_source_hash=identity.source_hash,
                )
            evidence.append(
                ref.model_copy(update={"provenance": provenance}).model_dump(
                    mode="json", by_alias=True
                )
            )
        if not evidence:
            raise ValueError("NORMATIVE_RUNTIME_SOURCE_EVIDENCE_REQUIRED")
        context = dict(
            **scope,
            source_role="RUNTIME_TARGET",
            boundary=dict(
                **scope,
                source_identity_ref=identity.source_identity_ref,
                source_hash=identity.source_hash,
                canonical_source_ir_ref=preparation.canonical_source_ir_pin.artifact_ref,
                canonical_source_ir_hash=document_hash,
            ),
            canonical_source=document.model_dump(
                mode="json", by_alias=True, exclude_none=False
            ),
            source_evidence=evidence,
            source_citation_keys={
                f"source-evidence:{index:04d}": item["evidenceRef"]
                for index, item in enumerate(evidence, start=1)
            },
        )
        context["source_reading_index"] = (
            NormativeSchemaProductionService.source_reading_index(context)
        )
        return context


    @classmethod
    def _verify_source_context(cls, store, scope, request, schema_receipt):
        binding = request.get("runtime_source_binding")
        if binding is None:
            return request["source_context"] == json.loads(schema_receipt.input_text)
        from contracts.canonical_source_ir import CanonicalSourceDocument
        from contracts.evidence_location import SourceIdentity
        from contracts.ontology_workbench_context import WorkspaceArtifactPreparationV1

        if set(binding) != {"preparation_pin", "source_identity", "canonical_source"}:
            return False
        pin = ArtifactPinV1.model_validate(binding["preparation_pin"])
        preparation = store.get(
            **scope,
            artifact_ref=pin.artifact_ref,
            contract_type=WorkspaceArtifactPreparationV1,
        )
        if (
            pin.artifact_kind != "workspace_artifact_preparation"
            or preparation is None
            or preparation.preparation_hash != pin.artifact_hash
        ):
            return False
        source = (
            SourceIdentity.model_validate(binding["source_identity"]),
            CanonicalSourceDocument.model_validate(binding["canonical_source"]),
        )
        return request["source_context"] == cls._runtime_source_context(
            store, scope, preparation, source
        )


    async def produce_persisted(
        self,
        *,
        store,
        organization_id,
        workspace_id,
        actor_ref,
        schema_pin,
        request_id,
        created_at,
        predecessor_proposal_pin=None,
        teaching_context=None,
        runtime_preparation=None,
        runtime_source=None,
        reexecution_control=None,
        verify_before_commit=None,
        authored_output=None,
    ):
        if not isinstance(store, OntologyBuildStore):
            raise TypeError(
                "semantic production requires the production artifact owner"
            )
        if created_at.utcoffset() != timedelta(0):
            raise ValueError("semantic production requires UTC time")
        execution = reexecution_control if reexecution_control is not None else self.reexecution_control
        if execution is not None:
            from contracts.model_gateway import ModelReexecutionControlV1
            from agents.auth_session import RequestContext
            ctx=self.request_context
            if not isinstance(execution,ModelReexecutionControlV1) or not isinstance(ctx,RequestContext) or not ctx.authenticated or (ctx.organization_id,ctx.workspace_id,'user:'+ctx.user_id)!=(organization_id,workspace_id,actor_ref):
                raise PermissionError('authenticated explicit reexecution scope required')
            request_id='reexecution:'+execution.command_id
        scope = dict(organization_id=organization_id, workspace_id=workspace_id)
        source_schema, source_report = NormativeSchemaProductionService.read_persisted(
            store=store, **scope, schema_pin=schema_pin
        )
        runtime_binding = None
        instructions = self.instructions
        scoped = source_schema.source_scoped_eligibility_hash is not None and runtime_preparation is None
        if scoped:
            instructions = self.scoped_instructions
        output_schema = self._scoped_output_schema(
            self.output_schema, fact_refs={fact.fact_ref: fact.value_type for fact in source_schema.fact_definitions or ()}
        ) if scoped else self.output_schema
        compiler_ref = self.COMPILER_REF
        if (runtime_preparation is None) != (runtime_source is None):
            raise ValueError("NORMATIVE_RUNTIME_SOURCE_REQUIRED")
        if runtime_preparation is not None:
            runtime_context = self._runtime_source_context(
                store, scope, runtime_preparation, runtime_source
            )
            identity, document = runtime_source
            runtime_binding = dict(
                preparation_pin=ArtifactPinV1(
                    artifact_kind="workspace_artifact_preparation",
                    artifact_ref=runtime_preparation.preparation_ref,
                    artifact_hash=runtime_preparation.preparation_hash,
                ).model_dump(mode="json"),
                source_identity=identity.model_dump(
                    mode="json", by_alias=True, exclude_none=False
                ),
                canonical_source=document.model_dump(
                    mode="json", by_alias=True, exclude_none=False
                ),
            )
            instructions = (
                (
                    Path(__file__).resolve().parents[1]
                    / "prompts/normative_semantic_runtime_target_v1.txt"
                ).read_text(encoding="utf-8")
                + "\n"
                + instructions
            )
            compiler_ref = self.RUNTIME_COMPILER_REF
        if source_schema.teaching_candidate:
            from services.teaching_candidate_scope import require_teaching_scope
            from storage.ontology_build_store import ontology_build_store_path

            require_teaching_scope(teaching_context, **scope)
            if (
                actor_ref != "user:" + teaching_context.user_id
                or store._path.resolve()
                != ontology_build_store_path(teaching_context.workspace_root).resolve()
            ):
                raise PermissionError("NORMATIVE_SEMANTIC_TEACHING_SCOPE_MISMATCH")
        if authored_output is not None:
            if (not source_schema.teaching_candidate or source_schema.development_eligibility_hash is None
                or self.provider != "delegated_ai_review" or not self.model.startswith("agent:")
                or execution is not None or runtime_binding is not None or predecessor_proposal_pin is not None):
                raise ValueError("NORMATIVE_SEMANTIC_AUTHORED_DEV_SCOPE_REQUIRED")
            caller_verify = verify_before_commit

            def verify_before_commit():
                require_teaching_scope(teaching_context, **scope)
                if caller_verify is not None:
                    caller_verify()

        correction_pin = (
            {"predecessor_proposal": predecessor_proposal_pin.model_dump(mode="json")}
            if predecessor_proposal_pin is not None
            else {}
        )
        request_hash = "sha256:" + content_hash(
            dict(
                **correction_pin,
                **({"authored_output": authored_output} if authored_output is not None else {}),
                **({'model_reexecution':execution.model_dump()} if execution is not None else {}),
                schema=schema_pin.model_dump(mode="json"),
                instructions=instructions,
                output_schema=output_schema,
                compiler_hash=self.compiler_hash,
                provider=self.provider,
                model=self.model,
                **(
                    {"runtime_source_binding": runtime_binding}
                    if runtime_binding is not None
                    else {}
                ),
            )
        )
        operation = dict(
            **scope,
            actor_ref=actor_ref,
            operation="PRODUCE_NORMATIVE_SEMANTICS",
            request_id=request_id,
            request_hash=request_hash,
        )
        prior = store.get_operation_result(
            **operation, artifact_kind="normative_semantic_candidate_set"
        )
        if prior is not None:
            return self.read_persisted(store=store, **scope, candidate_pin=prior)
        generation_operation = {**operation, "operation": "PROPOSE_NORMATIVE_SEMANTICS"}
        generation_pin = store.get_operation_result(
            **generation_operation, artifact_kind="normative_semantic_proposal_evidence"
        )
        if generation_pin is None:
            schema, report = source_schema, source_report
            if schema.fact_definitions is None:
                raise ValueError("NORMATIVE_SEMANTIC_FACT_DEFINITIONS_REQUIRED")
            source_receipt = store.get(
                **scope,
                artifact_ref=schema.proposal_evidence_ref,
                contract_type=NormativeSchemaProposalEvidenceV1,
            )
            request = dict(
                source_context=json.loads(source_receipt.input_text),
                normative_schema=schema.model_dump(mode="json"),
                schema_adequacy=report.model_dump(mode="json"),
            )
            if scoped:
                request["scoped_semantic_provider_view_version"] = 3
            if runtime_binding is not None:
                request.update(
                    source_context=runtime_context,
                    runtime_source_binding=runtime_binding,
                )
            if predecessor_proposal_pin is not None:
                request["zz_correction_context"] = self._correction_context(
                    store, scope, predecessor_proposal_pin, request
                )
            input_text = canonical_json(request)
            from contracts.ai_grounding import StructuredGenerationError

            execution_pin = None
            execution_basis = None
            def retain_execution(command):
                nonlocal execution_basis, execution_pin
                from contracts.model_gateway import ModelReexecutionRecordV1, canonical_hash
                execution_basis=dict(schema_version='model_reexecution_record.v1',**scope,actor_ref=actor_ref,
                    control=execution.model_dump(),command_hash=command.command_hash(execution.predecessor_id,actor_ref.removeprefix('user:'),workspace_id),
                    request_hash=canonical_hash(command.request),material_hash=canonical_hash(dict(input=input_text,instructions=instructions,output_schema=output_schema)),
                    schema_pin=schema_pin.model_dump(mode='json'),lineage=None,created_at=created_at.isoformat().replace('+00:00','Z'))
                execution_pin=retain_record(execution_basis,'PREPARE_MODEL_REEXECUTION')
            def retain_record(basis, operation_name):
                from contracts.model_gateway import ModelReexecutionRecordV1
                h=content_hash(basis)
                record=ModelReexecutionRecordV1(artifact_ref='model-reexecution:'+h,artifact_hash='sha256:'+h,**basis)
                return store.put_many_with_operation_result(**{**operation,'operation':operation_name},artifacts=(record,),
                    result_pin=ArtifactPinV1(artifact_kind='model_reexecution_record',artifact_ref=record.artifact_ref,artifact_hash=record.artifact_hash),verify_before_commit=verify_before_commit)
            def retain_lineage(lineage):
                nonlocal execution_pin
                if not lineage: raise ValueError('authoritative reexecution lineage required')
                execution_pin=retain_record({**execution_basis,'lineage':lineage},'OBSERVE_MODEL_REEXECUTION')
            rejected_text = None
            usage = None
            if authored_output is not None:
                provider, model, output = self.provider, self.model, authored_output
            else:
                try:
                    generated = await self.llm.generate_structured(
                        instructions=instructions,
                        input_text=provider_input_text(input_text),
                        json_schema=output_schema,
                        schema_name="normative_semantic_proposal_v1",
                        purpose="normative_semantic_proposal",
                        **(dict(reexecution=execution,before_reexecution=retain_execution,after_reexecution=retain_lineage) if execution is not None else {}),
                    )
                    provider, model, output = (
                        generated.provider,
                        generated.model,
                        generated.parsed,
                    )
                    usage = dict(generated.usage)
                except StructuredGenerationError as exc:
                    raw = exc.raw_response
                    if raw is None:
                        raise
                    provider, model, rejected_text = (
                        raw["provider"],
                        raw["model"],
                        raw["text"],
                    )
                    output = {}
                    usage = raw.get("usage")
            if (provider, model) != (self.provider, self.model):
                raise ValueError("NORMATIVE_SEMANTIC_PROVIDER_ATTRIBUTION_MISMATCH")
            basis = dict(
                schema_version="normative_semantic_proposal_evidence.v1",
                **scope,
                instructions=instructions,
                input_text=input_text,
                provider_input_text=provider_input_text(input_text),
                output_schema=output_schema,
                output=output,
                provider=provider,
                model=model,
                compiler_ref=compiler_ref,
                compiler_hash=self.compiler_hash,
                created_at=created_at.isoformat().replace("+00:00", "Z"),
            )
            if execution_pin is not None:
                basis["reexecution_record_pin"] = execution_pin.model_dump(mode="json")
            if usage is not None:
                basis["usage"] = usage
            if rejected_text is not None:
                basis["rejected_response_text"] = rejected_text
            digest = content_hash(basis)
            receipt = NormativeSemanticProposalEvidenceV1(
                evidence_ref="normative-semantic-proposal:" + digest,
                evidence_hash="sha256:" + digest,
                **basis,
            )
            generation_pin = store.put_many_with_operation_result(
                **generation_operation,
                artifacts=(receipt,),
                result_pin=ArtifactPinV1(
                    artifact_kind="normative_semantic_proposal_evidence",
                    artifact_ref=receipt.evidence_ref,
                    artifact_hash=receipt.evidence_hash,
                ),
                verify_before_commit=verify_before_commit,
            )
        receipt = self._receipt(
            store, scope, generation_pin.artifact_ref, generation_pin.artifact_hash
        )
        candidate = self._compile(receipt)
        winner = store.put_many_with_operation_result(
            **operation,
            artifacts=(candidate,),
            result_pin=self._pin(candidate),
            verify_before_commit=verify_before_commit,
        )
        return self.read_persisted(store=store, **scope, candidate_pin=winner)


    @classmethod
    def review_rejected_proposal_persisted(cls, *, ctx, authority_resolver, store,
        predecessor_pin, corrected_output, reviewer_kind, rationale, request_id, reviewed_at,
        predecessor_candidate_pin=None, discovery_request=None, discovery_observation=None, recovery=None,
        successor_schema_pin=None, vocabulary_schema_pin=None):
        from contracts.knowledge_classification import RuntimeContextDTO
        from services.runtime_context_transition_service import RuntimeAuthorityResolver
        from storage.ontology_build_store import ontology_build_store_path
        if not isinstance(store, OntologyBuildStore) or not isinstance(authority_resolver, RuntimeAuthorityResolver):
            raise TypeError("semantic correction requires production owners")
        if not ctx.authenticated or store._path.resolve() != ontology_build_store_path(ctx.workspace_root).resolve():
            raise ValueError("NORMATIVE_SEMANTIC_REVIEW_WORKSPACE_MISMATCH")
        actor = RuntimeContextDTO(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, actor_id=ctx.user_id)
        def authorize():
            authority_resolver.require_current_actor(actor_context=actor, authorization_class="TENANT_ADMIN")
        authorize()
        if reviewed_at.utcoffset() != timedelta(0) or not rationale.strip():
            raise ValueError("semantic review requires UTC time and a rationale")
        scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
        if predecessor_pin.artifact_kind != "normative_semantic_proposal_evidence":
            raise ValueError("NORMATIVE_SEMANTIC_CORRECTION_KIND_MISMATCH")
        prior = cls._receipt(store, scope, predecessor_pin.artifact_ref, predecessor_pin.artifact_hash)
        # A valid compiled candidate may also need a source-grounded semantic
        # correction. Its exact proposal pin proves the predecessor; do not
        # manufacture a structurally rejected proposal to retain that history.
        if predecessor_candidate_pin is None:
            cls._correction_context(store, scope, predecessor_pin, json.loads(prior.input_text))
        rebound = ()
        if successor_schema_pin is not None:
            if predecessor_candidate_pin is not None:
                raise ValueError("NORMATIVE_SEMANTIC_REBIND_REQUIRES_REJECTED_PROPOSAL")
            prior = cls._rebind_rejected_receipt(store, scope, prior, successor_schema_pin)
            rebound = (prior,)
        lineage = {}
        if predecessor_candidate_pin is not None:
            predecessor = cls.read_persisted(store=store, **scope, candidate_pin=predecessor_candidate_pin)
            if ((predecessor.proposal_evidence_ref,predecessor.proposal_evidence_hash) != (prior.evidence_ref,prior.evidence_hash)
                or predecessor.normative_schema_hash != json.loads(prior.input_text)['normative_schema']['schema_hash']):
                raise ValueError("NORMATIVE_SEMANTIC_REVIEW_SCHEMA_MISMATCH")
            if reviewed_at < predecessor.compiled_at:
                raise ValueError("semantic review cannot precede its predecessor")
            lineage = dict(predecessor_candidate_pin=predecessor_candidate_pin.model_dump(mode='json'))
        if any(value is not None for value in (discovery_request, discovery_observation, recovery)):
            from services.legal_evidence_recovery_service import LegalEvidenceRecoveryService
            from services.teaching_candidate_scope import require_teaching_scope

            require_teaching_scope(ctx, **scope)
            if (not isinstance(recovery, LegalEvidenceRecoveryService) or discovery_request is None
                or discovery_observation is None or predecessor_candidate_pin is None):
                raise ValueError("NORMATIVE_DISCOVERY_REVIEW_INPUT_REQUIRED")
            if (discovery_request.organization_id, discovery_request.workspace_id) != (
                scope["organization_id"], scope["workspace_id"]
            ):
                raise ValueError("NORMATIVE_DISCOVERY_REVIEW_SCOPE_MISMATCH")
            if (recovery._root / "workspaces" / ctx.workspace_id).resolve() != Path(ctx.workspace_root).resolve():
                raise ValueError("NORMATIVE_DISCOVERY_REVIEW_WORKSPACE_MISMATCH")
            result = recovery.recover(
                discovery_request, observations=(discovery_observation,), produced_at=reviewed_at,
            )
            support = NormativeDiscoverySupportV1(observation=discovery_observation, source_result=result)
            cls._verify_discovery_predecessor(predecessor, support)
            lineage["discovery_support"] = support.model_dump(mode="json")
        vocabulary_schema = None
        if vocabulary_schema_pin is not None:
            if predecessor_candidate_pin is None or successor_schema_pin is not None or "discovery_support" in lineage:
                raise ValueError("NORMATIVE_SEMANTIC_VOCABULARY_LINEAGE_REQUIRED")
            vocabulary_schema = cls._verified_vocabulary_schema(
                store=store, scope=scope, receipt=prior, schema_pin=vocabulary_schema_pin,
            )
            lineage["vocabulary_schema_pin"] = vocabulary_schema_pin.model_dump(mode="json")
        compiler_hash = "sha256:" + sha256(Path(__file__).read_bytes() + PROMPT_VIEW_HASH.encode('ascii') + LEGAL_SOURCE_CONTEXT_HASH.encode('ascii')).hexdigest()
        request_hash = "sha256:" + content_hash(dict(predecessor=predecessor_pin.model_dump(mode="json"),
            **({"successor_schema": successor_schema_pin.model_dump(mode="json")} if rebound else {}),
            corrected_output=corrected_output, reviewer_kind=reviewer_kind, rationale=rationale, compiler_hash=compiler_hash, **lineage))
        operation = dict(**scope, actor_ref="user:" + ctx.user_id, operation="REVIEW_NORMATIVE_CANDIDATE_SUCCESSOR" if predecessor_candidate_pin is not None else "REVIEW_REJECTED_NORMATIVE_SEMANTICS",
            request_id=request_id, request_hash=request_hash)
        winner = store.get_operation_result(**operation, artifact_kind="normative_semantic_candidate_set")
        if winner is None:
            basis = dict(schema_version="normative_semantic_correction_review.v1", **scope,
                actor_ref=operation["actor_ref"], reviewer_kind=reviewer_kind,
                predecessor_proposal_ref=prior.evidence_ref, predecessor_proposal_hash=prior.evidence_hash,
                corrected_output=corrected_output, rationale=rationale, compiler_hash=compiler_hash,
                reviewed_at=reviewed_at.isoformat().replace("+00:00", "Z"), **lineage)
            digest = content_hash(basis)
            review = NormativeSemanticCorrectionReviewV1(review_ref="normative-semantic-review:"+digest,
                review_hash="sha256:"+digest, **basis)
            candidate = cls._compile(prior, review=review, vocabulary_schema=vocabulary_schema)
            if review.discovery_support is not None:
                cls._verify_discovery_successor(predecessor, candidate, review.discovery_support)
            # Verify retained source/schema through the same owner before publication.
            schema, adequacy = NormativeSchemaProductionService.read_persisted(store=store, **scope,
                schema_pin=ArtifactPinV1(artifact_kind="normative_schema_contract",
                    artifact_ref=candidate.normative_schema_ref, artifact_hash=candidate.normative_schema_hash))
            source_receipt = store.get(**scope, artifact_ref=schema.proposal_evidence_ref,
                contract_type=NormativeSchemaProposalEvidenceV1)
            retained = json.loads(prior.input_text)
            if ((vocabulary_schema is None and (retained["normative_schema"] != schema.model_dump(mode="json")
                    or retained["schema_adequacy"] != adequacy.model_dump(mode="json")))
                or (vocabulary_schema is not None and schema != vocabulary_schema)
                or source_receipt is None or not cls._verify_source_context(store, scope, retained, source_receipt)):
                raise ValueError("NORMATIVE_SEMANTIC_REVIEW_SCHEMA_MISMATCH")
            winner = store.put_many_with_operation_result(**operation, artifacts=(*rebound, review, candidate),
                result_pin=cls._pin(candidate), verify_before_commit=authorize)
        return cls.read_persisted(store=store, **scope, candidate_pin=winner)


    @classmethod
    def _correction_context(cls, store, scope, pin, request, *, retained_diagnostic=None):
        if pin.artifact_kind != "normative_semantic_proposal_evidence":
            raise ValueError("NORMATIVE_SEMANTIC_CORRECTION_KIND_MISMATCH")
        prior = cls._receipt(store, scope, pin.artifact_ref, pin.artifact_hash)
        old = json.loads(prior.input_text)
        keys = ("source_context", "normative_schema", "schema_adequacy", "runtime_source_binding")
        if any(old.get(key) != request.get(key) for key in keys):
            raise ValueError("NORMATIVE_SEMANTIC_CORRECTION_INPUT_MISMATCH")
        from contracts.ai_grounding import StructuredGenerationError
        try:
            cls._compile(prior)
        except (ValueError, StructuredGenerationError) as exc:
            error = str(exc)
        else:
            raise ValueError("NORMATIVE_SEMANTIC_CORRECTION_REQUIRES_REJECTED_PROPOSAL")
        rejected = prior.output
        if prior.rejected_response_text is not None:
            rejected = prior.rejected_response_text
            # Diagnostic only: preserve the exact rejected bytes; never publish
            # a parsed or patched rejected proposal as a candidate.
            try:
                value = json.loads(rejected)
                _Proposal.model_validate({**value, "frames": [
                    {**frame, "frame_hash": "sha256:" + "0" * 64}
                    for frame in value.get("frames", [])]})
            except (ValueError, TypeError, AttributeError) as exc:
                error += ": " + str(exc)[:4000]
        if retained_diagnostic is not None:
            if not isinstance(retained_diagnostic, str) or not retained_diagnostic.strip():
                raise ValueError("NORMATIVE_SEMANTIC_CORRECTION_DIAGNOSTIC_INVALID")
            # Diagnostics are retained provider input, not executable authority.
            # Replay binds their bytes through the receipt, not current-library
            # exception wording. Source, predecessor and rejection still verify.
            error = retained_diagnostic
        return dict(predecessor=pin.model_dump(mode="json"),
            rejected_output=rejected, rejection_error=error)


    @staticmethod
    def _rebind_rejected_receipt(store, scope, original, successor_schema_pin):
        source_request = json.loads(original.input_text)
        if (original.retained_provider_evidence is not None
                or original.provider_input_text is None
                or source_request.get("scoped_semantic_provider_view_version") not in (2, 3)
                or "runtime_source_binding" in source_request
                or "zz_correction_context" in source_request or "correction_context" in source_request):
            raise ValueError("NORMATIVE_SEMANTIC_REBIND_SCOPED_SOURCE_REQUIRED")
        schema, adequacy = NormativeSchemaProductionService.read_persisted(
            store=store, **scope, schema_pin=successor_schema_pin)
        if schema.source_scoped_eligibility_hash is None or schema.teaching_candidate:
            raise ValueError("NORMATIVE_SEMANTIC_REBIND_SCOPED_SOURCE_REQUIRED")
        if schema.schema_hash == source_request["normative_schema"]["schema_hash"]:
            raise ValueError("NORMATIVE_SEMANTIC_REBIND_SUCCESSOR_REQUIRED")
        source = store.get(**scope, artifact_ref=schema.proposal_evidence_ref,
                           contract_type=NormativeSchemaProposalEvidenceV1)
        rebound_request = canonical_json(dict(
            source_context=json.loads(source.input_text),
            normative_schema=schema.model_dump(mode="json"),
            schema_adequacy=adequacy.model_dump(mode="json"),
            scoped_semantic_provider_view_version=source_request["scoped_semantic_provider_view_version"],
        ))
        verify_provider_input(original)
        if provider_input_text(rebound_request) != original.provider_input_text:
            raise ValueError("NORMATIVE_SEMANTIC_REBIND_PROVIDER_INPUT_MISMATCH")
        basis = original.model_dump(mode="json", exclude={
            "evidence_ref", "evidence_hash", "usage", "reexecution_record_pin",
        })
        basis.update(input_text=rebound_request, retained_provider_evidence=ArtifactPinV1(
            artifact_kind="normative_semantic_proposal_evidence",
            artifact_ref=original.evidence_ref, artifact_hash=original.evidence_hash,
        ).model_dump(mode="json"))
        digest = content_hash(basis)
        return NormativeSemanticProposalEvidenceV1(
            evidence_ref="normative-semantic-proposal:" + digest,
            evidence_hash="sha256:" + digest, **basis)

    @classmethod
    def _receipt(cls, store, scope, ref, digest):
        receipt = store.get(**scope, artifact_ref=ref, contract_type=NormativeSemanticProposalEvidenceV1)
        if receipt is None or receipt.evidence_hash != digest:
            raise ValueError("NORMATIVE_SEMANTIC_PROPOSAL_PIN_MISMATCH")
        if receipt.retained_provider_evidence is not None:
            pin = receipt.retained_provider_evidence
            original = store.get(**scope, artifact_ref=pin.artifact_ref,
                                 contract_type=NormativeSemanticProposalEvidenceV1)
            if (pin.artifact_kind != "normative_semantic_proposal_evidence"
                    or original is None or original.evidence_hash != pin.artifact_hash):
                raise ValueError("NORMATIVE_SEMANTIC_REBIND_ORIGINAL_PIN_MISMATCH")
            schema = json.loads(receipt.input_text)["normative_schema"]
            schema_pin = ArtifactPinV1(artifact_kind="normative_schema_contract",
                                       artifact_ref=schema["schema_ref"], artifact_hash=schema["schema_hash"])
            if receipt != cls._rebind_rejected_receipt(store, scope, original, schema_pin):
                raise ValueError("NORMATIVE_SEMANTIC_REBIND_REPLAY_MISMATCH")
        if receipt.reexecution_record_pin is not None:
            from contracts.model_gateway import ModelReexecutionRecordV1
            pin=receipt.reexecution_record_pin
            record=store.get(**scope,artifact_ref=pin.artifact_ref,contract_type=ModelReexecutionRecordV1)
            if record.artifact_hash!=pin.artifact_hash or record.lineage is None:
                raise ValueError('reexecution lineage pin mismatch')
            from contracts.model_gateway import canonical_hash
            material=canonical_hash(dict(input=receipt.input_text,instructions=receipt.instructions,output_schema=receipt.output_schema))
            schema=json.loads(receipt.input_text).get('normative_schema',{})
            if record.material_hash!=material:
                raise ValueError('reexecution material mismatch')
            if (record.schema_pin.artifact_kind,record.schema_pin.artifact_ref,record.schema_pin.artifact_hash)!=('normative_schema_contract',schema.get('schema_ref'),schema.get('schema_hash')):
                raise ValueError('reexecution schema binding mismatch')
        return receipt

    @staticmethod
    def _verify_discovery_predecessor(predecessor, support):
        observation = support.observation
        baseline = {ref for frame in predecessor.frames for ref in frame.evidence_refs}
        if (observation.requirement_id not in predecessor.unresolved_slot_refs
            or not set(observation.basis_refs) <= baseline
            or baseline.intersection(observation.evidence_refs)):
            raise ValueError("NORMATIVE_DISCOVERY_PREDECESSOR_GAP_MISMATCH")

    @staticmethod
    def _verify_discovery_successor(predecessor, candidate, support):
        remaining = set(predecessor.unresolved_slot_refs) - {support.observation.requirement_id}
        if not remaining <= set(candidate.unresolved_slot_refs):
            raise ValueError("NORMATIVE_DISCOVERY_OTHER_GAP_REMOVED")

    @staticmethod
    def _discovery_evidence(review):
        from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref

        support = review.discovery_support
        packet = support.source_result
        if (packet.request.organization_id, packet.request.workspace_id) != (
            review.organization_id, review.workspace_id
        ) or review.predecessor_candidate_pin is None:
            raise ValueError("NORMATIVE_DISCOVERY_REVIEW_SCOPE_MISMATCH")
        wanted = set(support.observation.evidence_refs)
        resolved = []
        for source in packet.sources:
            for region in source.regions:
                for anchor in region.evidence:
                    evidence = anchor.evidence_ref
                    if evidence.evidence_ref in wanted:
                        location = resolve_evidence_ref(evidence, source.canonical_document,
                            selector_hash=evidence.selector_hash)
                        if location.status != "exact":
                            raise ValueError("NORMATIVE_DISCOVERY_SUPPORT_NOT_EXACT")
                        resolved.append(evidence.model_dump(mode="json", by_alias=True))
        if {evidence["evidenceRef"] for evidence in resolved} != wanted:
            raise ValueError("NORMATIVE_DISCOVERY_SUPPORT_UNBOUND")
        return resolved

    @classmethod
    def _verified_vocabulary_schema(cls, *, store, scope, receipt, schema_pin):
        request = json.loads(receipt.input_text)
        if request.get("scoped_semantic_provider_view_version") not in (2, 3) or "runtime_source_binding" in request:
            raise ValueError("NORMATIVE_SEMANTIC_VOCABULARY_SCOPED_SOURCE_REQUIRED")
        old_schema = NormativeSchemaContractV1.model_validate(request["normative_schema"])
        predecessor_pin = ArtifactPinV1(artifact_kind="normative_schema_contract",
            artifact_ref=old_schema.schema_ref, artifact_hash=old_schema.schema_hash)
        schema, _ = NormativeSchemaProductionService.read_persisted(store=store, **scope, schema_pin=schema_pin)
        NormativeSchemaProductionService.verify_vocabulary_predecessor(
            store=store, scope=scope, schema=schema, predecessor_pin=predecessor_pin,
        )
        return schema

    @staticmethod
    def _common_exclusions(questions):
        """Only a unanimous, resolved applicability review can narrow completeness."""
        if not questions or any(not q.dimension_applicability or not q.applicability_resolved
                                for q in questions):
            return set()
        return set.intersection(*(
            {row.dimension for row in q.dimension_applicability if row.state == "NOT_APPLICABLE"}
            for q in questions
        ))

    @classmethod
    def _compile(cls, receipt, *, review=None, vocabulary_schema=None):
        verify_provider_input(receipt)
        if review is not None:
            review = NormativeSemanticCorrectionReviewV1.model_validate(review)
            if (review.organization_id, review.workspace_id, review.predecessor_proposal_ref, review.predecessor_proposal_hash) != (
                receipt.organization_id, receipt.workspace_id, receipt.evidence_ref, receipt.evidence_hash):
                raise ValueError("NORMATIVE_SEMANTIC_REVIEW_PREDECESSOR_MISMATCH")
        if receipt.rejected_response_text is not None and review is None:
            from contracts.ai_grounding import StructuredGenerationError
            raise StructuredGenerationError('NORMATIVE_SEMANTIC_STRUCTURED_RESPONSE_REJECTED',
                raw_response=dict(text=receipt.rejected_response_text, provider=receipt.provider, model=receipt.model))
        request = json.loads(receipt.input_text)
        if ("runtime_source_binding" in request) != (receipt.compiler_ref == cls.RUNTIME_COMPILER_REF):
            raise ValueError("NORMATIVE_RUNTIME_COMPILER_BINDING_MISMATCH")
        source = request["source_context"]
        schema = NormativeSchemaContractV1.model_validate(request["normative_schema"])
        if vocabulary_schema is not None:
            if review is None or review.vocabulary_schema_pin != ArtifactPinV1(
                    artifact_kind="normative_schema_contract",
                    artifact_ref=vocabulary_schema.schema_ref, artifact_hash=vocabulary_schema.schema_hash):
                raise ValueError("NORMATIVE_SEMANTIC_VOCABULARY_SCHEMA_MISMATCH")
            schema = vocabulary_schema
        elif review is not None and review.vocabulary_schema_pin is not None:
            raise ValueError("NORMATIVE_SEMANTIC_VOCABULARY_SCHEMA_REQUIRED")
        if (schema.organization_id, schema.workspace_id) != (receipt.organization_id, receipt.workspace_id):
            raise ValueError("NORMATIVE_SEMANTIC_SCOPE_MISMATCH")
        output = NormativeSchemaProductionService.resolve_source_citations(
            review.corrected_output if review else receipt.output, source)
        if receipt.compiler_ref in {"compiler:source-normative-semantics:v2", "compiler:source-normative-semantics:v3", cls.RUNTIME_COMPILER_REF}:
            blocks = {item["evidenceRef"]: item["provenance"]["source_block_id"] for item in NormativeSchemaProductionService.source_evidence(source)}
            region_keys = {key: blocks[ref] for key, ref in source.get("source_citation_keys", {}).items()}
            output = {**output, "frames": [{**frame, "source_region_refs": [region_keys.get(ref, ref)
                for ref in frame.get("source_region_refs", ())]} for frame in output.get("frames", ())]}
        frames = []
        adapter = TypeAdapter(NormativeFrameV1)
        for raw in output.get("frames", []):
            if "frame_hash" in raw or "epistemic_status" not in raw:
                raise ValueError("semantic proposal must declare epistemic status, not frame hashes")
            frame = adapter.validate_python({**raw, "frame_hash": "sha256:" + "0" * 64})
            digest = content_hash(frame.model_dump(mode="json", exclude={"frame_hash"}))
            frames.append(frame.model_copy(update={"frame_hash": "sha256:" + digest}))
        parsed = _Proposal.model_validate({**output, "frames": frames})
        if not parsed.frames:
            raise ValueError("semantic proposal contains no supported frames")
        source_evidence = NormativeSchemaProductionService.source_evidence(source)
        discovery = review.discovery_support if review is not None else None
        if discovery is not None:
            source_evidence = [*source_evidence, *cls._discovery_evidence(review)]
        cls._validate_frames(parsed.frames, source_evidence)
        scoped_version = request.get("scoped_semantic_provider_view_version")
        if scoped_version in (1, 2, 3):
            dependencies = source["legal_source_context"]["authority"]["dependencies"]
            for frame in parsed.frames:
                if frame.frame_kind != "temporal_condition" or frame.epistemic_status != "FOUND":
                    continue
                if not any(
                    set(frame.source_region_refs) & {"legal-section:" + section["section_id"]
                                                    for section in dependency["sections"]}
                    and (frame.effective_from, frame.effective_until) == registered_calendar_window(dependency)
                    for dependency in dependencies
                ):
                    raise ValueError("NORMATIVE_SEMANTIC_REGISTERED_EFFECTIVITY_MISMATCH")
        if schema.fact_definitions is not None:
            facts = {fact.fact_ref: fact for fact in schema.fact_definitions}
            for frame in parsed.frames:
                for predicate in (getattr(frame, "conditions", ()) or ()):
                    fact = facts.get(predicate.fact_ref)
                    comparison = facts.get(predicate.comparison_fact_ref)
                    if predicate.comparison_fact_ref is not None:
                        allowed = ({"integer", "number"} if predicate.operator in {"RATIO_LE", "RATIO_GT"}
                            else {"boolean"} if predicate.operator in {"AND", "OR"}
                            else {"date"} if predicate.operator == "CALENDAR_YEARS_AFTER" else {"string"})
                        valid = fact is not None and comparison is not None and fact.value_type in allowed and comparison.value_type in allowed
                    else:
                        valid = fact is not None and fact.accepts_predicate(predicate.operator, predicate.expected_value)
                    if not valid:
                        raise ValueError("NORMATIVE_SEMANTIC_FACT_BINDING_MISMATCH: "
                            + json.dumps(dict(frame_id=frame.frame_id, predicate_id=predicate.predicate_id,
                                fact_ref=predicate.fact_ref, declared_value_type=fact.value_type if fact else None,
                                operator=predicate.operator, expected_literal=predicate.expected_value), ensure_ascii=True))
                if frame.frame_kind == "rule":
                    for effect in frame.rule_effects or ():
                        fact = facts.get(effect.fact_ref)
                        if fact is None or not fact.accepts_predicate(
                            effect.operator, effect.expected_value
                        ):
                            raise ValueError("NORMATIVE_SEMANTIC_RULE_EFFECT_BINDING_MISMATCH")
                        if not set(effect.evidence_refs).issubset(frame.evidence_refs):
                            raise ValueError("NORMATIVE_SEMANTIC_RULE_EFFECT_EVIDENCE_MISMATCH")
                if frame.frame_kind == "temporal_condition":
                    fact = facts.get(frame.event_time_ref)
                    if fact is None or fact.value_type != "date":
                        raise ValueError("NORMATIVE_SEMANTIC_EVENT_TIME_FACT_MISMATCH")
        # Schema production and replay verify the persisted decision and its
        # predecessor. Never infer exclusions from a short required list.
        excluded = set()
        if scoped_version == 3 and schema.source_scoped_eligibility_hash:
            from contracts.ontology_building import CompetencyContractV1
            competency = CompetencyContractV1.model_validate(source["competency"])
            if (competency.competency_contract_ref, competency.competency_contract_hash) != (
                schema.competency_contract_ref, schema.competency_contract_hash
            ):
                raise ValueError("NORMATIVE_SEMANTIC_COMPETENCY_MISMATCH")
            excluded = cls._common_exclusions(competency.questions)
        unresolved = set(parsed.unresolved_slot_refs)
        for kind, definition in (("scope", "ScopeFrameV1"), ("qualification", "QualificationFrameV1")):
            retained_schema = receipt.output_schema.get("$defs", {}).get(definition, {})
            if "conditions" in retained_schema.get("required", ()):
                unresolved.update(frame.frame_id for frame in frames if frame.frame_kind == kind and not frame.conditions)
        entity_schema = receipt.output_schema.get("$defs", {}).get("EntityDistinctionFrameV1", {})
        if "rule_effects" in entity_schema.get("required", ()):
            unresolved.update(frame.frame_id for frame in frames
                if frame.frame_kind == "entity_distinction" and not frame.rule_effects)
        if receipt.compiler_ref != cls.RUNTIME_COMPILER_REF:
            unresolved.update(slot.dimension for slot in schema.slots
                              if slot.epistemic_status != "FOUND" and slot.dimension not in excluded)
        unresolved.update(frame.frame_id for frame in frames if frame.epistemic_status != "FOUND")
        kinds = {frame.frame_kind for frame in frames}
        if "relative_temporal_condition" in kinds:
            kinds.add("temporal_condition")
        if kinds & excluded:
            raise ValueError("NORMATIVE_SEMANTIC_FRAME_OUTSIDE_REVIEWED_SCOPE")
        # Explicit unresolved references remain blockers even outside the question.
        unresolved.update({"rule", "exception", "scope", "qualification", "precedence",
                           "temporal_condition", "entity_distinction"} - kinds - excluded)
        if receipt.compiler_ref == "compiler:source-normative-semantics:v3" and (schema.source_review_ref is not None or schema.development_eligibility_hash is not None):
            reviewed_absence = {slot.dimension for slot in schema.slots if slot.epistemic_status == "NONE_EVIDENCED"}
            if reviewed_absence & kinds:
                raise ValueError("semantic proposal contradicts reviewed source absence")
            unresolved.difference_update(reviewed_absence)
        if discovery is not None:
            requirement = discovery.observation.requirement_id
            support_refs = set(discovery.observation.evidence_refs)
            if requirement in unresolved or not any(
                requirement in (frame.frame_id, frame.frame_kind)
                and frame.epistemic_status == "FOUND"
                and support_refs <= set(frame.evidence_refs)
                and (frame.frame_kind != "scope" or support_refs <= {
                    ref for predicate in frame.conditions or () for ref in predicate.evidence_refs
                })
                for frame in frames
            ):
                raise ValueError("NORMATIVE_DISCOVERY_REQUIREMENT_STILL_UNRESOLVED")
        if any(ASCII_ID.fullmatch(ref) is None for ref in unresolved):
            raise ValueError("unresolved slot references must be ASCII-stable")
        boundary = source["boundary"]
        basis = dict(organization_id=receipt.organization_id, workspace_id=receipt.workspace_id,
            **{key: boundary[key] for key in ("source_identity_ref", "source_hash",
                "canonical_source_ir_ref", "canonical_source_ir_hash")},
            competency_contract_ref=schema.competency_contract_ref,
            competency_contract_hash=schema.competency_contract_hash,
            normative_schema_ref=schema.schema_ref, normative_schema_hash=schema.schema_hash,
            profile_ref=schema.profile_ref, profile_hash=schema.profile_hash,
            compiler_ref=receipt.compiler_ref, compiler_hash=receipt.compiler_hash,
            prompt_hash="sha256:" + sha256(receipt.instructions.encode()).hexdigest(),
            provider_ref=receipt.provider, model_ref=receipt.model,
            config_hash="sha256:" + content_hash(dict(provider=receipt.provider, model=receipt.model,
                                                      output_schema=receipt.output_schema)),
            proposal_evidence_ref=receipt.evidence_ref, proposal_evidence_hash=receipt.evidence_hash,
            frames=[f.model_dump(mode="json") for f in sorted(frames, key=lambda f: f.frame_id)],
            completeness_state="UNRESOLVED" if unresolved else "COMPLETE",
            unresolved_slot_refs=sorted(unresolved))
        if review is not None:
            basis.update(source_review_ref=review.review_ref, source_review_hash=review.review_hash,
                provider_ref="governed-correction-review:" + review.reviewer_kind,
                model_ref="not_applicable", compiler_hash=review.compiler_hash,
                config_hash="sha256:" + content_hash(dict(review=review.review_hash, output_schema=receipt.output_schema)))
            if review.predecessor_candidate_pin is not None:
                pin = ArtifactPinV1.model_validate(review.predecessor_candidate_pin)
                basis.update(predecessor_candidate_set_ref=pin.artifact_ref,
                    predecessor_candidate_set_hash=pin.artifact_hash, change_cause='bounded_repair',
                    triggering_ref=review.review_ref)
        if schema.teaching_candidate or discovery is not None:
            basis["teaching_candidate"] = True
        if schema.development_eligibility_hash is not None:
            basis['development_eligibility_hash'] = schema.development_eligibility_hash
        digest = content_hash(basis)
        return NormativeSemanticCandidateSetV1(candidate_set_ref="normative-candidate:" + digest,
            candidate_set_hash="sha256:" + digest, compiled_at=review.reviewed_at if review else receipt.created_at, **basis)


    @staticmethod
    def _validate_frames(frames, source_evidence):
        evidence = {item["evidenceRef"]: item["provenance"]["source_block_id"] for item in source_evidence}
        by_id = {frame.frame_id: frame for frame in frames}
        if len(by_id) != len(frames):
            raise ValueError("duplicate frame IDs")
        predicate_ids = set()
        for frame in frames:
            if frame.epistemic_status == "NONE_EVIDENCED":
                raise ValueError("semantic proposal cannot invent audited absence")
            if not set(frame.evidence_refs).issubset(evidence):
                raise ValueError("frame evidence outside retained source")
            if set(frame.source_region_refs) != {evidence[ref] for ref in frame.evidence_refs}:
                raise ValueError("frame regions must bind the exact cited evidence")
            for key, value in frame.model_dump().items():
                if key.endswith("_ref") or key.endswith("_refs") or key in {"actor_scope", "object_scope"}:
                    refs = value if isinstance(value, tuple) else (value,)
                    if any(not isinstance(ref, str) or ASCII_ID.fullmatch(ref) is None for ref in refs):
                        raise ValueError("semantic machine references must be ASCII-stable")
            for predicate in (getattr(frame, "conditions", ()) or ()):
                if predicate.predicate_id in predicate_ids or any(ASCII_ID.fullmatch(ref) is None
                    for ref in (predicate.predicate_id, predicate.fact_ref)):
                    raise ValueError("predicate identity must be unique and ASCII-stable")
                predicate_ids.add(predicate.predicate_id)
                if not set(predicate.evidence_refs).issubset(frame.evidence_refs):
                    raise ValueError("predicate evidence must belong to its frame")
            if frame.frame_kind == "temporal_condition" and frame.epistemic_status == "FOUND":
                start = date.fromisoformat(frame.effective_from)
                if frame.effective_until is not None and start > date.fromisoformat(frame.effective_until):
                    raise ValueError("temporal window is reversed")
        for frame in frames:
            if frame.frame_kind == "rule":
                for field, kind in (("exception_refs", "exception"), ("scope_refs", "scope"),
                    ("qualification_refs", "qualification"), ("temporal_condition_refs", "temporal_condition"),
                    ("precedence_refs", "precedence")):
                    for ref in getattr(frame, field):
                        target = by_id.get(ref)
                        allowed_kinds = {kind, "relative_temporal_condition"} if kind == "temporal_condition" else {kind}
                        if target is None or target.frame_kind not in allowed_kinds:
                            raise ValueError("semantic reference has missing or wrong-kind target")
                        if kind in {"exception", "scope"} and target.applies_to_rule_ref != frame.frame_id:
                            raise ValueError("semantic applicability points to another rule")
            elif frame.frame_kind in {"exception", "scope"}:
                target = by_id.get(frame.applies_to_rule_ref)
                field = "exception_refs" if frame.frame_kind == "exception" else "scope_refs"
                if target is None or target.frame_kind != "rule" or frame.frame_id not in getattr(target, field):
                    raise ValueError("semantic applicability must be reciprocal")
            elif frame.frame_kind == "precedence":
                if (frame.higher_priority_ref == frame.lower_priority_ref or
                    any(ref not in by_id for ref in (frame.higher_priority_ref, frame.lower_priority_ref)) or
                    not set(frame.condition_refs).issubset(predicate_ids)):
                    raise ValueError("precedence references must resolve")
            elif frame.frame_kind == "entity_distinction":
                for effect in frame.rule_effects or ():
                    target = by_id.get(effect.rule_ref)
                    if target is None or target.frame_kind != "rule":
                        raise ValueError("entity distinction effects must bind exact rules")

    @classmethod
    def rediscover_persisted(
        cls, *, store, candidate_pin, recovery, request, requirement,
        selected_refs, terms, limit,
    ):
        """Open one raw-source search round from a retained semantic gap."""
        from contracts.legal_evidence_recovery import LegalEvidenceRequestV1, RequirementObservationV1
        from services.legal_evidence_recovery_service import LegalEvidenceRecoveryService

        if not isinstance(store, OntologyBuildStore) or not isinstance(recovery, LegalEvidenceRecoveryService):
            raise TypeError("normative rediscovery requires production source and artifact owners")
        request = LegalEvidenceRequestV1.model_validate(request)
        requirement = RequirementObservationV1.model_validate(requirement)
        candidate = cls.read_persisted(store=store, organization_id=request.organization_id,
            workspace_id=request.workspace_id, candidate_pin=candidate_pin)
        if candidate.completeness_state == "COMPLETE":
            return ()
        if (requirement.requirement_id not in candidate.unresolved_slot_refs
            or requirement.state not in {"MISSING", "UNKNOWN"}):
            raise ValueError("NORMATIVE_DISCOVERY_REQUIREMENT_NOT_UNRESOLVED")
        cited = {ref for frame in candidate.frames for ref in frame.evidence_refs}
        if not set(requirement.basis_refs) <= cited or not cited <= set(selected_refs):
            raise ValueError("NORMATIVE_DISCOVERY_BASIS_OUTSIDE_INITIAL_SELECTION")
        return recovery.rediscover(request, gap=requirement, selected_refs=selected_refs,
            terms=terms, limit=limit)

    @classmethod
    def read_persisted(cls, *, store, organization_id, workspace_id, candidate_pin):
        scope = dict(organization_id=organization_id, workspace_id=workspace_id)
        if candidate_pin.artifact_kind != "normative_semantic_candidate_set":
            raise ValueError("NORMATIVE_SEMANTIC_INPUT_KIND_MISMATCH")
        candidate = store.get(**scope, artifact_ref=candidate_pin.artifact_ref,
                              contract_type=NormativeSemanticCandidateSetV1)
        if candidate is None or candidate.candidate_set_hash != candidate_pin.artifact_hash or not candidate.proposal_evidence_ref:
            raise ValueError("NORMATIVE_SEMANTIC_CANDIDATE_PIN_MISMATCH")
        if candidate.authoring_status is not None:
            raise ValueError("NORMATIVE_SEMANTIC_AUTHORED_DRAFT_NOT_ELIGIBLE")
        receipt = cls._receipt(store, scope, candidate.proposal_evidence_ref, candidate.proposal_evidence_hash)
        schema, _ = NormativeSchemaProductionService.read_persisted(store=store, **scope,
            schema_pin=ArtifactPinV1(artifact_kind="normative_schema_contract",
                artifact_ref=candidate.normative_schema_ref, artifact_hash=candidate.normative_schema_hash))
        source_receipt = store.get(**scope, artifact_ref=schema.proposal_evidence_ref,
                                  contract_type=NormativeSchemaProposalEvidenceV1)
        review = vocabulary_schema = None
        if candidate.source_review_ref is not None:
            review = store.get(**scope, artifact_ref=candidate.source_review_ref,
                contract_type=NormativeSemanticCorrectionReviewV1)
            if review is None or review.review_hash != candidate.source_review_hash:
                raise ValueError("NORMATIVE_SEMANTIC_REVIEW_PIN_MISMATCH")
            if review.vocabulary_schema_pin is not None:
                if review.predecessor_candidate_pin is None or review.discovery_support is not None:
                    raise ValueError("NORMATIVE_SEMANTIC_VOCABULARY_LINEAGE_REQUIRED")
                vocabulary_schema = cls._verified_vocabulary_schema(store=store, scope=scope, receipt=receipt,
                    schema_pin=review.vocabulary_schema_pin)
                if vocabulary_schema != schema:
                    raise ValueError("NORMATIVE_SEMANTIC_VOCABULARY_SCHEMA_MISMATCH")
            if review.predecessor_candidate_pin is not None:
                predecessor = cls.read_persisted(store=store, **scope,
                    candidate_pin=ArtifactPinV1.model_validate(review.predecessor_candidate_pin))
                if (predecessor.compiled_at > candidate.compiled_at
                        or (vocabulary_schema is None and predecessor.normative_schema_hash != candidate.normative_schema_hash)
                        or (vocabulary_schema is not None and (
                            predecessor.proposal_evidence_ref, predecessor.proposal_evidence_hash
                        ) != (receipt.evidence_ref, receipt.evidence_hash))):
                    raise ValueError("NORMATIVE_SEMANTIC_REVIEW_LINEAGE_MISMATCH")
                if review.discovery_support is not None:
                    cls._verify_discovery_predecessor(predecessor, review.discovery_support)
                    cls._verify_discovery_successor(predecessor, candidate, review.discovery_support)
        request = json.loads(receipt.input_text)
        context = request.get("zz_correction_context", request.get("correction_context"))
        if context is not None:
            pin = ArtifactPinV1.model_validate(context["predecessor"])
            if context != cls._correction_context(store, scope, pin, request,
                retained_diagnostic=context.get("rejection_error")):
                raise ValueError("NORMATIVE_SEMANTIC_CORRECTION_REPLAY_MISMATCH")
        if ((vocabulary_schema is None and request["normative_schema"] != schema.model_dump(mode="json")) or
            not cls._verify_source_context(store, scope, request, source_receipt) or
            cls._compile(receipt, review=review, vocabulary_schema=vocabulary_schema) != candidate):
            raise ValueError("NORMATIVE_SEMANTIC_REPLAY_MISMATCH")
        return candidate

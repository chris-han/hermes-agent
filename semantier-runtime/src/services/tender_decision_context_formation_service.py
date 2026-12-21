"""Form an authorized kernel WorkingContext for one Tender semantic decision."""

from __future__ import annotations

from datetime import datetime, timezone

from contracts.evidence_location import EvidenceRef, EvidenceSelector
from contracts.knowledge_classification import RuntimeContextDTO
from contracts.observed_constraint_hypothesis import RuntimeSemanticRetrievalSnapshotV1
from contracts.ontology_building import ArtifactPinV1
from contracts.runtime_semantic_source_region import RuntimeSemanticSourceRegionV1
from contracts.semantic_kernel import (
    ContextAssertion,
    ContextEdge,
    ContextGraph,
    ContextNode,
    ContextWorld,
    Evidence,
    FormationInput,
    IntentSnapshot,
    Ontology,
    OntologyEntityType,
    OntologyRelationType,
    ReasonerInvocation,
    ReasoningTrace,
    WorkingContext,
)
from contracts.tender_review import TenderReviewRecordV1, SourceOccurrenceSubjectV1
from eos.artifact_hashing import content_hash
from services.context_graph_kernel_service import ContextGraphKernelService
from services.runtime_context_transition_service import RuntimeAuthorityResolver
from services.working_context_projection_service import WorkingContextProjectionService
from storage.ontology_build_store import OntologyBuildStore


class TenderDecisionContextFormationService:
    """Bridge governed source-region evidence into the existing five-object kernel."""

    def __init__(
        self,
        *,
        build_store: OntologyBuildStore,
        authority_resolver: RuntimeAuthorityResolver,
        runtime_actor_id: str = "agent:tender-semantic-runtime",
    ) -> None:
        if not isinstance(build_store, OntologyBuildStore):
            raise TypeError("Tender decision context formation requires OntologyBuildStore")
        if not isinstance(authority_resolver, RuntimeAuthorityResolver):
            raise TypeError("Tender decision context formation requires RuntimeAuthorityResolver")
        if not runtime_actor_id.strip():
            raise ValueError("runtime_actor_id is required")
        self._store = build_store
        self._authority = authority_resolver
        self._runtime_actor_id = runtime_actor_id

    @staticmethod
    def _release_pin(snapshot: RuntimeSemanticRetrievalSnapshotV1) -> ArtifactPinV1:
        return ArtifactPinV1(
            artifact_kind="accepted_graph_release",
            artifact_ref=snapshot.accepted_graph_release_ref,
            artifact_hash=snapshot.accepted_graph_release_hash,
        )

    @staticmethod
    def _retrieval_pin(snapshot: RuntimeSemanticRetrievalSnapshotV1) -> ArtifactPinV1:
        return ArtifactPinV1(
            artifact_kind="runtime_semantic_retrieval_snapshot",
            artifact_ref=snapshot.snapshot_id,
            artifact_hash=snapshot.snapshot_hash,
        )

    @staticmethod
    def formation_policy(*, include_assertion_edge: bool = False) -> ArtifactPinV1:
        payload = {
            "policy": "tender_decision_context_formation",
            "version": "v1",
            "selection": "exact source-region evidence plus one pinned canonical pattern",
            "authority": "accepted graph release remains source authority",
        }
        if include_assertion_edge:
            payload["assertion_edge_projection"] = "v1"
        digest = content_hash(payload)
        return ArtifactPinV1(
            artifact_kind="context_formation_policy",
            artifact_ref=f"tender-decision-context-formation:v1:{digest}",
            artifact_hash=f"sha256:{digest}",
        )

    def _ontology(self, *, organization_id: str, workspace_id: str, recorded_at: datetime) -> Ontology:
        ontology = Ontology.create(
            organization_id=organization_id,
            workspace_id=workspace_id,
            version="tender-decision-context-projection-v1",
            predecessor=None,
            entity_types=(
                OntologyEntityType(type_id="SourceRegion", label="Source Region"),
                OntologyEntityType(type_id="CanonicalPattern", label="Canonical Pattern"),
            ),
            relation_types=(
                OntologyRelationType(
                    type_id="candidate_for",
                    label="candidate for governed semantic evaluation",
                    directional=True,
                ),
            ),
            rules=(),
            semantic_frames=(),
            provenance=(),
            recorded_at=recorded_at,
        )
        self._store.put(ontology)
        return ontology

    @staticmethod
    def _kernel_evidence(ref: EvidenceRef, *, additional_provenance=()) -> Evidence:
        provenance = ref.provenance
        canonical_ref = str(provenance.get("canonical_source_ir_ref") or "")
        canonical_hash = str(provenance.get("canonical_source_ir_hash") or "")
        pins = ()
        if canonical_ref and canonical_hash:
            pins = (
                ArtifactPinV1(
                    artifact_kind="canonical_source_ir",
                    artifact_ref=canonical_ref,
                    artifact_hash=canonical_hash,
                ),
            )
        return Evidence.create(
            organization_id=ref.organization_id,
            workspace_id=ref.workspace_id,
            source_ref=ref.source_identity_ref,
            source_hash=str(provenance.get("source_hash") or ""),
            selector=ref.selector,
            selector_hash=ref.selector_hash,
            evidence_role=ref.evidence_role,
            provenance=(*pins, *additional_provenance),
            observed_at=ref.created_at,
            source_time=None,
            recorded_at=ref.created_at,
        )

    def admit_document(self, *, actor_context, command, positions, verify_target,
                       review_record_pin=None, supporting: tuple[EvidenceRef, ...] = (), related=(), gaps=(), related_cursor=None) -> ContextGraph:
        """Admit exact document structure and, when pinned, its recorded review request."""
        scope = dict(organization_id=actor_context.organization_id, workspace_id=actor_context.workspace_id)
        self._authority.require_current_actor(actor_context=actor_context)
        version = "tender-document-review-context.v1" if review_record_pin is not None else "tender-document-source-context.v1"
        operation = "ADMIT_DOCUMENT_REVIEW_CONTEXT" if review_record_pin is not None else "ADMIT_DOCUMENT_DECISION_CONTEXT"
        if related_cursor is not None:
            version = "tender-related-context.v1"
        # A target assertion and a contextual source assertion can share a
        # selector. They must never share the same admission/retry identity.
        roles = {p.occurrence.evidence.evidence_role for p in positions if p.occurrence is not None}
        if "target" in roles:
            if roles != {"target"} or review_record_pin or related_cursor or supporting or related:
                raise ValueError("DOCUMENT_TARGET_ONLY_REQUIRED")
            version = "tender-document-target-context.v1"
        review_record = None
        if review_record_pin is not None:
            review_record = self._store.get(
                **scope, artifact_ref=review_record_pin.artifact_ref, contract_type=TenderReviewRecordV1,
            )
            if review_record is None or review_record.pin() != review_record_pin:
                raise ValueError("DOCUMENT_CONTEXT_REVIEW_RECORD_PIN_MISMATCH")
            if (
                review_record.session_ref != actor_context.session_id
                or review_record.target_artifact_pin != command.target_artifact_pin
                or review_record.preparation_pin != command.preparation_pin
                or review_record.source_identity_ref != command.source_identity_ref
                or review_record.source_hash != command.source_hash
                or review_record.canonical_source_ir_pin != command.canonical_source_ir_pin
                or review_record.status != "RECORDED"
                or review_record.action != "REQUEST_MATERIAL"
                or not review_record.requested_material.strip()
                or not isinstance(review_record.subject, SourceOccurrenceSubjectV1)
            ):
                raise ValueError("DOCUMENT_CONTEXT_REVIEW_RECORD_SCOPE_MISMATCH")
        request_hash = "sha256:" + content_hash({
            "session": actor_context.session_id,
            "command": command.model_dump(mode="json"),
            "formation_version": version,
        })
        prior = self._store.get_operation_result(
            **scope, actor_ref=actor_context.actor_id, operation=operation,
            request_id=request_hash, request_hash=request_hash, artifact_kind="context_graph",
        )
        if prior is not None:
            graph = self._store.get(**scope, artifact_ref=prior.artifact_ref, contract_type=ContextGraph)
            if graph is None or graph.pin() != prior:
                raise ValueError("DOCUMENT_CONTEXT_PIN_MISMATCH")
            return graph

        now = datetime.now(timezone.utc)
        document_ref = command.canonical_source_ir_pin.artifact_ref
        document_node = ContextNode(node_id=document_ref, node_type="DocumentRevision",
                                    label="Prepared document revision")
        nodes = [document_node]
        assertions = []
        evidence = []
        occurrence_nodes = {}
        position_kind = "page" if command.scope.kind == "PDF_PAGE_RANGE" else "paragraph"
        for position in positions:
            if position.occurrence is None:
                continue
            occurrence = position.occurrence
            witness = self._kernel_evidence(occurrence.evidence)
            occurrence_ref = f"{document_ref}:{position_kind}:{position.position}"
            nodes.append(ContextNode(node_id=occurrence_ref, node_type="DocumentOccurrence",
                                     label=f"{position_kind.capitalize()} {position.position}"))
            source_block_ref = str(occurrence.evidence.provenance.get("source_block_id") or "")
            if source_block_ref:
                occurrence_nodes[source_block_ref] = (occurrence_ref, witness, occurrence)
            assertions.append(ContextAssertion(
                assertion_id=f"{position_kind}:{position.position}", subject_ref=document_ref,
                predicate="contains_occurrence", object_ref=occurrence_ref, origin="SOURCE",
                evidence=(witness.pin(),),
            ))
            evidence.append(witness)
        if not assertions:
            raise ValueError("DOCUMENT_CONTEXT_EMPTY")

        if related:
            from services.tender_related_evidence import ROLE_IDS

            selected_ref, = (item.object_ref for item in assertions)
            for row, role in related:
                witness = self._kernel_evidence(row.occurrence.evidence)
                occurrence_ref = f"{document_ref}:paragraph:{row.position}"
                nodes.append(ContextNode(node_id=occurrence_ref, node_type="DocumentOccurrence",
                                         label=f"{role} · {row.position}"))
                assertions.append(ContextAssertion(
                    assertion_id=f"related:{ROLE_IDS[role]}:{row.position}",
                    subject_ref=selected_ref, predicate="has_related_provision",
                    object_ref=occurrence_ref, origin="SOURCE", evidence=(witness.pin(),),
                ))
                evidence.append(witness)

        source_nodes = {document_ref}
        source_set_pin = command.expected_source_scope_binding_set_pin
        for ref in supporting:
            witness = self._kernel_evidence(ref, additional_provenance=(source_set_pin,))
            source_ref = str(ref.provenance["canonical_source_ir_ref"])
            occurrence_ref = f"{source_ref}:support:{ref.selector_hash.removeprefix('sha256:')}"
            if source_ref not in source_nodes:
                nodes.append(ContextNode(node_id=source_ref, node_type="DocumentRevision",
                                         label="Prepared supporting source revision"))
                source_nodes.add(source_ref)
            if occurrence_ref in source_nodes:
                raise ValueError("DUPLICATE_DOCUMENT_SUPPORT")
            source_nodes.add(occurrence_ref)
            nodes.append(ContextNode(node_id=occurrence_ref, node_type="DocumentOccurrence",
                                     label="Supporting source occurrence"))
            assertions.append(ContextAssertion(
                assertion_id="support:" + content_hash((source_ref, ref.selector_hash)),
                subject_ref=source_ref, predicate="contains_occurrence", object_ref=occurrence_ref,
                origin="SOURCE", evidence=(witness.pin(),),
            ))
            evidence.append(witness)

        if review_record is not None:
            bound_occurrence = occurrence_nodes.get(review_record.subject.source_block_ref)
            if bound_occurrence is None:
                raise ValueError("DOCUMENT_CONTEXT_REVIEW_SUBJECT_OUT_OF_SCOPE")
            occurrence_ref, _, occurrence = bound_occurrence
            if (review_record.exact_quote != occurrence.exact_quote
                    or review_record.source_hash != command.source_hash):
                raise ValueError("DOCUMENT_CONTEXT_REVIEW_SUBJECT_MISMATCH")
            topic_digest = content_hash({
                "review_record": review_record.pin().model_dump(mode="json"),
                "requested_material": review_record.requested_material,
            })
            topic_ref = f"tender-review-topic:{topic_digest}"
            nodes.extend((
                ContextNode(node_id=topic_ref, node_type="Topic", label=review_record.requested_material),
                ContextNode(node_id=review_record.record_ref, node_type="Decision", label=review_record.action),
            ))
            record_selector = EvidenceSelector(
                schemaVersion="semantier.evidence_selector.v1", selectorKind="quote",
                exactQuote=review_record.requested_material, prefix=None, suffix=None,
                normalizedQuote=review_record.requested_material, structuralPath=[review_record.record_ref],
                table=None, sourceElementRef=review_record.record_ref,
            )
            record_evidence = Evidence.create(
                organization_id=review_record.organization_id, workspace_id=review_record.workspace_id,
                source_ref=review_record.record_ref, source_hash=review_record.record_hash,
                selector=record_selector, selector_hash=record_selector.selector_hash(),
                evidence_role="recorded_review_request", provenance=(review_record.pin(),),
                observed_at=review_record.recorded_at, source_time=None, recorded_at=now,
            )
            evidence.append(record_evidence)
            assertions.extend((
                ContextAssertion(
                    assertion_id="review-request-topic", subject_ref=review_record.record_ref,
                    predicate="requests_material_about", object_ref=topic_ref, origin="SOURCE",
                    evidence=(record_evidence.pin(),),
                ),
                ContextAssertion(
                    assertion_id="review-request-subject", subject_ref=review_record.record_ref,
                    predicate="concerns_occurrence", object_ref=occurrence_ref, origin="SOURCE",
                    evidence=(record_evidence.pin(), bound_occurrence[1].pin()),
                ),
            ))

        ontology = Ontology.create(
            **scope, version=version, predecessor=None,
            entity_types=(
                OntologyEntityType(type_id="DocumentRevision", label="Document revision"),
                OntologyEntityType(type_id="DocumentOccurrence", label="Document occurrence"),
                *((OntologyEntityType(type_id="Topic", label="Recorded review topic"),
                   OntologyEntityType(type_id="Decision", label="Recorded reviewer action")) if review_record is not None else ()),
            ),
            relation_types=(
                OntologyRelationType(type_id="contains_occurrence", label="Contains exact occurrence", directional=True),
                *((OntologyRelationType(type_id="has_related_provision", label="Has related provision",
                                        directional=True),) if related else ()),
                *((OntologyRelationType(type_id="requests_material_about", label="Recorded request names material about a topic", directional=True),
                   OntologyRelationType(type_id="concerns_occurrence", label="Recorded reviewer request concerns this exact occurrence", directional=True)) if review_record is not None else ()),
            ),
            rules=(), semantic_frames=(), provenance=(), recorded_at=now,
        )
        self._store.put_many((ontology, *evidence))
        pins = tuple(item.pin() for item in evidence)
        preparation = command.preparation_pin
        intent = IntentSnapshot.create(
            **scope, goal=command.intent,
            competency_questions=("What does the exact prepared source say in the selected range?",),
            hard_negatives=(
                "A source occurrence does not establish legal applicability.",
                "A recorded REQUEST_MATERIAL action is not legal approval or a legal conclusion.",
            ),
            material_dimensions=(
                ("document_revision", "source_occurrence", "review_topic", "review_decision")
                if review_record is not None else ("document_revision", "source_occurrence")
            ),
            source_roles=("target" if "target" in roles else "source",), required_semantics=("exact_quote",),
            unresolved_questions=(
                gaps + ((review_record.requested_material,) if review_record is not None else ())
            ), captured_at=now,
        )
        policies = (preparation, source_set_pin) if source_set_pin is not None else (preparation,)
        policy = preparation
        if related_cursor is not None:
            policy = ArtifactPinV1(artifact_kind="workbench_projection_cursor_head",
                                   artifact_ref=related_cursor.cursor_head_ref,
                                   artifact_hash=related_cursor.cursor_head_hash)
            policies = (*policies, policy)

        formation = FormationInput.create(
            **scope, intent=intent, ontology=ontology.pin(), evidence=pins,
            policy_pins=policies, predecessor_context=None, captured_at=now,
        )

        def verify_preparation(pin):
            if pin not in policies:
                raise ValueError("DOCUMENT_CONTEXT_PREPARATION_MISMATCH")

        def verify_authorization(basis):
            verify_target()
            self._authority.verify_authorization_basis(actor_context=actor_context, basis=basis)

        kernel = ContextGraphKernelService(
            store=self._store, verify_external_pin=verify_preparation, verify_authorization=verify_authorization,
        )
        proposed = kernel.form_context(
            formation_input=formation, world=ContextWorld(
                source_graph=preparation, mode="point", at_time=now,
                reasoning_version=version, governance_time=now,
            ),
            nodes=tuple(nodes), edges=tuple(ContextEdge.from_assertion(item) for item in assertions),
            assertions=tuple(assertions), selected_evidence=pins, excluded_evidence=(), conflicts=(),
            formation_policy=policy, formation_policy_version=version,
            applied_change_candidate=None, recorded_at=now, persist=False,
        )
        authorization = self._authority.current_actor_authorization_basis(
            actor_context=actor_context, operation="ADMIT_CONTEXT", subject=proposed.pin(),
            authorization_class="TENANT_MEMBER",
        )
        reasoning = ReasoningTrace(
            strategy="exact_document_and_recorded_review_projection", reasoning_version=version, invocations=(),
        )
        _, admitted = kernel.admit_new_context_with_request(
            proposed=proposed, authorization=authorization, reasoning=reasoning, evidence=pins,
            actor_id=actor_context.actor_id, reasoner_identity=version, recorded_at=now,
            request_id=request_hash, request_hash=request_hash, operation=operation,
        )
        return admitted

    def form(
        self,
        *,
        actor_context: RuntimeContextDTO,
        source_region: RuntimeSemanticSourceRegionV1,
        retrieval_snapshot: RuntimeSemanticRetrievalSnapshotV1,
        canonical_pattern_ref: str,
        formed_at: datetime | None = None,
        include_assertion_edge: bool = False,
    ) -> WorkingContext:
        formed_at = (formed_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
        if not actor_context.workspace_id:
            raise ValueError("Tender decision context requires workspace scope")
        scope = (actor_context.organization_id, actor_context.workspace_id)
        first = source_region.evidence[0].evidence_ref
        if scope != (first.organization_id, first.workspace_id) or scope != (
            retrieval_snapshot.organization_id,
            retrieval_snapshot.workspace_id,
        ):
            raise ValueError("TENDER_DECISION_CONTEXT_SCOPE_MISMATCH")
        matches = tuple(
            item
            for item in retrieval_snapshot.ordered_material
            if item.kind == "canonical_pattern" and item.ref == canonical_pattern_ref
        )
        if len(matches) != 1:
            raise ValueError("TENDER_CANONICAL_PATTERN_NOT_PINNED")
        pattern = matches[0]

        evidence = tuple(self._kernel_evidence(item.evidence_ref) for item in source_region.evidence)
        self._store.put_many(evidence)
        ontology = self._ontology(
            organization_id=actor_context.organization_id,
            workspace_id=actor_context.workspace_id,
            recorded_at=formed_at,
        )
        release_pin = self._release_pin(retrieval_snapshot)
        retrieval_pin = self._retrieval_pin(retrieval_snapshot)
        policy = self.formation_policy(include_assertion_edge=include_assertion_edge)
        intent = IntentSnapshot.create(
            organization_id=actor_context.organization_id,
            workspace_id=actor_context.workspace_id,
            goal="Evaluate one bounded Tender restriction semantic predicate",
            competency_questions=(
                "Does the exact source region establish the pinned Tender restriction pattern?",
            ),
            hard_negatives=(
                "Retrieval similarity alone must not become a positive semantic finding.",
            ),
            material_dimensions=("restriction", "evidence_binding", "runtime_authority"),
            source_roles=tuple(sorted({item.evidence_role for item in evidence})),
            required_semantics=("semantic_predicate",),
            unresolved_questions=(),
            captured_at=formed_at,
        )
        formation_input = FormationInput.create(
            organization_id=actor_context.organization_id,
            workspace_id=actor_context.workspace_id,
            intent=intent,
            ontology=ontology.pin(),
            evidence=tuple(item.pin() for item in evidence),
            policy_pins=(policy,),
            predecessor_context=None,
            captured_at=formed_at,
        )
        target_ref = source_region.source_region_ref
        pattern_node_ref = f"canonical-pattern:{pattern.ref}"
        assertion_id = f"decision-candidate:{content_hash({'target': target_ref, 'pattern': pattern.ref, 'retrieval': snapshot_identity(retrieval_snapshot)})}"
        assertion = ContextAssertion(
            assertion_id=assertion_id,
            subject_ref=target_ref,
            predicate="candidate_for",
            object_ref=pattern_node_ref,
            origin="DERIVED",
            evidence=tuple(item.pin() for item in evidence),
            derivation=retrieval_pin,
        )
        edges = (ContextEdge.from_assertion(assertion),) if include_assertion_edge else ()
        world = ContextWorld(
            source_graph=release_pin,
            mode="current",
            at_time=None,
            start_time=None,
            end_time=None,
            reasoning_version="tender-decision-context-projection-v1",
            governance_time=formed_at,
        )

        def verify_external(pin: ArtifactPinV1) -> None:
            if pin == policy or pin == release_pin:
                return
            raise ValueError("UNTRUSTED_TENDER_CONTEXT_EXTERNAL_PIN")

        kernel = ContextGraphKernelService(
            store=self._store,
            verify_external_pin=verify_external,
            verify_authorization=lambda basis: self._authority.verify_authorization_basis(
                actor_context=actor_context,
                basis=basis,
            ),
        )
        proposed = kernel.form_context(
            formation_input=formation_input,
            world=world,
            nodes=(
                ContextNode(node_id=target_ref, node_type="SourceRegion", label=source_region.text),
                ContextNode(
                    node_id=pattern_node_ref,
                    node_type="CanonicalPattern",
                    label=canonical_pattern_ref,
                ),
            ),
            edges=edges,
            assertions=(assertion,),
            selected_evidence=tuple(item.pin() for item in evidence),
            excluded_evidence=(),
            conflicts=(),
            formation_policy=policy,
            formation_policy_version="tender-decision-context-formation.v1",
            applied_change_candidate=None,
            recorded_at=formed_at,
            persist=False,
        )
        authorization = self._authority.current_actor_authorization_basis(
            actor_context=actor_context,
            operation="ADMIT_CONTEXT",
            subject=proposed.pin(),
            authorization_class="TENANT_MEMBER",
        )
        reasoning = ReasoningTrace(
            strategy="tender_decision_context_formation",
            reasoning_version=policy.artifact_hash,
            invocations=(
                ReasonerInvocation(
                    invocation_id=f"tender-context:{content_hash({'proposal': proposed.artifact_hash, 'retrieval': retrieval_snapshot.snapshot_hash})}",
                    strategy="exact_source_region_plus_retrieval_candidate",
                    executable_engine=policy,
                    rules=(retrieval_pin,),
                    inputs=(release_pin, retrieval_pin, *tuple(item.pin() for item in evidence)),
                    outputs=(assertion_id, *(edge.edge_id for edge in edges)),
                    proof_steps=(
                        "source-region EvidenceRefs converted to exact kernel Evidence",
                        "canonical pattern selected only from the pinned retrieval snapshot",
                        "accepted graph release retained as ContextWorld source authority",
                    ),
                    evidence=tuple(item.pin() for item in evidence),
                ),
            ),
            working_context=None,
            derived_assertion_ids=(assertion_id,),
            diagnostics=(),
        )
        request_hash = "sha256:" + content_hash(
            {
                "operation": "FORM_TENDER_DECISION_CONTEXT",
                "source_region_ref": source_region.source_region_ref,
                "retrieval_snapshot_ref": retrieval_snapshot.snapshot_id,
                "retrieval_snapshot_hash": retrieval_snapshot.snapshot_hash,
                "canonical_pattern_ref": canonical_pattern_ref,
                "actor_id": actor_context.actor_id,
                **({"assertion_edge_policy": policy.artifact_hash} if edges else {}),
            }
        )
        _decision, admitted = kernel.admit_new_context_with_request(
            proposed=proposed,
            authorization=authorization,
            reasoning=reasoning,
            evidence=tuple(item.pin() for item in evidence),
            actor_id=actor_context.actor_id,
            reasoner_identity=policy.artifact_ref,
            recorded_at=formed_at,
            request_id=f"tender-decision-context:{request_hash[7:31]}",
            request_hash=request_hash,
            operation="FORM_TENDER_DECISION_CONTEXT",
        )
        projection = WorkingContextProjectionService(
            build_store=self._store,
            authority_resolver=self._authority,
            runtime_actor_id=self._runtime_actor_id,
        )
        selection = dict(
            actor_context=actor_context,
            context=admitted.pin(),
            task_ref=f"tender-semantic:{source_region.source_region_ref}:{canonical_pattern_ref}",
            task_goal="evaluate bounded Tender restriction semantic predicate",
            selected_assertion_ids=(assertion_id,),
            delegated_operation="EVALUATE_TENDER_PREDICATE",
            commitment_mode="AUTO",
            formed_at=formed_at,
        )
        if edges:
            return projection.project(
                **selection,
                selected_node_ids=(target_ref, pattern_node_ref),
                selected_edge_ids=tuple(edge.edge_id for edge in edges),
            )
        return projection.project_for_reasoning(**selection)


def snapshot_identity(snapshot: RuntimeSemanticRetrievalSnapshotV1) -> str:
    return f"{snapshot.snapshot_id}@{snapshot.snapshot_hash}"


__all__ = ["TenderDecisionContextFormationService"]

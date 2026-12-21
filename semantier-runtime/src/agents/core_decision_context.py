"""Resolve scoped Decision Context evidence before native hosted inference."""

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256

from fastapi import HTTPException

from agents.auth_session import RequestContext
from agents.sessiondb_dev_selector import open_workspace_session_db
from agents.sessiondb_direct_history import read_with_continuation
from contracts.decision_trajectory_projection import (
    ContinuationBridgeRequest, ContinuationWorkingContextFormationV1, SemanticContinuationBasisV1,
    TenderSameSessionContinuationV1,
)
from contracts.knowledge_classification import RuntimeContextDTO
from contracts.ontology_building import ArtifactPinV1
from contracts.runtime_context_reconstruction import ResourceBoundsV1
from contracts.tender_review import TenderClaimChecksV1
from contracts.semantic_kernel import ContextGraph, DecisionRecord, Evidence, Ontology, WorkingContext
from eos.artifact_hashing import canonical_json, content_hash
from prompts.loader import load_repo_prompt
from semantier.effective_context import EffectiveContextCheckpointService, EffectiveContextStore
from services.decision_trajectory_projection_service import DecisionTrajectoryProjectionService
from services.runtime_context_proposal_provider import RuntimeContextProposalProviderRegistry
from services.runtime_context_transition_service import RuntimeAuthorityResolver
from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path


@dataclass(frozen=True)
class ResolvedCoreDecisionContext:
    payload: str
    working_context: WorkingContext
    graph: ContextGraph
    formation_pin: ArtifactPinV1 | None
    source_history_message_ids: tuple[int, int] | None = None


@dataclass(frozen=True)
class DocumentDecisionResult:
    message_id: int
    answer: str
    evidence: tuple[ArtifactPinV1, ...]
    unresolved_questions: tuple[str, ...]
    continuation: TenderSameSessionContinuationV1 | None
    claim_checks: TenderClaimChecksV1 | None = None


def publish_core_decision_context_basis(
    context: RequestContext, session_id: str, message_id: int | str, working_context, task_goal: str,
):
    """Bind an already admitted context to one exact completed Core Chat message.

    SessionDB remains the message/identity owner. Effective Context owns the
    append-only message boundary and checkpoint; OntologyBuildStore owns the
    typed continuation projection. Replays reuse the exact boundary and never
    append another event.
    """
    from semantier.effective_context import ActiveSemanticContract
    from semantier.effective_context.models import EventType, RefType
    from contracts.semantic_kernel import validate_context_admission_transition
    from services.working_context_projection_service import WorkingContextProjectionService

    if not context.authenticated or not context.organization_id or context.membership_status != "active":
        raise HTTPException(403, "Current Decision Context workspace required")
    session_id = str(session_id)
    message_id = str(message_id)
    if (not session_id.startswith(context.workspace_id + ":")
            or not message_id.isdecimal() or str(int(message_id)) != message_id):
        raise ValueError("CORE_CONTEXT_SOURCE_MESSAGE_REQUIRED")
    scope = {"organization_id": context.organization_id, "workspace_id": context.workspace_id}
    if (working_context.organization_id, working_context.workspace_id) != (
            context.organization_id, context.workspace_id):
        raise ValueError("CORE_CONTEXT_SOURCE_SCOPE_MISMATCH")
    if (working_context.task_goal != task_goal
            or working_context.responsibility.responsibility_bearer_id != context.user_id
            or working_context.responsibility.delegated_operation != "ADVISE_DECISION"):
        raise ValueError("CORE_CONTEXT_SOURCE_ADMISSION_MISMATCH")

    with closing(OntologyBuildStore(ontology_build_store_path(context.workspace_root))) as store:
        authority = RuntimeAuthorityResolver(
            graph_intent_store=None, ontology_build_store=store, runtime_context_store=None,
            authority_store=None, provider_registry=RuntimeContextProposalProviderRegistry(()),
        )
        actor = RuntimeContextDTO(context.organization_id, context.workspace_id, context.user_id)
        authority.require_current_actor(actor_context=actor)
        graph = store.get(**scope, artifact_ref=working_context.context_graph.artifact_ref,
                          contract_type=ContextGraph)
        if (graph is None or graph.pin() != working_context.context_graph or graph.state != "ADMITTED"
                or graph.world.mode != "point" or graph.admission_decision is None or graph.predecessor is None):
            raise ValueError("CORE_CONTEXT_SOURCE_GRAPH_UNAVAILABLE")
        decision = store.get(**scope, artifact_ref=graph.admission_decision.artifact_ref,
                             contract_type=DecisionRecord)
        proposed = store.get(**scope, artifact_ref=graph.predecessor.artifact_ref, contract_type=ContextGraph)
        if (decision is None or decision.pin() != graph.admission_decision
                or proposed is None or proposed.pin() != graph.predecessor):
            raise ValueError("CORE_CONTEXT_SOURCE_ADMISSION_UNAVAILABLE")
        validate_context_admission_transition(proposed, decision, graph)
        if (store.get(**scope, artifact_ref=working_context.ontology.artifact_ref, contract_type=Ontology) is None
                or any((value := store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=Evidence)) is None
                       or value.pin() != pin for pin in working_context.evidence)):
            raise ValueError("CORE_CONTEXT_SOURCE_EVIDENCE_UNAVAILABLE")
        checked = WorkingContextProjectionService(
            build_store=store, authority_resolver=authority,
            runtime_actor_id=working_context.responsibility.delegated_actor_id,
        ).project(
                actor_context=actor, context=working_context.context_graph,
                task_ref=working_context.task_ref, task_goal=working_context.task_goal,
                selected_node_ids=working_context.selected_node_ids,
                selected_edge_ids=working_context.selected_edge_ids,
                selected_assertion_ids=working_context.selected_assertion_ids,
                delegated_operation=working_context.responsibility.delegated_operation,
                commitment_mode=working_context.responsibility.commitment_mode,
                formed_at=working_context.formed_at,
            )
        if checked.pin() != working_context.pin():
            raise ValueError("CORE_CONTEXT_SOURCE_REFORMATION_MISMATCH")

        with open_workspace_session_db(context, history_worker=True) as db:
            session = db.get_session(session_id)
            if (not session or session.get("user_id") != context.user_id
                    or session.get("source") != "api_server"
                    or db.development_session_creation_pending(session_id)):
                raise ValueError("CORE_CONTEXT_SOURCE_SESSION_UNAVAILABLE")

            def read_message():
                return db.get_messages(session_id, after_id=int(message_id) - 1, limit=1), session_id

            rows = read_with_continuation(context, db, read_message)
            if (not rows or str(rows[0].get("id")) != message_id or rows[0].get("role") != "assistant"
                    or rows[0].get("tool_calls") or not isinstance(rows[0].get("content"), str)
                    or not rows[0]["content"]):
                raise ValueError("CORE_CONTEXT_SOURCE_MESSAGE_UNAVAILABLE")
            digest = sha256(rows[0]["content"].encode("utf-8")).hexdigest()

        checkpoints = EffectiveContextCheckpointService(EffectiveContextStore())
        events = checkpoints.store.list_events(*scope.values(), session_id)
        matching_refs = [
            ref for event in events if event.event_type == EventType.MESSAGE_COMMITTED
            for ref in event.output_refs if ref.ref_type == RefType.MESSAGE and ref.ref_id == message_id
        ]
        if matching_refs:
            if len(matching_refs) != 1 or matching_refs[0].content_hash != digest:
                raise ValueError("CORE_CONTEXT_SOURCE_MESSAGE_MISMATCH")
        else:
            checkpoints.record_message_committed(
                **scope, session_id=session_id, message_id=message_id,
                message_content_hash=digest, actor_ref=context.user_id,
                authority_context_ref=decision.artifact_ref,
            )

        knowledge = {
            "working_context": working_context.pin().model_dump(mode="json"),
            "working_context_value": working_context.model_dump(mode="json"),
            "trajectory_ref": session_id, "branch_id": "main",
        }
        existing = checkpoints.store.get_checkpoint_by_boundary(
            context.organization_id, context.workspace_id, session_id, message_id,
        )
        if existing is None:
            checkpoint = checkpoints.materialize_checkpoint(
                **scope, session_id=session_id, boundary_message_id=message_id,
                actor_ref=context.user_id, knowledge_state=knowledge,
                active_contract=ActiveSemanticContract(),
                authority_pins={
                    "historical_admission_proof_ref": decision.artifact_ref,
                    "principal_ref": context.user_id, "organization_ref": context.organization_id,
                    "workspace_ref": context.workspace_id,
                    "context_engine_version_ref": "semantier-core-decision-context-v1",
                },
                transcript_snapshot={"messages": [{
                    "message_id": message_id, "role": "assistant", "content_hash": digest,
                }]},
            )
        else:
            checkpoint = existing
        if (checkpoint.verification_status != "verified"
                or not checkpoints.verify_checkpoint(context.organization_id, context.workspace_id,
                                                     checkpoint.checkpoint_id)
                or checkpoint.session_id != session_id or checkpoint.boundary_message_id != message_id
                or checkpoints.store.get_payload(*scope.values(), checkpoint.knowledge_state_ref) != knowledge
                or checkpoints.store.get_payload(*scope.values(), checkpoint.authority_pins_ref).get(
                    "historical_admission_proof_ref") != decision.artifact_ref):
            raise ValueError("CORE_CONTEXT_SOURCE_CHECKPOINT_MISMATCH")

        basis = DecisionTrajectoryProjectionService.create_continuation_basis(
            checkpoint=checkpoint, working_context=working_context, graph=graph,
            trajectory_ref=session_id, branch_id="main",
        )
        retained = store.get(**scope, artifact_ref=basis.projection_ref,
                             contract_type=SemanticContinuationBasisV1)
        if retained is None:
            store.put(basis)
        elif retained.pin() != basis.pin():
            raise ValueError("CORE_CONTEXT_SOURCE_BASIS_MISMATCH")
        return basis


def _require_source_boundary(
    context: RequestContext, db, checkpoints: EffectiveContextCheckpointService,
    basis: SemanticContinuationBasisV1,
) -> tuple[int, str]:
    session_id = basis.source_session_id
    if not session_id.startswith(context.workspace_id + ":"):
        raise ValueError("CONTINUATION_SESSION_SCOPE_MISMATCH")
    checkpoint = checkpoints.store.get_checkpoint(
        basis.organization_id, basis.workspace_id, basis.checkpoint.artifact_ref,
    )
    if checkpoint.session_id != session_id or f"sha256:{checkpoint.checkpoint_hash}" != basis.checkpoint.artifact_hash:
        raise ValueError("CONTINUATION_SOURCE_CHECKPOINT_MISMATCH")
    message_id = int(checkpoint.boundary_message_id)
    if message_id < 1 or str(message_id) != checkpoint.boundary_message_id:
        raise ValueError("CONTINUATION_NATIVE_MESSAGE_REQUIRED")

    def read():
        session = db.get_session(session_id)
        if (not session or session.get("user_id") != context.user_id
                or session.get("source") != "api_server" or db.development_session_creation_pending(session_id)):
            raise ValueError("CONTINUATION_SOURCE_SESSION_UNAVAILABLE")
        return db.get_messages(session_id, after_id=message_id - 1, limit=1), session_id

    rows = read_with_continuation(context, db, read)
    if not rows or rows[0].get("id") != message_id or not isinstance(rows[0].get("content"), str):
        raise ValueError("CONTINUATION_NATIVE_MESSAGE_UNAVAILABLE")
    digest = sha256(rows[0]["content"].encode()).hexdigest()
    for event in checkpoints.store.list_events(basis.organization_id, basis.workspace_id, session_id):
        if event.sequence > checkpoint.boundary_event_sequence:
            break
        if event.event_type == "MESSAGE_COMMITTED" and any(
            ref.ref_type == "message" and ref.ref_id == str(message_id) and ref.content_hash == digest
            for ref in event.output_refs
        ):
            return message_id, rows[0]["content"]
    raise ValueError("CONTINUATION_NATIVE_MESSAGE_HASH_MISMATCH")


def read_document_decision_result(
    context: RequestContext, *, store: OntologyBuildStore, session_id: str,
    basis_pin: ArtifactPinV1, preparation_pin: ArtifactPinV1,
    formation_pin: ArtifactPinV1 | None,
    continuation_cursor: tuple[str, int] | None = None,
) -> DocumentDecisionResult:
    """Read a committed advisory result under the exact signed document session."""
    if not context.authenticated or not context.organization_id or context.membership_status != "active":
        raise PermissionError("CONTINUATION_AUTHENTICATED_CONTEXT_REQUIRED")
    scope = dict(organization_id=context.organization_id, workspace_id=context.workspace_id)
    actor = RuntimeContextDTO(context.organization_id, context.workspace_id, context.user_id)
    authority = RuntimeAuthorityResolver(
        graph_intent_store=None, ontology_build_store=store, runtime_context_store=None,
        authority_store=None, provider_registry=RuntimeContextProposalProviderRegistry(()),
    )
    checkpoints = EffectiveContextCheckpointService(EffectiveContextStore())
    projections = DecisionTrajectoryProjectionService
    basis = store.get(**scope, artifact_ref=basis_pin.artifact_ref, contract_type=SemanticContinuationBasisV1)
    if basis is None or basis.pin() != basis_pin or basis.source_session_id != session_id:
        raise ValueError("DOCUMENT_DECISION_RESULT_SESSION_MISMATCH")
    graph = _exact_admitted_graph(store, scope, actor, authority, basis.context_graph)
    if graph.world.source_graph != preparation_pin:
        raise ValueError("DOCUMENT_DECISION_RESULT_PREPARATION_MISMATCH")
    reconstruction = dict(
        checkpoint_service=checkpoints, build_store=store, authority_resolver=authority, actor_context=actor,
    )
    working = projections.reconstruct_continuation(
        basis_pin=basis_pin, projection_store=store, trajectory_ref=session_id, branch_id="main",
        **reconstruction,
    )
    if working.responsibility.delegated_operation != "ADVISE_DECISION":
        raise ValueError("DOCUMENT_DECISION_RESULT_AUTHORITY_MISMATCH")
    continuation = None
    with open_workspace_session_db(context, history_worker=True) as db:
        message_id, answer = _require_source_boundary(context, db, checkpoints, basis)
        if (continuation_cursor is not None
                and graph.world.reasoning_version == "tender-document-source-context.v1"
                and basis.admission_decision == graph.admission_decision
                and len(graph.assertions) == 1
                and working.selected_assertion_ids == (graph.assertions[0].assertion_id,)):
            try:
                _tender_continuation_history(
                    context, db, checkpoints, basis, working, session_id, boundary=(message_id, answer),
                )
            except (ValueError, PermissionError):
                pass
            else:
                cursor_ref, revision = continuation_cursor
                continuation = TenderSameSessionContinuationV1(
                    mode="TENDER_SAME_SESSION_CONTINUATION", continuation_basis_pin=basis_pin,
                    context_graph=basis.context_graph, assertion_ids=working.selected_assertion_ids,
                    cursor_ref=cursor_ref, expected_material_context_revision=revision,
                    bounds=ResourceBoundsV1(
                        max_candidates=1, max_items=128, max_payload_bytes=16384, max_context_tokens=16384,
                        max_event_steps=64, max_closure_bytes=65536, max_retrieval_latency_ms=5000,
                    ),
                )
        if formation_pin is not None:
            formation = projections.replay_continuation_working_context(
                formation_pin=formation_pin, **reconstruction,
            )
            if formation.working_context.pin() != basis.working_context:
                raise ValueError("DOCUMENT_DECISION_RESULT_FORMATION_MISMATCH")
            for pin in formation.parent_bases:
                parent = store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=SemanticContinuationBasisV1)
                if parent is None or parent.pin() != pin:
                    raise ValueError("CONTINUATION_SOURCE_BASIS_UNAVAILABLE")
                _require_source_boundary(context, db, checkpoints, parent)
    checks = None
    if graph.world.reasoning_version == "tender-related-context.v1":
        from services.tender_related_evidence import check_claims

        quotes = {}
        for assertion in graph.assertions:
            if assertion.assertion_id not in working.selected_assertion_ids or len(assertion.evidence) != 1:
                raise ValueError("INCOMPLETE_RELATED_SELECTION")
            pin, = assertion.evidence
            witness = store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=Evidence)
            if pin not in basis.evidence or witness is None or witness.pin() != pin:
                raise ValueError("UNBOUND_RELATED_EVIDENCE")
            quotes[assertion.assertion_id] = witness.selector.exact_quote
        checks = check_claims(answer, quotes)
    return DocumentDecisionResult(message_id, answer, basis.evidence, basis.unresolved_questions, continuation, checks)


def _core_context_task_ref(session_id: str, request_id: str) -> str:
    return "core-chat:" + content_hash([session_id, request_id])


def _exact_admitted_graph(store, scope, actor_context, authority, pin):
    from contracts.semantic_kernel import validate_context_admission_transition

    graph = store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=ContextGraph)
    if graph is None or graph.pin() != pin or graph.state != "ADMITTED" or graph.world.mode != "point":
        raise ValueError("CONTINUATION_GRAPH_UNAVAILABLE")
    if graph.predecessor is None or graph.admission_decision is None:
        raise ValueError("CONTINUATION_GRAPH_ADMISSION_UNAVAILABLE")
    decision = store.get(**scope, artifact_ref=graph.admission_decision.artifact_ref,
                         contract_type=DecisionRecord)
    proposed = store.get(**scope, artifact_ref=graph.predecessor.artifact_ref,
                         contract_type=ContextGraph)
    if decision is None or decision.pin() != graph.admission_decision or proposed is None or proposed.pin() != graph.predecessor:
        raise ValueError("CONTINUATION_GRAPH_ADMISSION_UNAVAILABLE")
    validate_context_admission_transition(proposed, decision, graph)
    authority.require_current_actor(actor_context=actor_context)
    for pin in (graph.ontology, *graph.evidence):
        model = Ontology if pin.artifact_kind == "ontology" else Evidence
        value = store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=model)
        if value is None or value.pin() != pin:
            raise ValueError("CONTINUATION_GRAPH_DEPENDENCY_UNAVAILABLE")
    return graph


def _require_related_selection(context, store, authority, session_id, graph, assertion_ids):
    """The signed session must still own the exact cursor that admitted the whole clause."""
    from services.runtime_session_service import GovernedRuntimeSessionResolver
    from storage.workbench_projection_cursor_store import WorkbenchProjectionCursorStore

    if tuple(assertion_ids) != tuple(item.assertion_id for item in graph.assertions):
        raise ValueError("INCOMPLETE_RELATED_SELECTION")
    resolver = GovernedRuntimeSessionResolver(authority_resolver=authority, request_context=context)
    owner = WorkbenchProjectionCursorStore(
        build_store=store, authority_resolver=authority, session_resolver=resolver, session_ref=session_id,
    )
    head = owner.exact_head(ctx=context, pin=graph.formation.formation_policy)
    if owner.get(ctx=context, cursor_ref=head.cursor_ref) != head:
        raise ValueError("STALE_RELATED_SELECTION")


def _require_tender_continuation_target(context, store, authority, selection, session_id, graph):
    from contracts.ontology_workbench_context import LifecycleArtifactBindingSetV1
    from services.runtime_session_service import GovernedRuntimeSessionResolver
    from storage.workbench_projection_cursor_store import WorkbenchProjectionCursorStore

    if (graph.pin() != selection.context_graph
            or graph.world.reasoning_version != "tender-document-source-context.v1"
            or graph.world.source_graph.artifact_kind != "workspace_artifact_preparation"
            or tuple(item.assertion_id for item in graph.assertions) != selection.assertion_ids):
        raise ValueError("TENDER_CONTINUATION_GRAPH_MISMATCH")
    resolver = GovernedRuntimeSessionResolver(authority_resolver=authority, request_context=context)
    cursor = WorkbenchProjectionCursorStore(
        build_store=store, authority_resolver=authority, session_resolver=resolver, session_ref=session_id,
    ).get(ctx=context, cursor_ref=selection.cursor_ref)
    if cursor.revision != selection.expected_material_context_revision:
        raise ValueError("TENDER_CONTINUATION_CURSOR_CHANGED")
    targets = store.get(
        organization_id=context.organization_id, workspace_id=context.workspace_id,
        artifact_ref=cursor.runtime_binding_set_pin.artifact_ref, contract_type=LifecycleArtifactBindingSetV1,
    )
    if (targets is None or targets.binding_set_hash != cursor.runtime_binding_set_pin.artifact_hash
            or len(targets.entries) != 1 or targets.entries[0].state != "ACTIVE"
            or targets.entries[0].preparation_pin != graph.world.source_graph):
        raise ValueError("TENDER_CONTINUATION_TARGET_CHANGED")


def _tender_continuation_history(context, db, checkpoints, basis, parent, session_id, *, boundary=None):
    if (basis.source_session_id != session_id or basis.trajectory_ref != session_id or basis.branch_id != "main"
            or parent.responsibility.responsibility_bearer_id != context.user_id
            or parent.responsibility.delegated_operation != "ADVISE_DECISION"):
        raise ValueError("TENDER_CONTINUATION_SOURCE_SCOPE_MISMATCH")
    message_id, answer = boundary or _require_source_boundary(context, db, checkpoints, basis)
    rows = read_with_continuation(
        context, db, lambda: (db.get_messages(session_id, latest=True, limit=2), session_id),
    )
    if (len(rows) != 2 or rows[1].get("id") != message_id or rows[1].get("role") != "assistant"
            or rows[1].get("content") != answer):
        raise ValueError("TENDER_CONTINUATION_HISTORY_CHANGED")
    user = rows[0]
    metadata = user.get("display_metadata") or user.get("metadata") or {}
    request_id = metadata.get("durable_request_id")
    if (user.get("role") != "user" or user.get("content") != parent.task_goal
            or type(user.get("id")) is not int or not 0 < user["id"] < message_id or not request_id
            or parent.task_ref != _core_context_task_ref(session_id, request_id)):
        raise ValueError("TENDER_CONTINUATION_ATTRIBUTION_MISMATCH")
    authored_hash = sha256(parent.task_goal.encode("utf-8")).hexdigest()
    if metadata.get("durable_request_hash") != authored_hash:
        raise ValueError("TENDER_CONTINUATION_ATTRIBUTION_MISMATCH")
    return (user["id"], message_id)


def resolve_core_decision_context(
    context: RequestContext, selection, message: str, *, session_id: str, request_id: str,
) -> ResolvedCoreDecisionContext:
    """Resolve or form the exact advisory context through existing semantic owners."""
    if not context.authenticated or not context.organization_id or context.membership_status != "active":
        raise HTTPException(403, "Current Decision Context workspace required")
    actor = RuntimeContextDTO(context.organization_id, context.workspace_id, context.user_id)
    scope = {"organization_id": context.organization_id, "workspace_id": context.workspace_id}
    focused = isinstance(selection, TenderSameSessionContinuationV1)
    source_history_message_ids = None
    try:
        with closing(OntologyBuildStore(ontology_build_store_path(context.workspace_root))) as store:
            authority = RuntimeAuthorityResolver(
                graph_intent_store=None, ontology_build_store=store, runtime_context_store=None,
                authority_store=None, provider_registry=RuntimeContextProposalProviderRegistry(()),
            )
            checkpoints = EffectiveContextCheckpointService(EffectiveContextStore())
            formation_pin = None
            formation = None
            if isinstance(selection, ArtifactPinV1):
                if selection.artifact_kind != "continuation_working_context_formation":
                    raise ValueError("CONTINUATION_FORMATION_KIND_MISMATCH")
                formation = DecisionTrajectoryProjectionService.replay_continuation_working_context(
                    formation_pin=selection, checkpoint_service=checkpoints, build_store=store,
                    authority_resolver=authority, actor_context=actor,
                )
                formation_pin = selection
                wc = formation.working_context
                graph = _exact_admitted_graph(store, scope, actor, authority, wc.context_graph)
                if len(formation.parent_bases) == 1 and graph.world.reasoning_version == "tender-document-source-context.v1":
                    raise ValueError("TENDER_CONTINUATION_EXPLICIT_SELECTION_REQUIRED")
                with open_workspace_session_db(context, history_worker=True) as db:
                    for pin in formation.parent_bases:
                        basis = store.get(**scope, artifact_ref=pin.artifact_ref,
                                          contract_type=SemanticContinuationBasisV1)
                        if basis is None or basis.pin() != pin:
                            raise ValueError("CONTINUATION_SOURCE_BASIS_UNAVAILABLE")
                        _require_source_boundary(context, db, checkpoints, basis)
                bounds = formation.bounds
            elif isinstance(selection, dict) and set(selection) in (
                {"context_graph", "bounds"},
                {"context_graph", "bounds", "assertion_ids"},
            ):
                from services.working_context_projection_service import WorkingContextProjectionService

                graph_pin = ArtifactPinV1.model_validate(selection["context_graph"])
                bounds = ResourceBoundsV1.model_validate(selection["bounds"])
                if graph_pin.artifact_kind != "context_graph" or bounds.max_candidates < 1:
                    raise ValueError("CONTINUATION_FORMATION_INPUT_INVALID")
                graph = _exact_admitted_graph(store, scope, actor, authority, graph_pin)
                if graph.world.reasoning_version == "tender-related-context.v1":
                    _require_related_selection(context, store, authority, session_id, graph,
                                               selection.get("assertion_ids", ()))
                task_ref = _core_context_task_ref(session_id, request_id)
                projection = WorkingContextProjectionService(
                    build_store=store, authority_resolver=authority,
                    runtime_actor_id="agent:semantier-core-chat",
                )
                projection_scope = dict(
                    actor_context=actor, context=graph.pin(), task_ref=task_ref, task_goal=message,
                    delegated_operation="ADVISE_DECISION", commitment_mode="CONFIRM",
                    formed_at=graph.world.governance_time,
                )
                if "assertion_ids" in selection:
                    wc = projection.project_for_reasoning(
                        **projection_scope, selected_assertion_ids=tuple(selection["assertion_ids"]),
                    )
                else:
                    wc = projection.project(
                        **projection_scope,
                        selected_node_ids=tuple(node.node_id for node in graph.nodes),
                        selected_edge_ids=tuple(edge.edge_id for edge in graph.edges),
                        selected_assertion_ids=tuple(item.assertion_id for item in graph.assertions),
                    )
                closure_items = (len(wc.selected_node_ids) + len(wc.selected_edge_ids)
                                 + len(wc.selected_assertion_ids) + len(wc.evidence))
                if closure_items > bounds.max_items or len(wc.model_dump_json().encode("utf-8")) > bounds.max_closure_bytes:
                    raise ValueError("CONTINUATION_CLOSURE_LIMIT")
            elif focused or (isinstance(selection, dict) and set(selection) in (
                {"parent_bases", "bounds"},
                {"parent_bases", "bounds", "bridge"},
            )):
                if focused:
                    parent_pins = (selection.continuation_basis_pin,)
                    bounds = selection.bounds
                    bridge = None
                else:
                    parent_pins = tuple(ArtifactPinV1.model_validate(pin) for pin in selection["parent_bases"])
                    bounds = ResourceBoundsV1.model_validate(selection["bounds"])
                    bridge = ContinuationBridgeRequest.model_validate(selection["bridge"]) if "bridge" in selection else None
                    if (len(parent_pins) < 2 or len(set(parent_pins)) != len(parent_pins)
                            or len(parent_pins) > bounds.max_candidates
                            or any(pin.artifact_kind != "semantic_continuation_basis" for pin in parent_pins)):
                        raise ValueError("CONTINUATION_PARENT_LIMIT")
                    with open_workspace_session_db(context, history_worker=True) as db:
                        for pin in parent_pins:
                            basis = store.get(**scope, artifact_ref=pin.artifact_ref,
                                              contract_type=SemanticContinuationBasisV1)
                            if basis is None or basis.pin() != pin:
                                raise ValueError("CONTINUATION_SOURCE_BASIS_UNAVAILABLE")
                            _require_source_boundary(context, db, checkpoints, basis)
                parents = DecisionTrajectoryProjectionService.reconstruct_continuation_parents(
                    basis_pins=parent_pins, max_parents=bounds.max_candidates,
                    checkpoint_service=checkpoints, build_store=store,
                    authority_resolver=authority, actor_context=actor,
                )
                graph_pin = parents[0][1].context_graph
                graph = _exact_admitted_graph(store, scope, actor, authority, graph_pin)
                required = tuple(sorted({assertion for _, parent in parents
                                         for assertion in parent.selected_assertion_ids}))
                if not required:
                    raise ValueError("CONTINUATION_REQUIRED_ASSERTION_MISSING")
                if focused:
                    (basis, parent), = parents
                    if required != selection.assertion_ids or basis.admission_decision != graph.admission_decision:
                        raise ValueError("TENDER_CONTINUATION_ADMISSION_MISMATCH")
                    _require_tender_continuation_target(context, store, authority, selection, session_id, graph)
                    with open_workspace_session_db(context, history_worker=True) as db:
                        source_history_message_ids = _tender_continuation_history(
                            context, db, checkpoints, basis, parent, session_id,
                        )
                formation = DecisionTrajectoryProjectionService.form_continuation_working_context(
                    basis_pins=parent_pins, bounds=bounds, context=graph.pin(), world=graph.world,
                    task_ref=_core_context_task_ref(session_id, request_id), task_goal=message,
                    required_assertion_ids=required, runtime_actor_id="agent:semantier-core-chat",
                    delegated_operation="ADVISE_DECISION", commitment_mode="CONFIRM",
                    formed_at=graph.world.governance_time, checkpoint_service=checkpoints,
                    build_store=store, authority_resolver=authority, actor_context=actor,
                    bridge=bridge,
                )
                wc = formation.working_context
                formation_pin = formation.pin()
            else:
                raise ValueError("CONTINUATION_FORMATION_INPUT_INVALID")
            if (wc.task_goal != message or wc.responsibility.delegated_operation != "ADVISE_DECISION"
                    or wc.responsibility.responsibility_bearer_id != context.user_id):
                raise ValueError("CONTINUATION_ADVISORY_TASK_MISMATCH")
            evidence = []
            for pin in wc.evidence:
                value = store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=Evidence)
                if value is None or value.pin() != pin or not value.selector.exact_quote:
                    raise ValueError("CONTINUATION_QUOTED_EVIDENCE_UNAVAILABLE")
                evidence.append({
                    "pin": pin.model_dump(mode="json"), "source_ref": value.source_ref,
                    "quote": value.selector.exact_quote,
                })
            if isinstance(formation, ContinuationWorkingContextFormationV1):
                retained = store.get(**scope, artifact_ref=formation.projection_ref,
                                     contract_type=ContinuationWorkingContextFormationV1)
                if retained is None:
                    store.put(formation)
                elif retained.pin() != formation.pin():
                    raise ValueError("CONTINUATION_FORMATION_PIN_MISMATCH")
    except (KeyError, PermissionError, ValueError) as exc:
        raise HTTPException(409, "Decision Context cannot be verified for this request") from exc
    from services.workspace_text_context import VERSION as text_version
    prompt = ("hosted_workspace/text_decision.md" if graph.world.reasoning_version == text_version
              else "hosted_workspace/decision_context.md")
    policy = load_repo_prompt(prompt, allowed_namespace="hosted_workspace")
    data = canonical_json({
        "formation": formation_pin.model_dump(mode="json") if formation_pin else None,
        "working_context": wc.pin().model_dump(mode="json"),
        **({"bridge_assertion_ids": formation.bridge_assertion_ids}
           if formation is not None and formation.bridge_assertion_ids else {}),
        "world": graph.world.model_dump(mode="json"),
        "assertions": [item.model_dump(mode="json") for item in graph.assertions
                       if item.assertion_id in wc.selected_assertion_ids],
        "conflicts": graph.formation.conflicts, "unresolved_questions": wc.unresolved_questions,
        "evidence": evidence,
    })
    payload = f"{policy.text.rstrip()}\n\n{data}"
    if len(payload.encode("utf-8")) > min(bounds.max_payload_bytes, bounds.max_context_tokens):
        raise HTTPException(413, "Decision Context exceeds the request allowance")
    return ResolvedCoreDecisionContext(payload, wc, graph, formation_pin, source_history_message_ids)


def prepare_core_decision_context(context: RequestContext, formation_pin: ArtifactPinV1, message: str) -> str:
    """Load exact evidence in the signed Workspace and serialize only admitted selections."""
    return resolve_core_decision_context(
        context, formation_pin, message, session_id="unbound:preview", request_id="unbound-preview",
    ).payload

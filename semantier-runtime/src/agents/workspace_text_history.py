"""Read signed text decisions through the existing session and checkpoint owners."""

from hashlib import sha256

from agents.auth_session import RequestContext
from agents.core_decision_context import read_document_decision_result
from contracts.decision_trajectory_projection import SemanticContinuationBasisV1
from contracts.semantic_kernel import ContextGraph, Evidence
from services.workspace_artifact_preparation_service import WorkspaceArtifactPreparationService
from services.workspace_text_context import VERSION
from services.workspace_text_evidence import TextSelection, project_advice, read_text_evidence
from storage.ontology_build_store import OntologyBuildStore


def read_text_history(
    ctx: RequestContext,
    session_id: str,
    store: OntologyBuildStore,
    preparation: WorkspaceArtifactPreparationService,
) -> list[dict]:
    if not ctx.authenticated or ctx.membership_status != "active":
        raise PermissionError("FORBIDDEN")
    scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)

    def exact(pin, model):
        value = store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=model)
        if value is None or value.pin() != pin:
            raise ValueError("ARTIFACT_PIN_MISMATCH")
        return value

    items = []
    for pin in store.list_session_continuation_pins(**scope, session_id=session_id):
        basis = exact(pin, SemanticContinuationBasisV1)
        if basis.source_session_id != session_id:
            raise PermissionError("FORBIDDEN")
        graph = exact(basis.context_graph, ContextGraph)
        if graph.world.reasoning_version != VERSION:
            continue
        result = read_document_decision_result(
            ctx,
            store=store,
            session_id=session_id,
            basis_pin=pin,
            preparation_pin=graph.world.source_graph,
            formation_pin=None,
        )
        sources = []
        passages = {}
        for evidence_pin in result.evidence:
            witness = exact(evidence_pin, Evidence)
            pins = {item.artifact_kind: item for item in witness.provenance}
            if set(pins) != {"workspace_artifact", "workspace_artifact_preparation", "canonical_source_ir"}:
                raise ValueError("ARTIFACT_PIN_MISMATCH")
            passage = read_text_evidence(
                preparation,
                ctx,
                TextSelection(
                    artifact_pin=pins["workspace_artifact"],
                    preparation_pin=pins["workspace_artifact_preparation"],
                    canonical_source_ir_pin=pins["canonical_source_ir"],
                ),
            )
            if (
                witness.source_ref != passage.reference.source_identity_ref
                or witness.selector != passage.reference.selector
                or witness.source_hash != passage.quote_hash
            ):
                raise ValueError("ARTIFACT_PIN_MISMATCH")
            passages[evidence_pin.artifact_ref] = passage
            sources.append(
                dict(
                    name=passage.original_name,
                    digest=passage.quote_hash,
                    selection=passage.selection.model_dump(mode="json"),
                    evidence=evidence_pin.model_dump(mode="json"),
                    cited=False,
                )
            )
        advice = project_advice(result.answer, passages)
        if advice:
            cited = {link["evidence"] for option in advice["options"] for link in option["links"]}
            cited.update(link["evidence"] for finding in advice["findings"] for link in finding["links"])
            for source in sources:
                source["cited"] = source["evidence"]["artifact_ref"] in cited
        items.append(
            dict(
                basis=pin.model_dump(mode="json"),
                message_id=result.message_id,
                question=graph.intent.goal,
                answer=result.answer,
                advice=advice,
                answer_hash="sha256:" + sha256(result.answer.encode()).hexdigest(),
                sources=sources,
                unresolved=list(result.unresolved_questions),
            )
        )
    items.sort(key=lambda item: item["message_id"])
    previous = {}
    for item in items:
        item["previous_basis"] = previous.get(item["question"])
        previous[item["question"]] = item["basis"]
    return items


def recover_text_basis(ctx, session_id, question, resolved):
    """Repair the derived projection without entering the inference path."""
    from agents.chat_request_effect import ChatRequestEffect
    from agents.hermes_boundary_provider import durable_request_metadata
    from agents.core_decision_context import publish_core_decision_context_basis

    request_id = resolved.graph.pin().artifact_hash.removeprefix("sha256:")
    guard = ChatRequestEffect({
        "user_id": ctx.user_id, "workspace_id": ctx.workspace_id,
        "hermes_home": ctx.hermes_home, "session_id": session_id,
        "request_metadata": durable_request_metadata(request_id, question),
        "source_context": resolved.payload,
    }, request_context=ctx, existing_only=True)
    try:
        row = guard.completed_native_row()
        return publish_core_decision_context_basis(
            ctx, session_id, row["id"], resolved.working_context, question,
        ).pin()
    finally:
        guard.close()


def verify_text_turn(ctx, session_id, request_id, message, binding, resolved):
    """Recheck signed originals and the admitted session before a native text turn."""
    import os
    from contextlib import ExitStack
    from agents.webapi.ontology_workbench_context_routes import _workbench_owner_context
    from eos.artifact_hashing import content_hash
    from services.workspace_artifact_service import WorkspaceArtifactService
    from services.workspace_artifact_preparation_service import KnowledgeDesignSourcePreparationAdapter
    from services.workspace_text_evidence import TextPreview, selected_passages
    from storage.knowledge_extraction_store import KnowledgeExtractionStore

    graph = resolved.graph
    preview = TextPreview(question=message, selections=binding.selections)
    digest = "sha256:" + content_hash([session_id, VERSION, preview.model_dump(mode="json")])
    if (
        request_id != graph.pin().artifact_hash.removeprefix("sha256:")
        or message != graph.intent.goal
        or binding.user_hash != sha256(f"{message}\n\n{resolved.payload}".encode()).hexdigest()
        or set(resolved.working_context.evidence) != set(graph.evidence)
    ):
        raise ValueError("TEXT_DECISION_INPUT_CHANGED")
    with ExitStack() as stack:
        owners = _workbench_owner_context(ctx=ctx, session_locator=session_id, channel="web")
        stack.callback(owners.source_registry.close)
        stack.callback(owners.build_store.close)
        prior = owners.build_store.get_operation_result(
            organization_id=ctx.organization_id,
            workspace_id=ctx.workspace_id,
            actor_ref=ctx.user_id,
            request_id=digest,
            request_hash=digest,
            operation="ADMIT_WORKSPACE_TEXT_CONTEXT",
            artifact_kind="context_graph",
        )
        if prior != graph.pin() or owners.session_ref != session_id:
            raise ValueError("TEXT_DECISION_SESSION_CHANGED")
        artifacts = WorkspaceArtifactService(
            build_store=owners.build_store,
            authority_resolver=owners.authority_resolver,
            max_bytes=int(os.environ.get("SEMANTIER_WORKSPACE_ARTIFACT_MAX_BYTES", "20971520")),
        )
        extraction = KnowledgeExtractionStore(owners.source_registry._db_path)
        stack.callback(extraction._conn.close)
        preparation = WorkspaceArtifactPreparationService(
            artifact_service=artifacts,
            design_adapter=KnowledgeDesignSourcePreparationAdapter(
                artifact_service=artifacts,
                knowledge_store=owners.source_registry,
                extraction_store=extraction,
            ),
        )
        selected_passages(preparation, ctx, preview)

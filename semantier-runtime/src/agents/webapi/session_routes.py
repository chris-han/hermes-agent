from __future__ import annotations

import json
import hashlib
import logging
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from fastapi import APIRouter
from agents.workspace_session_logs import workspace_session_dir

import os
import re
import sqlite3
import sys
import uuid

from fastapi import HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from agents.hermes_boundary_provider import durable_request_metadata
from agents.auth_session import RequestContext
from agents.chat_execution_transport import is_release_smoke_request, require_qualified_chat_transport
from agents.runtime_memory_boundary import reconcile_retained_context_items
from agents.governed_context import (
    build_governed_runtime_context_prompt,
    is_analytics_query_message,
)
from agents.sandbox_scope import SandboxScope, sandbox_key_for_request
from agents.workspace_session_logs import (
    WorkspaceSessionResolutionError,
    create_workspace_session_log,
    delete_workspace_session_log,
    derive_workspace_session_transport_metadata,
    link_workspace_session_trajectory,
    replace_workspace_session_log_messages,
    resolve_or_create_workspace_session_id,
    resolve_workspace_session_id,  # noqa: F401 - compatibility export via agents.webapi_gateway
    update_workspace_session_title,
)
from agents.webapi.deps import (
    enforce_rate_limit as _enforce_rate_limit,
    ensure_repo_hermes_agent_on_path as _ensure_repo_hermes_agent_on_path,
    require_authenticated_context as _require_authenticated_context,
)
from agents.webapi.embedded_proxy_service import (
    _post_embedded_chat_completion,
    _post_tender_runtime_expert_completion,
    _stream_embedded_chat_completion,
)
from agents.webapi.session_service import (
    _AFFIRMATIVE_FOLLOWUP_MESSAGES,
    _CRON_ERROR_FOLLOWUP_CONTEXT_PROMPT,
    _LOCAL_HERMES_HOME,
    _LOGGER,
    _SHORT_AFFIRMATIVE_FOLLOWUP_CONTEXT_PROMPT,
)
from contracts.knowledge_workbench_context import (
    ActiveFunctionV4,
    KnowledgeWorkbenchContextV4,
    UserIntentV4,
)
from gateway.execution_boundary import (
    BoundaryPaths,
    BoundaryPolicy,
    ExecutionBoundary,
)
from pydantic import ValidationError
from runtime_paths import sqlite_db_path

from semantier.semantica_context_graph.artifact_repository import ContextGraphArtifactRepository
from semantier.semantica_context_graph.bridge import TenderExpertRequest
from semantier.semantica_context_graph.tender_mapper import MAPPER_VERSION
from semantier.semantica_context_graph.workflow_context import (
    WorkflowContextRejected,
    browser_source_anchor,
    resolve_untrusted_workbench_hint,
)
from storage.human_grounding_store import HumanGroundingStore
from services.ontology_candidate_context_resolver import (
    OntologyCandidateContextRejected,
    resolve_ontology_candidate_context,
)
from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path

router = APIRouter(tags=["webapi-gateway"])

_SESSION_TITLE_MAX_LENGTH = 100
_PROMPTS_ROOT = Path(__file__).resolve().parents[2] / "prompts" / "agents"


def _branch_session_at_message(
    db: Any,
    source_session_id: str,
    child_session_id: str,
    *,
    title: str,
    branch_point_message_id: str,
    branch_point_sequence: int,
    idempotency_key: str,
    request_hash: str,
    authenticated_context: RequestContext | None = None,
) -> dict[str, Any]:
    # Freeze inherited restriction before the native child can be persisted. A
    # failed branch may leave a harmless restrictive binding, never an escape.
    if authenticated_context is not None:
        from agents.wiki_task_runtime import bind_wiki_task, wiki_profile_actor
        if wiki_profile_actor(authenticated_context.workspace_id, source_session_id):
            bind_wiki_task(authenticated_context, child_session_id, "llm-wiki")
    legacy_branch = getattr(db, "branch_session_at_message", None) or getattr(db, "branch_session", None)
    if callable(legacy_branch):
        return legacy_branch(
            source_session_id,
            child_session_id,
            title=title,
            branch_point_message_id=branch_point_message_id,
            branch_point_sequence=branch_point_sequence,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
        )

    source = db.get_session(source_session_id)
    if source is None:
        raise KeyError("SOURCE_SESSION_NOT_FOUND")
    messages = db.get_messages(source_session_id)
    lineage_root_id = str(
        source.get("lineage_root_id")
        or source.get("parent_session_id")
        or source_session_id
    )
    if branch_point_sequence > len(messages):
        raise KeyError("BRANCH_POINT_NOT_FOUND")
    boundary = messages[branch_point_sequence - 1]
    if (
        str(boundary.get("id") or "") != branch_point_message_id
        or str(boundary.get("role") or "") != "assistant"
    ):
        raise KeyError("BRANCH_POINT_NOT_FOUND")

    with sqlite3.connect(str(db.db_path)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute(
            """CREATE TABLE IF NOT EXISTS semantier_session_branches (
                child_session_id TEXT PRIMARY KEY,
                source_session_id TEXT NOT NULL,
                branch_point_message_id TEXT NOT NULL,
                branch_point_sequence INTEGER NOT NULL,
                title TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                request_hash TEXT NOT NULL
            )"""
        )
        existing_branch = conn.execute(
            "SELECT * FROM semantier_session_branches WHERE child_session_id = ?",
            (child_session_id,),
        ).fetchone()
    if db.get_session(child_session_id) is not None:
        if existing_branch is None or any(
            (
                str(existing_branch["source_session_id"]) != source_session_id,
                str(existing_branch["branch_point_message_id"])
                != branch_point_message_id,
                int(existing_branch["branch_point_sequence"])
                != branch_point_sequence,
                str(existing_branch["title"]) != title,
                str(existing_branch["idempotency_key"]) != idempotency_key,
                str(existing_branch["request_hash"]) != request_hash,
            )
        ):
            raise ValueError("IDEMPOTENCY_CONFLICT")
        return {
            "id": child_session_id,
            "session_id": child_session_id,
            "parent_session_id": source_session_id,
            "lineage_root_id": lineage_root_id,
            "branch_point_message_id": branch_point_message_id,
            "branch_point_sequence": branch_point_sequence,
            "message_count": len(db.get_messages(child_session_id)),
            "idempotent": True,
        }

    source_model_config = source.get("model_config")
    if isinstance(source_model_config, str):
        try:
            parsed_model_config = json.loads(source_model_config)
        except json.JSONDecodeError:
            parsed_model_config = {}
    elif isinstance(source_model_config, dict):
        parsed_model_config = dict(source_model_config)
    else:
        parsed_model_config = {}
    parsed_model_config["_branched_from"] = source_session_id
    db.create_session(
        child_session_id,
        source=str(source.get("source") or "api_server"),
        model=source.get("model"),
        model_config=parsed_model_config,
        system_prompt=source.get("_system_prompt_resolved") or source.get("system_prompt"),
        user_id=source.get("user_id"),
        parent_session_id=source_session_id,
        display_name=title,
    )
    try:
        # The child owns a new transcript occurrence through the inclusive
        # boundary. Preserve message payloads, never source-row identities.
        db.append_messages_batch(
            child_session_id,
            [
                {
                    key: value
                    for key, value in message.items()
                    if key not in {
                        "id", "session_id", "message_uid", "_row_id",
                        "_db_row_snapshot", "_canonical_row",
                    }
                }
                for message in messages[:branch_point_sequence]
            ],
        )
        with sqlite3.connect(str(db.db_path)) as conn:
            conn.execute(
                """INSERT INTO semantier_session_branches(
                    child_session_id, source_session_id, branch_point_message_id,
                    branch_point_sequence, title, idempotency_key, request_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    child_session_id,
                    source_session_id,
                    branch_point_message_id,
                    branch_point_sequence,
                    title,
                    idempotency_key,
                    request_hash,
                ),
            )
            conn.commit()
    except BaseException:
        db.delete_session(child_session_id)
        raise
    return {
        "id": child_session_id,
        "session_id": child_session_id,
        "parent_session_id": source_session_id,
        "lineage_root_id": lineage_root_id,
        "branch_point_message_id": branch_point_message_id,
        "branch_point_sequence": branch_point_sequence,
        "message_count": branch_point_sequence,
        "idempotent": False,
    }
_WEBAPI_BUNDLED_SKILL_INVOCATION_PROMPT = (
    _PROMPTS_ROOT / "WEBAPI_BUNDLED_SKILL_INVOCATION.md"
)


def _compat_attr(name: str):
    compat_module = sys.modules.get("agents.webapi_gateway")
    if compat_module is not None and name in vars(compat_module):
        return getattr(compat_module, name)
    return globals()[name]


def _normalize_session_label(label: str | None) -> str | None:
    if not isinstance(label, str):
        return None
    normalized = re.sub(r"\s+", " ", label).strip()
    if not normalized:
        return None
    if len(normalized) <= _SESSION_TITLE_MAX_LENGTH:
        return normalized
    return normalized[: _SESSION_TITLE_MAX_LENGTH - 3].rstrip() + "..."


def _set_unique_session_title(db, session_id: str, label: str | None) -> str | None:
    """Keep native collision numbering inside the session title length contract."""
    candidate = db.sanitize_title(label)
    while True:
        try:
            db.set_session_title(session_id, candidate or "")
            return candidate
        except ValueError as exc:
            if "already in use by session" not in str(exc):
                raise
            candidate = db.get_next_title_in_lineage(candidate or "")
            match = re.fullmatch(r"(.*)( #\d+)", candidate)
            if match:
                stem, suffix = match.groups()
                candidate = stem[: _SESSION_TITLE_MAX_LENGTH - len(suffix)].rstrip() + suffix
            # Truncation may collide with a previously shortened title. Resolve
            # that lineage too, including suffix growth from #9 to #10.


_ALLOWED_V4_ACTIVE_FUNCTIONS = frozenset(
    {
        ("contextgraph-studio", "source_registration", "sources"),
        ("contextgraph-studio", "schema_discovery", "schema"),
        ("contextgraph-studio", "candidate_extraction", "extract"),
        ("contextgraph-studio", "human_grounding", "ground"),
        ("contextgraph-studio", "graph_exploration", "graph"),
        ("contextgraph-studio", "tender_inspection", "inspect"),
        ("contextgraph-studio", "release_comparison", "compare"),
        ("contextgraph-studio", "evaluation", "evaluate"),
        ("semantica-showcase2", "knowledge-graph_exploration", "knowledge-graph"),
        ("semantica-showcase2", "ontology_exploration", "ontology"),
        ("semantica-showcase2", "embedding_exploration", "embedding"),
        ("semantica-showcase2", "semantic-network_exploration", "semantic-network"),
        ("semantica-showcase2", "temporal_exploration", "temporal"),
        ("semantica-showcase2", "analytics_exploration", "analytics"),
        ("semantica-showcase2", "lineage_exploration", "lineage"),
    }
)


def _allowlisted_v4_active_function(
    value: ActiveFunctionV4 | None,
) -> dict[str, str] | None:
    if value is None:
        return None
    identity = (value.surface, value.function, value.tab)
    if identity not in _ALLOWED_V4_ACTIVE_FUNCTIONS:
        return None
    return value.model_dump(mode="json")


def _resolve_v4_user_intent(
    value: UserIntentV4 | None,
    trusted: dict[str, Any],
) -> dict[str, Any] | None:
    if value is None:
        return None
    resolved = {
        "kind": value.kind,
        "source": value.source,
        "explicitness": value.explicitness,
        "targetType": None,
        "targetIds": [],
    }
    governed_targets = {
        "node": tuple(trusted.get("selectedNodeIds") or ()),
        "edge": tuple(trusted.get("selectedEdgeIds") or ()),
    }
    allowed_ids = governed_targets.get(value.target_type or "", ())
    requested_ids = tuple(value.target_ids)
    if requested_ids and all(item in allowed_ids for item in requested_ids):
        resolved["targetType"] = value.target_type
        resolved["targetIds"] = list(requested_ids)
    return resolved


def _resolve_v4_workbench_selection(
    ctx: RequestContext,
    raw: dict[str, Any],
) -> dict[str, Any]:
    try:
        parsed = KnowledgeWorkbenchContextV4.model_validate(raw)
    except ValidationError as exc:
        raise HTTPException(
            status_code=400, detail="invalid KnowledgeWorkbenchContext.v4 schema"
        ) from exc
    organization_id = str(ctx.organization_id or "").strip()
    workspace_id = str(ctx.workspace_id or "").strip()
    if not organization_id or not workspace_id:
        raise HTTPException(status_code=401, detail="authenticated tenant context required")
    unsupported = (
        parsed.selected_exemplar_evaluation_ref,
        parsed.selected_canonical_pattern_ref,
        parsed.selected_observed_hypothesis_ref,
        parsed.selected_finding_derivation_ref,
    )
    if any(unsupported):
        raise HTTPException(
            status_code=409,
            detail="stale or invalid workbench context: governed resolver unavailable",
        )
    graph_pins = (parsed.graph_ref, parsed.graph_version, parsed.graph_hash)
    if any(graph_pins) and not all(graph_pins):
        raise HTTPException(
            status_code=400, detail="graphRef, graphVersion, and graphHash are required"
        )
    if (
        parsed.selected_node_ids or parsed.selected_edge_ids or parsed.source_anchors
    ) and not all(graph_pins):
        raise HTTPException(
            status_code=400, detail="graph pins are required for graph selections"
        )
    if (
        parsed.selected_rule_ids
        or parsed.selected_candidate_id is not None
        or parsed.selected_evidence_refs
    ):
        raise HTTPException(
            status_code=409,
            detail="stale or invalid workbench context: governed selection resolver unavailable",
        )
    if (
        parsed.selected_source_semantic_witness_ref is not None
        and parsed.source_semantic_witness_set_ref is None
    ):
        raise HTTPException(
            status_code=409,
            detail="stale or invalid workbench context: witness set is required",
        )
    trusted = {
        "schemaVersion": "knowledge_workbench_context.v4",
        "activeFunction": _allowlisted_v4_active_function(parsed.active_function),
        "userIntent": None,
        "graphRef": None,
        "graphVersion": None,
        "graphHash": None,
        "authorityState": None,
        "runMode": None,
        "candidateGraphId": None,
        "acceptedReleaseId": None,
        "acceptedReleaseVersion": None,
        "selectedNodeIds": [],
        "selectedEdgeIds": [],
        "selectedRuleIds": [],
        "selectedCandidateId": None,
        "selectedEvidenceRefs": [],
        "activeSourceIdentityRef": None,
        "sourceAnchors": [],
        "governanceState": "candidate",
        "hasAcceptedRelease": False,
        "extractionRunId": None,
        "providerRef": None,
        "providerCommit": None,
        "targetEvidenceRef": None,
        "activeRuleVersionId": None,
        "graphRuleId": None,
        "originEvidenceRef": None,
        "schemaCandidateRef": None,
        "schemaCandidateHash": None,
        "schemaDecisionRef": None,
        "schemaDecisionHash": None,
        "selectedSchemaAmbiguityIds": [],
        "gateOperatingMode": None,
        "gateFallbackReason": None,
        "canonicalSourceIrRef": None,
        "canonicalSourceIrHash": None,
        "graphIntentBriefRef": None,
        "graphIntentBriefHash": None,
        "graphIntentReviewState": None,
        "graphIntentSelectedQuestionIds": [],
        "graphIntentUnresolvedMaterialQuestionIds": [],
        "sourceSemanticWitnessSetRef": None,
        "sourceSemanticWitnessSetHash": None,
        "selectedSourceSemanticWitnessRef": None,
        "selectedSourceSemanticWitnessHash": None,
        "selectedExemplarEvaluationRef": None,
        "selectedExemplarEvaluationHash": None,
        "selectedCanonicalPatternRef": None,
        "selectedCanonicalPatternHash": None,
        "selectedObservedHypothesisRef": None,
        "selectedObservedHypothesisHash": None,
        "selectedFindingDerivationRef": None,
        "selectedFindingDerivationHash": None,
    }
    trusted["userIntent"] = _resolve_v4_user_intent(parsed.user_intent, trusted)
    if parsed.source_semantic_witness_set_ref is None:
        return KnowledgeWorkbenchContextV4.model_validate(trusted).model_dump(
            mode="json", by_alias=True
        )

    db_path = Path(
        os.environ.get(
            "SEMANTIER_EOS_DB_PATH",
            str(sqlite_db_path("eos.db", ".semantier/eos.db")),
        )
    )
    from storage import hosted_postgres as hosted
    if not hosted.enabled() and not db_path.is_file():
        raise HTTPException(status_code=409, detail="stale or invalid workbench context")
    store = HumanGroundingStore(db_path, graph_backend=None)
    try:
        row = store._conn.execute(
            hosted.sql_query(
                """SELECT artifact_ref FROM source_semantic_witness_manifests
                WHERE organization_id=? AND workspace_id=? AND manifest_ref=?
                  AND content_hash=?""",
                """SELECT artifact_ref FROM source_semantic_witness_manifests
                WHERE organization_id=%s AND workspace_id=%s AND manifest_ref=%s
                  AND content_hash=%s""",
            ),
            (
                organization_id,
                workspace_id,
                parsed.source_semantic_witness_set_ref,
                parsed.source_semantic_witness_set_hash,
            ),
        ).fetchone()
        if row is None:
            raise ValueError("witness manifest pin is missing")
        manifest = store.replay_source_semantic_witness_manifest(
            organization_id=organization_id,
            workspace_id=workspace_id,
            manifest_ref=parsed.source_semantic_witness_set_ref,
            content_hash=parsed.source_semantic_witness_set_hash,
            artifact_ref=row["artifact_ref"],
        )
        if parsed.selected_source_semantic_witness_ref is not None:
            selected = store.replay_source_semantic_witness(
                organization_id=organization_id,
                workspace_id=workspace_id,
                witness_ref=parsed.selected_source_semantic_witness_ref,
                witness_hash=parsed.selected_source_semantic_witness_hash,
            )
            if (
                selected.witness_id,
                selected.witness_hash,
            ) not in {
                (entry.witness_ref, entry.witness_hash)
                for entry in manifest.witnesses
            }:
                raise ValueError("selected witness is not in the pinned witness set")
    except (KeyError, ValueError) as exc:
        raise HTTPException(
            status_code=409, detail="stale or invalid workbench context"
        ) from exc
    finally:
        store._conn.close()

    trusted["sourceSemanticWitnessSetRef"] = manifest.manifest_ref
    trusted["sourceSemanticWitnessSetHash"] = manifest.content_hash
    if parsed.selected_source_semantic_witness_ref is not None:
        trusted["selectedSourceSemanticWitnessRef"] = selected.witness_id
        trusted["selectedSourceSemanticWitnessHash"] = selected.witness_hash
    trusted["activeSourceIdentityRef"] = manifest.source_binding.source_identity_ref
    trusted["canonicalSourceIrRef"] = manifest.source_binding.canonical_source_ir_ref
    trusted["canonicalSourceIrHash"] = manifest.source_binding.canonical_source_ir_hash
    trusted["userIntent"] = _resolve_v4_user_intent(parsed.user_intent, trusted)
    return KnowledgeWorkbenchContextV4.model_validate(trusted).model_dump(
        mode="json", by_alias=True
    )


def _resolve_accepted_release_workbench_context(
    ctx: RequestContext,
    selection: KnowledgeWorkbenchContextV4,
    trusted: dict[str, Any],
) -> str:
    """Resolve the OW2 selection against the tenant's materialized release."""
    from agents.webapi.knowledge_builder_routes import _eos_path

    release_ref = selection.accepted_release_id
    if (
        not release_ref
        or release_ref != selection.graph_ref
        or release_ref != selection.graph_version
        or release_ref != selection.accepted_release_version
        or len(selection.selected_node_ids) != 1
        or selection.selected_edge_ids
    ):
        raise HTTPException(status_code=409, detail="invalid accepted release selection")

    store = HumanGroundingStore(_eos_path(), graph_backend=None)
    try:
        record = store.read_materialized_release_record(
            release_ref,
            organization_id=str(ctx.organization_id),
            workspace_id=str(ctx.workspace_id),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail="stale or invalid graph release") from exc
    finally:
        store._conn.close()

    if (
        record["retirement_state"] != "active"
        or record["lifecycle_status"] != "materialized"
        or record["lineage_contract"] != "exact_v4_v3"
        or record["content_hash"] != selection.graph_hash
    ):
        raise HTTPException(status_code=409, detail="stale or invalid graph release")
    node_id = selection.selected_node_ids[0]
    node = next((node for node in record["release"]["nodes"] if node["node_id"] == node_id), None)
    if node is None:
        raise HTTPException(status_code=409, detail="node not found in graph release")

    trusted.update({
        "graphRef": release_ref,
        "graphVersion": release_ref,
        "graphHash": record["content_hash"],
        "authorityState": "authoritative",
        "acceptedReleaseId": release_ref,
        "acceptedReleaseVersion": release_ref,
        "selectedNodeIds": [node_id],
        "sourceAnchors": [
            browser_source_anchor(anchor)
            for anchor in node.get("source_anchors", [])
        ],
        "governanceState": "approved",
        "hasAcceptedRelease": True,
    })
    trusted["userIntent"] = _resolve_v4_user_intent(selection.user_intent, trusted)
    return KnowledgeWorkbenchContextV4.model_validate(trusted).model_dump_json(by_alias=True)


def _resolve_workbench_context_hint(ctx: RequestContext, raw: Any) -> str | None:
    """Re-resolve browser graph context before bounded specialist use."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="knowledge_workbench_context must be an object")
    active = raw.get("activeFunction")
    if isinstance(active, dict) and active.get("surface") == "semantic-projection-showcase":
        from contracts.semantic_projection_context import resolve_semantic_projection_context
        if not ctx.organization_id or not ctx.workspace_id:
            raise HTTPException(status_code=400, detail="governed workspace required")
        if raw.get("schemaVersion") != "knowledge_workbench_context.v2" or any(raw.get(k) for k in ("graphRef", "graphVersion", "graphHash", "candidateGraphId", "acceptedReleaseId", "workflowSimulation")):
            raise HTTPException(status_code=400, detail="recorded specimen cannot carry graph authority")
        try:
            selection = resolve_semantic_projection_context(raw.get("semanticProjection"))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return json.dumps({"schemaVersion": "knowledge_workbench_context.v2", "activeFunction": {"surface": "semantic-projection-showcase", "function": "recorded_semantic_projection", "tab": "specimen"}, "graphRef": None, "authorityState": "candidate", "semanticProjection": selection}, ensure_ascii=False, sort_keys=True)
    v4_context = None
    if raw.get("schemaVersion") == "knowledge_workbench_context.v4":
        v4_context = _resolve_v4_workbench_selection(ctx, raw)
    organization_id = str(ctx.organization_id or "").strip()
    workspace_id = str(ctx.workspace_id or "").strip()
    artifact_id = str(raw.get("graphRef") or raw.get("graph_ref") or "").strip()
    graph_version = str(raw.get("graphVersion") or raw.get("graph_version") or "").strip()
    graph_hash = str(raw.get("graphHash") or raw.get("graph_hash") or "").strip()
    if v4_context is not None and not any((artifact_id, graph_version, graph_hash)):
        # Navigation and pinned source witnesses do not require a graph. The
        # v4 owner has already rebuilt them without browser-supplied authority.
        return json.dumps(v4_context, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    active_function = raw.get("activeFunction")
    surface = (
        str(active_function.get("surface") or "").strip()
        if isinstance(active_function, dict)
        else ""
    )
    candidate_ref = str(raw.get("candidateGraphId") or "").strip()
    is_ontology_candidate = (
        raw.get("schemaVersion") == "knowledge_workbench_context.v2"
        and surface in {"ontology-workbench", "ontology-workbench2"}
        and bool(candidate_ref or graph_hash)
    )
    if is_ontology_candidate:
        if (
            not organization_id
            or not workspace_id
            or not candidate_ref
            or not graph_hash
            or artifact_id
            or graph_version
        ):
            raise HTTPException(
                status_code=400,
                detail="candidateGraphId and graphHash are required without graphRef/graphVersion",
            )
        store = OntologyBuildStore(ontology_build_store_path(ctx.workspace_root))
        try:
            resolved_candidate = resolve_ontology_candidate_context(
                store,
                organization_id=organization_id,
                workspace_id=workspace_id,
                candidate_ref=candidate_ref,
                candidate_hash=graph_hash,
                browser_hint=raw,
            )
        except OntologyCandidateContextRejected as exc:
            raise HTTPException(
                status_code=409,
                detail="stale or invalid ontology candidate context",
            ) from exc
        finally:
            store.close()
        return json.dumps(
            resolved_candidate,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    if not organization_id or not artifact_id or not graph_version or not graph_hash:
        raise HTTPException(status_code=400, detail="graphRef, graphVersion, and graphHash are required")
    if v4_context is not None and raw.get("acceptedReleaseId"):
        return _resolve_accepted_release_workbench_context(
            ctx, KnowledgeWorkbenchContextV4.model_validate(raw), v4_context
        )
    repository = ContextGraphArtifactRepository(
        ctx.workspace_root,
        organization_id=organization_id,
        workspace_id=ctx.workspace_id,
    )
    try:
        canonical, pointers = resolve_untrusted_workbench_hint(
            repository,
            tenant_id=organization_id,
            domain="tender-sensitive",
            artifact_id=artifact_id,
            graph_version=graph_version,
            graph_hash=graph_hash,
            browser_hint=raw,
        )
    except WorkflowContextRejected as exc:
        raise HTTPException(status_code=409, detail="stale or invalid graph context") from exc
    resolved_context = dict(v4_context or {})
    resolved_context.update(
        {
            "graphRef": canonical.graph_ref,
            "graphVersion": canonical.graph_version,
            "graphHash": canonical.graph_hash,
            "authorityState": canonical.authority_state,
            "runMode": canonical.run_mode,
            "selectedNodeIds": pointers["selected_node_ids"],
            "selectedEdgeIds": pointers["selected_edge_ids"],
            "sourceAnchors": pointers["source_anchors"],
        }
    )
    if v4_context is not None:
        parsed_v4 = KnowledgeWorkbenchContextV4.model_validate(raw)
        resolved_context["userIntent"] = _resolve_v4_user_intent(
            parsed_v4.user_intent, resolved_context
        )
        resolved_context = KnowledgeWorkbenchContextV4.model_validate(
            resolved_context
        ).model_dump(mode="json", by_alias=True)
    return json.dumps(
        resolved_context,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


async def _resolve_tender_journey_context_hint(ctx: RequestContext, session_id: str, raw: Any) -> str | None:
    """Resolve navigation-only references through the existing authenticated owners."""
    if raw is None:
        return None
    from contracts.tender_journey import TenderJourneyChatSelectionV1
    from agents.tender_journey_tool_api import TenderJourneyToolAPI
    from services.runtime_errors import RuntimeContextError
    try:
        selection = TenderJourneyChatSelectionV1.model_validate(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="INVALID_TENDER_JOURNEY_SELECTION") from exc
    try:
        api = TenderJourneyToolAPI(context=ctx, session_ref=session_id)
        episode = None
        if selection.transition_id is not None:
            saved = await api.invoke(operation="action", payload={
                "action": "read_episode", "journey_id": selection.journey_id,
                "arguments": {"transition_id": selection.transition_id},
            })
            episode = saved["episode"]
        current = await api.invoke(operation="resolve", payload={"journey_id": selection.journey_id})
        return json.dumps({
            "schema_version": "tender_journey_chat_context.v1",
            "current_journey": current["journey"],
            "selected_episode": episode,
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="JOURNEY_EPISODE_NOT_FOUND") from exc
    except (RuntimeContextError, PermissionError) as exc:
        raise HTTPException(status_code=403, detail="FORBIDDEN") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _append_workbench_context(system_message: str | None, context_json: str | None) -> str | None:
    if not context_json:
        return system_message
    bounded = f"{system_message}\n" if system_message else ""
    try:
        parsed = json.loads(context_json)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and parsed.get("semanticProjection"):
        from contracts.semantic_projection_context import SEMANTIC_PROJECTION_POLICY
        bounded += SEMANTIC_PROJECTION_POLICY + "\n"
    return bounded + context_json


async def _maybe_run_tender_runtime_expert(
    *,
    ctx: RequestContext,
    parent_session_id: str,
    message: str,
    model: str | None,
    context_json: str | None,
    enabled: bool,
) -> Any | None:
    """Use the isolated Runtime Expert only for an explicit graph-workbench turn.

    Main Hermes owns routing only.  The specialist request is reconstructed from
    the server-resolved graph pin; browser-provided profile/stage/certification
    claims never enter the request.
    """
    if not enabled or not context_json:
        return None
    context = json.loads(context_json)
    if not context.get("graphRef"):
        return None
    repository = ContextGraphArtifactRepository(
        ctx.workspace_root,
        organization_id=str(ctx.organization_id or ""),
        workspace_id=ctx.workspace_id,
    )
    metadata = repository.get(str(context["graphRef"]))
    request = TenderExpertRequest(
        organization_id=str(ctx.organization_id or ""),
        workspace_id=ctx.workspace_id,
        parent_session_id=parent_session_id,
        graph_ref=metadata.artifact_id,
        graph_version=metadata.graph_version,
        graph_hash=metadata.content_hash,
        semantica_commit=metadata.semantica_commit,
        message=message,
        run_mode=str(context.get("runMode") or "evaluation_baseline"),
        selected_node_ids=tuple(str(value) for value in context.get("selectedNodeIds", ())),
        selected_edge_ids=tuple(str(value) for value in context.get("selectedEdgeIds", ())),
        source_anchors=tuple(
            value for value in context.get("sourceAnchors", ()) if isinstance(value, dict)
        ),
        mapper_version=MAPPER_VERSION,
        request_id=f"runtime-expert:{uuid.uuid4().hex}",
    )
    result = await _post_tender_runtime_expert_completion(
        request=request,
        hermes_home=ctx.hermes_home,
        model=model,
    )
    return {
        "ok": result.status == "completed",
        "status": result.status,
        "request_id": result.request_id,
        "specialist_session_id": result.specialist_session_id,
        "message": result.message,
        "evidence": list(result.evidence),
        "graph_refs": list(result.graph_refs),
        "interaction": result.interaction,
        "error_code": result.error_code,
    }


def _prepare_governed_analytics_context(
    ctx: RequestContext,
    *,
    user_message: str = "",
) -> dict[str, Any] | None:
    if user_message and not is_analytics_query_message(user_message):
        return None

    try:
        from agents import gateway_identity

        org_context = gateway_identity.get_user_organization_context(ctx.user_id)
    except Exception as exc:
        _LOGGER.warning("governed analytics preflight skipped: %s", exc)
        return None
    if not isinstance(org_context, dict):
        return None

    organization_id = str(
        org_context.get("organization_id") or ctx.organization_id or ""
    ).strip()
    dataset_type = str(
        org_context.get("dataset_type") or ctx.dataset_type or ""
    ).strip().upper()
    active_dataset_version_id = str(
        org_context.get("active_dataset_version_id") or ""
    ).strip()
    dataset_key = str(org_context.get("dataset_key") or "").strip()
    if not organization_id or not dataset_type:
        return None

    activation_context = None
    try:
        from agents.governed_context import resolve_governed_activation_context

        activation_context = resolve_governed_activation_context(
            user_id=ctx.user_id,
            workspace_id=ctx.workspace_id,
        )
    except Exception as exc:
        _LOGGER.warning("governed activation context resolution failed: %s", exc)

    def _with_activation_context(payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(activation_context, dict):
            return payload
        updated = dict(payload)
        updated["activation_set_snapshot_id"] = activation_context.get(
            "activation_set_snapshot_id"
        )
        updated["activation_resolver_policy_version"] = activation_context.get(
            "activation_resolver_policy_version"
        )
        updated["resolved_activation_set_hash"] = activation_context.get(
            "resolved_activation_set_hash"
        )
        return updated

    if dataset_type == "REAL":
        try:
            from eos.real_company_setup_orchestration import run_real_company_setup

            return _with_activation_context(run_real_company_setup(
                organization_id=organization_id,
                dataset_type=dataset_type,
                active_dataset_version_id=active_dataset_version_id or None,
                requested_by=ctx.user_id,
                idempotency_key=f"web-session-preflight:{ctx.workspace_id}:{organization_id}",
                member_role=ctx.member_role,
                can_change_settings=ctx.can_change_settings,
            ))
        except Exception as exc:
            _LOGGER.warning("real-company setup preflight failed: %s", exc)
            return None

    if dataset_type != "DEMO" or not dataset_key:
        return None

    try:
        from eos.real_company_lakehouse_refresh import refresh_lakehouse
        from plugins.governed_analytics import _check_analytics_requirements

        ok, message = _check_analytics_requirements()
        if ok:
            return _with_activation_context({"ok": True, "setup_status": "DEMO_ACTIVE", "refreshed": False})
        if not str(message).startswith("LAKEHOUSE_"):
            return _with_activation_context({"ok": False, "setup_status": "DEMO_ACTIVE", "error": message})
        return _with_activation_context(refresh_lakehouse(
            organization_id=organization_id,
            dataset_version_id=dataset_key,
            requested_by=ctx.user_id,
            idempotency_key=f"web-session-preflight:{ctx.workspace_id}:{organization_id}:{dataset_key}",
            replace=True,
        ))
    except Exception as exc:
        _LOGGER.warning("demo lakehouse preflight failed: %s", exc)
        return None



@router.get("/sessions")
async def list_sessions(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
):
    def read_in_worker():
        ctx = _require_authenticated_context(request)
        payload = {"sessions": _list_workspace_sessions_primary(ctx, limit=limit)}
        return JSONResponse(_normalize_sessions(payload, ctx))
    return await run_in_threadpool(read_in_worker)



@router.post("/sessions")
async def create_session(request: Request) -> Any:
    ctx = _require_authenticated_context(request)
    _enforce_rate_limit("session_create_user", request=request, ctx=ctx)
    _enforce_rate_limit(
        "session_create_tenant",
        request=request,
        ctx=ctx,
        subject=str(ctx.organization_id or ctx.workspace_id),
    )
    try:
        body = await request.json()
    except Exception:
        body = {}
    label = body.get("label") if isinstance(body, dict) else None
    normalized_label = _normalize_session_label(label)
    friendly_id = body.get("friendlyId") if isinstance(body, dict) else None
    explicit_id = body.get("id") if isinstance(body, dict) else None
    _prepare_governed_analytics_context(ctx)
    requested_id = (friendly_id if isinstance(friendly_id, str) and friendly_id.strip()
                    else explicit_id if isinstance(explicit_id, str) else None)
    from hermes_state_backend import postgres_enabled

    if postgres_enabled() and os.environ.get("SEMANTIER_SESSIONDB_DEV_EXCLUSIVE_CREATE") == "1":
        session = await run_in_threadpool(_create_scoped_development_session, ctx,
                                          label=normalized_label, session_id=requested_id)
    else:
        session = _create_session_record(ctx, label=normalized_label, session_id=requested_id)
    return {
        "ok": True,
        "sessionKey": _external_session_id(session["id"], ctx),
        "friendlyId": _external_session_id(session["id"], ctx),
        "entry": _to_semantier_session_summary(session, ctx),
        "modelApplied": False,
    }


@router.post("/sessions/{session_key:path}/branches")
async def branch_session(session_key: str, request: Request) -> Any:
    """Create an isolated session through an inclusive assistant boundary."""
    ctx = _require_authenticated_context(request)
    _enforce_rate_limit("session_create_user", request=request, ctx=ctx)
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    idempotency_key = str(
        request.headers.get("Idempotency-Key") or body.get("idempotencyKey") or ""
    ).strip()
    if not idempotency_key:
        raise HTTPException(status_code=400, detail="IDEMPOTENCY_KEY_REQUIRED")
    branch_point = body.get("branchPoint")
    if not isinstance(branch_point, dict):
        raise HTTPException(status_code=400, detail="BRANCH_POINT_REQUIRED")
    message_id = str(branch_point.get("messageId") or "").strip()
    sequence = branch_point.get("sequence")
    if not message_id or type(sequence) is not int or sequence < 1:
        raise HTTPException(status_code=409, detail="BRANCH_POINT_NOT_PERSISTED")

    requested_session_key = unquote(str(session_key or "")).strip()
    if ":" in requested_session_key:
        requested_workspace_id = requested_session_key.split(":", 1)[0].strip()
        if requested_workspace_id and requested_workspace_id != str(ctx.workspace_id).strip():
            raise HTTPException(status_code=404, detail="SOURCE_SESSION_NOT_FOUND")
    from hermes_state_backend import postgres_enabled

    scoped_branch = postgres_enabled() and os.environ.get("SEMANTIER_SESSIONDB_DEV_EXCLUSIVE_CREATE") == "1"
    if scoped_branch:
        source_id = _scoped_pg_session_id(ctx, requested_session_key)
        db = _workspace_session_list_db(ctx)
        try:
            source = None if db.development_session_creation_pending(source_id) else db.get_session(source_id)
        except Exception:
            raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None
        finally:
            db.close()
        if source is None:
            raise HTTPException(status_code=404, detail="SOURCE_SESSION_NOT_FOUND")
    else:
        source_id = _resolve_workspace_runtime_session_id(ctx, requested_session_key)
    if not source_id or not _session_belongs_to_workspace(source_id, ctx):
        raise HTTPException(status_code=404, detail="SOURCE_SESSION_NOT_FOUND")

    # A branch is only exposed when the P0 checkpoint is already verified. It
    # is safer to fail closed than to silently branch from transcript text.
    organization_id = str(ctx.organization_id or "").strip()
    if not organization_id:
        raise HTTPException(status_code=422, detail="BRANCH_CONTEXT_INCOMPLETE")
    try:
        from semantier.effective_context import EffectiveContextCheckpointService, EffectiveContextStore

        ecc_store = EffectiveContextStore()
        ecc_service = EffectiveContextCheckpointService(ecc_store)
        checkpoint = ecc_store.get_checkpoint_by_boundary(
            organization_id, ctx.workspace_id,
            _external_session_id(source_id, ctx) if scoped_branch else session_key.strip(), message_id
        ) or ecc_store.get_checkpoint_by_boundary(
            organization_id, ctx.workspace_id, source_id, message_id
        )
        if checkpoint is None or checkpoint.verification_status != "verified":
            raise HTTPException(status_code=422, detail="BRANCH_CONTEXT_INCOMPLETE")
        if not ecc_service.verify_checkpoint(
            organization_id, ctx.workspace_id, checkpoint.checkpoint_id
        ):
            raise HTTPException(status_code=422, detail="BRANCH_CONTEXT_INCOMPLETE")
    except HTTPException:
        raise
    except Exception as exc:
        _LOGGER.warning("branch checkpoint verification failed: %s", exc)
        raise HTTPException(status_code=422, detail="BRANCH_CONTEXT_INCOMPLETE") from exc

    if not scoped_branch:
        source = _get_workspace_session_detail_primary(ctx, source_id)
    source_title = str((source or {}).get("title") or "").strip()
    requested_title = str(body.get("title") or "").strip()
    title = _normalize_session_label(requested_title or f"⎇ {source_title or 'New Session'}")
    if title and not title.startswith("⎇ "):
        title = _normalize_session_label(f"⎇ {title}")
    request_hash = hashlib.sha256(
        json.dumps(
            {
                "workspace_id": str(ctx.workspace_id),
                "source_session_id": source_id,
                "checkpoint_id": checkpoint.checkpoint_id,
                "checkpoint_hash": checkpoint.checkpoint_hash,
                "branch_point": {
                    "message_id": message_id,
                    "sequence": sequence,
                },
                "title": title,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    child_id = f"{ctx.workspace_id}:branch_{hashlib.sha256(idempotency_key.encode('utf-8')).hexdigest()[:24]}"

    if scoped_branch:
        child, child_checkpoint, trajectory_link = await run_in_threadpool(
            _complete_scoped_development_branch, ctx, source_id, child_id, checkpoint,
            title=title or "⎇ New Session", branch_point_message_id=message_id,
            branch_point_sequence=sequence, idempotency_key=idempotency_key, request_hash=request_hash,
        )
        idempotent_replay = child["idempotent"]
    else:
        db = _workspace_session_db(ctx)
        try:
            idempotent_replay = db.get_session(child_id) is not None
            child = _branch_session_at_message(
                db,
                source_id,
                child_id,
                title=title or "⎇ New Session",
                branch_point_message_id=message_id,
                branch_point_sequence=sequence,
                idempotency_key=idempotency_key,
                request_hash=request_hash,
                authenticated_context=ctx,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            code = str(exc).strip("'")
            raise HTTPException(
                status_code=404 if code in {"SOURCE_SESSION_NOT_FOUND", "BRANCH_POINT_NOT_FOUND"} else 409,
                detail=code,
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        finally:
            db.close()

        try:
            child_checkpoint = ecc_service.branch_checkpoint(
                organization_id=organization_id,
                workspace_id=ctx.workspace_id,
                source_checkpoint_id=checkpoint.checkpoint_id,
                child_session_id=_external_session_id(child_id, ctx),
                boundary_message_id=message_id,
                actor_ref=str(ctx.user_id or "workspace-branch"),
                authority_context_ref=str(
                    ecc_store.get_payload(
                        organization_id, ctx.workspace_id, checkpoint.authority_pins_ref
                    ).get("historical_admission_proof_ref")
                    or ""
                ),
            )
        except Exception as exc:
            cleanup_db = _workspace_session_db(ctx)
            try:
                cleanup_db.delete_session(child_id, sessions_dir=ctx.hermes_home / "sessions")
            finally:
                cleanup_db.close()
            _LOGGER.exception("branch checkpoint creation failed for %s", child_id)
            raise HTTPException(status_code=422, detail="BRANCH_CONTEXT_INCOMPLETE") from exc

        try:
            transport = derive_workspace_session_transport_metadata(
                platform="webchat",
                session_id=child_id,
                session_key=_external_session_id(child_id, ctx),
                platform_session_key=_external_session_id(child_id, ctx),
                origin_user_id=ctx.user_id,
            )
            create_workspace_session_log(
                ctx.hermes_home,
                session_id=child_id,
                title=title,
                source="api_server",
                platform="webchat",
                session_key=transport.platform_session_key,
                chat_id=transport.chat_id,
                thread_id=transport.thread_id,
                origin_user_id=transport.origin_user_id,
                workspace_id=ctx.workspace_id,
                workspace_owner_id=ctx.workspace_id,
            )
            replace_workspace_session_log_messages(ctx.hermes_home, child_id, [])
            trajectory_link = link_workspace_session_trajectory(
                ctx.hermes_home,
                source_session_id=source_id,
                child_session_id=child_id,
                lineage_root_id=str(child.get("lineage_root_id") or source_id),
                branch_point_message_id=message_id,
                boundary_message_sequence=sequence,
            )
        except Exception as exc:
            _LOGGER.exception("branch child log creation failed for %s", child_id)
            cleanup_db = _workspace_session_db(ctx)
            try:
                cleanup_db.delete_session(child_id, sessions_dir=ctx.hermes_home / "sessions")
            finally:
                cleanup_db.close()
            delete_workspace_session_log(ctx.hermes_home, child_id)
            raise HTTPException(status_code=500, detail="BRANCH_LINK_FAILED") from exc

    child["id"] = child_id
    child["session_id"] = child_id
    child["title"] = title
    child["parent_session_id"] = source_id
    child["branch_point_message_id"] = message_id
    child["branch_point_sequence"] = sequence
    child["lineage_root_id"] = child.get("lineage_root_id") or source_id
    return {
        "ok": True,
        "session": {
            **_to_semantier_session_summary(child, ctx),
            "parentSessionId": _external_session_id(source_id, ctx),
            "lineageRootId": _external_session_id(str(child["lineage_root_id"]), ctx),
            "branchPointMessageId": message_id,
            "branchPointSequence": sequence,
            "isBranch": True,
        },
        "continuity": {
            "trajectoryLinkCount": int(
                trajectory_link.get("trajectoryLinkCount") or 0
            ),
            "parentTrajectoryRef": str(trajectory_link.get("parentTrajectoryRef") or ""),
            "branchView": {
                "checkpointId": child_checkpoint.checkpoint_id,
                "checkpointHash": child_checkpoint.checkpoint_hash,
                "sourceSessionId": _external_session_id(source_id, ctx),
                "branchPointMessageId": message_id,
                "branchPointSequence": sequence,
                "knowledgeStateRef": child_checkpoint.knowledge_state_ref,
                "activeContractRef": child_checkpoint.active_contract_ref,
                "authorityPinsRef": child_checkpoint.authority_pins_ref,
                "transcriptSnapshotRef": child_checkpoint.transcript_snapshot_ref,
                "trajectoryRange": {
                    "fromSequence": child_checkpoint.trajectory_from_sequence,
                    "toSequence": child_checkpoint.trajectory_to_sequence,
                },
                "parentCheckpointId": child_checkpoint.parent_checkpoint_id,
                "lineageRootCheckpointId": child_checkpoint.lineage_root_checkpoint_id,
            },
            "contextSnapshotHash": child_checkpoint.checkpoint_hash,
            "checkpointId": child_checkpoint.checkpoint_id,
            "idempotentReplay": idempotent_replay,
        },
    }


@router.patch("/sessions")
async def rename_session(request: Request) -> Any:
    ctx = _require_authenticated_context(request)
    body = await request.json()
    session_key = ""
    label: str | None = None
    if isinstance(body, dict):
        session_key = str(
            body.get("sessionKey") or body.get("friendlyId") or ""
        ).strip()
        raw_label = body.get("label")
        label = _normalize_session_label(raw_label)
    if not session_key:
        raise HTTPException(status_code=400, detail="sessionKey required")
    session = _update_session_record(ctx=ctx, session_key=session_key, label=label)
    return {
        "ok": True,
        "sessionKey": _external_session_id(session["id"], ctx),
        "entry": _to_semantier_session_summary(session, ctx),
    }


@router.delete("/sessions")
async def delete_session(
    request: Request,
    sessionKey: str | None = Query(default=None),
    friendlyId: str | None = Query(default=None),
) -> Any:
    ctx = _require_authenticated_context(request)
    resolved = (sessionKey or "").strip() or (friendlyId or "").strip()
    if not resolved:
        raise HTTPException(status_code=400, detail="sessionKey required")
    _delete_session_record(ctx, resolved)
    return {"ok": True, "sessionKey": resolved}


def _extract_session_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        items = payload.get("items")
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
        sessions = payload.get("sessions")
        if isinstance(sessions, list):
            return [item for item in sessions if isinstance(item, dict)]
    return []
























def _session_execution_boundary(
    ctx: RequestContext,
    *,
    session_id: str,
) -> ExecutionBoundary:
    session_root = workspace_session_dir(ctx.hermes_home, session_id)
    runs_root = (session_root / "runs").resolve()
    uploads_root = (session_root / "uploads").resolve()
    artifacts_root = (session_root / "artifacts").resolve()
    logs_root = (session_root / "logs").resolve()
    for path in (runs_root, uploads_root, artifacts_root, logs_root):
        path.mkdir(parents=True, exist_ok=True)
    workspace_root = ctx.hermes_home.resolve()
    return ExecutionBoundary(
        source="webapi_chat_stream",
        session_id=session_id,
        user_id=ctx.user_id,
        workspace_id=ctx.workspace_id,
        paths=BoundaryPaths(
            hermes_home=workspace_root,
            terminal_cwd=workspace_root,
            runs_root=runs_root,
            uploads_root=uploads_root,
            artifacts_root=artifacts_root,
            logs_root=logs_root,
        ),
        policy=BoundaryPolicy(
            provider_fallback_enabled=False,
            require_boundary=True,
            allowed_read_roots=(workspace_root, uploads_root, artifacts_root),
            allowed_write_roots=(runs_root, uploads_root, artifacts_root, logs_root),
        ),
        audit_metadata={
            "authority_source": "semantier_authenticated_context",
            "transport": "webapi_chat_stream",
        },
        subprocess_env={
            "SEMANTIER_WORKSPACE_RUNS_DIR": str(runs_root),
            "SEMANTIER_WORKSPACE_ARTIFACTS_DIR": str(artifacts_root),
            "WIKI_PATH": str((workspace_root / "wiki").resolve()),
        },
    )


def _skill_command_slug(value: str) -> str:
    normalized = value.strip().lower().replace("_", "-").replace(" ", "-")
    normalized = re.sub(r"[^a-z0-9-]", "", normalized)
    normalized = re.sub(r"-{2,}", "-", normalized).strip("-")
    return normalized


def _webapi_bundled_skill_invocation_prompt(
    *,
    skill_name: str,
    skill_content: str,
    user_instruction: str,
) -> str:
    template = _WEBAPI_BUNDLED_SKILL_INVOCATION_PROMPT.read_text(encoding="utf-8")
    return template.format(
        skill_name=skill_name,
        skill_content=skill_content,
        user_instruction=user_instruction,
    ).strip()


def _parse_web_skill_slash_message(message: str) -> tuple[str, str] | None:
    if not message.startswith("/"):
        return None
    match = re.match(r"^/([^\s/]+)(.*)$", message)
    if match is None:
        return None
    command = _skill_command_slug(match.group(1))
    remainder = match.group(2) or ""
    if remainder and not remainder[0].isspace():
        return None
    if not command:
        return None
    return command, remainder[1:] if remainder.startswith(" ") else remainder


def _expand_bundled_web_skill_slash_command(
    ctx: RequestContext,
    *,
    session_id: str,
    message: str,
    command: str,
) -> tuple[str, str | None] | None:
    try:
        from agents.hermes_bundled_skill_adapter import (
            list_bundled_skill_inventory,
            load_bundled_skill_content,
        )
        from agent.skill_utils import parse_frontmatter, skill_matches_platform
        from agents.runtime_inventory import _disabled_skill_names
    except Exception as exc:
        _LOGGER.warning("Bundled slash skill expansion unavailable: %s", exc)
        return None

    disabled = _disabled_skill_names(ctx.hermes_home)
    boundary = _session_execution_boundary(ctx, session_id=session_id)
    manifest = list_bundled_skill_inventory(boundary=boundary)
    entry = next(
        (
            item
            for item in manifest.entries
            if command
            in {
                _skill_command_slug(item.name),
                _skill_command_slug(Path(item.skill_id).name),
            }
        ),
        None,
    )
    if entry is None:
        return None
    if entry.name in disabled or entry.skill_id in disabled:
        raise _slash_command_http_error(
            "slash_command_disabled_skill",
            command,
            f"The **{entry.name}** skill is installed but disabled.",
        )

    raw_content = load_bundled_skill_content(
        entry.name,
        manifest_entry=entry,
        boundary=boundary,
    )
    frontmatter, body = parse_frontmatter(raw_content)
    if not skill_matches_platform(frontmatter):
        raise _slash_command_http_error(
            "slash_command_platform_incompatible_skill",
            command,
            f"The **{entry.name}** skill is not compatible with this platform.",
        )

    parsed = _parse_web_skill_slash_message(message)
    user_instruction = parsed[1] if parsed is not None else ""
    expanded_message = _webapi_bundled_skill_invocation_prompt(
        skill_name=entry.name,
        skill_content=body.strip(),
        user_instruction=user_instruction,
    )
    _persist_session_skill_marker(
        ctx,
        session_id=session_id,
        skill_name=entry.name,
        slash_command=f"/{command}",
        source="bundled",
    )
    return expanded_message, entry.name


def _webapi_builtin_slash_commands() -> set[str]:
    try:
        from hermes_cli.commands import COMMANDS

        return {str(command).strip().lstrip("/") for command in COMMANDS}
    except Exception:
        return {
            "clear",
            "help",
            "model",
            "new",
            "save",
            "skills",
            "skin",
        }


def _webapi_plugin_command_resolver(command: str) -> Any:
    try:
        from hermes_cli.plugins import get_plugin_command_handler

        return get_plugin_command_handler(command)
    except Exception:
        return None


def _slash_command_http_error(kind: str, command: str, message: str | None = None) -> HTTPException:
    status = 400 if kind != "slash_command_expansion_failed" else 500
    detail = {
        "code": kind,
        "command": f"/{command.lstrip('/')}",
        "message": message or kind,
    }
    return HTTPException(status_code=status, detail=detail)


@contextmanager
def _webapi_skill_command_runtime_bound(
    ctx: RequestContext,
    *,
    session_id: str,
):
    resolved_home = Path(ctx.hermes_home).expanduser().resolve()
    try:
        from runtime_paths import bind_workspace_session_env

        binder = bind_workspace_session_env(resolved_home, session_id)
    except Exception:
        binder = None
    if binder is not None:
        try:
            binder.__enter__()
        except Exception:
            binder = None
        else:
            try:
                yield
            except BaseException:
                exc_info = sys.exc_info()
                suppress = binder.__exit__(*exc_info)
                if not suppress:
                    raise
            else:
                binder.__exit__(None, None, None)
            return

    previous = {
        "HERMES_HOME": os.environ.get("HERMES_HOME"),
        "SEMANTIER_WORKSPACE_ID": os.environ.get("SEMANTIER_WORKSPACE_ID"),
        "SEMANTIER_WRITE_SAFE_ROOT": os.environ.get("SEMANTIER_WRITE_SAFE_ROOT"),
        "SEMANTIER_TERMINAL_CWD": os.environ.get("SEMANTIER_TERMINAL_CWD"),
    }
    context_token = None
    reset_active_hermes_home = None
    try:
        from hermes_constants import (
            reset_active_hermes_home as _reset_active_hermes_home,
            set_active_hermes_home,
        )

        context_token = set_active_hermes_home(resolved_home)
        reset_active_hermes_home = _reset_active_hermes_home
    except Exception:
        context_token = None
        reset_active_hermes_home = None

    os.environ["HERMES_HOME"] = str(resolved_home)
    os.environ["SEMANTIER_WORKSPACE_ID"] = str(ctx.workspace_id)
    os.environ["SEMANTIER_WRITE_SAFE_ROOT"] = str(resolved_home)
    os.environ["SEMANTIER_TERMINAL_CWD"] = str(resolved_home)
    try:
        yield
    finally:
        if context_token is not None and reset_active_hermes_home is not None:
            try:
                reset_active_hermes_home(context_token)
            except Exception:
                pass
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _reset_webapi_skill_command_caches() -> None:
    try:
        import agent.skill_commands as skill_commands

        skill_commands._skill_commands = {}
        skill_commands._skill_commands_platform = None
    except Exception:
        pass
    try:
        from agent.skill_utils import _external_dirs_cache_clear

        _external_dirs_cache_clear()
    except Exception:
        pass


def _persist_session_skill_marker(
    ctx: RequestContext,
    *,
    session_id: str,
    skill_name: str,
    slash_command: str,
    source: str,
) -> None:
    run_id = f"skill-{_skill_command_slug(skill_name) or 'skill'}"
    run_path = workspace_session_dir(ctx.hermes_home, session_id) / "runs" / f"{run_id}.json"
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    payload = {
        "id": run_id,
        "runId": run_id,
        "sessionKey": session_id,
        "status": "complete",
        "createdAt": now,
        "updatedAt": now,
        "toolCalls": [
            {
                "id": f"skill:{skill_name}",
                "type": "skill",
                "kind": "skill",
                "phase": "complete",
                "name": skill_name,
                "args": {
                    "slashCommand": slash_command,
                    "source": source,
                },
                "preview": f"Loaded skill: {skill_name}",
            }
        ],
    }
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _expand_web_skill_slash_command(
    ctx: RequestContext,
    *,
    session_id: str,
    message: str,
) -> tuple[str, str | None]:
    if not message.startswith("/"):
        return message, None
    from agents.wiki_task_runtime import wiki_profile_actor
    command = message.split(maxsplit=1)[0]
    selected_wiki = command in ("/llm-wiki", "/research/llm-wiki")
    if selected_wiki:
        # Use only manifest-pinned raw bundled content: dynamic skill rendering
        # can run inline shell outside model-tool dispatch.
        bundled = _expand_bundled_web_skill_slash_command(
            ctx, session_id=session_id, message=message, command="llm-wiki"
        )
        if bundled is None:
            raise _slash_command_http_error("slash_command_expansion_failed", "llm-wiki", "Pinned documentary wiki skill unavailable")
        return bundled
    if wiki_profile_actor(ctx.workspace_id, session_id) is not None:
        raise _slash_command_http_error("slash_command_unsupported", command, "This documentary wiki session cannot execute dynamic slash skills")
    try:
        from agent.skill_commands import (
            DynamicSkillPayloadBuildError,
            classify_slash_command,
            expand_dynamic_skill_command,
        )
    except Exception as exc:
        _LOGGER.warning("Installed slash skill expansion unavailable: %s", exc)
        if message.startswith("/"):
            raise _slash_command_http_error(
                "slash_command_expansion_failed",
                message.split(maxsplit=1)[0].lstrip("/"),
                "Slash command expansion is unavailable.",
            )
        return message, None

    with _webapi_skill_command_runtime_bound(ctx, session_id=session_id):
        _reset_webapi_skill_command_caches()
        classification = classify_slash_command(
            message,
            built_in_commands=_webapi_builtin_slash_commands(),
            plugin_command_resolver=_webapi_plugin_command_resolver,
            platform="webapi",
        )
        if classification is None:
            return message, None
        if classification.kind in {"built_in", "plugin"}:
            raise _slash_command_http_error(
                "slash_command_unsupported",
                classification.command,
                "This WebAPI session endpoint does not dispatch slash commands.",
            )
        if classification.kind == "unknown":
            bundled_expansion = _expand_bundled_web_skill_slash_command(
                ctx,
                session_id=session_id,
                message=message,
                command=classification.command,
            )
            if bundled_expansion is not None:
                return bundled_expansion
            raise _slash_command_http_error(
                "slash_command_unknown",
                classification.command,
                classification.message,
            )
        if classification.kind in {"disabled_skill", "platform_incompatible_skill"}:
            raise _slash_command_http_error(
                f"slash_command_{classification.kind}",
                classification.command,
                classification.message,
            )
        try:
            invocation = expand_dynamic_skill_command(message, task_id=session_id)
        except DynamicSkillPayloadBuildError as exc:
            bundled_expansion = _expand_bundled_web_skill_slash_command(
                ctx,
                session_id=session_id,
                message=message,
                command=classification.command,
            )
            if bundled_expansion is not None:
                return bundled_expansion
            raise _slash_command_http_error(
                "slash_command_expansion_failed",
                classification.command,
                str(exc),
            ) from exc
        if invocation is None:
            bundled_expansion = _expand_bundled_web_skill_slash_command(
                ctx,
                session_id=session_id,
                message=message,
                command=classification.command,
            )
            if bundled_expansion is not None:
                return bundled_expansion
            raise _slash_command_http_error(
                "slash_command_unknown",
                classification.command,
                f"Unknown command `/{classification.command}`.",
            )
        slash_command = invocation.command_key
        skill_name = invocation.skill_name
        _persist_session_skill_marker(
            ctx,
            session_id=session_id,
            skill_name=skill_name,
            slash_command=slash_command,
            source="installed",
        )
        _LOGGER.info(
            "Expanded dynamic skill slash command",
            extra={
                "session_id": session_id,
                "command_key": invocation.command_key,
                "skill_name": skill_name,
            },
        )
        return invocation.expanded_message, skill_name


def _session_identifier(session: dict[str, Any]) -> str:
    return str(session.get("id") or session.get("session_id") or "").strip()


def _workspace_session_prefix(ctx: RequestContext) -> str:
    return f"{ctx.workspace_id}:"


def _is_legacy_public_session(session_id: str, ctx: RequestContext) -> bool:
    return ctx.workspace_id == "public" and ":" not in session_id


def _session_belongs_to_workspace(session_id: str, ctx: RequestContext) -> bool:
    if not session_id:
        return False
    return session_id.startswith(
        _workspace_session_prefix(ctx)
    ) or _is_legacy_public_session(session_id, ctx)


def _external_session_id(session_id: str, ctx: RequestContext) -> str:
    prefix = _workspace_session_prefix(ctx)
    if session_id.startswith(prefix):
        return session_id[len(prefix) :]
    return session_id


def _internal_session_id(session_key: str, ctx: RequestContext) -> str:
    resolved = session_key.strip()
    if not resolved:
        return ""
    prefix = _workspace_session_prefix(ctx)
    if resolved.startswith(prefix):
        return resolved
    return f"{prefix}{resolved}"


def _resolve_or_create_workspace_runtime_session_id(
    ctx: RequestContext,
    *,
    session_key: str,
    create_if_missing: bool,
    title: str | None = None,
) -> str:
    _require_sessiondb_boundary()
    requested = (session_key or "").strip()
    if not requested:
        return ""
    workspace_id = str(getattr(ctx, "workspace_id", "") or "").strip()
    if not workspace_id:
        return ""

    try:
        transport_session_id = (
            requested
            if requested.startswith(f"{workspace_id}:")
            else f"{workspace_id}:{requested}"
        )
        transport = derive_workspace_session_transport_metadata(
            platform="webchat",
            session_id=transport_session_id,
            session_key=requested,
            platform_session_key=requested,
            origin_user_id=getattr(ctx, "user_id", None),
        )
        return resolve_or_create_workspace_session_id(
            ctx.hermes_home,
            workspace_id=workspace_id,
            alias=requested,
            preferred_session_id=requested,
            platform_session_key=transport.platform_session_key,
            chat_id=transport.chat_id,
            thread_id=transport.thread_id,
            origin_user_id=transport.origin_user_id,
            source="api_server",
            platform="webchat",
            title=title,
            create_if_missing=create_if_missing,
        )
    except WorkspaceSessionResolutionError:
        # Alias miss / mapping absence is handled as not-found semantics.
        return ""
    except Exception as exc:
        _LOGGER.exception(
            "workspace session resolution failed for workspace=%s key=%s",
            getattr(ctx, "workspace_id", ""),
            requested,
        )
        raise HTTPException(
            status_code=500, detail="Workspace session resolution failed"
        ) from exc


def _normalize_workspace_session_route_key(
    ctx: RequestContext, session_key: str
) -> str:
    requested = unquote(str(session_key or "").strip())
    if not requested:
        return ""
    if "/" not in requested and "\\" not in requested:
        return requested

    try:
        candidate = Path(requested).expanduser().resolve(strict=False)
        sessions_root = (Path(ctx.hermes_home) / "sessions").resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return requested

    if candidate.parent == sessions_root:
        return candidate.name
    if candidate.name == "logs" and candidate.parent.parent == sessions_root:
        return candidate.parent.name
    if (
        candidate.parent.name == "logs"
        and candidate.parent.parent.parent == sessions_root
    ):
        return candidate.parent.parent.name
    return requested


def _resolve_workspace_runtime_session_id(ctx: RequestContext, session_key: str) -> str:
    requested = _normalize_workspace_session_route_key(ctx, session_key)
    if not requested:
        return ""

    if _scoped_development_sessiondb_enabled():
        candidate = _scoped_pg_session_id(ctx, requested)
        db = _workspace_session_db(ctx, read_only=True)
        try:
            if (not db.development_session_creation_pending(candidate)
                    and db.get_session(candidate) is not None):
                return candidate
            return ""
        finally:
            db.close()

    _require_sessiondb_boundary()

    # An explicit resource lookup cannot use transport/origin aliases: that
    # producer path may select another conversation and bind the requested key.
    from agents.workspace_session_logs import _read_json, _session_segment

    home = Path(ctx.hermes_home).expanduser().resolve()
    sessions = home / "sessions"
    index_path = sessions / "sessions.json"
    index = (
        _read_json(index_path, {})
        if index_path.resolve().is_relative_to(home)
        else {}
    )
    if not isinstance(index, dict):
        index = {}
    internal = _internal_session_id(requested, ctx)
    candidates = list(dict.fromkeys((internal, requested)))
    for candidate in tuple(candidates):
        entry = index.get(candidate)
        alias_target = str(entry.get("session_id") or "").strip() if isinstance(entry, dict) else ""
        if (alias_target and _session_belongs_to_workspace(alias_target, ctx)
                and alias_target not in candidates):
            candidates.append(alias_target)
    for candidate in candidates:
        if not _session_belongs_to_workspace(candidate, ctx):
            continue
        # Existing producer path helpers mkdir, even on a miss. Construct only
        # read paths here and keep symlink targets inside the governed home.
        # Non-own colon inputs never reach log-path tail normalization.
        segment = _session_segment(home, candidate)
        logs = sessions / segment / "logs"
        filename = f"{segment}.json" if segment.startswith("session_") else f"session_{segment}.json"
        log_path = logs / filename
        jsonl_path = logs / f"{segment}.jsonl"
        legacy_resolved = ""
        if log_path.resolve().is_relative_to(home) and log_path.is_file():
            payload = _read_json(log_path, None)
            legacy_resolved = (
                str(payload.get("session_id") or "").strip()
                if isinstance(payload, dict) else ""
            ) or candidate
        elif jsonl_path.resolve().is_relative_to(home) and jsonl_path.is_file():
            legacy_resolved = candidate
        if legacy_resolved and _session_belongs_to_workspace(legacy_resolved, ctx):
            return legacy_resolved
        # Retained pre-canonical logs may live directly under sessions/.
        for name in dict.fromkeys((candidate, quote(candidate, safe="-_."))):
            if "/" in name or "\\" in name:
                continue
            legacy_path = sessions / f"session_{name}.json"
            if legacy_path.resolve().is_relative_to(home) and legacy_path.is_file():
                payload = _read_json(legacy_path, None)
                legacy_resolved = str(payload.get("session_id") or "").strip() if isinstance(payload, dict) else ""
                if legacy_resolved and _session_belongs_to_workspace(legacy_resolved, ctx):
                    return legacy_resolved
        for legacy_path in sessions.glob("session_*.json"):
            if legacy_path.resolve().is_relative_to(home) and legacy_path.is_file():
                payload = _read_json(legacy_path, None)
                if isinstance(payload, dict) and payload.get("session_id") == candidate:
                    return candidate

    db = _workspace_session_db(ctx, read_only=True)
    try:
        for candidate in candidates:
            if _session_belongs_to_workspace(candidate, ctx) and db.get_session(candidate) is not None:
                return candidate
    finally:
        db.close()
    return ""


def _ensure_runtime_session_hydrated(ctx: RequestContext, session_key: str) -> str:
    runtime_session_id = _resolve_workspace_runtime_session_id(ctx, session_key)
    if not runtime_session_id:
        runtime_session_id = _resolve_or_create_workspace_runtime_session_id(
            ctx,
            session_key=(session_key or "").strip(),
            create_if_missing=True,
        )
    if not runtime_session_id:
        raise HTTPException(status_code=404, detail="Session not found")

    db = _workspace_session_db(ctx)
    try:
        if db.get_session(runtime_session_id) is None:
            db.create_session(runtime_session_id, "api_server")
        return runtime_session_id
    finally:
        db.close()


def _rewrite_session_record_for_workspace(
    session: dict[str, Any],
    ctx: RequestContext,
) -> dict[str, Any]:
    rewritten = dict(session)
    session_id = _session_identifier(rewritten)
    external_id = _external_session_id(session_id, ctx)
    if "id" in rewritten or session_id:
        rewritten["id"] = external_id
    if "session_id" in rewritten or session_id:
        rewritten["session_id"] = external_id
    session_key = str(rewritten.get("session_key") or "").strip()
    if session_key:
        rewritten["session_key"] = _external_session_id(session_key, ctx)
    return rewritten


def _session_runtime_home() -> Path:
    return (
        Path(os.environ.get("SEMANTIER_LOCAL_STATE_DIR") or str(_LOCAL_HERMES_HOME))
        .expanduser()
        .resolve()
    )


def _require_sessiondb_boundary():
    from hermes_state_backend import postgres_enabled
    # Hosted history has no request-bound PostgreSQL principal yet. Prefix
    # filtering cannot protect the shared store from foreign SQL access.
    if postgres_enabled() and not _scoped_development_sessiondb_enabled():
        raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified")


def _scoped_development_sessiondb_enabled() -> bool:
    from hermes_state_backend import postgres_enabled
    if (not postgres_enabled()
            or os.environ.get("SEMANTIER_ENVIRONMENT") != "development"
            or os.environ.get("SEMANTIER_SESSIONDB_DEV_EXCLUSIVE_CREATE") != "1"):
        return False
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured
    return scoped_development_sessiondb_configured()


def _workspace_session_db(ctx: RequestContext, *, read_only: bool = False):
    from hermes_state_backend import open_session_db

    if _scoped_development_sessiondb_enabled():
        from agents.sessiondb_dev_selector import open_workspace_session_db
        return open_workspace_session_db(ctx, read_only=read_only)
    _require_sessiondb_boundary()
    # Standalone SQLite retains its existing local runtime store.
    runtime_home = _session_runtime_home()
    path = runtime_home / "state.db"
    return open_session_db(db_path=path, read_only=read_only and path.is_file())


def _with_session_profile_instructions(
    ctx: RequestContext, session_id: str, system_message: str | None
) -> str | None:
    db = _workspace_session_db(ctx, read_only=True)
    try:
        session = db.get_session(session_id) or {}
    finally:
        db.close()
    profile_name = str(session.get("profile_name") or "").strip()
    if not profile_name:
        return system_message
    from agents.webapi.agent_profile_market import (
        effective_hosted_profile_binding,
        installed_profile_instructions,
    )

    try:
        effective_hosted_profile_binding(ctx.hermes_home, profile_name)
        instructions = installed_profile_instructions(ctx.hermes_home, profile_name)
    except (OSError, PermissionError, ValueError):
        raise HTTPException(409, "Session Agent Profile binding is unavailable") from None
    return "\n\n".join(part for part in (system_message, instructions) if part)


def _workspace_session_list_db(ctx: RequestContext):
    """Use only a fresh, independently credentialed DEVELOPMENT PG store."""
    from hermes_state_backend import postgres_enabled
    if not postgres_enabled():
        return _workspace_session_db(ctx, read_only=True)
    try:
        from agents.sessiondb_dev_selector import open_workspace_session_db
        return open_workspace_session_db(ctx, read_only=True)
    except Exception:
        # No raw connection errors or credential material may reach the client.
        raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None


def _session_source_to_platform(
    source: str | None, fallback: str | None = None
) -> str | None:
    normalized = str(source or "").strip()
    if fallback:
        return fallback
    if normalized == "api_server":
        return "webchat"
    return normalized or None


_CRON_STOP_FOOTER_RE = re.compile(
    r'To stop or manage this job, send me a new message \(e\.g\. "'
    r'(?P<command>stop reminder [^"\r\n]+)'
    r'"\)\.'
)

_SESSION_MEMORY_HEADERS: tuple[tuple[str, str], ...] = (
    ("memory", "MEMORY (your personal notes)"),
    ("user_profile", "USER PROFILE (who the user is)"),
)
_SESSION_SEARCH_MEMORY_SNAPSHOT_LIMIT = 5
_SESSION_SEARCH_MEMORY_CONTENT_LIMIT = 12_000


def _is_memory_separator_line(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and set(stripped) == {"═"}


def _extract_session_memory_snapshots(
    system_prompt: str | None,
) -> list[dict[str, str]]:
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        return []

    lines = system_prompt.splitlines()
    markers: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        for kind, prefix in _SESSION_MEMORY_HEADERS:
            if not line.startswith(prefix):
                continue
            content_start = index + 1
            if content_start < len(lines) and _is_memory_separator_line(
                lines[content_start]
            ):
                content_start += 1
            block_start = index
            if index > 0 and _is_memory_separator_line(lines[index - 1]):
                block_start = index - 1
            markers.append(
                {
                    "kind": kind,
                    "title": line.strip(),
                    "block_start": block_start,
                    "content_start": content_start,
                }
            )
            break

    snapshots: list[dict[str, str]] = []
    for marker_index, marker in enumerate(markers):
        end_index = len(lines)
        if marker_index + 1 < len(markers):
            end_index = int(markers[marker_index + 1]["block_start"])
        else:
            for index in range(int(marker["content_start"]), len(lines)):
                if lines[index].startswith("Conversation started:"):
                    end_index = index
                    break

        content_lines = lines[int(marker["content_start"]) : end_index]
        content = "\n".join(content_lines).strip()
        if content:
            snapshots.append(
                {
                    "kind": str(marker["kind"]),
                    "title": str(marker["title"]),
                    "content": content,
                    "source": "session_db.system_prompt",
                }
            )
    return snapshots


def _session_search_snapshot_content(payload: Any) -> str | None:
    if not isinstance(payload, dict) or payload.get("success") is not True:
        return None

    selected: dict[str, Any] = {}
    for key in ("mode", "query", "results", "source", "total", "truncated"):
        if key in payload:
            selected[key] = payload[key]
    if not selected:
        selected = payload

    content = json.dumps(selected, ensure_ascii=False, indent=2, sort_keys=True)
    if len(content) > _SESSION_SEARCH_MEMORY_CONTENT_LIMIT:
        content = (
            content[:_SESSION_SEARCH_MEMORY_CONTENT_LIMIT].rstrip()
            + "\n...[truncated]"
        )
    return content


def _extract_session_search_memory_snapshots(
    messages: list[dict[str, Any]],
) -> list[dict[str, str]]:
    snapshots: list[dict[str, str]] = []
    for message in messages:
        if message.get("role") != "tool" or message.get("tool_name") != "session_search":
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue
        snapshot_content = _session_search_snapshot_content(payload)
        if not snapshot_content:
            continue
        title_query = payload.get("query") if isinstance(payload, dict) else None
        title = "SESSION SEARCH MEMORY (retrieved during this session)"
        if isinstance(title_query, str) and title_query.strip():
            title = f"{title}: {title_query.strip()}"
        snapshots.append(
            {
                "kind": "session_search",
                "title": title,
                "content": snapshot_content,
                "source": "session_db.messages.session_search",
            }
        )
        if len(snapshots) >= _SESSION_SEARCH_MEMORY_SNAPSHOT_LIMIT:
            break
    return snapshots


def _message_fill_input_actions(content: str) -> list[dict[str, str]]:
    match = _CRON_STOP_FOOTER_RE.search(content)
    if match is None:
        return []
    command = match.group("command").strip()
    if not command:
        return []
    return [{"type": "fill_input", "label": command, "value": command}]


def _add_workspace_message_actions(normalized: dict[str, Any]) -> None:
    if normalized.get("role") != "assistant":
        return
    content = normalized.get("content")
    if not isinstance(content, str):
        return
    actions = _message_fill_input_actions(content)
    if actions:
        normalized["actions"] = actions


def _db_message_to_workspace_message(message: dict[str, Any]) -> dict[str, Any]:
    timestamp = message.get("timestamp")
    created_at = None
    if isinstance(timestamp, (int, float)):
        created_at = datetime.fromtimestamp(
            float(timestamp), tz=timezone.utc
        ).isoformat()
    normalized: dict[str, Any] = {
        "id": message.get("id"),
        "message_id": message.get("message_id"),
        "message_sequence": message.get("message_sequence"),
        "role": message.get("role") or "assistant",
        "content": message.get("content") or "",
    }
    if created_at:
        normalized["created_at"] = created_at
    if isinstance(timestamp, (int, float)):
        normalized["timestamp"] = float(timestamp)
    if isinstance(message.get("tool_calls"), list):
        normalized["tool_calls"] = message["tool_calls"]
    if isinstance(message.get("tool_call_id"), str):
        normalized["tool_call_id"] = message["tool_call_id"]
    if isinstance(message.get("tool_name"), str):
        normalized["tool_name"] = message["tool_name"]
    if isinstance(message.get("finish_reason"), str):
        normalized["finish_reason"] = message["finish_reason"]
    if isinstance(message.get("reasoning"), str):
        normalized["reasoning"] = message["reasoning"]
    if isinstance(message.get("reasoning_content"), str):
        normalized["reasoning_content"] = message["reasoning_content"]
    if isinstance(message.get("display_metadata"), dict):
        normalized["metadata"] = message["display_metadata"]
    _add_workspace_message_actions(normalized)
    return normalized


def _cloud_session_selection(session):
    raw=session.get('model_config') or {}
    if isinstance(raw,str):
        try:raw=json.loads(raw)
        except (ValueError,TypeError):raw={}
    binding=(((raw.get('browser_model_lock') or {}).get('model_options') or {}).get('semantier_cloud') or {}) if isinstance(raw,dict) else {}
    lock = raw.get('browser_model_lock') or {} if isinstance(raw, dict) else {}
    return {
        'modelAccountId': binding.get('account_id'),
        'modelRevision': binding.get('capability_revision'),
        'modelProvider': lock.get('provider'),
        'modelRouteSource': lock.get('route_source'),
        'modelConfirmed': lock.get('confirmed') is True,
    }


def _db_session_to_workspace_record(
    session: dict[str, Any],
    *,
    last_active: float | None = None,
) -> dict[str, Any]:
    session_id = str(session.get("id") or session.get("session_id") or "").strip()
    started_at_raw = session.get("started_at")
    started_at = (
        float(started_at_raw) if isinstance(started_at_raw, (int, float)) else 0.0
    )
    if last_active is None:
        last_active_raw = session.get("last_active")
        if isinstance(last_active_raw, (int, float)):
            last_active = float(last_active_raw)
        else:
            last_active = started_at
    title = str(session.get("title") or "").strip() or None
    display_name = str(session.get("display_name") or title or "").strip() or None
    source = str(session.get("source") or "").strip() or None
    platform = _session_source_to_platform(source)
    model = str(session.get("model") or "").strip() or None
    message_count_raw = session.get("message_count")
    message_count = int(message_count_raw) if isinstance(message_count_raw, int) else 0
    return {
        "id": session_id,
        "session_id": session_id,
        "session_key": session_id,
        "started_at": started_at,
        "last_active": last_active,
        "message_count": message_count,
        "is_active": False,
        "title": title,
        "display_name": display_name,
        "source": source,
        "model": model,
        "profile_name": session.get("profile_name"),
        **_cloud_session_selection(session),
        "platform": platform,
        "parent_session_id": session.get("parent_session_id"),
        "lineage_root_id": session.get("lineage_root_id"),
        "branch_point_message_id": session.get("branch_point_message_id"),
        "branch_point_sequence": session.get("branch_point_sequence"),
        "is_branch": bool(session.get("parent_session_id")),
    }


def _list_workspace_sessions_primary(
    ctx: RequestContext,
    *,
    limit: int,
    offset: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    db = _workspace_session_list_db(ctx)
    try:
        with getattr(db, "workspace_read_batch", nullcontext)():
            db_limit = max(db.session_count(), limit + offset, 1)
            for session in db.search_sessions(limit=db_limit, offset=0):
                record = _db_session_to_workspace_record(session)
                session_id = _session_identifier(record)
                if not _session_belongs_to_workspace(session_id, ctx):
                    continue
                if hasattr(db, 'development_session_creation_pending') and db.development_session_creation_pending(session_id):
                    continue
                rows.append(record)
            rows.sort(
                key=lambda item: (
                    -float(item.get("last_active") or item.get("started_at") or 0),
                    -float(item.get("started_at") or 0),
                    str(item.get("session_id") or item.get("id") or ""),
                )
            )
            selected = rows[offset : offset + limit]
            for record in selected:
                record.update(_cloud_session_selection(db.get_session(_session_identifier(record)) or {}))
            return selected
    except Exception:
        from hermes_state_backend import postgres_enabled
        if postgres_enabled():
            raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None
        raise
    finally:
        db.close()


def _get_workspace_session_detail_primary(
    ctx: RequestContext,
    session_id: str,
    *,
    db=None,
) -> dict[str, Any] | None:
    owns_db = db is None
    if owns_db:
        db = _workspace_session_db(ctx, read_only=True)
    try:
        session = db.get_session(session_id)
        if session is None:
            return None
        messages = db.get_messages(session_id, limit=1, latest=True)
        started_at = session.get("started_at")
        last_active = float(started_at) if isinstance(started_at, (int, float)) else 0.0
        if messages:
            last_ts = messages[-1].get("timestamp")
            if isinstance(last_ts, (int, float)):
                last_active = float(last_ts)
        return _db_session_to_workspace_record(
            session,
            last_active=last_active,
        )
    finally:
        if owns_db:
            db.close()


def _get_workspace_session_messages_primary(
    ctx: RequestContext,
    session_id: str,
    *,
    limit: int | None = None,
    offset: int = 0,
    latest: bool = False,
    after_id: int | None = None,
    db=None,
) -> tuple[str, list[dict[str, Any]]] | None:
    owns_db = db is None
    if owns_db:
        db = _workspace_session_db(ctx, read_only=True)
    try:
        session = db.get_session(session_id)
        if session is not None:
            messages = [
                _db_message_to_workspace_message(item)
                for item in db.get_messages(
                    session_id, limit=limit, offset=offset, latest=latest,
                    **({"after_id": after_id} if after_id is not None else {})
                )
            ]
            return session_id, messages
    finally:
        if owns_db:
            db.close()
    return None


def _get_workspace_session_latest_descendant_primary(
    ctx: RequestContext,
    session_id: str,
    *,
    db=None,
) -> tuple[str, list[str]] | None:
    owns_db = db is None
    if owns_db:
        db = _workspace_session_db(ctx)
    try:
        sid = db.resolve_session_id(session_id) if owns_db else session_id
        if (
            not sid
            or not _session_belongs_to_workspace(sid, ctx)
            or db.get_session(sid) is None
            or (not owns_db and db.development_session_creation_pending(sid))
        ):
            return None

        rows = db.list_session_records()

        children: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            child_id = str(row["id"] or "").strip()
            parent_id = str(row["parent_session_id"] or "").strip()
            if (
                child_id
                and parent_id
                and _session_belongs_to_workspace(child_id, ctx)
                and _session_belongs_to_workspace(parent_id, ctx)
                and (owns_db or not db.development_session_creation_pending(child_id))
            ):
                children.setdefault(parent_id, []).append(
                    {
                        "id": child_id,
                        "started_at": row["started_at"],
                    }
                )

        def started(row: dict[str, Any]) -> float:
            try:
                return float(row.get("started_at") or 0)
            except (TypeError, ValueError):
                return 0.0

        current = sid
        path = [sid]
        seen = {sid}
        while children.get(current):
            candidates = [row for row in children[current] if row["id"] not in seen]
            if not candidates:
                break
            candidates.sort(key=started, reverse=True)
            current = candidates[0]["id"]
            path.append(current)
            seen.add(current)
        return current, path
    finally:
        if owns_db:
            db.close()


def _workspace_session_records(
    payload: Any, ctx: RequestContext
) -> list[dict[str, Any]]:
    rows = _extract_session_list(payload)
    return [
        _rewrite_session_record_for_workspace(item, ctx)
        for item in rows
        if _session_belongs_to_workspace(_session_identifier(item), ctx)
    ]


def _timestamp_to_epoch_ms(value: Any) -> int:
    if value in (None, ""):
        return 0
    try:
        return int(float(value) * 1000)
    except (TypeError, ValueError):
        return 0


def _iso_timestamp_to_epoch_seconds(value: Any) -> float:
    if not isinstance(value, str):
        return 0.0
    raw = value.strip()
    if not raw:
        return 0.0
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _session_created_at_ms(session: dict[str, Any]) -> int:
    return _timestamp_to_epoch_ms(session.get("started_at"))


def _session_updated_at_ms(session: dict[str, Any]) -> int:
    last_active = session.get("last_active")
    if last_active not in (None, "", 0, 0.0, "0", "0.0"):
        return _timestamp_to_epoch_ms(last_active)
    return _session_created_at_ms(session)


def _to_semantier_session_summary(
    session: dict[str, Any],
    ctx: RequestContext,
) -> dict[str, Any]:
    session_id = _external_session_id(_session_identifier(session), ctx)
    title = str(session.get("title") or "").strip()
    label = title or session_id
    summary = {
        "key": session_id,
        "friendlyId": session_id,
        "label": label,
        "title": title or label,
        "derivedTitle": title or label,
        "updatedAt": _session_updated_at_ms(session),
        "createdAt": _session_created_at_ms(session),
    }
    optional_fields = {
        "source": session.get("source"),
        "platform": session.get("platform"),
        "model": session.get("model"),
        "profileName": session.get("profile_name"),
        "modelAccountId": session.get("modelAccountId") or _cloud_session_selection(session).get("modelAccountId"),
        "modelRevision": session.get("modelRevision") or _cloud_session_selection(session).get("modelRevision"),
        "isActive": session.get("is_active"),
        "messageCount": session.get("message_count"),
        "parentSessionId": (
            _external_session_id(str(session["parent_session_id"]), ctx)
            if session.get("parent_session_id")
            else None
        ),
        "lineageRootId": (
            _external_session_id(str(session["lineage_root_id"]), ctx)
            if session.get("lineage_root_id")
            else None
        ),
        "branchPointMessageId": session.get("branch_point_message_id"),
        "branchPointSequence": session.get("branch_point_sequence"),
        "isBranch": session.get("is_branch"),
    }
    for key, value in optional_fields.items():
        if value is not None:
            summary[key] = value
    return summary


def _normalize_sessions(payload: Any, ctx: RequestContext) -> list[dict[str, Any]]:
    summaries = [
        _to_semantier_session_summary(item, ctx)
        for item in _workspace_session_records(payload, ctx)
    ]
    return sorted(
        summaries, key=lambda item: (-int(item["updatedAt"]), str(item["key"]))
    )


def _merge_system_message(
    ctx: RequestContext,
    *,
    user_message: str,
    requested_system_message: str | None,
) -> str | None:
    governed_context = build_governed_runtime_context_prompt(
        user_id=ctx.user_id,
        workspace_id=ctx.workspace_id,
        user_message=user_message,
    )
    parts = [
        requested_system_message,
        governed_context,
    ]
    return "\n\n".join(part.strip() for part in parts if part and part.strip()) or None


def _cron_error_followup_context_system_message(
    ctx: RequestContext,
    *,
    session_id: str,
    user_message: str,
) -> str | None:
    normalized_message = " ".join((user_message or "").strip().lower().split())
    if normalized_message not in _AFFIRMATIVE_FOLLOWUP_MESSAGES:
        return None

    db = _workspace_session_db(ctx)
    try:
        persisted = db.get_messages(session_id)
    finally:
        db.close()

    if persisted and not any(item.get("role") == "user" for item in persisted):
        for item in reversed(persisted):
            if item.get("role") != "assistant":
                continue
            content = str(item.get("content") or "").strip()
            lowered = content.lower()
            if "cronjob response:" in lowered and (
                "failed" in lowered or "error" in lowered
            ):
                return _CRON_ERROR_FOLLOWUP_CONTEXT_PROMPT.format(
                    latest_cron_output=content
                )

    return None


def _short_affirmative_followup_context_system_message(
    ctx: RequestContext,
    *,
    session_id: str,
    user_message: str,
) -> str | None:
    normalized_message = " ".join((user_message or "").strip().lower().split())
    if normalized_message not in _AFFIRMATIVE_FOLLOWUP_MESSAGES:
        return None

    db = _workspace_session_db(ctx)
    try:
        persisted = db.get_messages(session_id)
    finally:
        db.close()

    for item in reversed(persisted or []):
        if item.get("role") != "assistant":
            continue
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        return _SHORT_AFFIRMATIVE_FOLLOWUP_CONTEXT_PROMPT.format(
            latest_assistant_message=content
        )
    return None


def _with_cron_error_followup_context(
    ctx: RequestContext,
    *,
    session_id: str,
    user_message: str,
    system_message: str | None,
) -> str | None:
    cron_context = _cron_error_followup_context_system_message(
        ctx,
        session_id=session_id,
        user_message=user_message,
    )
    affirmative_context = _short_affirmative_followup_context_system_message(
        ctx,
        session_id=session_id,
        user_message=user_message,
    )
    parts = [system_message, cron_context, affirmative_context]
    return "\n\n".join(part.strip() for part in parts if part and part.strip()) or None


def _normalize_workspace_session_route_key(
    ctx: RequestContext, session_key: str
) -> str:
    requested = unquote(str(session_key or "").strip())
    if not requested:
        return ""
    if "/" not in requested and "\\" not in requested:
        return requested

    try:
        candidate = Path(requested).expanduser().resolve(strict=False)
        sessions_root = (Path(ctx.hermes_home) / "sessions").resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return requested

    if candidate.parent == sessions_root:
        return candidate.name
    if candidate.name == "logs" and candidate.parent.parent == sessions_root:
        return candidate.parent.name
    if (
        candidate.parent.name == "logs"
        and candidate.parent.parent.parent == sessions_root
    ):
        return candidate.parent.parent.name
    return requested


def _require_managed_conversation(ctx, session_key):
    from agents.auth_db import get_workspace_config,is_postgresql
    if not is_postgresql():
        return
    internal=_resolve_workspace_runtime_session_id(ctx,session_key)
    db=_workspace_session_db(ctx,read_only=True)
    try:
        session=db.get_session(internal) if internal else None
    finally:
        db.close()
    raw=(session or {}).get("model_config") or {}
    raw=json.loads(raw) if isinstance(raw,str) else raw
    lock=raw.get("browser_model_lock") or {}
    binding=(lock.get("model_options") or {}).get("semantier_cloud")
    if isinstance(binding,dict):
        if binding.get("organization_id")!=ctx.organization_id:
            raise HTTPException(403,"Conversation account belongs to another organization.")
        return
    if lock.get("confirmed") and lock.get("provider") not in (None,"","auto","semantier-cloud"):
        return  # Existing explicit custom conversations retain their own pinned route.
    model=get_workspace_config(ctx.workspace_id).get("model") or {}
    model=model if isinstance(model,dict) else {}
    if model.get("provider") not in (None,"","auto","semantier-cloud"):
        return
    raise HTTPException(409,"This conversation has no account-bound model. Choose an authorized default and start a new chat; its history is retained.")


def _complete_scoped_development_branch(ctx, source_id, child_id, checkpoint, **branch):
    from agents.auth_db import is_postgresql
    from agents.sessiondb_dev_fs import _projection_names, create_development_projection
    from agents.sessiondb_dev_selector import open_workspace_session_db
    from agents.wiki_task_runtime import bind_wiki_task, wiki_profile_actor

    try:
        if not is_postgresql():
            raise PermissionError("scoped branch requires PostgreSQL identity")
        with open_workspace_session_db(ctx) as db, db._revalidate():
            if wiki_profile_actor(ctx.workspace_id, source_id):
                bind_wiki_task(ctx, child_id, "llm-wiki")
            child = db.prepare_development_branch(
                source_id, child_id, source_checkpoint_id=checkpoint.checkpoint_id,
                source_checkpoint_hash=checkpoint.checkpoint_hash, **branch,
            )
            trajectory = (source_id, child["lineage_root_id"],
                          branch["branch_point_message_id"], branch["branch_point_sequence"])
            create_development_projection(
                db.home, session_id=child_id, user_id=ctx.user_id, workspace_id=ctx.workspace_id,
                nonce=child["projection_nonce"], title=branch["title"], exclusive_writer=True,
                branch=trajectory, sandbox_key=sandbox_key_for_request(SandboxScope(
                    workspace_id=ctx.workspace_id, lane="interactive_session", scope_id=child_id,
                    adapter_key=None, network_enabled=False)),
            )
            verified = db.complete_development_branch(child_id, branch["request_hash"])
            _, _, link = _projection_names(child_id, ctx.workspace_id, trajectory)
            return child, verified, {"trajectoryLinkCount": 1, "parentTrajectoryRef": link["parent_trajectory_ref"]}
    except KeyError as exc:
        if exc.args and exc.args[0] in {"SOURCE_SESSION_NOT_FOUND", "BRANCH_POINT_NOT_FOUND"}:
            raise HTTPException(status_code=404, detail=exc.args[0]) from None
        raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None
    except Exception:
        raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None


def _create_scoped_development_session(ctx, *, label, session_id):
    from agents.auth_db import is_postgresql
    from agents.auth_db_postgres import locked_workspace_config
    from agents.sessiondb_dev_fs import create_development_projection
    from agents.sessiondb_dev_selector import open_workspace_session_db
    from agents.sessiondb_principal import development_model_lock

    key = (session_id or "").strip() or f"session_{uuid.uuid4().hex[:12]}"
    request_key = key
    if re.fullmatch(r"session_desktop_[A-Za-z0-9_-]{1,96}", key):
        # Workspace supplies a stable request identity. Keep the native scoped
        # receipt key shape fixed, and bind the original identity in the receipt.
        digest = hashlib.sha256(f"{ctx.workspace_id}:{key}".encode()).hexdigest()
        key = f"session_{digest[:12]}"
    sid = _scoped_pg_session_id(ctx, key)
    if not re.fullmatch(r"session_[0-9a-f]{12}", _external_session_id(sid, ctx)):
        raise HTTPException(status_code=400, detail="Invalid session ID")
    from agents.webapi.agent_profile_market import selected_market_profile

    try:
        profile_name = (selected_market_profile(ctx.hermes_home)
                        if os.environ.get("SEMANTIER_HOSTED_CORE_EXECUTION") == "1" else None)
    except (OSError, ValueError):
        raise HTTPException(409, "Selected Agent Profile is unavailable") from None
    receipt_input = [sid, label] if request_key == key else [sid, label, request_key]
    if profile_name:
        receipt_input.append({"profile_name": profile_name})
    fingerprint = hashlib.sha256(json.dumps(receipt_input, ensure_ascii=False).encode("utf-8")).hexdigest()
    try:
        if not is_postgresql():
            raise PermissionError("scoped creation requires PostgreSQL identity")
        with open_workspace_session_db(ctx) as db, db._revalidate(), locked_workspace_config(ctx.workspace_id) as config:
            receipt = db.prepare_development_session(
                sid, request_fingerprint=fingerprint,
                **({"profile_name": profile_name} if profile_name else {}),
            )
            current = db.get_session(sid)
            if db.development_session_creation_pending(sid):
                title = current.get("title") or _set_unique_session_title(db, sid, label)
                model_lock = development_model_lock(config, ctx.organization_id)
                if model_lock is not None:
                    db.update_session_runtime_lock(sid, **model_lock)
                create_development_projection(
                    db.home, session_id=sid, user_id=ctx.user_id, workspace_id=ctx.workspace_id,
                    nonce=receipt["projection_nonce"], title=title, exclusive_writer=True,
                    sandbox_key=sandbox_key_for_request(SandboxScope(
                        workspace_id=ctx.workspace_id, lane="interactive_session", scope_id=sid,
                        adapter_key=None, network_enabled=False)),
                )
                db.finalize_development_session(sid, receipt["projection_nonce"], exclusive_writer=True)
            return _db_session_to_workspace_record(db.get_session(sid))
    except Exception:
        raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None


def _create_session_record(
    ctx: RequestContext,
    *,
    label: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    normalized_label = _normalize_session_label(label)
    requested_session_key = (
        session_id or ""
    ).strip() or f"session_{uuid.uuid4().hex[:12]}"
    resolved_session_id = _resolve_or_create_workspace_runtime_session_id(
        ctx,
        session_key=requested_session_key,
        create_if_missing=True,
        title=normalized_label,
    )
    if not resolved_session_id:
        raise HTTPException(status_code=500, detail="Failed to create session")

    resolved_label = normalized_label
    payload_sandbox_key = sandbox_key_for_request(
        SandboxScope(
            workspace_id=ctx.workspace_id,
            lane="interactive_session",
            scope_id=resolved_session_id,
            adapter_key=None,
            network_enabled=False,
        )
    )
    transport = derive_workspace_session_transport_metadata(
        platform="webchat",
        session_id=resolved_session_id,
        session_key=resolved_session_id,
        platform_session_key=resolved_session_id,
        origin_user_id=ctx.user_id,
    )
    payload = create_workspace_session_log(
        ctx.hermes_home,
        session_id=resolved_session_id,
        title=resolved_label,
        source="api_server",
        platform="webchat",
        session_key=transport.platform_session_key,
        chat_id=transport.chat_id,
        thread_id=transport.thread_id,
        origin_user_id=transport.origin_user_id,
        workspace_id=ctx.workspace_id,
        sandbox_key=payload_sandbox_key,
        workspace_owner_id=ctx.workspace_id,
    )
    db = _workspace_session_db(ctx)
    try:
        from agents.webapi.agent_profile_market import selected_market_profile

        try:
            profile_name = selected_market_profile(ctx.hermes_home)
        except (OSError, ValueError):
            raise HTTPException(409, "Selected Agent Profile is unavailable") from None
        db.create_session(
            resolved_session_id,
            "api_server",
            **({"profile_name": profile_name} if profile_name else {}),
        )
        from agents.auth_db import get_workspace_config
        from agent.semantier_gateway import snapshot_auxiliary_assignments
        configuration = get_workspace_config(ctx.workspace_id)
        configured = configuration.get("model") or {}
        if isinstance(configured, dict) and configured.get("provider") == "semantier-cloud" and configured.get("organization_id") == ctx.organization_id and configured.get("account_id"):
            binding = {key:configured.get(key) for key in ("key_env","base_url","account_id","organization_id","capability_revision")}
            db.update_session_runtime_lock(resolved_session_id, model=configured.get("default"), provider="semantier-cloud",
                model_options={"semantier_cloud":binding, "semantier_auxiliary":snapshot_auxiliary_assignments(configuration)},route_source="raw_request",confirmed=True)

        if isinstance(configured,dict) and configured.get('provider') not in (None,'','auto','semantier-cloud') and configured.get('default'):
            db.update_session_runtime_lock(resolved_session_id,model=configured['default'],provider=configured['provider'],model_options={},route_source='raw_request',confirmed=True)

        if resolved_label:
            resolved_label = _set_unique_session_title(db, resolved_session_id, resolved_label)
    finally:
        db.close()
    if resolved_label != normalized_label:
        payload = update_workspace_session_title(
            ctx.hermes_home, resolved_session_id, resolved_label
        )
    return {
        "id": resolved_session_id,
        "session_id": resolved_session_id,
        "title": payload.get("title"),
        "display_name": payload.get("display_name"),
        "source": payload.get("source"),
        "started_at": _iso_timestamp_to_epoch_seconds(payload.get("session_start")),
        "last_active": _iso_timestamp_to_epoch_seconds(payload.get("last_updated")),
        "message_count": payload.get("message_count") or 0,
        "profile_name": profile_name,
    }


def _update_session_record(
    ctx: RequestContext,
    *,
    session_key: str,
    label: str | None = None,
) -> dict[str, Any]:
    resolved = _resolve_workspace_runtime_session_id(ctx, session_key)
    if not resolved:
        raise HTTPException(status_code=404, detail="Session not found")
    normalized_label = _normalize_session_label(label)
    payload = update_workspace_session_title(
        ctx.hermes_home, resolved, normalized_label
    )
    if payload is None:
        raise HTTPException(status_code=404, detail="Session not found")
    db = _workspace_session_db(ctx)
    try:
        db.create_session(resolved, str(payload.get("source") or "api_server"))
        resolved_label = _set_unique_session_title(db, resolved, normalized_label)
        if resolved_label != normalized_label:
            payload = update_workspace_session_title(ctx.hermes_home, resolved, resolved_label)
    finally:
        db.close()
    return {
        "id": resolved,
        "session_id": resolved,
        "title": payload.get("title"),
        "display_name": payload.get("display_name"),
        "source": payload.get("source"),
        "started_at": _iso_timestamp_to_epoch_seconds(payload.get("session_start")),
        "last_active": _iso_timestamp_to_epoch_seconds(payload.get("last_updated")),
        "message_count": payload.get("message_count") or 0,
    }


def _delete_session_record(ctx: RequestContext, session_key: str) -> None:
    resolved = _resolve_workspace_runtime_session_id(ctx, session_key)
    if not resolved:
        raise HTTPException(status_code=404, detail="Session not found")

    artifact_deleted = delete_workspace_session_log(ctx.hermes_home, resolved, exact=True)
    db_deleted = False
    db = _workspace_session_db(ctx)
    try:
        sessions_dir = ctx.hermes_home / "sessions"
        runtime_session_id = db.resolve_session_id(resolved)
        if runtime_session_id == resolved:
            db_deleted = bool(db.delete_session(resolved, sessions_dir=sessions_dir))
    finally:
        db.close()

    if artifact_deleted is None and not db_deleted:
        raise HTTPException(status_code=404, detail="Session not found")


def _scoped_pg_session_id(ctx: RequestContext, session_id: str) -> str:
    """Resolve an exact scoped identifier without legacy filesystem aliases."""
    requested = str(session_id or "").strip()
    if (not requested or "/" in requested or "\\" in requested
            or (":" in requested and not requested.startswith(_workspace_session_prefix(ctx)))):
        raise HTTPException(status_code=404, detail="Session not found")
    return _internal_session_id(requested, ctx)


@router.api_route(
    "/api/sessions",
    methods=["GET", "POST", "PATCH", "DELETE"],
)
async def api_sessions(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    sessionKey: str | None = Query(default=None),
    friendlyId: str | None = Query(default=None),
) -> Any:
    ctx = await run_in_threadpool(_require_authenticated_context, request)
    if request.method == "GET":
        def read_in_worker():
            payload = {
                "sessions": _list_workspace_sessions_primary(
                    ctx, limit=limit, offset=offset
                )
            }
            sessions = _workspace_session_records(payload, ctx)
            return {
                "sessions": sessions,
                "total": len(sessions),
                "limit": limit,
                "offset": offset,
            }
        return await run_in_threadpool(read_in_worker)
    if request.method == "POST":
        return await create_session(request)
    if request.method == "PATCH":
        return await rename_session(request)
    resolved = (sessionKey or "").strip() or (friendlyId or "").strip()
    if not resolved:
        raise HTTPException(status_code=400, detail="sessionKey required")
    _delete_session_record(ctx, resolved)
    return {"ok": True, "sessionKey": resolved}


@router.api_route(
    "/api/sessions/search",
    methods=["GET"],
)
async def api_sessions_search(
    request: Request,
    q: str = Query(default=""),
    limit: int = Query(default=20, ge=1, le=500),
) -> Any:
    ctx = _require_authenticated_context(request)
    from hermes_state_backend import postgres_enabled
    if postgres_enabled():
        db = _workspace_session_list_db(ctx)
        try:
            _ensure_repo_hermes_agent_on_path()
            from hermes_cli.web_routers.sessions import search_sessions_with_database
            payload = await search_sessions_with_database(q=q, limit=limit, db=db)
            if isinstance(payload, dict) and isinstance(payload.get('results'), list):
                payload['results'] = [row for row in payload['results'] if isinstance(row, dict)
                    and not db.development_session_creation_pending(str(row.get('session_id') or ''))]
        except Exception:
            raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None
        finally:
            db.close()
    else:
        _ensure_repo_hermes_agent_on_path()
        from hermes_cli.web_routers.sessions import search_sessions
        from hermes_constants import set_hermes_home_override,reset_hermes_home_override

        token=set_hermes_home_override(str(_session_runtime_home()))
        try:
            payload = await search_sessions(q=q, limit=limit)
        finally:
            reset_hermes_home_override(token)
    # Scope results to the authenticated workspace. Workspace-scoped session
    # ids carry a `{workspace_id}:` prefix; older unscoped ids are dropped
    # rather than leaked across tenants.
    prefix = _workspace_session_prefix(ctx)
    results = payload.get("results") if isinstance(payload, dict) else None
    if isinstance(results, list):
        scoped: list[dict[str, Any]] = []
        for row in results:
            if not isinstance(row, dict):
                continue
            sid = str(row.get("session_id") or "")
            if not sid.startswith(prefix):
                continue
            rewritten = dict(row)
            rewritten["session_id"] = _external_session_id(sid, ctx)
            scoped.append(rewritten)
        return {"results": scoped}
    return {"results": []}


@router.api_route(
    "/api/sessions/{session_id}",
    methods=["GET", "DELETE"],
)
async def api_session_detail(session_id: str, request: Request) -> Any:
    def execute_in_worker():
        ctx = _require_authenticated_context(request)
        if request.method == "DELETE":
            _delete_session_record(ctx, session_id)
            return {"ok": True}
        from hermes_state_backend import postgres_enabled
        if postgres_enabled():
            # Fresh scoped PG reads never consult legacy filesystem aliases.
            # A caller cannot select another workspace by embedding its prefix.
            requested = _scoped_pg_session_id(ctx, session_id)
            db = _workspace_session_list_db(ctx)
            try:
                detail = None if db.development_session_creation_pending(requested) else _get_workspace_session_detail_primary(ctx, requested, db=db)
            except Exception:
                raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None
            finally:
                db.close()
        else:
            detail = _get_workspace_session_detail_primary(
                ctx,
                _resolve_workspace_runtime_session_id(ctx, session_id),
            )
        if not isinstance(detail, dict):
            raise HTTPException(status_code=404, detail="Session not found")
        profile_name = str(detail.get("profile_name") or "").strip()
        if profile_name:
            from agents.webapi.agent_profile_market import effective_hosted_profile_binding

            try:
                detail["profileBinding"] = effective_hosted_profile_binding(
                    ctx.hermes_home, profile_name
                )
            except (OSError, PermissionError, ValueError):
                raise HTTPException(409, "Session Agent Profile binding is unavailable") from None
        return _rewrite_session_record_for_workspace(detail, ctx)
    return await run_in_threadpool(execute_in_worker)


@router.post("/api/sessions/import")
async def api_session_import(request: Request) -> Any:
    """Restore Runtime-issued ordinary backups into the same DEVELOPMENT scope."""
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured

    ctx = await run_in_threadpool(_require_authenticated_context, request)
    if (not scoped_development_sessiondb_configured()
            or os.environ.get("SEMANTIER_SESSIONDB_DEV_EXCLUSIVE_CREATE") != "1"):
        raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified")
    _enforce_rate_limit("session_create_user", request=request, ctx=ctx)
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 4 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Session backup exceeds the import limit")
        raw.extend(chunk)
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        raise HTTPException(status_code=400, detail="Invalid session backup") from None
    if not isinstance(body, dict) or set(body) != {"backups"} or not isinstance(body["backups"], list):
        raise HTTPException(status_code=400, detail="Invalid session backup")
    if not 1 <= len(body["backups"]) <= 50:
        raise HTTPException(status_code=400, detail="Invalid session backup count")
    return await run_in_threadpool(_import_scoped_development_backups, ctx, body["backups"])


def _import_scoped_development_backups(ctx, backups):
    from agents.auth_db import is_postgresql
    from agents.sessiondb_dev_backup import verify_backup_proof
    from agents.sessiondb_dev_selector import open_workspace_session_db

    try:
        if not is_postgresql():
            raise PermissionError("scoped import requires PostgreSQL identity")
        with open_workspace_session_db(ctx) as db:
            sessions = []
            for entry in backups:
                if not isinstance(entry, dict) or set(entry) != {"session", "proof"}:
                    raise HTTPException(status_code=400, detail="Invalid session backup")
                session = entry["session"]
                if not isinstance(session, dict):
                    raise HTTPException(status_code=400, detail="Invalid session backup")
                try:
                    verified = verify_backup_proof(session, entry["proof"], scope=db.scope, user_id=ctx.user_id)
                except (ValueError, RecursionError):
                    verified = False
                if not verified:
                    raise HTTPException(status_code=403, detail="Session backup proof mismatch")
                sid = session.get("id")
                if (not isinstance(sid, str)
                        or not re.fullmatch(re.escape(_workspace_session_prefix(ctx)) + r"session_[0-9a-f]{12}", sid)
                        or session.get("user_id") != ctx.user_id or session.get("source") != "api_server"
                        or session.get("parent_session_id") is not None or session.get("origin_json") is not None):
                    raise HTTPException(status_code=422, detail="Session backup requires lineage or ownership reconciliation")
                sessions.append(session)
            try:
                result = db.import_sessions(sessions, require_complete=True)
            except ValueError:
                raise HTTPException(status_code=409, detail="Session backup conflicts with retained history") from None
            if not result["ok"]:
                raise HTTPException(status_code=422, detail="Session backup could not be restored")
            return {**result, "imported_ids": [_external_session_id(sid, ctx) for sid in result["imported_ids"]]}
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None


@router.get("/api/sessions/{session_id}/export")
async def api_session_export(session_id: str, request: Request) -> Any:
    """Export an exact session from the authenticated DEVELOPMENT store."""
    def read_export():
        from hermes_state_backend import postgres_enabled

        ctx = _require_authenticated_context(request)
        if not postgres_enabled():
            raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified")
        sid = _scoped_pg_session_id(ctx, session_id)
        db = _workspace_session_list_db(ctx)
        try:
            from agents.sessiondb_dev_execution import require_no_pending_api_continuation

            limit = 5000
            payload = db.read_development_export(sid, message_limit=limit + 1)
            if payload is None:
                raise HTTPException(status_code=404, detail="Session not found")
            require_no_pending_api_continuation(ctx, db, sid)
            if len(payload["messages"]) > limit:
                raise HTTPException(status_code=413, detail="Session export exceeds the message limit")
            from fastapi.encoders import jsonable_encoder
            from agents.sessiondb_dev_backup import backup_proof

            payload = jsonable_encoder(payload)
            proof = backup_proof(payload, scope=db.scope, user_id=ctx.user_id)
            headers = {"X-Semantier-Session-Backup-Proof": proof} if proof else None
            return JSONResponse(payload, headers=headers)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None
        finally:
            db.close()

    return await run_in_threadpool(read_export)


@router.get("/api/sessions/{session_id}/memory-snapshot")
async def api_session_memory_snapshot(session_id: str, request: Request) -> Any:
    ctx = _require_authenticated_context(request)
    runtime_session_id = _resolve_workspace_runtime_session_id(ctx, session_id)
    if not runtime_session_id:
        raise HTTPException(status_code=404, detail="Session not found")

    db = _workspace_session_db(ctx)
    try:
        session = db.get_session(runtime_session_id)
        messages = db.get_messages(runtime_session_id)
    finally:
        db.close()
    if not isinstance(session, dict):
        raise HTTPException(status_code=404, detail="Session not found")

    snapshots = _extract_session_memory_snapshots(session.get("system_prompt"))
    snapshots.extend(_extract_session_search_memory_snapshots(messages))
    return {
        "session_id": _external_session_id(runtime_session_id, ctx),
        "sessionKey": _external_session_id(runtime_session_id, ctx),
        "snapshots": snapshots,
    }




@router.api_route(
    "/api/sessions/{session_id}/latest-descendant",
    methods=["GET"],
)
async def api_session_latest_descendant(session_id: str, request: Request) -> Any:
    def resolve():
        from hermes_state_backend import postgres_enabled

        ctx = _require_authenticated_context(request)
        if postgres_enabled():
            runtime_session_id = _scoped_pg_session_id(ctx, session_id)
            db = _workspace_session_list_db(ctx)
            try:
                result = _get_workspace_session_latest_descendant_primary(ctx, runtime_session_id, db=db)
            except Exception:
                raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None
            finally:
                db.close()
        else:
            runtime_session_id = _resolve_workspace_runtime_session_id(ctx, session_id)
            if not runtime_session_id.startswith(_workspace_session_prefix(ctx)):
                raise HTTPException(status_code=404, detail="Session not found")
            result = _get_workspace_session_latest_descendant_primary(ctx, runtime_session_id)
        return ctx, runtime_session_id, result

    ctx, runtime_session_id, resolved = await run_in_threadpool(resolve)
    if resolved is None:
        raise HTTPException(status_code=404, detail="Session not found")
    latest, path = resolved
    return {
        "requested_session_id": _external_session_id(
            path[0] if path else runtime_session_id, ctx
        ),
        "session_id": _external_session_id(latest, ctx),
        "path": [_external_session_id(item, ctx) for item in path],
        "changed": bool(path and latest != path[0]),
    }


def _require_worker_workspace(request: Request, ctx: RequestContext) -> None:
    """Reject a stale client scope before opening its Cloud store."""
    for name, expected in (
        ("user-id", ctx.user_id), ("workspace-id", ctx.workspace_id),
        ("organization-id", ctx.organization_id),
    ):
        values = request.headers.getlist("x-semantier-" + name)
        if values and values != [expected]:
            raise HTTPException(403, "cloud_worker_workspace_changed")


def _cloud_worker_launch_selection(session: dict, ctx: RequestContext) -> dict:
    from hermes_state_sessions import _parse_model_config

    lock = _parse_model_config(session.get("model_config")).get("browser_model_lock")
    options = lock.get("model_options") if isinstance(lock, dict) else None
    binding = options.get("semantier_cloud") if isinstance(options, dict) else None
    if (not isinstance(binding, dict) or lock.get("confirmed") is not True
            or binding.get("organization_id") != ctx.organization_id
            or lock.get("model") != session.get("model")):
        raise HTTPException(409, "cloud_worker_confirmed_model_required")
    selection = {"model": lock.get("model"), "account_id": binding.get("account_id"),
                 "revision": binding.get("capability_revision")}
    if any(not isinstance(value, str) or not value for value in selection.values()):
        raise HTTPException(409, "cloud_worker_confirmed_model_required")
    return selection


@router.post("/api/sessions/{session_id}/worker-assignment")
async def api_session_worker_assignment(session_id: str, request: Request) -> Any:
    """Admit a worker for the current user's ordinary Cloud conversation."""
    from agents.webapi.deps import require_hosted_csrf
    from agents.sessiondb_dev_selector import open_workspace_session_db
    from hermes_state_runtime import RuntimeStoreError, admit_cloud_worker_execution

    ctx = await run_in_threadpool(_require_authenticated_context, request)
    require_hosted_csrf(request)
    _require_worker_workspace(request, ctx)
    runtime_session_id = _scoped_pg_session_id(ctx, session_id)
    if not _scoped_development_sessiondb_enabled():
        raise HTTPException(503, "cloud_sessiondb_isolation_unqualified")

    claims = request.headers.getlist("x-semantier-worker-claim")
    assignments = request.headers.getlist("x-semantier-worker-execution")
    if (len(claims) != 1 or not re.fullmatch(r"[A-Za-z0-9_-]{43}", claims[0])
            or len(assignments) != 1 or not re.fullmatch(r"[a-f0-9]{32}", assignments[0])):
        raise HTTPException(400, "invalid_worker_assignment")

    local_turn = request.headers.getlist("x-semantier-worker-local-turn")
    if local_turn not in ([], ["1"]):
        raise HTTPException(400, "invalid_worker_assignment")

    def admit():
        try:
            with open_workspace_session_db(ctx) as db:
                if db.development_session_creation_pending(runtime_session_id):
                    raise HTTPException(409, "worker_session_pending")
                return admit_cloud_worker_execution(
                    db, session_id=runtime_session_id, execution_id="cloud:" + assignments[0],
                    adoption_secret=claims[0], user_id=ctx.user_id,
                    project_launch=(lambda session: _cloud_worker_launch_selection(session, ctx)) if local_turn else None,
                )
        except PermissionError:
            raise HTTPException(403, "worker_assignment_denied") from None
        except RuntimeStoreError as error:
            if error.reason in {"not_found", "permission_denied"}:
                raise HTTPException(403, "worker_assignment_denied") from None
            raise HTTPException(409, error.reason) from None

    return JSONResponse(await run_in_threadpool(admit), headers={"Cache-Control": "no-store"})


@router.get("/api/sessions/{session_id}/worker-completion/{execution_ref}")
async def api_session_worker_completion(session_id: str, execution_ref: str, request: Request) -> Any:
    """Recover the previous result through the signed Workspace read boundary."""
    from agents.sessiondb_dev_selector import open_workspace_session_db
    from hermes_state_runtime import RuntimeStoreError, read_cloud_worker_completion

    ctx = await run_in_threadpool(_require_authenticated_context, request)
    _require_worker_workspace(request, ctx)
    runtime_session_id = _scoped_pg_session_id(ctx, session_id)
    if not _scoped_development_sessiondb_enabled():
        raise HTTPException(503, "cloud_sessiondb_isolation_unqualified")
    if not re.fullmatch(r"[a-f0-9]{32}", execution_ref):
        raise HTTPException(404, "cloud_turn_not_found")

    def read():
        try:
            with open_workspace_session_db(ctx, read_only=True) as db:
                completion = read_cloud_worker_completion(
                    db, execution_id="cloud:" + execution_ref, session_id=runtime_session_id, user_id=ctx.user_id,
                )
        except PermissionError:
            raise HTTPException(403, "worker_assignment_denied") from None
        except RuntimeStoreError as error:
            if error.reason in {"not_found", "permission_denied"}:
                raise HTTPException(404, "cloud_turn_not_found") from None
            raise HTTPException(409, "cloud_turn_not_recoverable") from None
        if completion is None:
            raise HTTPException(404, "cloud_turn_not_found")
        return completion

    return JSONResponse(await run_in_threadpool(read), headers={"Cache-Control": "no-store"})


@router.post("/api/sessions/{session_id}/worker-receipts")
async def api_session_worker_receipt(session_id: str, request: Request) -> Any:
    """Use the native receipt transaction for a previously admitted worker."""
    from agents.webapi.deps import require_hosted_csrf
    from hermes_state_errors import CompressionSessionBusyError, SessionActiveWriteGuardError, SessionTurnLeaseLostError
    from hermes_state_runtime import RuntimeStoreError, mutate_worker_execution

    ctx = await run_in_threadpool(_require_authenticated_context, request)
    require_hosted_csrf(request)
    _require_worker_workspace(request, ctx)
    runtime_session_id = _scoped_pg_session_id(ctx, session_id)
    if not _scoped_development_sessiondb_enabled():
        raise HTTPException(503, "cloud_sessiondb_isolation_unqualified")

    claims = request.headers.getlist("x-semantier-worker-claim")
    if len(claims) != 1 or not 16 <= len(claims[0]) <= 1024:
        raise HTTPException(403, "worker_claim_required")

    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 4 * 1024 * 1024:
            raise HTTPException(413, "worker_receipt_too_large")
        raw.extend(chunk)
    try:
        command = json.loads(raw)
    except (ValueError, RecursionError):
        raise HTTPException(400, "invalid_worker_receipt") from None
    if not isinstance(command, dict) or set(command) != {
        "epoch", "execution_id", "generation", "sequence", "operation", "payload",
    }:
        raise HTTPException(400, "invalid_worker_receipt")
    if not isinstance(command["execution_id"], str) or not 1 <= len(command["execution_id"]) <= 1024:
        raise HTTPException(400, "invalid_worker_receipt")

    def persist():
        from agents.sessiondb_dev_selector import open_workspace_session_db

        try:
            with open_workspace_session_db(ctx) as db:
                return mutate_worker_execution(
                    db, session_id=runtime_session_id, adoption_secret=claims[0], **command,
                )
        except PermissionError:
            raise HTTPException(403, "worker_assignment_denied") from None
        except (CompressionSessionBusyError, SessionActiveWriteGuardError, SessionTurnLeaseLostError):
            raise HTTPException(409, "session_busy") from None
        except RuntimeStoreError as error:
            if error.reason in {"not_found", "permission_denied"}:
                raise HTTPException(403, "worker_assignment_denied") from None
            if error.reason == "invalid_params":
                raise HTTPException(400, "invalid_worker_receipt") from None
            raise HTTPException(409, error.reason) from None

    return JSONResponse(await run_in_threadpool(persist), headers={"Cache-Control": "no-store"})


@router.api_route(
    "/api/sessions/{session_id}/messages",
    methods=["GET"],
)
async def api_session_messages(
    session_id: str,
    request: Request,
    limit: int | None = Query(default=None, ge=0),
    offset: int = Query(default=0, ge=0),
    order: str | None = Query(default=None),
    after_id: int | None = Query(default=None, ge=0),
) -> Any:
    if order not in (None, "oldest", "latest"):
        raise HTTPException(
            status_code=400,
            detail="order must be one of: oldest, latest",
        )
    if after_id is not None and (offset or order == "latest"):
        raise HTTPException(status_code=400, detail="after_id requires oldest paging without offset")
    default_page = limit is None
    page_limit = 500 if limit is None else min(limit, 500)
    latest_page = after_id is None and (order == "latest" or (order is None and default_page))
    from hermes_state_backend import postgres_enabled
    if postgres_enabled():
        def read_scoped():
            ctx = _require_authenticated_context(request)
            runtime_session_id = _scoped_pg_session_id(ctx, session_id)
            from agents.sessiondb_dev_execution import PendingContinuationUnqualified
            db = None
            failure_stage = "reader_selection"
            try:
                from agents.sessiondb_dev_selector import open_workspace_session_db
                from agents.sessiondb_direct_history import read_with_continuation

                db = open_workspace_session_db(ctx, history_worker=True)
                failure_stage = "direct_history"

                def read_messages():
                    if (db.development_session_creation_pending(runtime_session_id)
                            or db.get_session(runtime_session_id) is None):
                        return None, runtime_session_id
                    rows = db.get_messages(
                        runtime_session_id, limit=page_limit, offset=offset,
                        latest=latest_page, include_ancestors=False,
                        **({"after_id": after_id} if after_id is not None else {}),
                    )
                    if rows:
                        sequence_by_row = {
                            row_id: position
                            for position, row_id in enumerate(db.get_active_message_ids(runtime_session_id), 1)
                        }
                        for row in rows:
                            row_id = row["id"]
                            row["message_id"] = str(row_id)
                            row["message_sequence"] = sequence_by_row[row_id]
                    return rows, runtime_session_id

                rows = read_with_continuation(ctx, db, read_messages)
                if rows is None:
                    return ctx, None
                failure_stage = "workspace_projection"
                return ctx, (runtime_session_id, [_db_message_to_workspace_message(row) for row in rows])
            except HTTPException:
                raise
            except PendingContinuationUnqualified:
                raise HTTPException(status_code=503, detail="cloud_sessiondb_continuation_recovery_unqualified") from None
            except Exception as error:
                logging.getLogger(__name__).warning(
                    "Scoped Main history failed stage=%s category=%s", failure_stage, type(error).__name__,
                )
                raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None
            finally:
                if db is not None:
                    db.close()
        ctx, payload = await run_in_threadpool(read_scoped)
    else:
        def context_in_worker():
            ctx = _require_authenticated_context(request)
            return ctx, _resolve_workspace_runtime_session_id(ctx, session_id)
        ctx, runtime_session_id = await run_in_threadpool(context_in_worker)
        from agents.hermes_embedded_api import recover_authenticated_api_session
        try:
            await recover_authenticated_api_session(ctx, runtime_session_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        payload = await run_in_threadpool(_get_workspace_session_messages_primary,
            ctx,
            runtime_session_id,
            limit=page_limit,
            offset=offset,
            latest=latest_page,
            **({"after_id": after_id} if after_id is not None else {}),
        )
    if payload is None:
        raise HTTPException(status_code=404, detail="Session not found")
    response_session_id, messages = payload
    rewritten = {
        "session_id": response_session_id,
        "messages": messages,
        "pagination": {
            "limit": page_limit,
            "offset": offset,
            "order": "latest" if latest_page else "oldest",
            "next_cursor": str(max((int(item["id"]) for item in messages), default=after_id or 0)),
            "has_more": page_limit > 0 and len(messages) == page_limit,
            "returned": len(messages),
        },
    }
    rewritten["session_id"] = _external_session_id(
        response_session_id,
        ctx,
    )
    return rewritten


def _run_explicit_chat_tool(
    ctx: RequestContext, session_id: str, message: str, action: dict
) -> dict:
    """An authenticated explicit action invokes the registered tool without a model turn."""
    if not ctx.authenticated:
        raise HTTPException(401, "Authentication required")
    if not isinstance(action, dict):
        raise HTTPException(400, "Explicit chat tool unavailable")
    tool_name = action.get("name")
    toolset_by_name = {
        "screen_resumes": "auto_resume_screening",
        "form_knowledge_candidate": "knowledge_formation",
        "read_knowledge_candidate": "knowledge_formation",
    }
    toolset = toolset_by_name.get(tool_name)
    if toolset is None:
        raise HTTPException(400, "Explicit chat tool unavailable")
    args = action.get("arguments")
    if not isinstance(args, dict):
        raise HTTPException(400, "Explicit chat tool arguments required")
    if tool_name == "screen_resumes" and args.get("mode") != "lineage_v1":
        raise HTTPException(400, "Explicit screening requires lineage_v1")
    runtime_id = _resolve_workspace_runtime_session_id(ctx, session_id)
    if not runtime_id:
        raise HTTPException(404, "Session not found")
    from agents.launcher import _load_db_workspace_config

    config = _load_db_workspace_config(ctx.workspace_id)
    plugins = config.get("plugins") or {}
    toolsets = (config.get("platform_toolsets") or {}).get("api_server") or []
    if (
        toolset not in (plugins.get("enabled") or [])
        or toolset in (plugins.get("disabled") or [])
        or toolset not in toolsets
    ):
        raise HTTPException(503, "Explicit tool not enabled for this workspace")
    _ensure_repo_hermes_agent_on_path()
    from runtime_paths import bind_workspace_session_env
    from gateway.execution_boundary import bind_execution_boundary
    from gateway.session_context import set_session_vars, clear_session_vars
    from model_tools import handle_function_call
    from agents.governed_tool_context import bind_authenticated_tool_context
    call_id = "explicit-" + uuid.uuid4().hex
    boundary = _session_execution_boundary(ctx, session_id=runtime_id)
    with (
        bind_execution_boundary(boundary),
        bind_workspace_session_env(ctx.hermes_home, runtime_id),
    ):
        tokens = set_session_vars(
            platform="api_server",
            source="webchat",
            user_id=ctx.user_id,
            workspace_owner_id=ctx.workspace_id,
            session_id=runtime_id,
            session_key=runtime_id,
            hermes_home=str(ctx.hermes_home),
            async_delivery=False,
        )
        try:
            with bind_authenticated_tool_context(ctx):
                output = handle_function_call(
                    tool_name,
                    args,
                    session_id=runtime_id,
                    task_id=runtime_id,
                    tool_call_id=call_id,
                    user_task=message,
                    enabled_tools=[tool_name],
                    enabled_toolsets=[toolset],
                )
        finally:
            clear_session_vars(tokens)
    db = _workspace_session_db(ctx)
    try:
        db.append_messages_batch(
            runtime_id,
            [
                {"role": "user", "content": message},
                {
                    "role": "tool",
                    "tool_name": tool_name,
                    "tool_call_id": call_id,
                    "content": output,
                    "display_kind": "explicit_tool_result",
                    "display_metadata": {
                        "invocation": "user_explicit",
                        "model_ran": False,
                    },
                },
            ],
        )
    finally:
        db.close()
    return {
        "ok": True,
        "session_id": _external_session_id(runtime_id, ctx),
        "tool_result": json.loads(output),
        "model_ran": False,
    }

def _scoped_workspace_text_turn_enabled():
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured

    return (os.environ.get("SEMANTIER_SESSIONDB_DEV_WORKSPACE_TURN") == "1"
            and scoped_development_sessiondb_configured())


def _require_scoped_followup_desktop(request, ctx, raw_message):
    if os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") == "1" and raw_message.split()[:1] == ["/followup"]:
        from agents.webapi.wingman_routes import _expect_desktop_scope

        _expect_desktop_scope(request, ctx)


def _main_arming_authority(request, message):
    from agents.persistent_work_command import is_arm_command

    if not is_arm_command(message):
        return None
    if not _scoped_workspace_text_turn_enabled() or os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") != "1":
        raise HTTPException(503, "Signed scheduled Wingman work unavailable")
    from agents.webapi.wingman_identity import main_arming_issuer

    return main_arming_issuer(request)


async def _run_scoped_workspace_text_turn(
    ctx, session_id, body, request_metadata, *, composer=False, on_delta=None, arming_issuer=None, request=None,
    workbench_context_json=None, tender_journey_selection=None,
):
    from agents.chat_execution_transport import run_scoped_workspace_turn
    from agents.task_process_boundary import scoped_runtime_credentials_protected

    if not scoped_runtime_credentials_protected():
        raise HTTPException(503, "cloud_sessiondb_isolation_unqualified")
    fields = {"message", "requestIdentity", "requestHash"}
    decision_context = None
    if "decision_context" in body and not composer:
        from contracts.decision_trajectory_projection import ContinuationBridgeRequest, TenderSameSessionContinuationV1
        from contracts.ontology_building import ArtifactPinV1
        from contracts.runtime_context_reconstruction import ResourceBoundsV1
        from pydantic import ValidationError

        decision_context = body["decision_context"]
        if isinstance(decision_context, dict) and decision_context.get("mode") == "TENDER_SAME_SESSION_CONTINUATION":
            try:
                decision_context = TenderSameSessionContinuationV1.model_validate(decision_context)
            except ValidationError as exc:
                raise HTTPException(400, "Invalid Decision Context selection") from exc
        elif isinstance(decision_context, dict) and set(decision_context) in (
            {"context_graph", "bounds"},
            {"context_graph", "bounds", "assertion_ids"},
        ):
            try:
                context_pin = ArtifactPinV1.model_validate(decision_context["context_graph"])
                ResourceBoundsV1.model_validate(decision_context["bounds"])
            except ValidationError as exc:
                raise HTTPException(400, "Invalid Decision Context selection") from exc
            if context_pin.artifact_kind != "context_graph":
                raise HTTPException(400, "Invalid Decision Context selection")
            if "assertion_ids" in decision_context:
                assertion_ids = decision_context["assertion_ids"]
                if not isinstance(assertion_ids, list) or not assertion_ids or any(
                    not isinstance(item, str) or not item for item in assertion_ids
                ) or len(set(assertion_ids)) != len(assertion_ids):
                    raise HTTPException(400, "Invalid Decision Context assertion selection")
        elif isinstance(decision_context, dict) and set(decision_context) in (
            {"parent_bases", "bounds"},
            {"parent_bases", "bounds", "bridge"},
        ):
            try:
                parent_pins = tuple(ArtifactPinV1.model_validate(pin) for pin in decision_context["parent_bases"])
                ResourceBoundsV1.model_validate(decision_context["bounds"])
                if "bridge" in decision_context:
                    ContinuationBridgeRequest.model_validate(decision_context["bridge"])
            except (ValidationError, TypeError) as exc:
                raise HTTPException(400, "Invalid Decision Context selection") from exc
            if (len(parent_pins) < 2 or len(parent_pins) > 8
                    or any(pin.artifact_kind != "semantic_continuation_basis" for pin in parent_pins)):
                raise HTTPException(400, "Invalid Decision Context selection")
        else:
            try:
                decision_context = ArtifactPinV1.model_validate(decision_context)
            except ValidationError as exc:
                raise HTTPException(400, "Invalid Decision Context selection") from exc
            if decision_context.artifact_kind != "continuation_working_context_formation":
                raise HTTPException(400, "Invalid Decision Context selection")
        selection_bytes = (decision_context.model_dump_json().encode("utf-8")
                           if isinstance(decision_context, (ArtifactPinV1, TenderSameSessionContinuationV1))
                           else json.dumps(decision_context, ensure_ascii=False).encode("utf-8"))
        if len(selection_bytes) > 256_000:
            raise HTTPException(413, "Decision Context selection exceeds the request allowance")
        fields.add("decision_context")
    expected_model = None
    branch_selection = None
    workbench_page = False
    if composer:
        fields.update(("model", "presentation_context", "system_message"))
        # Workspace serializes its default thinking level in this legacy field.
        # Custom system instructions and explicit non-default modes are outside this turn.
        if body.get("system_message") not in (None, "low"):
            raise HTTPException(400, "Unsupported Composer thinking mode")
        expected_model = body.get("model")
        if expected_model is not None and (
            not isinstance(expected_model, str) or not expected_model or len(expected_model) > 200
        ):
            raise HTTPException(400, "Invalid Composer model assertion")
        page = body.get("presentation_context")
        workbench_page = isinstance(page, dict) and page.get("path") == "/desktop/interaction-workbench"
        if page is not None and (
            not isinstance(page, dict)
            or set(page) != {"path", "search"}
            or page.get("path") not in ("/chat/new", f"/chat/{session_id}", "/desktop/interaction-workbench")
            or page.get("search") != ""
        ):
            raise HTTPException(400, "Unsupported Composer presentation context")
        if "knowledge_workbench_context" in body:
            selection = body["knowledge_workbench_context"]
            if (not workbench_page or not isinstance(selection, dict)
                    or selection.get("schemaVersion") != "knowledge_workbench_context.v4"
                    or workbench_context_json is None):
                raise HTTPException(400, "Unsupported Composer workbench selection")
            if len(workbench_context_json.encode("utf-8")) > 256_000:
                raise HTTPException(413, "Composer workbench selection exceeds the request allowance")
            fields.add("knowledge_workbench_context")
        if "interaction_branch" in body:
            branch_selection = body["interaction_branch"]
            if (
                not workbench_page or not isinstance(branch_selection, dict)
                or set(branch_selection) != {"sessionKey", "messageId", "sequence", "branchId"}
                or branch_selection["sessionKey"] != session_id
                or not isinstance(branch_selection["messageId"], str)
                or not re.fullmatch(r"[1-9][0-9]{0,15}", branch_selection["messageId"])
                or type(branch_selection["sequence"]) is not int
                or not 1 <= branch_selection["sequence"] <= 2**31 - 1
                or not isinstance(branch_selection["branchId"], str)
                or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", branch_selection["branchId"])
            ):
                raise HTTPException(400, "Invalid Workbench branch selection")
            fields.add("interaction_branch")
        if tender_journey_selection is not None:
            fields.add("tender_journey_context")
    if (set(body) - fields or not request_metadata
            or len(body["message"]) > 12000):
        raise HTTPException(400, "Scoped Workspace chat requires bounded text and request identity")
    internal = _scoped_pg_session_id(ctx, session_id)
    request_id = request_metadata["durable_request_id"]
    hosted = (
        os.environ.get("SEMANTIER_HOSTED_CORE_EXECUTION") == "1"
        and not is_release_smoke_request(request_id)
        and body["message"].split()[:1] != ["/followup"]
        and arming_issuer is None
    )
    if decision_context is not None and (not hosted or body["message"].lstrip().startswith("/")):
        raise HTTPException(400, "Decision Context requires protected hosted Chat")
    if (workbench_context_json is not None or branch_selection is not None) and (
        not hosted or body["message"].lstrip().startswith("/")
    ):
        raise HTTPException(400, "Workbench selection requires protected hosted Chat")
    if tender_journey_selection is not None and (
        not hosted or body["message"].lstrip().startswith("/")
        or decision_context is not None or workbench_context_json is not None or branch_selection is not None
    ):
        raise HTTPException(400, "Tender correction requires its own protected hosted turn")
    if hosted:
        from agents.hosted_core_execution import dispatch_main_chat

        data = await dispatch_main_chat(
            request, ctx, internal, request_id, body["message"], expected_model=expected_model,
            on_delta=on_delta,
            **({"decision_context": decision_context} if decision_context is not None else {}),
            **({"workbench_context": workbench_context_json} if workbench_context_json is not None else {}),
            **({"branch_selection": branch_selection} if branch_selection is not None else {}),
            **({"workbench_suggestions": True} if workbench_page and tender_journey_selection is None
               and not body["message"].lstrip().startswith("/") else {}),
            **({"tender_journey_selection": tender_journey_selection} if tender_journey_selection is not None else {}),
        )
        return internal, data
    try:
        data = await run_scoped_workspace_turn(
            ctx, internal, body["message"], request_metadata["durable_request_id"],
            expected_model=expected_model, on_delta=on_delta,
            **({"arming_issuer": arming_issuer} if arming_issuer is not None else {}),
        )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "Scoped Workspace chat unavailable") from None
    return internal, data


async def _tender_presend(ctx, session_id, request, body):
    from agents.hosted_core_execution import dispatch_main_chat
    from agents.task_process_boundary import scoped_runtime_credentials_protected
    from contracts.tender_journey import TenderJourneyChatSelectionV1

    if (os.environ.get("SEMANTIER_HOSTED_CORE_EXECUTION") != "1"
            or os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") != "1"
            or not _scoped_workspace_text_turn_enabled()
            or not scoped_runtime_credentials_protected()):
        raise HTTPException(503, "Protected DEVELOPMENT Tender pre-send unavailable")
    message, model, revision = (body.get(key) for key in ("message", "model", "tender_presend_revision"))
    if (set(body) - {"message", "model", "requestIdentity", "requestHash", "tender_journey_context",
                    "tender_presend_revision"}
            or not isinstance(message, str) or not message.strip() or len(message) > 12000
            or message.lstrip().startswith("/") or not isinstance(model, str) or not 0 < len(model) <= 200
            or type(revision) is not int or revision < 0):
        raise HTTPException(400, "Invalid selected Tender pre-send request")
    try:
        selection = TenderJourneyChatSelectionV1.model_validate(body.get("tender_journey_context"))
        identity = durable_request_metadata(body.get("requestIdentity"), message, body.get("requestHash"))
        if selection.transition_id is not None or not identity or is_release_smoke_request(identity["durable_request_id"]):
            raise ValueError("current Tender selection and request identity required")
    except ValueError as exc:
        raise HTTPException(400, "Invalid selected Tender pre-send request") from exc
    return await dispatch_main_chat(
        request, ctx, _scoped_pg_session_id(ctx, session_id), identity["durable_request_id"], message,
        expected_model=model, tender_journey_selection=selection, tender_presend_revision=revision,
    )


@router.post("/api/sessions/{session_id}/chat")
async def api_session_chat(session_id: str, request: Request) -> Any:
    ctx = _require_authenticated_context(request)
    _enforce_rate_limit("chat_user", request=request, ctx=ctx)
    _enforce_rate_limit(
        "chat_tenant",
        request=request,
        ctx=ctx,
        subject=str(ctx.organization_id or ctx.workspace_id),
    )
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    if "tender_presend_revision" in body:
        return await _tender_presend(ctx, session_id, request, body)

    if "decision_context" in body and (
        not _scoped_workspace_text_turn_enabled() or "tool_action" in body
        or body.get("runtime_expert") or str(body.get("message", "")).lstrip().startswith("/")
    ):
        raise HTTPException(400, "Decision Context requires protected hosted Chat")

    if ('source_evidence_context' in body or 'source_page_images' in body) and ('tool_action' in body or body.get('runtime_expert') is True):
        raise HTTPException(status_code=400, detail='source selection requires nonstream Chat')

    if 'images' in body:
        raise HTTPException(400, 'raw images are unsupported; select registered source_page_images')

    workbench_context_json = _resolve_workbench_context_hint(
        ctx, body.get("knowledge_workbench_context")
    )

    raw_message = body.get("message")
    message = raw_message.strip() if isinstance(raw_message, str) else ""
    if not message:
        raise HTTPException(status_code=400, detail="message required")

    if ('source_evidence_context' in body or 'source_page_images' in body) and message.split(maxsplit=1)[0:1] == ['/skills']:
        raise HTTPException(status_code=400, detail='source selection requires nonstream Chat')

    from services.learning_review_commands import maybe_learning_review_command
    review = maybe_learning_review_command(ctx, message, body.get("requestIdentity"))
    if review is not None:
        if 'source_evidence_context' in body or 'source_page_images' in body:
            raise HTTPException(status_code=400, detail='source selection requires nonstream Chat')
        return review

    try:
        request_metadata = durable_request_metadata(body.get("requestIdentity"), raw_message, body.get("requestHash"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    arming_issuer = _main_arming_authority(request, raw_message)
    if "tool_action" in body and arming_issuer is not None:
        raise HTTPException(400, "Scheduled Wingman arming requires a Main command")
    if "tool_action" in body:
        return _run_explicit_chat_tool(ctx, session_id, message, body["tool_action"])

    if _scoped_workspace_text_turn_enabled():
        if (is_release_smoke_request(request_metadata.get("durable_request_id"))
                and os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") != "1"):
            raise HTTPException(503, "Protected release smoke transport unavailable")
        _require_scoped_followup_desktop(request, ctx, raw_message)
        internal, data = await _run_scoped_workspace_text_turn(
            ctx, session_id, body, request_metadata, arming_issuer=arming_issuer, request=request,
        )
        external = _external_session_id(internal, ctx)
        return {
            "ok": True, "session_id": external, "run_id": external,
            "message": data["choices"][0]["message"]["content"], "usage": data.get("usage"),
            **{key: data[key] for key in ("continuation_basis", "decision_context_formation")
               if isinstance(data.get(key), dict)},
        }

    if is_release_smoke_request(request_metadata.get("durable_request_id")):
        raise HTTPException(503, "Protected release smoke transport unavailable")

    require_qualified_chat_transport()
    _require_managed_conversation(ctx, session_id)
    raw_model = body.get("model")
    model = (
        raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
    )
    runtime_expert_result = await _maybe_run_tender_runtime_expert(
        ctx=ctx,
        parent_session_id=session_id,
        message=message,
        model=model,
        context_json=workbench_context_json,
        enabled=body.get("runtime_expert") is True,
    )
    if runtime_expert_result is not None:
        return runtime_expert_result
    raw_system = body.get("system_message")
    requested_system_message = (
        raw_system.strip()
        if isinstance(raw_system, str) and raw_system.strip()
        else None
    )
    system_message = _merge_system_message(
        ctx,
        user_message=message,
        requested_system_message=requested_system_message,
    )
    system_message = _append_workbench_context(system_message, workbench_context_json)

    _prepare_governed_analytics_context(ctx, user_message=message)
    if 'source_evidence_context' in body or 'source_page_images' in body:
        internal_session_id = _resolve_workspace_runtime_session_id(ctx, session_id)
        if not internal_session_id:
            raise HTTPException(status_code=404, detail='Session not found')
    else:
        internal_session_id = _ensure_runtime_session_hydrated(ctx, session_id)
    expanded_message, _expanded_skill = _expand_web_skill_slash_command(
        ctx,
        session_id=internal_session_id,
        message=message,
    )
    from agents.wiki_task_runtime import prepare_wiki_task
    expanded_message = prepare_wiki_task(ctx, internal_session_id, _expanded_skill, expanded_message)
    system_message = _with_cron_error_followup_context(
        ctx,
        session_id=internal_session_id,
        user_message=message,
        system_message=system_message,
    )
    if ctx.organization_id:
        reconcile_retained_context_items(context=ctx)
    selected_evidence = None
    source_context = None
    if 'source_evidence_context' in body:
        from agents.webapi.evidence_routes import resolve_chat_evidence_selection
        selected_evidence = resolve_chat_evidence_selection(ctx, session_id, body['source_evidence_context'])
        as_of = body.get('asOf')
        if as_of is not None:
            if not isinstance(as_of, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?)?', as_of):
                raise HTTPException(status_code=400, detail='invalid asOf')
            try:
                datetime.fromisoformat(as_of.replace('Z', '+00:00'))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail='invalid asOf') from exc
        source_context = json.dumps({'asOf': as_of, 'sourceEvidence': [
            {key: value for key, value in item.items() if key != 'reference'}
            for item in selected_evidence]}, ensure_ascii=False, indent=2)
    image_records = None
    chat_kwargs = {}
    if 'source_page_images' in body:
        import yaml
        try:
            config = yaml.safe_load((Path(ctx.hermes_home) / 'config.yaml').read_text()) or {}
            selected_model = model or config.get('model', {}).get('default')
            if (not selected_model or selected_model != config.get('model', {}).get('default')
                    or config.get('model', {}).get('supports_vision') is not True):
                raise ValueError('native image capability not configured for selected model')
        except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
            raise HTTPException(409, 'native source images require a configured vision model') from exc
        from agents.webapi.evidence_routes import resolve_chat_source_page_images
        image_parts, image_records = resolve_chat_source_page_images(ctx, session_id, body['source_page_images'])
        chat_kwargs['source_image_parts'] = image_parts
        # Bind image selection to the existing durable source-context identity.
        source_context = json.dumps({'sourceContext':source_context, 'sourceImages':image_records}, ensure_ascii=False)

    if source_context is not None:
        chat_kwargs['source_context'] = source_context
    system_message = _with_session_profile_instructions(
        ctx, internal_session_id, system_message
    )
    data, response_session_id = await _post_embedded_chat_completion(
        session_id=internal_session_id,
        upload_session_id=session_id,
        message=expanded_message,
        request_metadata=request_metadata,
        model=model,
        system_message=system_message,
        hermes_home=ctx.hermes_home,
        user_id=ctx.user_id,
        workspace_id=ctx.workspace_id,
        **chat_kwargs,
    )
    result = {
        "ok": True,
        "session_id": _external_session_id(response_session_id, ctx),
        "run_id": _external_session_id(response_session_id, ctx),
        "message": (((data.get("choices") or [{}])[0] or {}).get("message") or {}).get(
            "content"
        ),
        "usage": data.get("usage"),
    }
    if selected_evidence is not None:
        # Re-resolve after the response; stale or changed sources never become citations.
        verified = resolve_chat_evidence_selection(ctx, session_id, body['source_evidence_context'])
        by_ref = {item['evidenceRef']: item for item in verified}
        emitted = set(re.findall(r'(?<![A-Za-z0-9_:])evidence:[0-9a-f]{64}(?![A-Za-z0-9])', str(result['message'] or '')))
        result['availableEvidence'] = selected_evidence
        result['citedEvidence'] = [item for item in selected_evidence
            if item['evidenceRef'] in emitted and by_ref.get(item['evidenceRef']) == item]
    if image_records is not None:
        _, current = resolve_chat_source_page_images(ctx, session_id, body['source_page_images'])
        if current != image_records:
            raise HTTPException(409, 'source page images changed during chat')
        result['availableSourceImages'] = image_records
    return result



async def _stream_scoped_workspace_turn(
    ctx, session_id, body, request_metadata, *, arming_issuer=None, request=None, workbench_context_json=None,
    tender_journey_selection=None,
):
    import asyncio
    from starlette.responses import StreamingResponse

    events = asyncio.Queue()

    async def execute():
        try:
            _, data = await _run_scoped_workspace_text_turn(
                ctx, session_id, body, request_metadata, composer=True,
                on_delta=lambda text: events.put_nowait(("delta", text)),
                **({"workbench_context_json": workbench_context_json} if workbench_context_json is not None else {}),
                **({"tender_journey_selection": tender_journey_selection} if tender_journey_selection is not None else {}),
                **({"request": request} if request is not None else {}),
                **({"arming_issuer": arming_issuer} if arming_issuer is not None else {}))
            events.put_nowait(("complete", data))
        except Exception as exc:
            events.put_nowait(("error", exc))

    async def close():
        owner.cancel()
        await asyncio.gather(owner, return_exceptions=True)

    def frame(delta, finish=None, **fields):
        chunk = {"object": "chat.completion.chunk", "choices": [{
            "index": 0, "delta": delta, "finish_reason": finish,
        }], **fields}
        return f"data: {json.dumps(chunk)}\n\n"

    owner = asyncio.create_task(execute())
    try:
        first = await events.get()
        if first[0] == "error":
            raise first[1]
    except BaseException:
        await close()
        raise

    async def chunks():
        sent = False
        kind, value = first
        try:
            while kind == "delta":
                sent = True
                yield frame({"content": value})
                kind, value = await events.get()
            if kind == "error":
                yield frame({}, "error", error={"message": "Scoped Workspace inference unavailable"})
                return
            delta = {} if sent else value["choices"][0]["message"]
            yield frame(delta, "stop", id=value["id"], usage=value.get("usage"))
            yield "data: [DONE]\n\n"
        finally:
            await close()

    return StreamingResponse(chunks(), media_type="text/event-stream")


@router.post("/api/sessions/{session_id}/chat/stream")
async def api_session_chat_stream(session_id: str, request: Request) -> Response:
    ctx = _require_authenticated_context(request)
    _enforce_rate_limit("chat_user", request=request, ctx=ctx)
    _enforce_rate_limit(
        "chat_tenant",
        request=request,
        ctx=ctx,
        subject=str(ctx.organization_id or ctx.workspace_id),
    )
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    if "tender_presend_revision" in body:
        raise HTTPException(400, "Tender pre-send requires nonstream session Chat")
    if "decision_context" in body:
        raise HTTPException(400, "Decision Context requires nonstream session Chat")

    workbench_context_json = _resolve_workbench_context_hint(
        ctx, body.get("knowledge_workbench_context")
    )

    raw_message = body.get("message")
    message = raw_message.strip() if isinstance(raw_message, str) else ""
    if not message:
        raise HTTPException(status_code=400, detail="message required")

    from services.learning_review_commands import maybe_learning_review_command
    review = maybe_learning_review_command(ctx, message, body.get("requestIdentity"))
    if review is not None:
        return review

    try:
        request_metadata = durable_request_metadata(body.get("requestIdentity"), raw_message, body.get("requestHash"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    arming_issuer = _main_arming_authority(request, raw_message)
    if (os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") == "1"
            and _scoped_workspace_text_turn_enabled()):
        _require_scoped_followup_desktop(request, ctx, raw_message)
        tender_selection = None
        if "tender_journey_context" in body:
            from contracts.tender_journey import TenderJourneyChatSelectionV1
            try:
                tender_selection = TenderJourneyChatSelectionV1.model_validate(body["tender_journey_context"])
            except ValueError as exc:
                raise HTTPException(400, "INVALID_TENDER_JOURNEY_SELECTION") from exc
            if tender_selection.transition_id is not None:
                raise HTTPException(400, "Historical Tender episodes are not active correction selections")
        return await _stream_scoped_workspace_turn(
            ctx, session_id, body, request_metadata, arming_issuer=arming_issuer, request=request,
            workbench_context_json=workbench_context_json,
            **({"tender_journey_selection": tender_selection} if tender_selection is not None else {}),
        )
    tender_context_json = await _resolve_tender_journey_context_hint(
        ctx, session_id, body.get("tender_journey_context")
    )
    if arming_issuer is not None:
        raise HTTPException(503, "Signed scheduled Wingman work unavailable")

    if is_release_smoke_request(request_metadata.get("durable_request_id")):
        raise HTTPException(503, "Protected release smoke transport unavailable")

    require_qualified_chat_transport()
    _require_managed_conversation(ctx, session_id)
    raw_model = body.get("model")
    model = (
        raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
    )
    raw_system = body.get("system_message")
    requested_system_message = (
        raw_system.strip()
        if isinstance(raw_system, str) and raw_system.strip()
        else None
    )
    system_message = _merge_system_message(
        ctx,
        user_message=message,
        requested_system_message=requested_system_message,
    )
    system_message = _append_workbench_context(system_message, workbench_context_json)
    system_message = _append_workbench_context(system_message, tender_context_json)
    from agents.webapi.presentation_context import presentation_system_context
    system_message = _append_workbench_context(
        system_message, presentation_system_context(ctx, message, body.get("presentation_context")),
    )

    _prepare_governed_analytics_context(ctx, user_message=message)
    internal_session_id = _ensure_runtime_session_hydrated(ctx, session_id)
    expanded_message, _expanded_skill = _expand_web_skill_slash_command(
        ctx,
        session_id=internal_session_id,
        message=message,
    )
    from agents.wiki_task_runtime import prepare_wiki_task
    expanded_message = prepare_wiki_task(ctx, internal_session_id, _expanded_skill, expanded_message)
    system_message = _with_cron_error_followup_context(
        ctx,
        session_id=internal_session_id,
        user_message=message,
        system_message=system_message,
    )
    if ctx.organization_id:
        reconcile_retained_context_items(context=ctx)
    return await _stream_embedded_chat_completion(
        session_id=internal_session_id,
        upload_session_id=session_id,
        message=expanded_message,
        request_metadata=request_metadata,
        model=model,
        system_message=system_message,
        hermes_home=ctx.hermes_home,
        user_id=ctx.user_id,
        workspace_id=ctx.workspace_id,
    )


@router.post("/api/sessions/send")
async def api_sessions_send(request: Request) -> Any:
    ctx = _require_authenticated_context(request)
    _enforce_rate_limit("chat_user", request=request, ctx=ctx)
    _enforce_rate_limit(
        "chat_tenant",
        request=request,
        ctx=ctx,
        subject=str(ctx.organization_id or ctx.workspace_id),
    )
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    if "decision_context" in body:
        raise HTTPException(400, "Decision Context requires nonstream session Chat")

    workbench_context_json = _resolve_workbench_context_hint(
        ctx, body.get("knowledge_workbench_context")
    )

    raw_session_key = (
        body.get("sessionKey") or body.get("friendlyId") or body.get("session_id")
    )
    session_key = raw_session_key.strip() if isinstance(raw_session_key, str) else ""
    if not session_key:
        raise HTTPException(status_code=400, detail="sessionKey required")

    raw_message = body.get("message")
    message = raw_message.strip() if isinstance(raw_message, str) else ""
    if not message:
        raise HTTPException(status_code=400, detail="message required")

    from services.learning_review_commands import maybe_learning_review_command
    review = maybe_learning_review_command(ctx, message, body.get("requestIdentity"))
    if review is not None:
        return review

    try:
        request_metadata = durable_request_metadata(body.get("requestIdentity"), raw_message, body.get("requestHash"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    require_qualified_chat_transport()
    _require_managed_conversation(ctx, session_key)
    raw_model = body.get("model")
    model = (
        raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
    )
    runtime_expert_result = await _maybe_run_tender_runtime_expert(
        ctx=ctx,
        parent_session_id=session_key,
        message=message,
        model=model,
        context_json=workbench_context_json,
        enabled=body.get("runtime_expert") is True,
    )
    if runtime_expert_result is not None:
        return runtime_expert_result
    raw_system = body.get("system_message")
    requested_system_message = (
        raw_system.strip()
        if isinstance(raw_system, str) and raw_system.strip()
        else None
    )
    system_message = _merge_system_message(
        ctx,
        user_message=message,
        requested_system_message=requested_system_message,
    )
    system_message = _append_workbench_context(system_message, workbench_context_json)

    _prepare_governed_analytics_context(ctx, user_message=message)
    internal_session_id = _ensure_runtime_session_hydrated(ctx, session_key)
    expanded_message, _expanded_skill = _expand_web_skill_slash_command(
        ctx,
        session_id=internal_session_id,
        message=message,
    )
    from agents.wiki_task_runtime import prepare_wiki_task
    expanded_message = prepare_wiki_task(ctx, internal_session_id, _expanded_skill, expanded_message)
    system_message = _with_cron_error_followup_context(
        ctx,
        session_id=internal_session_id,
        user_message=message,
        system_message=system_message,
    )
    if ctx.organization_id:
        reconcile_retained_context_items(context=ctx)
    data, response_session_id = await _post_embedded_chat_completion(
        session_id=internal_session_id,
        message=expanded_message,
        request_metadata=request_metadata,
        model=model,
        system_message=system_message,
        hermes_home=ctx.hermes_home,
        user_id=ctx.user_id,
        workspace_id=ctx.workspace_id,
    )
    external_session_id = _external_session_id(response_session_id, ctx)
    return {
        "ok": True,
        "sessionKey": external_session_id,
        "session_id": external_session_id,
        "runId": external_session_id,
        "run_id": external_session_id,
        "message": (((data.get("choices") or [{}])[0] or {}).get("message") or {}).get(
            "content"
        ),
        "usage": data.get("usage"),
    }

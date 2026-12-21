from __future__ import annotations

import base64
import json
import hashlib
import re
from typing import Mapping

from contracts.knowledge_classification import RuntimeContextDTO

from gateway.execution_boundary import (
    BoundaryPaths,
    BoundaryPolicy,
    ExecutionBoundary,
    ExecutionBoundaryRequest,
)
from runtime_paths import (
    workspace_root_path,
    workspace_session_segment,
    workspace_wiki_root,
)


def _trusted_internal(request: ExecutionBoundaryRequest) -> bool:
    if not bool(request.metadata.get("trusted_internal_boundary")):
        return False
    trust = (
        request.headers.get("X-Hermes-Execution-Boundary-Trust")
        or request.headers.get("x-hermes-execution-boundary-trust")
        or ""
    ).strip()
    return trust == "semantier-internal"


def _decode_internal_boundary_header(headers: Mapping[str, str]) -> dict[str, str]:
    raw = headers.get("X-Hermes-Execution-Boundary") or headers.get(
        "x-hermes-execution-boundary"
    )
    if not raw:
        return {}
    decoded = base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8")
    payload = json.loads(decoded)
    return payload if isinstance(payload, dict) else {}


def durable_request_metadata(identity: object, original_message: str, supplied_hash: object = None) -> dict[str, str]:
    """Bind caller correlation to original intent without granting authority."""
    if identity is None:
        if supplied_hash is not None:
            raise ValueError("requestHash requires requestIdentity")
        return {}
    if not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", identity):
        raise ValueError("invalid requestIdentity")
    digest = hashlib.sha256(original_message.encode("utf-8")).hexdigest()
    if supplied_hash is not None and supplied_hash != digest:
        raise ValueError("requestHash does not match original message")
    return {"durable_request_id": identity, "durable_request_hash": digest, "durable_request_text": original_message}


class SemantierExecutionBoundaryProvider:
    def __init__(self):
        from agents.cloud_mode import require_cloud_control
        require_cloud_control()

    def for_workspace_actor(self, actor: RuntimeContextDTO, *, source: str) -> ExecutionBoundary:
        """Bind a current actor to the native disk guard. Authority is rechecked by the query owner."""
        if not actor.workspace_id or not actor.session_id or not actor.actor_id:
            raise PermissionError("Workspace actor and session required")
        boundary = self.resolve(ExecutionBoundaryRequest(
            source=source, session_id=actor.session_id, user_id=actor.actor_id, workspace_id=actor.workspace_id,
        ))
        if boundary is None:
            raise PermissionError("Workspace execution boundary required")
        return boundary

    def resolve(self, request: ExecutionBoundaryRequest, *, admitted_main: bool = False) -> ExecutionBoundary | None:
        payload: dict[str, str] = {}
        if _trusted_internal(request):
            payload.update(_decode_internal_boundary_header(request.headers))
            payload.pop("durable_request_text", None)
            original_text = request.metadata.get("durable_request_text")
            if original_text is not None:
                payload["durable_request_text"] = original_text
            payload.setdefault(
                "workspace_id",
                request.headers.get("X-Semantier-Workspace-Id", ""),
            )
            payload.setdefault("user_id", request.headers.get("X-Semantier-User-Id", ""))
            payload.setdefault(
                "session_id",
                request.headers.get("X-Semantier-Upload-Session-Id", ""),
            )

        request_id = payload.get("durable_request_id")
        request_hash = payload.get("durable_request_hash")
        if request_id is not None or request_hash is not None:
            if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id):
                raise ValueError("invalid durable_request_id")
            if not isinstance(request_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", request_hash):
                raise ValueError("invalid durable_request_hash")
            original_text = payload.get("durable_request_text")
            if not isinstance(original_text, str) or hashlib.sha256(original_text.encode("utf-8")).hexdigest() != request_hash:
                raise ValueError("durable request text does not match intent hash")

        workspace_id = str(payload.get("workspace_id") or request.workspace_id or "").strip()
        if not workspace_id:
            return None

        user_id = str(payload.get("user_id") or request.user_id or "").strip() or None
        if (request.source == "gateway_runner"
                and request.metadata.get("transport") == "embedded"
                and request.metadata.get("trusted_internal_boundary") is True
                and request.metadata.get("platform") == "feishu"):
            # The native sender is an external open ID, never a Workspace actor.
            from agents.feishu_ingress_identity import (
                FeishuIngressOwnerResolutionError, resolve_feishu_ingress_owner,
            )
            try:
                owner = resolve_feishu_ingress_owner(open_id=request.user_id)
            except FeishuIngressOwnerResolutionError as exc:
                raise PermissionError("FEISHU_BOUNDARY_OWNER_UNAVAILABLE") from exc
            if owner.owner_workspace_id != workspace_id:
                raise PermissionError("FEISHU_BOUNDARY_OWNER_MISMATCH")
            user_id = owner.owner_user_id
        session_id = str(payload.get("session_id") or request.session_id or "").strip()
        if not session_id:
            raise ValueError("session_id required for Semantier execution boundary")

        wiki_tools = None
        # The protected worker verifies signed Main identity after Application
        # admission. Only Application owns the Wiki profile lookup.
        if not admitted_main:
            from agents.wiki_task_runtime import wiki_profile_actor
            from services.wiki_mutation_service import PROFILE_TOOLS, current_entitlement, validated_wiki_root

            profile_actor = wiki_profile_actor(workspace_id, session_id)
            if profile_actor is not None:
                if not _trusted_internal(request) or profile_actor != user_id:
                    raise PermissionError("wiki profile requires trusted authenticated actor")
                current_entitlement(user_id, workspace_id)
                validated_wiki_root(workspace_id)
                wiki_tools = PROFILE_TOOLS

        workspace = workspace_root_path(workspace_id).resolve()
        session_segment = workspace_session_segment(workspace_id, session_id)
        session_root = workspace / "sessions" / session_segment
        runs = session_root / "runs"
        uploads = session_root / "uploads"
        artifacts = session_root / "artifacts"
        logs = session_root / "logs"
        for path in (runs, uploads, artifacts, logs):
            path.mkdir(parents=True, exist_ok=True)
        resolved_workspace = workspace.resolve()
        resolved_runs = runs.resolve()
        resolved_uploads = uploads.resolve()
        resolved_artifacts = artifacts.resolve()
        resolved_logs = logs.resolve()
        resolved_wiki = workspace_wiki_root(workspace_id).resolve()

        return ExecutionBoundary(
            source=request.source,
            session_id=session_id,
            user_id=user_id,
            workspace_id=workspace_id,
            paths=BoundaryPaths(
                hermes_home=resolved_workspace,
                profile_owner_root=resolved_workspace,
                terminal_cwd=resolved_workspace,
                runs_root=resolved_runs,
                uploads_root=resolved_uploads,
                artifacts_root=resolved_artifacts,
                logs_root=resolved_logs,
            ),
            policy=BoundaryPolicy(
                provider_fallback_enabled=False,
                require_boundary=True,
                allowed_tool_names=wiki_tools,
                allowed_read_roots=(
                    resolved_workspace,
                    resolved_uploads,
                    resolved_artifacts,
                ),
                allowed_write_roots=(
                    resolved_runs,
                    resolved_uploads,
                    resolved_artifacts,
                    resolved_logs,
                ),
            ),
            audit_metadata={
                "authority_source": "semantier_authenticated_context",
                **({"wiki_task_profile": "documentary-wiki.v1"} if wiki_tools is not None else {}),
                "transport": request.metadata.get("transport", "unknown"),
                **{key: payload[key] for key in ("durable_request_id", "durable_request_hash", "durable_request_text") if key in payload},
            },
            subprocess_env={
                "SEMANTIER_WORKSPACE_RUNS_DIR": str(resolved_runs),
                "SEMANTIER_WORKSPACE_ARTIFACTS_DIR": str(resolved_artifacts),
                "WIKI_PATH": str(resolved_wiki),
            },
        )


def native_inventory_boundary(runner):
    """Read-only host inventory of native authorities this Runtime actually owns."""
    from pathlib import Path
    from gateway.runtime_ownership import process_ownership
    from hermes_state_backend import resolve_postgres_scope
    authorities = runner.session_authorities
    home = Path(authorities.launch.profile_id).resolve()
    scope = resolve_postgres_scope(home)
    roots = tuple(Path(authority.profile_id).resolve() for authority in authorities.serving())
    if ((scope.tenant_id, scope.workspace_id) != ('semantier-platform', 'platform-assets')
            or not roots or any(not process_ownership.owns(root) for root in roots)):
        raise PermissionError('owned platform native inventory required')
    return ExecutionBoundary(source='semantier_native_inventory',
        paths=BoundaryPaths(profile_owner_root=home),
        policy=BoundaryPolicy(provider_fallback_enabled=False, require_boundary=True,
            allowed_read_roots=roots, allowed_write_roots=(), allowed_tool_names=()),
        audit_metadata={'authority_source':'semantier_platform_inventory',
            'native_instance_id':runner.session_runtime_descriptor['instance_id']})

"""Workspace-scoped session lookup for the native Projects owner and HTTP routes."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote, unquote

from fastapi import HTTPException

import runtime_paths
from agents.auth_session import RequestContext
from agents.session_mode import SessionMode, workspace_session_mode
from agents.sessiondb_dev_selector import scoped_session_execution_enabled


def _session_runtime_home() -> Path:
    """Locate local session state without creating it or consulting the active profile."""
    raw = os.environ.get("SEMANTIER_LOCAL_STATE_DIR") or (runtime_paths._REPO_ROOT / runtime_paths._DEFAULT_RUNTIME_ROOT)
    return Path(raw).expanduser().resolve()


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


def _scoped_pg_session_id(ctx: RequestContext, session_id: str) -> str:
    """Resolve an exact scoped identifier without legacy filesystem aliases."""
    requested = str(session_id or "").strip()
    if (not requested or "/" in requested or "\\" in requested
            or (":" in requested and not requested.startswith(_workspace_session_prefix(ctx)))):
        raise HTTPException(status_code=404, detail="Session not found")
    return _internal_session_id(requested, ctx)


def _require_sessiondb_boundary():
    if workspace_session_mode() is not SessionMode.LOCAL and not scoped_session_execution_enabled():
        raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified")


def _workspace_session_db(ctx: RequestContext, *, read_only: bool = False):
    from agents.sessiondb_dev_selector import SessionIsolationUnavailable, open_interactive_session_db

    try:
        return open_interactive_session_db(ctx, local_home=_session_runtime_home, read_only=read_only)
    except SessionIsolationUnavailable:
        raise HTTPException(status_code=503, detail="cloud_sessiondb_isolation_unqualified") from None


def _resolve_scoped_session_id(ctx: RequestContext, requested: str) -> str:
    candidate = _scoped_pg_session_id(ctx, requested)
    db = _workspace_session_db(ctx, read_only=True)
    try:
        if (not db.development_session_creation_pending(candidate)
                and db.get_session(candidate) is not None):
            return candidate
        return ""
    finally:
        db.close()


def _resolve_workspace_runtime_session_id(ctx: RequestContext, session_key: str) -> str:
    requested = _normalize_workspace_session_route_key(ctx, session_key)
    if not requested:
        return ""

    if scoped_session_execution_enabled():
        return _resolve_scoped_session_id(ctx, requested)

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

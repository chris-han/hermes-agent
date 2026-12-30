"""Resolve an authenticated Project binding and task on the native owner transaction."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from pathlib import Path

from fastapi import HTTPException

from agents.hermes_checkout import ensure_repo_hermes_agent_on_path

# Directory-level defense: actual file reads/mutations additionally pass through
# the existing Workspace file owner and its full private-file/path guards.
_PRIVATE_DIRS = frozenset("home cache cron hooks audio_cache image_cache state swarm platforms sandboxes workspaces pairing backups mcp-tokens".split())


def _scope(ctx) -> dict:
    return {"organization_id": ctx.organization_id, "workspace_id": ctx.workspace_id,
            "actor_id": ctx.user_id}


def _relative_root(ctx, relative: str) -> Path:
    if not relative or relative != relative.strip() or chr(92) in relative or ":" in relative:
        raise HTTPException(403, "PROJECT_ROOT_UNAVAILABLE")
    parts = relative.split("/")
    if any(not part or part in {".", ".."} or part.startswith(".") or
           part.lower() in _PRIVATE_DIRS or any(ord(c) < 32 for c in part) for part in parts):
        raise HTTPException(403, "PROJECT_ROOT_UNAVAILABLE")
    workspace = Path(ctx.workspace_root)
    try:
        if not workspace.is_absolute() or not workspace.is_dir() or workspace.resolve(strict=True) != workspace:
            raise ValueError
        current = workspace
        for part in parts:
            current = current / part
            if current.is_symlink() or not current.is_dir():
                raise ValueError
        if current.resolve(strict=True) != current or not current.is_relative_to(workspace):
            raise ValueError
        return current
    except (OSError, ValueError):
        raise HTTPException(403, "PROJECT_ROOT_UNAVAILABLE") from None


def _root_relative(ctx, root: str) -> str:
    try:
        relative = Path(root).relative_to(Path(ctx.workspace_root)).as_posix()
    except ValueError:
        raise HTTPException(403, "PROJECT_ROOT_UNAVAILABLE") from None
    if _relative_root(ctx, relative) != Path(root):
        raise HTTPException(403, "PROJECT_ROOT_UNAVAILABLE")
    return relative


def _native_projects_module():
    ensure_repo_hermes_agent_on_path()
    from hermes_cli import projects_db
    return projects_db


@contextmanager
def _native_owner(ctx, *, read_only=False, patience_s=None, propagate_body_errors=False, include_session_owner=False):
    from agents.auth_db import is_postgresql
    projects_db = _native_projects_module()
    from hermes_state_backend import postgres_enabled
    hosted = is_postgresql()
    if hosted != postgres_enabled():
        raise HTTPException(503, "PROJECT_NATIVE_OWNER_UNAVAILABLE")
    # The native Projects owner shares the already-qualified native Workspace
    # transaction, identity/revocation lease and exact physical owner. Never
    # load a global database credential or fall back to another profile.
    body_error = None
    try:
        with ExitStack() as owner:
            db = None
            if hosted:
                from agents.sessiondb_dev_selector import open_workspace_session_db
                db = owner.enter_context(open_workspace_session_db(ctx,read_only=read_only))
                if patience_s is None:
                    conn = owner.enter_context(projects_db.scoped_connection(db,read_only=read_only))
                else:
                    # The verified store itself owns the bounded native writer
                    # lock and signed identity lease. No nested writer connection.
                    conn = owner.enter_context(db._transaction(read_only=read_only,patience_s=patience_s))
            else:
                conn = owner.enter_context(projects_db.connect_closing(Path(ctx.hermes_home) / "projects.db"))
            try:
                yield (projects_db,conn,db) if include_session_owner else (projects_db,conn)
            except BaseException as error:
                body_error = error
                raise
    except HTTPException:
        raise
    except Exception as error:
        # A long protected application operation can fail after it has acquired
        # this owner's lease; preserve its error and let the native transaction
        # unwind rather than relabeling it as an unavailable Projects store.
        if propagate_body_errors and error is body_error:
            raise
        if isinstance(error, PermissionError):
            raise HTTPException(403,"PROJECT_NATIVE_OWNER_UNAVAILABLE") from None
        if isinstance(error, ValueError):
            code = str(error)
            if code == "PROJECT_UNAVAILABLE":
                raise HTTPException(404, code) from None
            if code.startswith("PROJECT_"):
                raise HTTPException(409, code) from None
        raise HTTPException(503, "PROJECT_NATIVE_OWNER_UNAVAILABLE") from None


def _require_current_root(ctx,pdb,conn,project_id: str,revision: int) -> str:
    project=pdb.get_hosted_project(conn,project_id,owner=_scope(ctx))
    binding=pdb.get_project_root_binding(conn,project.id)
    if binding["revision"] != revision or binding["root"] is None:
        raise HTTPException(409,"PROJECT_ROOT_STALE_OR_UNBOUND")
    return _root_relative(ctx,binding["root"])


def _owned_session(ctx,session_ref: str) -> str:
    from agents.workspace_session_identity import _resolve_workspace_runtime_session_id
    internal = _resolve_workspace_runtime_session_id(ctx,session_ref)
    if not internal:
        raise HTTPException(404,"PROJECT_TASK_UNAVAILABLE")
    return internal


def _owned_session_on_native_connection(ctx, db, conn, session_ref: str) -> str:
    """Resolve a retained session on the already-verified native owner transaction."""
    if db is None:
        # Standalone Projects and SessionDB are distinct existing owners.
        return _owned_session(ctx,session_ref)
    from agents.workspace_session_identity import (
        _normalize_workspace_session_route_key, _scoped_pg_session_id,
    )
    if (getattr(conn,"hermes_scope",None) != db.scope or
            getattr(db,"_bound_user",None) != ctx.user_id or
            getattr(db,"_bound_organization",None) != ctx.organization_id or
            db.scope.workspace_id != ctx.workspace_id or
            db.home != Path(ctx.hermes_home).resolve()):
        raise HTTPException(409,"PROJECT_SCOPE_CHANGED")
    requested=_normalize_workspace_session_route_key(ctx,session_ref)
    if not requested:
        raise HTTPException(404,"PROJECT_TASK_UNAVAILABLE")
    session_id=_scoped_pg_session_id(ctx,requested)
    # Exactly the owner methods used by the normal scoped session resolver,
    # composed on the current verified connection. No nested pool acquisition.
    row=db._session_on_conn(conn,session_id)
    if (row is None or row.get("user_id") != ctx.user_id or
            db._development_session_creation_pending_on_conn(conn,session_id)):
        raise HTTPException(404,"PROJECT_TASK_UNAVAILABLE")
    return session_id


def _require_project_task_with_owner(ctx,pdb,conn,db,project_id,session_ref,revision):
    _require_current_root(ctx,pdb,conn,project_id,revision)
    internal=_owned_session_on_native_connection(ctx,db,conn,session_ref)
    result=pdb.get_hosted_project_task(conn,project_id,internal,owner=_scope(ctx))
    return {"logical_project_id":project_id,"session_ref":session_ref,**result}


def require_project_task(ctx, project_id: str, session_ref: str, project_binding_revision: int) -> dict:
    """Re-resolve current root and exact task for an already authorized action."""
    if ctx.membership_status != "active" or not all(_scope(ctx).values()):
        raise HTTPException(404,"PROJECT_UNAVAILABLE")
    with _native_owner(ctx,read_only=True,include_session_owner=True) as (pdb,conn,db):
        return _require_project_task_with_owner(ctx,pdb,conn,db,project_id,session_ref,project_binding_revision)

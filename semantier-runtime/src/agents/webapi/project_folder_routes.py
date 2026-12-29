"""Signed native Project folder catalog: correlation is not file access authority."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from pathlib import Path
import sqlite3
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from agents.route_policy import RouteAuthorizationClass, classify_authorization_class
from agents.webapi.deps import ensure_repo_hermes_agent_on_path, require_hosted_csrf, require_route_authorization

router = APIRouter(prefix="/api/workspace/projects")

# Directory-level defense: actual file reads/mutations additionally pass through
# the existing Workspace file owner and its full private-file/path guards.
_PRIVATE_DIRS = frozenset("home cache cron hooks audio_cache image_cache state swarm platforms sandboxes workspaces pairing backups mcp-tokens".split())


class ProjectCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=256)


class RootBinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=0)
    relative_root: str | None = Field(max_length=2048)


class WorkspaceFolderCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["mkdir", "rmdir"]
    path: str = Field(min_length=1,max_length=2048)


class TaskBinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=0)
    project_binding_revision: int = Field(ge=1)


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


@contextmanager
def _owner(request: Request, response: Response, *, include_session_owner=False):
    response.headers["Cache-Control"] = "private, no-store"
    path = request.scope["route"].path
    authorization = classify_authorization_class(request.method, path)
    if authorization != RouteAuthorizationClass.SELF_ONLY:
        raise HTTPException(500, "PROJECT_ROUTE_POLICY_REQUIRED")
    ctx = require_route_authorization(request, authorization_class=authorization, route_hint=path)
    if ctx.membership_status != "active" or not all(_scope(ctx).values()):
        raise HTTPException(404, "PROJECT_UNAVAILABLE")
    # These are consistency assertions, never identity or permission grants.
    expected = (ctx.user_id, ctx.organization_id, ctx.workspace_id)
    actual = tuple(request.headers.get(h) for h in
                   ("x-semantier-user-id","x-semantier-organization-id","x-semantier-workspace-id"))
    if actual != expected:
        raise HTTPException(409, "PROJECT_SCOPE_CHANGED")
    if request.method == "POST":
        require_hosted_csrf(request)
    with _native_owner(ctx,read_only=request.method=="GET",include_session_owner=include_session_owner) as native:
        yield (ctx, *native)


def _public(ctx, pdb, conn, project) -> dict:
    binding = pdb.get_project_root_binding(conn, project.id, require_current=False)
    state = "UNBOUND"
    if binding["root"] is not None:
        try:
            current = pdb.get_project_root_binding(conn, project.id)
            _root_relative(ctx, current["root"])
            state = "BOUND"
        except (ValueError, HTTPException):
            state = "UNAVAILABLE"
    return {"logical_project_id":project.id, "name":project.name,
            "binding_state":state, "binding_revision":binding["revision"]}


@router.get("")
def list_folder_projects(request: Request, response: Response):
    with _owner(request, response) as (ctx, pdb, conn):
        return {"scope":_scope(ctx), "projects":[_public(ctx,pdb,conn,p)
                for p in pdb.list_hosted_projects(conn, owner=_scope(ctx))]}


@router.post("")
def create_folder_project(body: ProjectCreate, request: Request, response: Response):
    with _owner(request, response) as (ctx, pdb, conn):
        pid = pdb.create_project(conn, name=body.name, hosted_owner=_scope(ctx))
        return _public(ctx,pdb,conn,pdb.get_hosted_project(conn,pid,owner=_scope(ctx)))


def _assert_unassociated_folder(ctx,pdb,conn,db,locator,action):
    from agents.webapi.project_file_owner import _parts
    target=Path(ctx.workspace_root).joinpath(*_parts(locator))
    # Read current plus archived native folder associations under the same writer
    # fence. Unbinding a hosted root does NOT erase its historical primary path.
    for project in pdb.list_projects(conn,include_archived=True):
        recorded_paths=[folder.path for folder in project.folders]
        if project.primary_path:
            recorded_paths.append(project.primary_path)
        # A reserved native root remains a fence even if its folder projection
        # is inconsistent or the project is archived.
        reserved=pdb._read_project_root_binding(conn,project.id)["root"]
        if reserved:
            recorded_paths.append(reserved)
        for registered_path in recorded_paths:
            registered=Path(registered_path)
            if target==registered or target.is_relative_to(registered) or registered.is_relative_to(target):
                raise HTTPException(409,"WORKSPACE_FOLDER_PROJECT_ASSOCIATED")
    if action=="rmdir":
        if db is None:
            # Only the existing verified hosted SessionDB can prove this guard;
            # Desktop native local keeps its own original filesystem owner.
            raise HTTPException(409,"WORKSPACE_FOLDER_HISTORY_OWNER_UNAVAILABLE")
        from psycopg import sql
        path=str(target)
        # Preserve current AND historical session cwd/repository references,
        # including hidden/archived rows; the existing native scoped RLS applies.
        used=conn.execute(sql.SQL("SELECT 1 FROM {} WHERE cwd=%s OR starts_with(cwd,%s) OR git_repo_root=%s OR starts_with(git_repo_root,%s) LIMIT 1").format(db.table("sessions")),
                          (path,path+"/",path,path+"/")).fetchone()
        if used:
            raise HTTPException(409,"WORKSPACE_FOLDER_SESSION_ASSOCIATED")


@router.post("/folders")
def mutate_workspace_folder(body: WorkspaceFolderCommand, request: Request, response: Response):
    from agents.webapi.project_file_owner import mutate_empty_folder
    with _owner(request,response,include_session_owner=True) as (ctx,pdb,conn,db):
        # PostgreSQL verified owner already holds its scoped writer and revocation
        # lease. Compose with native SQLite writer fencing where applicable.
        with pdb.write_txn(conn):
            _assert_unassociated_folder(ctx,pdb,conn,db,body.path,body.action)
            created=mutate_empty_folder(ctx.workspace_root,body.path,body.action)
    result={"ok":True,"path":body.path}
    return {**result,"created":created} if body.action=="mkdir" else {**result,"removed":True}


@router.get("/folders/list")
def list_workspace_folder_entries(request: Request,response: Response,path: str = "",
                                  max_depth: Annotated[int,Query(ge=0,le=6)] = 6,
                                  max_entries: Annotated[int,Query(ge=1,le=20_000)] = 20_000):
    from agents.webapi.project_file_owner import list_workspace_entries
    with _owner(request,response) as (ctx, _pdb, _conn):
        workspace=str(ctx.workspace_root)
        root,entries=list_workspace_entries(ctx.workspace_root,path,max_depth,max_entries)
    with _owner(request,response) as (ctx, _pdb, _conn):
        if str(ctx.workspace_root)!=workspace:
            raise HTTPException(409,"WORKSPACE_FOLDER_CHANGED")
    return {"root":root,"entries":entries}


@router.get("/{project_id}")
def get_folder_project(project_id: str, request: Request, response: Response):
    with _owner(request, response) as (ctx,pdb,conn):
        return _public(ctx,pdb,conn,pdb.get_hosted_project(conn,project_id,owner=_scope(ctx)))


@router.post("/{project_id}/binding")
def bind_folder_project(project_id: str, body: RootBinding, request: Request, response: Response):
    with _owner(request,response) as (ctx,pdb,conn):
        project = pdb.get_hosted_project(conn,project_id,owner=_scope(ctx))
        root = None if body.relative_root is None else str(_relative_root(ctx,body.relative_root))
        pdb.set_project_root_binding(conn,project.id,expected_revision=body.expected_revision,root=root)
        return _public(ctx,pdb,conn,pdb.get_hosted_project(conn,project_id,owner=_scope(ctx)))


def _require_current_root(ctx,pdb,conn,project_id: str,revision: int) -> str:
    project=pdb.get_hosted_project(conn,project_id,owner=_scope(ctx))
    binding=pdb.get_project_root_binding(conn,project.id)
    if binding["revision"] != revision or binding["root"] is None:
        raise HTTPException(409,"PROJECT_ROOT_STALE_OR_UNBOUND")
    return _root_relative(ctx,binding["root"])


@router.get("/{project_id}/root")
def resolve_folder_project_root(project_id: str, request: Request, response: Response,
                                revision: Annotated[int,Query(ge=1)]):
    with _owner(request,response) as (ctx,pdb,conn):
        relative=_require_current_root(ctx,pdb,conn,project_id,revision)
        # The BFF still must apply its full workspace guard to every candidate
        # path and enforce containment beneath this project. No absolute path.
        return {"logical_project_id":project_id,"binding_revision":revision,"relative_root":relative}



@router.get("/{project_id}/files/list")
def list_project_files(project_id: str, request: Request, response: Response,
                       revision: Annotated[int,Query(ge=1)], path: str = "",
                       max_depth: Annotated[int,Query(ge=0,le=6)] = 6,
                       max_entries: Annotated[int,Query(ge=1,le=20_000)] = 20_000):
    from agents.webapi.project_file_owner import list_files
    with _owner(request,response) as (ctx,pdb,conn):
        relative=_require_current_root(ctx,pdb,conn,project_id,revision)
        workspace=str(ctx.workspace_root)
        entries=list_files(ctx.workspace_root,relative,path,max_depth,max_entries)
    # A new owner/identity lease must agree after the bounded I/O.
    with _owner(request,response) as (ctx,pdb,conn):
        if str(ctx.workspace_root)!=workspace or _require_current_root(ctx,pdb,conn,project_id,revision)!=relative:
            raise HTTPException(409,"PROJECT_ROOT_STALE_OR_UNBOUND")
    return {"logical_project_id":project_id,"binding_revision":revision,"root":path,"entries":entries}


@router.get("/{project_id}/files/read")
def read_project_file(project_id: str, request: Request, response: Response,
                      revision: Annotated[int,Query(ge=1)], path: str):
    from agents.webapi.project_file_owner import read_file
    with _owner(request,response) as (ctx,pdb,conn):
        relative=_require_current_root(ctx,pdb,conn,project_id,revision)
        workspace=str(ctx.workspace_root)
        payload=read_file(ctx.workspace_root,relative,path)
    with _owner(request,response) as (ctx,pdb,conn):
        if str(ctx.workspace_root)!=workspace or _require_current_root(ctx,pdb,conn,project_id,revision)!=relative:
            raise HTTPException(409,"PROJECT_ROOT_STALE_OR_UNBOUND")
    return Response(payload,media_type="application/octet-stream",headers={"Cache-Control":"private, no-store"})


def _owned_session(ctx,session_ref: str) -> str:
    from agents.webapi.session_routes import _resolve_workspace_runtime_session_id
    internal = _resolve_workspace_runtime_session_id(ctx,session_ref)
    if not internal:
        raise HTTPException(404,"PROJECT_TASK_UNAVAILABLE")
    return internal


@router.post("/{project_id}/tasks/{session_ref}")
def bind_folder_project_task(project_id: str, session_ref: str, body: TaskBinding,
                             request: Request, response: Response):
    with _owner(request,response,include_session_owner=True) as (ctx,pdb,conn,db):
        _require_current_root(ctx,pdb,conn,project_id,body.project_binding_revision)
        internal=_owned_session_on_native_connection(ctx,db,conn,session_ref)
        result=pdb.set_hosted_project_task(conn,project_id,internal,owner=_scope(ctx),
            expected_revision=body.expected_revision,project_binding_revision=body.project_binding_revision)
        return {"logical_project_id":project_id,"session_ref":session_ref,**result}


@router.get("/{project_id}/tasks/{session_ref}")
def get_folder_project_task(project_id: str, session_ref: str, request: Request, response: Response,
                            revision: Annotated[int,Query(ge=1)]):
    with _owner(request,response,include_session_owner=True) as (ctx,pdb,conn,db):
        return _require_project_task_with_owner(ctx,pdb,conn,db,project_id,session_ref,revision)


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


def _session_project_with_owner(ctx,pdb,conn,db,session_ref: str)->dict:
    internal=_owned_session_on_native_connection(ctx,db,conn,session_ref)
    result=pdb.get_hosted_session_project(conn,internal,owner=_scope(ctx))
    _require_current_root(ctx,pdb,conn,result["logical_project_id"],result["project_binding_revision"])
    return result


def require_session_project(ctx,session_ref: str)->dict:
    """Reverse resolve a real managed task's current scope without caller-supplied project ID."""
    if ctx.membership_status!="active" or not all(_scope(ctx).values()):
        raise HTTPException(404,"PROJECT_UNAVAILABLE")
    with _native_owner(ctx,read_only=True,include_session_owner=True) as (pdb,conn,db):
        return _session_project_with_owner(ctx,pdb,conn,db,session_ref)


def authorize_tender_delivery_intake(ctx,source_session: str,target_session: str)->dict:
    """Both exact sessions must be linked to the same current logical project.

    This returns identity evidence only. The Tender owner still authorizes
    each exact case, delivery, actor, content version and accepted input effect.
    """
    if ctx.membership_status!="active" or not all(_scope(ctx).values()):
        raise HTTPException(404,"PROJECT_UNAVAILABLE")
    with _native_owner(ctx,read_only=True,include_session_owner=True) as (pdb,conn,db):
        source=_session_project_with_owner(ctx,pdb,conn,db,source_session)
        target=_session_project_with_owner(ctx,pdb,conn,db,target_session)
        if (source["logical_project_id"],source["project_binding_revision"]) != (
            target["logical_project_id"],target["project_binding_revision"]):
            raise HTTPException(403,"PROJECT_TASK_SCOPE_MISMATCH")
        return {"logical_project_id":source["logical_project_id"],
                "project_binding_revision":source["project_binding_revision"]}


def _owned_session_on_native_connection(ctx, db, conn, session_ref: str) -> str:
    """Resolve a retained session on the already-verified native owner transaction."""
    if db is None:
        # Standalone Projects and SessionDB are distinct existing owners.
        return _owned_session(ctx,session_ref)
    from agents.webapi.session_routes import (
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


@contextmanager
def fenced_native_delivery_intake(ctx,source_session: str,target_session: str):
    """Hold the current native project/task writer fence through one artifact effect.

    Lock order: signed identity lease, native canonical writer, then the separate
    immutable artifact store's authority-write lock. The returned verifier is
    usable only during this context and reads the same native owner connection.
    A standalone Projects writer locks its own SQLite DB; current session and
    artifact authorities still must be independently verified by the caller.
    """
    def identity():
        if not getattr(ctx,"authenticated",False) or ctx.membership_status!="active" or not all(_scope(ctx).values()):
            raise HTTPException(404,"PROJECT_UNAVAILABLE")
        return (_scope(ctx),getattr(ctx,"session_token_hash",None),
                getattr(ctx,"session_issued_at",None),Path(ctx.hermes_home),Path(ctx.workspace_root))

    captured_identity=identity()
    active=False
    with ExitStack() as lease:
        pdb,conn,db=lease.enter_context(_native_owner(
            ctx,read_only=False,patience_s=3,propagate_body_errors=True,include_session_owner=True))
        if getattr(conn,"hermes_scope",None) is None:
            # BEGIN IMMEDIATE on the actual native Projects DB, bounded
            # connection-local wait. No shadow lock or new database.
            try:
                conn.execute("PRAGMA busy_timeout=3000")
                lease.enter_context(pdb.write_txn(conn))
            except sqlite3.Error:
                raise HTTPException(503,"PROJECT_NATIVE_FENCE_UNAVAILABLE") from None

        def read_pair():
            if identity()!=captured_identity:
                raise HTTPException(409,"PROJECT_SCOPE_CHANGED")
            try:
                source_id=_owned_session_on_native_connection(ctx,db,conn,source_session)
                target_id=_owned_session_on_native_connection(ctx,db,conn,target_session)
                source=pdb.get_hosted_session_project(conn,source_id,owner=_scope(ctx))
                target=pdb.get_hosted_session_project(conn,target_id,owner=_scope(ctx))
                _require_current_root(ctx,pdb,conn,source["logical_project_id"],source["project_binding_revision"])
                _require_current_root(ctx,pdb,conn,target["logical_project_id"],target["project_binding_revision"])
            except ValueError:
                raise HTTPException(409,"PROJECT_TASK_UNAVAILABLE") from None
            if (source["logical_project_id"],source["project_binding_revision"]) != (
                target["logical_project_id"],target["project_binding_revision"]):
                raise HTTPException(403,"PROJECT_TASK_SCOPE_MISMATCH")
            return (source_id,target_id,source,target)

        captured=read_pair()
        active=True

        def verify():
            if not active:
                raise HTTPException(409,"PROJECT_NATIVE_FENCE_CLOSED")
            if read_pair()!=captured:
                raise HTTPException(409,"PROJECT_TASK_STALE")
            return {"logical_project_id":captured[2]["logical_project_id"],
                    "project_binding_revision":captured[2]["project_binding_revision"]}

        def task_receipt(expected: dict | None = None) -> dict:
            # Recheck on this exact live connection, then expose the revision
            # evidence only. No file path, session grant or owner lookup token.
            result={**verify(),"source_task_revision":captured[2]["revision"],
                    "target_task_revision":captured[3]["revision"]}
            if expected is not None and expected!=result:
                raise HTTPException(409,"PROJECT_TASK_STALE")
            return result

        verify.task_receipt=task_receipt
        try:
            yield verify
        finally:
            active=False

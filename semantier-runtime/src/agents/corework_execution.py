"""Sealed, owner-bound PostgreSQL authority for the existing CoreWork scheduler."""

from contextlib import contextmanager
from contextvars import Context, ContextVar
from functools import wraps
from hashlib import sha256
import json
import os
import re
from types import SimpleNamespace

from agents.task_process_boundary import (
    runtime_database_credential,
    scoped_runtime_credentials_protected,
)

_OWNER_KEYS = ("user_id", "workspace_id", "organization_id")
_TABLES = {
    "semantier_jobs": {"SELECT", "INSERT", "UPDATE"},
    "semantier_timer_occurrences": {"SELECT", "INSERT", "UPDATE"},
    "semantier_responsibilities": {"SELECT", "INSERT", "UPDATE"},
    "semantier_responsibility_waits": {"SELECT", "INSERT", "UPDATE"},
    "semantier_responsibility_checkpoints": {"SELECT", "INSERT"},
    "semantier_responsibility_events": {"SELECT", "INSERT"},
    "semantier_responsibility_wakes": {"SELECT", "INSERT"},
}
_COORDINATION_TABLES = {
    "semantier_coordination_contexts": {"SELECT", "INSERT"},
    "semantier_coordination_receipts": {"SELECT", "INSERT"},
}
_WEIXIN_TABLES = {
    "semantier_effect_outbox": {"SELECT", "INSERT", "UPDATE"},
    "semantier_durable_events": {"SELECT", "INSERT"},
}


def pooled_corework_tables(conn, tables):
    """Select the exact privilege contract for a pooled Core Work login."""
    row = conn.execute("""
        SELECT EXISTS (
            SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
            WHERE n.nspname='hermes_pooled' AND c.relname=ANY(%s)
              AND has_any_column_privilege(current_user,c.oid,'SELECT,INSERT')
        ) AS coordination_granted
    """, (list(_COORDINATION_TABLES),)).fetchone()
    # The principal verifier rejects partial grants and checks both RLS policies.
    granted = row["coordination_granted"] if isinstance(row, dict) else row[0]
    return tables | _COORDINATION_TABLES if granted else tables


def workspace_corework_ref(schema):
    return "SEMANTIER_SESSIONDB_DEV_EXECUTION_DSN_COREWORK_" + sha256(schema.encode()).hexdigest().upper()


_selected = ContextVar("corework_execution", default=None)
_workspace_execution = ContextVar("workspace_execution", default=None)
_persistent_workspace_selected = ContextVar("persistent_workspace_selected", default=False)
_principal_verification_cache = ContextVar("corework_principal_verification_cache", default=None)


@contextmanager
def scheduler_storage(context=None, *, workspace=False):
    from agents.job_store import protected_execution_path
    from storage import hosted_postgres

    if workspace:
        if context is None or not scoped_runtime_credentials_protected():
            raise PermissionError("sealed Workspace CoreWork authority required")
        path = context.workspace_root.resolve() / "state.db"
    else:
        path = protected_execution_path()
    if path is None:
        yield
        return
    try:
        mapping = hosted_postgres.mapped_store("execution", path)
    except hosted_postgres.HostedStorageUnavailable:
        if workspace:
            raise hosted_postgres.HostedStorageUnavailable("sealed Workspace CoreWork binding unavailable") from None
        raise
    schema = mapping["schema"]
    if not schema.startswith("hermes_"):
        if workspace:
            raise PermissionError("native Workspace CoreWork binding required")
        yield
        return

    entry = mapping.get("corework_scheduler")
    if not scoped_runtime_credentials_protected():
        raise PermissionError("sealed CoreWork scheduler authority required")
    if (not isinstance(entry, dict)
            or set(entry) not in ({"owner", "scope", "role", "dsn_env"}, {"owner", "scope", "role", "dsn_env", "weixin"})
            or ("weixin" in entry and (entry["weixin"] is not True or not workspace))
            or not isinstance(entry["owner"], dict)
            or set(entry["owner"]) != set(_OWNER_KEYS)
            or any(not isinstance(value, str) or not value for value in entry["owner"].values())
            or not isinstance(entry["scope"], list)
            or len(entry["scope"]) != 3
            or any(not isinstance(value, str) or not value for value in entry["scope"])
            or not isinstance(entry["role"], str) or not entry["role"]
            or not isinstance(entry["dsn_env"], str)
            or not re.fullmatch(r"SEMANTIER_SESSIONDB_DEV_EXECUTION_DSN_[A-Z0-9_]+", entry["dsn_env"])):
        if workspace:
            raise hosted_postgres.HostedStorageUnavailable("Workspace CoreWork scheduler binding unavailable")
        raise PermissionError("sealed CoreWork scheduler authority required")
    if context is not None and any(getattr(context, key, None) != entry["owner"][key] for key in _OWNER_KEYS):
        raise PermissionError("current CoreWork scheduler owner required")

    token = _selected.set((path, schema, entry))
    verification_token = _principal_verification_cache.set({})
    try:
        yield
    finally:
        _principal_verification_cache.reset(verification_token)
        _selected.reset(token)


def worker_storage_context():
    """Carry the selected store binding without carrying open transactions."""
    context = Context()
    selected = _selected.get()
    if selected is not None:
        context.run(_selected.set, selected)
    workspace = _workspace_execution.get()
    if workspace is not None:
        context.run(_workspace_execution.set, workspace)
    return context


def selected_execution_path():
    selection = _selected.get() or _workspace_execution.get()
    return selection[0] if selection else None


def selected_workspace_execution_schema(path):
    selection = _workspace_execution.get()
    if selection is None:
        return None
    if selection[0] != path:
        raise PermissionError("Workspace execution path changed")
    return selection[1]


@contextmanager
def workspace_execution_storage(context):
    """Bind ordinary Core Work to the current dedicated Workspace execution owner."""
    from storage import hosted_postgres
    from agents.auth_db_postgres import connection
    from agents.sessiondb_dev_selector import _registered_active_workspace_scope

    if (_selected.get() is not None or scoped_runtime_credentials_protected()
            or not hosted_postgres.enabled()):
        raise PermissionError("ordinary Workspace execution storage required")
    if not context.authenticated or context.membership_status != "active":
        raise PermissionError("current Workspace execution identity required")

    home = context.hermes_home.resolve()
    with connection() as identity:
        scope = _registered_active_workspace_scope(
            identity, user_id=context.user_id, workspace_id=context.workspace_id,
            organization_id=context.organization_id, home=home,
        )
    path = home / "state.db"
    if scope.pooled:
        raise PermissionError("dedicated Workspace execution scope required")
    binding = (path, scope.schema)
    if _workspace_execution.get() not in (None, binding):
        raise PermissionError("Workspace execution scope changed")
    token = _workspace_execution.set(binding)
    try:
        yield
    finally:
        _workspace_execution.reset(token)


def workflow_coordination_readable():
    """Use only the already-bound coordination owner; never expand scheduler ACL."""
    selected = _selected.get()
    if selected is None:
        # Ordinary execution storage and local stores retain their current owner.
        return True
    if selected[1] != "hermes_pooled":
        # Dedicated protected scheduler grants contain no coordination tables.
        return False
    from agents import job_store

    # The checked connection enforces the existing exact pooled ACL contract,
    # including rejection of any partial coordination grants.
    with job_store._connect() as conn:
        return _COORDINATION_TABLES.keys() <= pooled_corework_tables(conn, _TABLES).keys()


def scheduler_owner():
    selection = _selected.get()
    return selection[2]["owner"] if selection else None


def persistent_work_workspace(context):
    workspace = os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK_WORKSPACE")
    return bool(workspace and getattr(context, "workspace_id", None) == workspace)


@contextmanager
def persistent_work_storage(context):
    if not persistent_work_workspace(context):
        with scheduler_storage(context):
            yield
        return
    from agents.gateway_identity import resolve_workspace_paths

    root, _ = resolve_workspace_paths(context.workspace_id)
    owner = {key: getattr(context, key, None) for key in _OWNER_KEYS}
    with scheduler_storage(SimpleNamespace(workspace_root=root, **owner), workspace=True):
        token = _persistent_workspace_selected.set(True)
        try:
            yield
        finally:
            _persistent_workspace_selected.reset(token)


def scheduler_operation(*, owned=False):
    """Select the dedicated connection only for scheduled-work operations."""
    def decorate(method):
        @wraps(method)
        def run(self, *args, **kwargs):
            context = (args[0] if args else kwargs["ctx"]) if owned else None
            if _selected.get() is not None:
                owner = scheduler_owner()
                if context is not None and any(getattr(context, key, None) != value for key, value in owner.items()):
                    raise PermissionError("current CoreWork scheduler owner required")
                return method(self, *args, **kwargs)
            with scheduler_storage(context):
                return method(self, *args, **kwargs)
        return run
    return decorate


def connect_if_selected(path, *, autocommit):
    """Return a real driver connection and leave its lifetime with the caller."""
    selection = _selected.get()
    if selection is None:
        return None
    selected_path, schema, entry = selection
    if path != selected_path:
        return None

    import psycopg
    from psycopg import sql
    from psycopg.rows import dict_row

    from agents.auth_db_postgres import connection
    from agents.gateway_identity import resolve_workspace_paths
    from agents.sessiondb_dev_execution import _verify_execution_grants
    from agents.sessiondb_dev_selector import _lock_workspace_registry, _registered_active_workspace_scope
    from storage.hosted_postgres import _row_factory

    if not scoped_runtime_credentials_protected():
        raise PermissionError("sealed CoreWork scheduler authority required")
    dsn = runtime_database_credential(entry["dsn_env"])
    if not dsn:
        raise PermissionError("sealed CoreWork scheduler connection required")
    owner = entry["owner"]
    _, home = resolve_workspace_paths(owner["workspace_id"])
    with connection() as identity:
        _lock_workspace_registry(identity)
        scope = _registered_active_workspace_scope(identity, **owner, home=home.resolve())
        row = identity.execute(
            "SELECT payload_json FROM semantier_identity.users WHERE user_id=%s",
            (owner["user_id"],),
        ).fetchone()
        user = json.loads(row["payload_json"]) if row else {}
        if user.get("disabled") or user.get("status", "active") != "active":
            raise PermissionError("current CoreWork scheduler owner required")
        physical_schema = scope.storage_schema if scope.pooled else scope.schema
        if physical_schema != schema or list(scope.identity) != entry["scope"]:
            raise PermissionError("canonical CoreWork execution scope changed")
        database = (identity.info.host, identity.info.port, identity.info.dbname)

    try:
        conn = psycopg.connect(dsn, autocommit=autocommit, row_factory=dict_row, connect_timeout=5,
                               options="-c search_path=pg_catalog -c timezone=UTC")
    except psycopg.Error:
        raise PermissionError("sealed CoreWork scheduler connection unavailable") from None
    try:
        if (conn.info.host, conn.info.port, conn.info.dbname) != database:
            raise PermissionError("CoreWork scheduler database mismatch")
        tables = _TABLES | _WEIXIN_TABLES if entry.get("weixin") else _TABLES
        outbox_role = None
        if entry.get("weixin"):
            outbox_credential = runtime_database_credential(
                "SEMANTIER_SESSIONDB_DEV_EXECUTION_DSN_CHAT_OUTBOX_" + scope.schema.upper()
            )
            if not outbox_credential:
                raise PermissionError("sealed Workspace chat outbox credential required")
            outbox_role = psycopg.conninfo.conninfo_to_dict(outbox_credential).get("user")
            if not outbox_role or outbox_role == entry["role"]:
                raise PermissionError("distinct Workspace chat outbox login required")
        cache = _principal_verification_cache.get()
        verification_key = (database, schema, entry["role"], tuple(
            (name, tuple(sorted(privileges))) for name, privileges in sorted(tables.items())
        ), outbox_role)
        if scope.pooled:
            from agents.sessiondb_principal import verify_pooled_session_principal

            verify_pooled_session_principal(
                conn, scope, expected_role=entry["role"], scheduler=True,
                tables=pooled_corework_tables(conn, tables),
            )
        elif cache is None or verification_key not in cache:
            _verify_execution_grants(
                conn, schema, tables, entry["role"], scheduler=True, shared_outbox_role=outbox_role,
            )
            if cache is not None:
                cache[verification_key] = True
        conn.execute(sql.SQL("SET search_path TO {},pg_catalog").format(sql.Identifier(schema)))
        conn.row_factory = _row_factory
        if not autocommit:
            conn.commit()
        return conn
    except BaseException:
        conn.close()
        raise

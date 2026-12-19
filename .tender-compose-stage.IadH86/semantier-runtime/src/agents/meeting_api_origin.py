"""Core admission of prospective native API origins; metadata is never authority."""

from contextlib import contextmanager
from datetime import datetime, timezone


@contextmanager
def admitted_api_actor(adapter, boundary, session_id, session_key, profile):
    from contracts.workflow_execution import meeting_context_from_execution_boundary
    from agents.gateway_identity import get_user_organization_context, get_user_record
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionStore, SessionSource

    from gateway.execution_boundary import current_execution_boundary

    current = current_execution_boundary()
    if (current is None or current is not boundary
            or current.audit_metadata.get("authority_source") != "semantier_authenticated_context"
            or not current.user_id or not current.workspace_id):
        raise ValueError("WORKFLOW_AUTHENTICATED_CONTEXT_REQUIRED")
    user = get_user_record(current.user_id)
    if not user or user.get("workspace_id") != current.workspace_id:
        raise ValueError("WORKFLOW_SCOPE_REQUIRED")
    org = get_user_organization_context(current.user_id) or {}
    if not org.get("organization_id"):
        # This hook may attach a meeting origin; it does not authorize chat.
        # Ordinary authenticated turns continue without meeting authority.
        yield
        return
    ctx = meeting_context_from_execution_boundary()
    if not session_id or not session_key:
        # Unaddressable/stateless API turns are not eligible origins.
        yield
        return
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured

    scoped = scoped_development_sessiondb_configured()
    if scoped:
        from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB

        db = getattr(adapter, "_explicit_session_db", None)
        if (not isinstance(db, VerifiedPostgreSQLSessionDB)
                or not db._require_development_genesis or db._revalidate is None or db.read_only
                or db._bound_user != ctx.user_id or db._bound_organization != ctx.organization_id
                or db.scope.workspace_id != ctx.workspace_id
                or db.scope.source_store_id != "workspace-native-" + ctx.workspace_id
                or db.home != boundary.paths.hermes_home
                or adapter._ensure_session_db() is not db):
            raise PermissionError("API_ORIGIN_SCOPED_STORE_REQUIRED")
    else:
        db = adapter._ensure_session_db()
    if db is None:
        raise RuntimeError("API_ORIGIN_DURABLE_STORE_REQUIRED")
    if scoped:
        db.bind_development_api_origin(session_id, session_key)
    else:
        if db.get_session(session_id) is None:
            db.create_session(session_id, source="api_server", user_id=ctx.user_id)
        adapter._bind_declared_conversation(session_id, session_key, strict=True)
    source = SessionSource(
        platform=Platform.API_SERVER,
        chat_id=session_id,
        user_id=ctx.user_id,
        workspace_owner_id=ctx.workspace_id,
        adapter_key="semantier_embedded_api",
        delivery_adapter_key="semantier_embedded_api",
        profile=profile or None,
    )
    store = SessionStore(
        (db.home if scoped else adapter._session_db_home()) / "sessions", GatewayConfig(), session_db=db
    )
    store._db = db
    entry = store.admit_native_api_session(
        session_key=session_key, session_id=session_id, source=source
    )
    origin = {
        "schema_version": "meeting_api_actor_origin.v1",
        "organization_id": ctx.organization_id,
        "workspace_id": ctx.workspace_id,
        "actor_user_id": ctx.user_id,
        "session_id": entry.session_id,
        "session_key": entry.session_key,
        "source": entry.origin.to_dict(),
        "profile": profile or None,
        "adapter_owner": "semantier_embedded_api",
        "authorization_basis": "current_core_identity_scope",
        "authorization_purpose": "meeting_ambiguous_availability_clarification",
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }
    if scoped:
        origin.update(schema_version="meeting_api_actor_origin.v2",
                      sessiondb_scope=list(db.scope.identity))
    from gateway.execution_boundary import bind_execution_boundary
    from dataclasses import replace

    with bind_execution_boundary(
        replace(
            boundary,
            audit_metadata={**boundary.audit_metadata, "api_actor_origin": origin},
        )
    ):
        yield


def prospective_meeting_origin(ctx, workflow_binding):
    """Only the worker's Core-owned admission can supply the stored value."""
    from contracts.workflow_execution import hash_value
    from gateway.execution_boundary import current_execution_boundary

    boundary = current_execution_boundary()
    origin = (
        boundary.audit_metadata.get("api_actor_origin")
        if boundary is not None
        else None
    )
    if origin is None:
        return None
    if (origin["actor_user_id"], origin["organization_id"], origin["workspace_id"]) != (
        ctx.user_id,
        ctx.organization_id,
        ctx.workspace_id,
    ):
        raise PermissionError("API_ORIGIN_SCOPE_MISMATCH")
    return {
        **origin,
        "workflow_binding_hash": hash_value(workflow_binding),
        "definition_hash": workflow_binding["definitionArtifactHash"],
        "execution_hash": workflow_binding["executionHash"],
    }


def verify_prospective_origin(origin, ctx, workflow_binding):
    expected = prospective_meeting_origin(ctx, workflow_binding)
    if expected is None or origin != expected:
        raise PermissionError("API_ORIGIN_ATTESTATION_REQUIRED")
    return origin


def _validated_scoped_admission(record, origin, *, committed=False):
    import hashlib
    import json

    from agents.internal_continuation import DISPATCHED, MAX_CONTINUATION_PAYLOAD_BYTES, PENDING, derive_continuation_id
    from contracts.workflow_execution import hash_value

    try:
        payload = json.loads(record.payload_json)
        owner = origin["actor_user_id"]
        organization = origin["organization_id"]
        workspace = origin["workspace_id"]
        scope_identity = origin["sessiondb_scope"]
        if (
            len(record.payload_json.encode()) > MAX_CONTINUATION_PAYLOAD_BYTES
            or record.state not in ((PENDING, DISPATCHED) if committed else (PENDING,))
            or origin["schema_version"] != "meeting_api_actor_origin.v2"
            or origin["adapter_owner"] != "semantier_embedded_api"
            or payload["kind"] != "AGENT_CONTINUE"
            or payload["api_actor_origin_hash"] != hash_value(origin)
            or record.workspace_id != workspace
            or record.session_key != origin["session_key"]
            or not all(isinstance(key, str) and key for key in (owner, organization, workspace))
            or hashlib.sha256(record.payload_json.encode()).hexdigest() != record.payload_hash
            or derive_continuation_id(
                workspace_id=record.workspace_id, workflow_id=record.workflow_id,
                event_id=record.event_id, session_key=record.session_key,
                payload_json=record.payload_json,
            ) != record.continuation_id
        ):
            raise ValueError("inconsistent scoped meeting origin")
    except (KeyError, TypeError, ValueError, AttributeError):
        raise PermissionError("API_ORIGIN_SCOPED_ADMISSION_MISMATCH") from None

    return owner, organization, workspace, scope_identity


@contextmanager
def _scoped_meeting_registry_lease(record, origin, *, committed=False):
    """Hold the active owner and exact source checks through the native transaction."""
    import os

    from agents.auth_db_postgres import connection
    from agents.gateway_identity import resolve_workspace_paths
    from agents.sessiondb_dev_selector import (
        _lock_workspace_registry,
        _registered_active_workspace_scope,
        scoped_development_sessiondb_configured,
    )

    if not scoped_development_sessiondb_configured() or os.environ.get("HERMES_DATABASE_URL"):
        raise PermissionError("API_ORIGIN_SCOPED_STORE_REQUIRED")
    owner, organization, workspace, scope_identity = _validated_scoped_admission(record, origin, committed=committed)
    _, home = resolve_workspace_paths(workspace)

    with connection() as conn:
        if conn.execute("SHOW transaction_isolation").fetchone()["transaction_isolation"] != "read committed":
            raise PermissionError("read committed identity transaction required")
        _lock_workspace_registry(conn)
        scope = _registered_active_workspace_scope(
            conn, user_id=owner, workspace_id=workspace,
            organization_id=organization, home=home.resolve(),
        )
        if scope_identity != list(scope.identity):
            raise PermissionError("API_ORIGIN_SCOPED_SOURCE_MISMATCH")
        yield scope, home, (conn.info.host, conn.info.port, conn.info.dbname), owner, organization


def verify_scoped_meeting_admission_source(record, origin, *, check_native_session=False):
    """Check a loaded admission and its immutable meeting origin before credential selection."""
    from agents.sessiondb_dev_selector import _scoped_credential

    with _scoped_meeting_registry_lease(record, origin) as (scope, home, database, _, _):
        if check_native_session:
            from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB

            session_id = origin.get("session_id")
            if not isinstance(session_id, str) or not session_id.startswith(scope.workspace_id + ":"):
                raise PermissionError("API_ORIGIN_SCOPED_SESSION_REQUIRED")
            dsn, role, pair = _scoped_credential(scope, history_worker=True)
            with VerifiedPostgreSQLSessionDB(
                dsn, scope, home=home, expected_role=role,
                expected_database=database,
                require_development_genesis=True, read_only=True, history_role_pair=pair,
            ) as db:
                with db._transaction(read_only=True, repeatable_read=True) as reader:
                    _check_scoped_native_session_on_conn(db, reader, record, origin)

            writer_dsn, writer_role, writer_pair = _scoped_credential(scope, history_worker=False)
            if writer_pair != pair:
                raise PermissionError("API_ORIGIN_SCOPED_CREDENTIALS_CHANGED")
            with VerifiedPostgreSQLSessionDB(
                writer_dsn, scope, home=home, expected_role=writer_role,
                expected_database=database,
                require_development_genesis=True, history_role_pair=writer_pair,
            ) as writer:
                with writer._transaction() as writer_conn:
                    writer._lock_conversation(writer_conn, session_id)
                    _check_scoped_native_session_on_conn(writer, writer_conn, record, origin)
                    if not writer_conn.execute(
                        """SELECT bool_and(pg_catalog.has_table_privilege(current_user, target, operation)) AS allowed
                           FROM unnest(%s::text[], %s::text[]) AS permissions(target, operation)""",
                        ([scope.storage_schema + ".session_turn_leases"] * 3 + [scope.storage_schema + ".messages"],
                         ["INSERT", "UPDATE", "DELETE", "INSERT"]),
                    ).fetchone()["allowed"]:
                        raise PermissionError("API_ORIGIN_SCOPED_WRITER_REQUIRED")
        return scope


@contextmanager
def _open_scoped_meeting_writer(record, origin, *, expected_scope, expected_database, verify_case, committed=False):
    """Borrow the persisted actor's verified native writer without a request cookie."""
    from agents.sessiondb_dev_selector import _scoped_credential
    from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB

    @contextmanager
    def selection():
        if verify_case() != origin:
            raise PermissionError("scoped Meeting origin changed")
        with _scoped_meeting_registry_lease(record, origin, committed=committed) as binding:
            scope, _, database, _, _ = binding
            if scope != expected_scope or database != expected_database:
                raise PermissionError("scoped Meeting writer binding changed")
            yield binding, _scoped_credential(scope, history_worker=False, require_pair=True)

    with selection() as initial:
        (scope, home, database, user, organization), (dsn, role, pair) = initial

    @contextmanager
    def revalidate():
        with selection() as current:
            if current != initial:
                raise PermissionError("scoped Meeting writer selection changed")
            yield

    with VerifiedPostgreSQLSessionDB(
        dsn, scope, home=home, expected_role=role, expected_database=database,
        require_development_genesis=True, revalidate=revalidate, bound_user=user,
        bound_organization=organization, history_role_pair=pair,
    ) as writer:
        yield writer


def claim_development_meeting_turn(writer, record, origin, *, holder):
    """Claim and persist one acceptance under the caller's already verified native owner."""
    import os
    import time

    from psycopg import sql
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured
    from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB
    from hermes_state_postgresql_leases import claim_lease_row

    if (not scoped_development_sessiondb_configured() or os.environ.get("HERMES_DATABASE_URL")
            or not isinstance(writer, VerifiedPostgreSQLSessionDB) or writer.read_only
            or not writer._require_development_genesis or writer._revalidate is None
            or not isinstance(holder, str) or not holder.strip()):
        raise PermissionError("scoped Meeting turn writer required")
    owner, organization, workspace, identity = _validated_scoped_admission(record, origin)
    session_id = origin.get("session_id")
    if (identity != list(writer.scope.identity) or workspace != writer.scope.workspace_id
            or owner != writer._bound_user or organization != writer._bound_organization
            or not isinstance(session_id, str) or not session_id.startswith(workspace + ":")):
        raise PermissionError("scoped Meeting turn source mismatch")

    with writer._transaction() as conn:
        key = writer._lock_conversation(conn, session_id)
        _check_scoped_native_session_on_conn(writer, conn, record, origin, lock_rows=True)
        existing = conn.execute(sql.SQL(
            "SELECT 1 FROM {} WHERE session_id=%s AND platform_message_id=%s LIMIT 1"
        ).format(writer.table("messages")), (session_id, record.continuation_id)).fetchone()
        if existing:
            return False
        now = time.time()
        acquired, _ = claim_lease_row(conn, "session_turn_leases", "conversation_id", key, holder, now, now + 120)
        if not acquired:
            return False
        writer._guard_on_conn(conn, session_id, turn_lease_holder=holder)
        writer._append_on_conn(conn, session_id, [{
            "role": "user", "content": record.payload_json, "platform_message_id": record.continuation_id,
            "display_kind": "hidden", "display_metadata": {"internal": True, "allow_gateway_control": False},
        }])
        return True


def _project_scoped_meeting_result(writer, record, origin, result, *, holder):
    """Project the verified committed result and release only this turn's lease."""
    from psycopg import sql
    from hermes_state_messages import internal_result_metadata

    session_id = origin["session_id"]
    result_id = record.continuation_id + ":result"
    metadata = internal_result_metadata(result["response_hash"], None, None)
    with writer._transaction() as conn:
        key = writer._lock_conversation(conn, session_id)
        _check_scoped_native_session_on_conn(writer, conn, record, origin, lock_rows=True)
        marker = conn.execute(sql.SQL(
            "SELECT role, content, display_kind, active FROM {} "
            "WHERE session_id=%s AND platform_message_id=%s FOR SHARE"
        ).format(writer.table("messages")), (session_id, record.continuation_id)).fetchall()
        if (len(marker) != 1 or marker[0]["role"] != "user" or marker[0]["content"] != record.payload_json
                or marker[0]["display_kind"] != "hidden" or not marker[0]["active"]):
            raise PermissionError("scoped Meeting result acceptance marker changed")
        if holder is not None:
            conn.execute(sql.SQL("DELETE FROM {} WHERE conversation_id=%s AND holder=%s").format(
                writer.table("session_turn_leases"),
            ), (key, holder))
        prior = conn.execute(sql.SQL(
            "SELECT * FROM {} WHERE session_id=%s AND platform_message_id=%s FOR SHARE"
        ).format(writer.table("messages")), (session_id, result_id)).fetchall()
        if prior:
            decoded = writer._decode_message(prior[0])
            if (len(prior) != 1 or decoded["role"] != "assistant"
                    or decoded["content"] != result["response"] or decoded.get("display_metadata") != metadata):
                raise ValueError("INTERNAL_RESULT_IDENTITY_CONFLICT")
            return prior[0]["id"]
        writer._guard_on_conn(conn, session_id)
        return writer._append_on_conn(conn, session_id, [{
            "role": "assistant", "content": result["response"], "platform_message_id": result_id,
            "display_metadata": metadata,
        }])[0]


def _check_scoped_native_session_on_conn(db, conn, record, origin, *, lock_rows=False):
    import json
    from psycopg import sql

    session_id = origin["session_id"]
    owner = origin["actor_user_id"]
    row_lock = sql.SQL(" FOR SHARE" if lock_rows else "")
    row = conn.execute(sql.SQL(
        "SELECT user_id, session_key, source, ended_at FROM {} WHERE id=%s{}"
    ).format(db.table("sessions"), row_lock), (session_id,)).fetchone()
    if (not row or row["session_key"] != record.session_key
            or row["user_id"] != owner or row["source"] != "api_server"
            or row["ended_at"] is not None
            or db._development_session_creation_pending_on_conn(conn, session_id)):
        raise PermissionError("API_ORIGIN_SCOPED_SESSION_REQUIRED")
    if not conn.execute(
        "SELECT pg_catalog.has_table_privilege(current_user,%s,'SELECT') AS allowed",
        (db.scope.storage_schema + ".gateway_routing",),
    ).fetchone()["allowed"]:
        raise PermissionError("API_ORIGIN_SCOPED_ROUTING_READER_REQUIRED")
    route = conn.execute(sql.SQL(
        "SELECT entry_json FROM {} WHERE scope=%s AND session_key=%s{}"
    ).format(db.table("gateway_routing"), row_lock), (
        str((db.home / "sessions").resolve()), record.session_key,
    )).fetchone()
    try:
        entry = json.loads(route["entry_json"]) if route else None
        if (not isinstance(entry, dict)
                or entry.get("session_id") != session_id
                or entry.get("session_key") != record.session_key
                or entry.get("platform") != "api_server"
                or not isinstance(origin.get("source"), dict)
                or entry.get("origin") != origin["source"]):
            raise ValueError("native route differs from the admitted source")
    except (TypeError, ValueError):
        raise PermissionError("API_ORIGIN_SCOPED_ROUTE_MISMATCH") from None

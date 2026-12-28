"""DEVELOPMENT-only server-owned selection for a personal workspace store.

Credential references are process configuration; request data cannot supply a
schema, role or DSN. A scheduled Work check uses only the independent reader
and the exact authority retained after signed enrollment.
"""
import json
import logging
import os
import sqlite3
import stat
from contextlib import closing, contextmanager
from collections.abc import Callable
from pathlib import Path
import re

from agents.session_mode import SessionMode, workspace_session_mode
from agents.task_process_boundary import runtime_database_credential
from agents.auth_session import session_cookie_max_age, session_issue_time


_logger = logging.getLogger(__name__)


def development_postgres_sessiondb():
    """Keep DEVELOPMENT's shared execution owners closed during credential rollback."""
    return os.environ.get("SEMANTIER_ENVIRONMENT") == "development" and workspace_session_mode() is not SessionMode.LOCAL


def scoped_development_sessiondb_configured():
    """Identify the candidate composition before using a scoped execution owner."""
    return (development_postgres_sessiondb()
            and runtime_database_credential("SEMANTIER_SESSIONDB_DEV_CREDENTIAL_MAP") is not None)


def scoped_session_execution_enabled() -> bool:
    return (workspace_session_mode() is SessionMode.POSTGRES_EXCLUSIVE
            and os.environ.get("SEMANTIER_ENVIRONMENT") == "development"
            and scoped_development_sessiondb_configured())


def _local_identity(path: Path, *, initializing: bool = False):
    """Retain the selected LOCAL directory and regular, unaliased database."""
    home = path.parent
    configured = Path(os.environ.get("SEMANTIER_LOCAL_STATE_DIR") or home).expanduser().absolute()
    if configured != home or home.resolve(strict=True) != home:
        raise SessionIsolationUnavailable()
    parent = home.lstat()
    if initializing and os.name == "posix" and (parent.st_uid != os.geteuid() or parent.st_mode & 0o022):
        raise SessionIsolationUnavailable()
    main = path.lstat()
    for suffix in ("", "-wal", "-shm", "-journal", ".quarantine.lock"):
        try:
            info = main if not suffix else path.with_name(path.name + suffix).lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise SessionIsolationUnavailable()
        if os.name == "posix" and (info.st_uid != os.geteuid() or (initializing and info.st_mode & 0o022)):
            raise SessionIsolationUnavailable()
    return parent.st_dev, parent.st_ino, main.st_dev, main.st_ino


def _local_schema_ready(path: Path) -> bool:
    """Only the exact durable owner's schema can authorize a first native open."""
    from hermes_state_holders import read_only_db_uri
    from hermes_state_schema import schema_read_probe_statements

    metadata = "SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY type, name"
    with closing(sqlite3.connect(read_only_db_uri(path), uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='sessions'").fetchone():
            for statement in schema_read_probe_statements():
                db.execute(statement)
            return True

        from agents.durable_responsibility import DurableResponsibilityStore

        with closing(sqlite3.connect(":memory:")) as expected:
            DurableResponsibilityStore.ensure_schema(expected)
            if db.execute(metadata).fetchall() != expected.execute(metadata).fetchall():
                raise SessionIsolationUnavailable()
        if (db.execute("PRAGMA journal_mode").fetchone() != ("wal",)
                or db.execute("PRAGMA application_id").fetchone() != (0,)
                or db.execute("PRAGMA user_version").fetchone() != (0,)
                or db.execute("PRAGMA integrity_check(1)").fetchone() != ("ok",)
                or db.execute("PRAGMA foreign_key_check").fetchone() is not None):
            raise SessionIsolationUnavailable()
        return False


def _open_local_read(path: Path, local_home: Callable[[], Path]):
    from hermes_state_backend import open_session_db
    from hermes_state_dbfile import quarantine_cross_process_lock
    from storage import hosted_postgres

    try:
        identity = _local_identity(path)

        def revalidate(*, initializing=False):
            if (workspace_session_mode() is not SessionMode.LOCAL or local_home() != path.parent
                    or (initializing and hosted_postgres.enabled())
                    or _local_identity(path, initializing=initializing) != identity):
                raise SessionIsolationUnavailable()

        if not _local_schema_ready(path):
            # The first reader may have a sibling doing the same bootstrap. Recheck
            # the selected file and schema inside Hermes' own startup lock.
            revalidate(initializing=True)
            with quarantine_cross_process_lock(path) as acquired:
                if not acquired:
                    raise SessionIsolationUnavailable()
                revalidate(initializing=True)
                if not _local_schema_ready(path):
                    revalidate(initializing=True)
                    open_session_db(db_path=path, read_only=False).close()
        revalidate()
        return open_session_db(db_path=path, read_only=True)
    except SessionIsolationUnavailable:
        raise
    except (OSError, sqlite3.Error):
        raise SessionIsolationUnavailable() from None


def open_interactive_session_db(context, *, local_home: Callable[[], Path], read_only: bool):
    """Never select the standalone database on an unqualified hosted request."""
    if workspace_session_mode() is SessionMode.LOCAL:
        from hermes_state_backend import open_session_db

        path = local_home() / "state.db"
        if read_only:
            try:
                path.lstat()
            except FileNotFoundError:
                pass  # Preserve the native first-open path for a new home.
            except OSError:
                raise SessionIsolationUnavailable() from None
            else:
                return _open_local_read(path, local_home)
        return open_session_db(db_path=path, read_only=False)
    if not scoped_session_execution_enabled():
        raise SessionIsolationUnavailable()
    return open_workspace_session_db(context, read_only=read_only)


class SessionIsolationUnavailable(PermissionError):
    """The configured hosted store has no qualified interactive binding."""


def _require_identity_login_without_session_access(conn):
    row = conn.execute("""SELECT current_user=session_user AS same_login,
      NOT (r.rolsuper OR r.rolcreatedb OR r.rolcreaterole OR r.rolreplication OR r.rolbypassrls)
       AND NOT pg_catalog.has_database_privilege(current_user,pg_catalog.current_database(),'CREATE') AS restricted,
      EXISTS (SELECT 1 FROM pg_catalog.pg_roles x WHERE x.rolname<>current_user
              AND pg_catalog.pg_has_role(current_user,x.oid,'MEMBER')) AS membership,
      EXISTS (SELECT 1 FROM pg_catalog.pg_namespace n WHERE pg_catalog.left(n.nspname,7)='hermes_'
              AND (n.nspowner=r.oid OR pg_catalog.has_schema_privilege(current_user,n.oid,'USAGE,CREATE')))
      OR EXISTS (SELECT 1 FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
        WHERE pg_catalog.left(n.nspname,7)='hermes_' AND c.relkind IN ('r','p','v','m','S')
          AND (c.relowner=r.oid OR CASE WHEN c.relkind='S'
               THEN pg_catalog.has_sequence_privilege(current_user,c.oid,'USAGE,SELECT,UPDATE')
               ELSE pg_catalog.has_table_privilege(current_user,c.oid,'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
                    OR (EXISTS (SELECT 1 FROM pg_catalog.pg_attribute a WHERE a.attrelid=c.oid
                         AND a.attnum>0 AND NOT a.attisdropped AND a.attacl IS NOT NULL)
                        AND pg_catalog.has_any_column_privilege(current_user,c.oid,'SELECT,INSERT,UPDATE,REFERENCES'))
               END))
      OR EXISTS (SELECT 1 FROM pg_catalog.pg_proc p JOIN pg_catalog.pg_namespace n ON n.oid=p.pronamespace
        WHERE pg_catalog.left(n.nspname,3)<>'pg_' AND n.nspname<>'information_schema'
          AND p.prosecdef AND pg_catalog.has_schema_privilege(current_user,n.oid,'USAGE')
          AND pg_catalog.has_function_privilege(current_user,p.oid,'EXECUTE')
          AND NOT EXISTS (SELECT 1 FROM (VALUES
            (pg_catalog.to_regprocedure('semantier_identity.provision_workspace_storage(text,text)')),
            (pg_catalog.to_regprocedure('semantier_identity.provision_winman_profile(text,text,text)')),
            (pg_catalog.to_regprocedure('semantier_identity.activate_winman_profile(text,text,text,text,bigint,bigint)')),
            (pg_catalog.to_regprocedure('semantier_identity.record_winman_stage(text,text,text,text,text,bigint,bigint)'))
          ) AS workspace_owner_functions(oid) WHERE workspace_owner_functions.oid=p.oid)) AS session_access
      FROM pg_catalog.pg_roles r WHERE r.rolname=current_user""").fetchone()
    if not row or not row['same_login'] or not row['restricted'] or row['membership'] or row['session_access']:
        raise PermissionError("identity login has session database authority")


def _registered_wingman_scope(conn, context, parent_scope, workspace_home):
    """Read the existing materialized profile under the allocator's locks."""
    from agents.core_file_scope import reject_links
    from hermes_constants import named_profile_is_live
    from hermes_state_postgresql import SessionScope

    locked = conn.execute("""SELECT
        pg_catalog.pg_try_advisory_xact_lock_shared(pg_catalog.hashtext('winman-profile-install'))
        AND pg_catalog.pg_try_advisory_xact_lock_shared(pg_catalog.hashtext('winman-profile'),
                                                       pg_catalog.hashtext(%s)) AS acquired""",
        (context.user_id,)).fetchone()
    if not locked['acquired']:
        raise ValueError('Wingman provisioning maintenance in progress')
    unprotected = conn.execute("""SELECT pg_catalog.has_table_privilege(
        current_user,'semantier_identity.winman_profile_bindings','INSERT,UPDATE,DELETE,TRUNCATE')
        OR pg_catalog.has_any_column_privilege(
           current_user,'semantier_identity.winman_profile_bindings','INSERT,UPDATE') AS unsafe""").fetchone()
    if unprotected['unsafe']:
        raise ValueError('protected Wingman binding required')
    row = conn.execute("""SELECT bot_id,tenant_id,source_store_id,schema_name,hermes_home
        FROM semantier_identity.winman_profile_bindings
        WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND materialized""",
        (context.user_id, context.workspace_id, context.organization_id)).fetchone()
    if row is None or not re.fullmatch(r'bot_[a-f0-9]{32}', row['bot_id']):
        raise ValueError('materialized Wingman binding required')
    home = workspace_home / 'profiles' / ('winman-' + row['bot_id'][4:])
    scope = SessionScope(parent_scope.tenant_id, parent_scope.workspace_id, 'winman-native-' + context.user_id, pooled=parent_scope.pooled)
    if (row['tenant_id'], row['source_store_id'], row['schema_name'], row['hermes_home']) != (
        scope.tenant_id, scope.source_store_id, scope.storage_schema, str(home),
    ) or scope == parent_scope:
        raise ValueError('Wingman source binding mismatch')
    reject_links(home)
    if not named_profile_is_live(home):
        raise ValueError('live Wingman profile required')
    return scope, home


def _lock_workspace_registry(conn):
    # Hold the provisioning owner's lock through the scoped transaction,
    # including maintenance steps before it takes the registry table lock.
    maintenance = conn.execute("""SELECT pg_catalog.pg_try_advisory_xact_lock_shared(
        pg_catalog.hashtext('workspace-provisioning-install')) AS acquired""").fetchone()
    if not maintenance['acquired']:
        raise PermissionError('workspace provisioning maintenance in progress')
    _require_identity_login_without_session_access(conn)


def _registered_active_workspace_scope(conn, *, user_id, workspace_id, organization_id, home):
    split = os.environ.get('SEMANTIER_TRUSTED_INFERENCE_SPLIT') == '1'
    if split:
        from agents.auth_db_postgres import lock_scoped_identity_user

        lock_scoped_identity_user(conn, user_id)
    query = """SELECT b.user_id,b.workspace_id,b.tenant_id,b.source_store_id,
        b.schema_name,b.hermes_home,u.payload_json FROM semantier_identity.workspace_runtime_bindings b
        JOIN semantier_identity.users u ON u.user_id=b.user_id
        WHERE b.user_id=%s AND b.workspace_id=%s"""
    if not split:
        query += " FOR SHARE OF u"
    row = conn.execute(query, (user_id, workspace_id)).fetchone()
    if row is None:
        raise PermissionError('current workspace binding required')
    return _validate_active_workspace_binding(row, home=home, organization_id=organization_id)


def _validate_active_workspace_binding(row, *, home, organization_id):
    from agents.workspace_storage_provisioning import registered_workspace_scope

    try:
        payload = json.loads(row['payload_json'])
        memberships = payload.get('organization_memberships', [])
        if (not isinstance(memberships, list)
                or payload.get('organization_id') != organization_id
                or payload.get('membership_status') != 'active'
                or not any(isinstance(m, dict) and m.get('organization_id') == organization_id
                           and m.get('membership_status') == 'active' for m in memberships)
                or row['hermes_home'] != str(home)):
            raise ValueError('identity mismatch')
        values = tuple(row[k] for k in ('user_id','workspace_id','tenant_id','source_store_id',
                                        'schema_name','hermes_home','payload_json'))
        return registered_workspace_scope(values, home.parent, pooled=row["schema_name"] == "hermes_pooled")
    except (KeyError, TypeError, ValueError, AttributeError):
        raise PermissionError('current workspace binding required') from None


def select_development_meeting_preflight_scope(state_db_path):
    """Resolve the scheduler's exact personal Workspace from protected identity data."""
    from agents.auth_db_postgres import connection
    from agents.gateway_identity import resolve_workspace_paths

    if not scoped_development_sessiondb_configured() or os.environ.get("HERMES_DATABASE_URL"):
        raise PermissionError("scoped DEVELOPMENT continuation required")
    path = Path(state_db_path).resolve()
    if path.name != "state.db":
        raise PermissionError("scoped Meeting continuation path required")
    with connection() as conn:
        if conn.execute("SHOW transaction_isolation").fetchone()["transaction_isolation"] != "read committed":
            raise PermissionError("read committed identity transaction required")
        _lock_workspace_registry(conn)
        rows = conn.execute("""SELECT b.user_id,b.workspace_id,b.tenant_id,b.source_store_id,
            b.schema_name,b.hermes_home,u.payload_json FROM semantier_identity.workspace_runtime_bindings b
            JOIN semantier_identity.users u ON u.user_id=b.user_id
            WHERE b.hermes_home=%s FOR SHARE OF u""", (str(path.parent),)).fetchall()
        if len(rows) != 1:
            raise PermissionError("current workspace binding required")
        row = rows[0]
        try:
            organization = json.loads(row["payload_json"])["organization_id"]
            _, home = resolve_workspace_paths(row["workspace_id"])
            if not isinstance(organization, str) or not organization or home.resolve() != path.parent:
                raise ValueError("workspace home or organization changed")
        except (KeyError, TypeError, ValueError, AttributeError):
            raise PermissionError("current workspace binding required") from None
        scope = _validate_active_workspace_binding(row, home=path.parent, organization_id=organization)
        return scope, path, (conn.info.host, conn.info.port, conn.info.dbname)


def _scoped_credential(scope, *, history_worker, require_pair=False):
    """Resolve only the server-configured login for an already checked scope."""
    try:
        config = json.loads(runtime_database_credential('SEMANTIER_SESSIONDB_DEV_CREDENTIAL_MAP', '{}'))
        entry = config[scope.schema]
        if not isinstance(entry, dict) or set(entry) not in (
                {'role', 'dsn_env'}, {'role', 'dsn_env', 'history_reader'}):
            raise ValueError('credential configuration invalid')
        writer = {key: entry[key] for key in ('role', 'dsn_env')}
        reader = entry.get('history_reader')
        roles = None
        if 'history_reader' in entry:
            if not isinstance(reader, dict) or set(reader) != {'role', 'dsn_env'}:
                raise ValueError('history credential configuration invalid')
            if writer['role'] == reader['role'] or writer['dsn_env'] == reader['dsn_env']:
                raise ValueError('history credential must be independent')
            roles = (writer['role'], reader['role'])
        for credential in [writer] + ([reader] if reader is not None else []):
            if (not isinstance(credential['role'], str) or not credential['role']
                    or not isinstance(credential['dsn_env'], str)
                    or not re.fullmatch(r'SEMANTIER_SESSIONDB_DEV_DSN_[A-Z0-9_]+', credential['dsn_env'])):
                raise ValueError('credential configuration invalid')
        if require_pair and roles is None:
            raise ValueError('independent Wingman credential pair required')
        selected = reader if history_worker else writer
        if selected is None:
            raise ValueError('independent history credential required')
        dsn = runtime_database_credential(selected['dsn_env'])
        if not dsn:
            raise ValueError('credential unavailable')
        return dsn, selected['role'], roles
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        _logger.warning("Scoped session credential selection refused reason=%s", str(error))
        raise PermissionError('current scoped session credential unavailable') from None


@contextmanager
def _selected_workspace_credential(context, *, history_worker=False, wingman_profile=False):
    """Resolve the current protected binding and server-owned credential."""
    if (os.environ.get('SEMANTIER_ENVIRONMENT') != 'development'
            or os.environ.get('HERMES_DATABASE_URL')
            or not getattr(context, 'authenticated', False)
            or getattr(context, 'membership_status', None) != 'active'
            or any(not isinstance(getattr(context, key, None), str)
                   or not getattr(context, key).strip()
                   for key in ('user_id', 'workspace_id', 'organization_id'))):
        raise PermissionError('development scoped session authority required')
    from agents.auth_db_postgres import connection, lock_session_revocation
    from agents.auth_db import is_postgresql, is_session_revoked

    token_hash = getattr(context, 'session_token_hash', None)
    if not isinstance(token_hash, str) or not re.fullmatch(r'[0-9a-f]{64}', token_hash):
        raise PermissionError('current authenticated session required')
    issued_at = getattr(context, 'session_issued_at', None)
    if type(issued_at) is not int or not 0 <= session_issue_time() - issued_at < session_cookie_max_age():
        raise PermissionError('current authenticated session required')
    home = Path(context.hermes_home).expanduser().resolve()
    with connection() as conn:
        # The revocation row must be read from a fresh snapshot after taking
        # its advisory lock, including when an outer identity transaction is reused.
        if conn.execute('SHOW transaction_isolation').fetchone()['transaction_isolation'] != 'read committed':
            raise PermissionError('read committed identity transaction required')
        _lock_workspace_registry(conn)
        if is_postgresql():
            lock_session_revocation(conn, token_hash, shared=True)
            revoked = conn.execute('SELECT 1 FROM semantier_identity.revoked_sessions WHERE token_hash=%s',
                                   (token_hash,)).fetchone() is not None
        else:
            # Mixed-store fixtures use the SQLite authentication owner; that
            # revocation cannot be serialized by the PostgreSQL lock.
            revoked = is_session_revoked(token_hash)
        if revoked:
            raise PermissionError('current authenticated session required')
        scope = _registered_active_workspace_scope(
            conn, user_id=context.user_id, workspace_id=context.workspace_id,
            organization_id=context.organization_id, home=home,
        )
        try:
            if wingman_profile:
                scope, home = _registered_wingman_scope(conn, context, scope, home)
            dsn, role, roles = _scoped_credential(
                scope, history_worker=history_worker, require_pair=wingman_profile,
            )
        except (KeyError, TypeError, ValueError, AttributeError):
            raise PermissionError('current scoped session credential unavailable') from None
        # Revocation and membership locks can wait past the signed expiry.
        if not 0 <= session_issue_time() - issued_at < session_cookie_max_age():
            raise PermissionError('current authenticated session required')
        database = (conn.info.host, conn.info.port, conn.info.dbname)
        yield dsn, scope, home, role, database, roles


@contextmanager
def _scheduled_history_selection(context):
    from agents.auth_db_postgres import connection
    from agents.task_process_boundary import scoped_runtime_credentials_protected

    if (os.environ.get("SEMANTIER_ENVIRONMENT") != "development"
            or os.environ.get("HERMES_DATABASE_URL")
            or not scoped_runtime_credentials_protected()
            or not context.authenticated or context.membership_status != "active"):
        raise PermissionError("protected DEVELOPMENT scheduled Workspace required")
    with connection() as conn:
        if conn.execute("SHOW transaction_isolation").fetchone()["transaction_isolation"] != "read committed":
            raise PermissionError("read committed identity transaction required")
        _lock_workspace_registry(conn)
        home = context.hermes_home.resolve()
        scope = _registered_active_workspace_scope(
            conn, user_id=context.user_id, workspace_id=context.workspace_id,
            organization_id=context.organization_id, home=home,
        )
        dsn, role, roles = _scoped_credential(scope, history_worker=True, require_pair=True)
        yield scope, home, dsn, role, roles, (conn.info.host, conn.info.port, conn.info.dbname)


def pin_scheduled_session_scope(context, canonical):
    """Retain the physical scope of one session resolved under signed enrollment."""
    db = open_workspace_session_db(context, history_worker=True)
    try:
        if not db.has_governed_scheduled_session(canonical):
            raise PermissionError("scheduled Workspace session unavailable")
        return list(db.scope.identity)
    finally:
        db.close()


def require_scheduled_workspace_session(context, canonical, expected_scope):
    """Revalidate the registered Workspace and expose only exact session existence."""
    with _scheduled_history_selection(context) as selection:
        scope, home, dsn, role, roles, database = selection
        if list(scope.identity) != expected_scope or not canonical.startswith(context.workspace_id + ":"):
            raise PermissionError("scheduled Workspace session binding changed")

    @contextmanager
    def revalidate():
        with _scheduled_history_selection(context) as current:
            if current != selection:
                raise PermissionError("scheduled Workspace session binding changed")
            yield

    from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB
    db = VerifiedPostgreSQLSessionDB(
        dsn, scope, home=home, expected_role=role, expected_database=database,
        require_development_genesis=True, read_only=True, revalidate=revalidate,
        bound_user=context.user_id, bound_organization=context.organization_id, history_role_pair=roles,
    )
    try:
        if not db.has_governed_scheduled_session(canonical):
            raise PermissionError("scheduled Workspace session unavailable")
    finally:
        db.close()


def open_workspace_session_db(context, *, read_only=False, history_worker=False):
    """Open an authenticated personal workspace store."""
    return _open_scoped_session_db(context, read_only=read_only, history_worker=history_worker,
                                   wingman_profile=False)


def open_wingman_session_db(context, *, write=False):
    """Open an existing Wingman store with the explicitly selected operation credential."""
    return _open_scoped_session_db(context, read_only=not write, history_worker=not write,
                                   wingman_profile=True)


def _open_scoped_session_db(context, *, read_only, history_worker, wingman_profile):
    """Open a store that revalidates current selection before each transaction."""
    if history_worker:
        read_only = True
    with _selected_workspace_credential(context, history_worker=history_worker, wingman_profile=wingman_profile) as selection:
        pass
    bound_user = context.user_id
    bound_organization = context.organization_id
    bound_session = (context.session_token_hash, context.session_issued_at)

    @contextmanager
    def revalidate():
        with _selected_workspace_credential(context, history_worker=history_worker, wingman_profile=wingman_profile) as current:
            if (current != selection or context.user_id != bound_user or context.organization_id != bound_organization
                    or (context.session_token_hash, context.session_issued_at) != bound_session):
                raise PermissionError('scoped session authority changed')
            yield

    dsn, scope, home, role, database, roles = selection
    from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB
    return VerifiedPostgreSQLSessionDB(dsn, scope, home=home, expected_role=role,
                                       expected_database=database, require_development_genesis=True,
                                       read_only=read_only, revalidate=revalidate, bound_user=bound_user,
                                       bound_organization=bound_organization, history_role_pair=roles,
                                       session_issued_at=bound_session[1])


class WorkerRequestError(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


@contextmanager
def _worker_store(context, binding, *, read_only=False, admitting=None):
    from hermes_state_errors import (
        CompressionSessionBusyError, SessionActiveWriteGuardError, SessionTurnLeaseLostError,
    )
    from hermes_state_runtime import RuntimeStoreError

    if binding is None:
        from agents.sessiondb_workers import ManagedWorkspaceWorkers
        binding = ManagedWorkspaceWorkers
    try:
        with open_workspace_session_db(context, read_only=read_only) as db:
            if admitting is not None and db.development_session_creation_pending(admitting):
                raise WorkerRequestError("worker_session_pending")
            yield binding(db, context.user_id)
    except (CompressionSessionBusyError, SessionActiveWriteGuardError, SessionTurnLeaseLostError) as exc:
        raise WorkerRequestError("session_busy") from exc
    except RuntimeStoreError as exc:
        raise WorkerRequestError(exc.reason) from exc


def _cloud_worker_launch_selection(session: dict, organization_id: str) -> dict:
    from hermes_state_sessions import _parse_model_config

    lock = _parse_model_config(session.get("model_config")).get("browser_model_lock")
    options = lock.get("model_options") if isinstance(lock, dict) else None
    binding = options.get("semantier_cloud") if isinstance(options, dict) else None
    if (not isinstance(binding, dict) or lock.get("confirmed") is not True
            or binding.get("organization_id") != organization_id
            or lock.get("model") != session.get("model")):
        raise WorkerRequestError("cloud_worker_confirmed_model_required")
    selection = {"model": lock.get("model"), "account_id": binding.get("account_id"),
                 "revision": binding.get("capability_revision")}
    if any(not isinstance(value, str) or not value for value in selection.values()):
        raise WorkerRequestError("cloud_worker_confirmed_model_required")
    from agents.social_managed_owner import selected_dev_draft_candidate
    if selected_dev_draft_candidate():
        selection["social_draft_qualification"] = True
    return selection


def admit_workspace_worker(context, *, session_id: str, execution_ref: str, claim: str,
                           local_turn: bool, binding=None) -> dict:
    """Project the confirmed assignment inside the native admission transaction."""
    with _worker_store(context, binding, admitting=session_id) as workers:
        return workers.admit(
            session_id=session_id, execution_id="cloud:" + execution_ref, claim=claim,
            project_launch=(lambda row: _cloud_worker_launch_selection(row, context.organization_id))
            if local_turn else None,
        )


def read_workspace_completion(context, *, session_id: str, execution_ref: str, binding=None) -> dict | None:
    with _worker_store(context, binding, read_only=True) as workers:
        return workers.completion(session_id=session_id, execution_id="cloud:" + execution_ref)


def commit_workspace_receipt(context, *, session_id: str, claim: str, command: dict, binding=None) -> dict:
    with _worker_store(context, binding) as workers:
        from agents.social_managed_owner import SOCIAL_RECEIPT, commit_social_receipt
        if command.get("operation") == SOCIAL_RECEIPT:
            return commit_social_receipt(context, workers, session_id=session_id, claim=claim, command=command)
        return workers.persist(session_id=session_id, claim=claim, command=command)

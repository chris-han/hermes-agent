"""Read-only DEVELOPMENT continuation check under an independent scope login."""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import re

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from agents.task_process_boundary import runtime_database_credential, scoped_runtime_credentials_protected
from agents.durable_protocol_versions import assert_row_supported
from agents.internal_continuation import derive_continuation_id


class PendingContinuationUnqualified(PermissionError):
    """A scoped continuation exists but its recovery path is not qualified."""


@contextmanager
def _execution_connection(dsn, scope, role, purpose, *, row_factory=dict_row):
    """Lease a separate execution login without widening the SessionDB pool budget."""
    with ExitStack() as stack:
        try:
            if scope.pooled:
                from hermes_state_postgresql import sessiondb_connection

                dsn = psycopg.conninfo.make_conninfo(dsn, options="-c search_path=pg_catalog")
                manager = sessiondb_connection(
                    dsn, scope, profile=("execution", purpose, role), row_factory=row_factory,
                )
            else:
                manager = psycopg.connect(dsn, row_factory=row_factory, options="-c search_path=pg_catalog")
            conn = stack.enter_context(manager)
        except (psycopg.Error, TimeoutError):
            raise PermissionError(f"scoped {purpose} login unavailable") from None
        yield conn


def require_no_pending_api_continuation(context, session_db, session_id, *, snapshot=None):
    """Fail closed if scoped execution authority or pending recovery is unknown.

    This does not dispatch work. The caller must supply the verified session
    store selected for the same request and keep it open during this check.
    Return the effective login's PostgreSQL role OID so consecutive checks
    can detect a principal replacement.
    """
    try:
        config = json.loads(runtime_database_credential('SEMANTIER_SESSIONDB_DEV_EXECUTION_CREDENTIAL_MAP', '{}'))
        entry = config[session_db.scope.schema]
        if (not isinstance(entry, dict) or set(entry) != {'role', 'dsn_env'}
                or not isinstance(entry['role'], str) or not entry['role']
                or entry['role'] == session_db._expected_role
                or not isinstance(entry['dsn_env'], str)
                or not re.fullmatch(r'SEMANTIER_SESSIONDB_DEV_EXECUTION_DSN_[A-Z0-9_]+', entry['dsn_env'])):
            raise ValueError('invalid credential configuration')
        dsn = runtime_database_credential(entry['dsn_env'])
        if not dsn:
            raise ValueError('credential unavailable')
    except (ValueError, TypeError, KeyError, AttributeError):
        raise PermissionError('scoped execution credential unavailable') from None

    with _execution_connection(dsn, session_db.scope, entry["role"], "continuation") as conn:
        if snapshot is None:
            conn.execute('SET TRANSACTION READ ONLY')
        else:
            conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            conn.execute(sql.SQL('SET TRANSACTION SNAPSHOT {}').format(sql.Literal(snapshot)))
        conn.execute('SET LOCAL search_path TO pg_catalog')
        if (conn.info.host, conn.info.port, conn.info.dbname) != session_db._expected_database:
            raise PermissionError('scoped execution database mismatch')
        if session_db.scope.pooled:
            from agents.sessiondb_principal import verify_pooled_session_principal

            verify_pooled_session_principal(conn, session_db.scope, expected_role=entry['role'], continuation=True)
            role_oid = conn.execute("SELECT to_regrole(quote_ident(current_user))::oid AS role_oid").fetchone()['role_oid']
            schema = session_db.scope.storage_schema
        else:
            schema = session_db.scope.schema
            role_oid = _verify_execution_principal(conn, schema, 'semantier_internal_continuations', entry['role'])
        target = sql.Identifier(schema, 'semantier_internal_continuations')
        rows = conn.execute(sql.SQL(
            'SELECT continuation_id,workspace_id,workflow_id,event_id,session_key,payload_hash,payload_json,state, '
            'schema_version,workflow_contract_version,continuation_payload_version '
            'FROM {} WHERE session_key=ANY(%s)',
        ).format(target), ([session_id] if isinstance(session_id, str) else list(session_id),)).fetchall()
        for row in rows:
            assert_row_supported('continuation', row)
            if row['workspace_id'] != context.workspace_id:
                raise PermissionError('continuation workspace conflict')
            payload_json = row['payload_json']
            if (hashlib.sha256(payload_json.encode('utf-8')).hexdigest() != row['payload_hash']
                    or derive_continuation_id(
                        workspace_id=row['workspace_id'], workflow_id=row['workflow_id'],
                        event_id=row['event_id'], session_key=row['session_key'], payload_json=payload_json,
                    ) != row['continuation_id']):
                raise PermissionError('continuation identity or payload integrity changed')
            payload = json.loads(payload_json)
            if not isinstance(payload, dict):
                raise PermissionError('continuation provenance unavailable')
            if row['state'] not in {'PENDING', 'DISPATCHED', 'REJECTED'}:
                raise PermissionError('continuation state unavailable')
            if 'api_actor_origin_hash' in payload and row['state'] == 'PENDING':
                raise PendingContinuationUnqualified('continuation recovery unqualified')
        return role_oid


def _verify_execution_principal(conn, schema, table, expected_role, *, write=False):
    """Verify the effective login has authority over exactly one execution table."""
    tables = {table: {"SELECT", "INSERT", "UPDATE"} if write else {"SELECT"}}
    return _verify_execution_grants(conn, schema, tables, expected_role)


def _verify_execution_login(conn, expected_role):
    """Verify a dedicated execution login before its scoped grants are reconciled."""
    role = conn.execute("""SELECT current_user,session_user,r.oid,r.rolcanlogin,r.rolsuper,r.rolcreatedb,
        r.rolcreaterole,r.rolreplication,r.rolbypassrls,
        has_database_privilege(current_user,current_database(),'CREATE') AS db_create,
        (SELECT datdba=r.oid FROM pg_database WHERE datname=current_database()) AS db_owner
        FROM pg_roles r WHERE r.rolname=current_user""").fetchone()
    if (not role or role['current_user'] != expected_role or role['session_user'] != expected_role
            or not role['rolcanlogin'] or any(role[k] for k in ('rolsuper','rolcreatedb','rolcreaterole',
                                                                  'rolreplication','rolbypassrls','db_create','db_owner'))):
        raise PermissionError('scoped execution principal invalid')
    if conn.execute("""SELECT EXISTS (SELECT 1 FROM pg_roles r
        WHERE r.rolname<>current_user AND pg_has_role(current_user,r.oid,'MEMBER')) AS member""").fetchone()['member']:
        raise PermissionError('scoped execution principal has unsafe privileges')
    return role['oid']


def _verify_execution_grants(conn, schema, tables, expected_role, *, scheduler=False, unprovisioned=False, shared_outbox_role=None, strict_delegation=False):
    if unprovisioned and not scheduler:
        raise ValueError("unprovisioned authority check requires the scheduler")
    role_oid = _verify_execution_login(conn, expected_role)
    unsafe = conn.execute("""SELECT
      EXISTS (SELECT 1 FROM pg_namespace n WHERE left(n.nspname,3)<>'pg_' AND n.nspname<>'information_schema'
         AND (n.nspowner=(SELECT oid FROM pg_roles WHERE rolname=current_user)
              OR (left(n.nspname,7)='hermes_' AND n.nspname<>%s AND has_schema_privilege(current_user,n.oid,'USAGE,CREATE'))
              OR ((n.nspname=%s OR %s) AND has_schema_privilege(current_user,n.oid,'CREATE'))))
      OR EXISTS (SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
         WHERE left(n.nspname,3)<>'pg_' AND n.nspname<>'information_schema' AND c.relkind IN ('r','p','v','m','f','S') AND
         (c.relowner=(SELECT oid FROM pg_roles WHERE rolname=current_user)
          OR (c.relkind='S' AND has_sequence_privilege(current_user,c.oid,'USAGE,SELECT,UPDATE'))
          OR (c.relkind IN ('r','p','v','m','f') AND NOT (n.nspname=%s AND c.relname=ANY(%s))
              AND (has_table_privilege(current_user,c.oid,'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
                   OR has_any_column_privilege(current_user,c.oid,'SELECT,INSERT,UPDATE,REFERENCES')))))
      OR EXISTS (SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
         WHERE left(n.nspname,3)<>'pg_' AND n.nspname<>'information_schema'
           AND (p.proowner=(SELECT oid FROM pg_roles WHERE rolname=current_user)
                OR (p.prosecdef AND has_schema_privilege(current_user,n.oid,'USAGE')
                    AND has_function_privilege(current_user,p.oid,'EXECUTE')))) AS unsafe""",
        (schema, schema, scheduler or strict_delegation, schema, list(tables))).fetchone()
    if unsafe['unsafe']:
        raise PermissionError('scoped execution principal has unsafe privileges')
    shared = conn.execute("""SELECT EXISTS (SELECT 1 FROM pg_roles r JOIN pg_namespace n ON n.nspname=%s
      WHERE r.rolcanlogin AND NOT r.rolsuper AND r.oid<>n.nspowner AND r.rolname<>current_user
        AND (pg_has_role(r.oid,current_user,'MEMBER') OR pg_has_role(r.oid,n.nspowner,'MEMBER')))
      OR EXISTS (SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
        CROSS JOIN LATERAL aclexplode(COALESCE(c.relacl,acldefault('r',c.relowner))) a
        WHERE n.nspname=%s AND c.relname=ANY(%s)
          AND a.grantee<>n.nspowner AND a.grantee<>(SELECT oid FROM pg_roles WHERE rolname=current_user)
          AND (c.relname <> 'semantier_effect_outbox' OR a.grantee IS DISTINCT FROM
               (SELECT oid FROM pg_roles WHERE rolname=%s)
               OR a.is_grantable OR a.privilege_type NOT IN ('SELECT','INSERT','UPDATE')))
      OR EXISTS (SELECT 1 FROM pg_attribute col JOIN pg_class c ON c.oid=col.attrelid
        JOIN pg_namespace n ON n.oid=c.relnamespace
        CROSS JOIN LATERAL aclexplode(col.attacl) a
        WHERE n.nspname=%s AND c.relname=ANY(%s)
          AND col.attnum>0 AND NOT col.attisdropped
          AND a.grantee NOT IN (c.relowner,(SELECT oid FROM pg_roles WHERE rolname=current_user))) AS shared""",
        (schema, schema, list(tables), shared_outbox_role, schema, list(tables))).fetchone()
    if shared['shared']:
        raise PermissionError('scoped execution data has foreign grants')
    for table, expected in tables.items():
        if unprovisioned:
            expected = set()
        privilege = conn.execute("""SELECT has_schema_privilege(current_user,n.oid,'USAGE') AS schema_read,
            has_table_privilege(current_user,c.oid,'SELECT') AS table_read,
            has_table_privilege(current_user,c.oid,'INSERT') AS table_insert,
            has_table_privilege(current_user,c.oid,'UPDATE') AS table_update,
            has_table_privilege(current_user,c.oid,'DELETE,TRUNCATE,REFERENCES,TRIGGER') AS forbidden,
            has_any_column_privilege(current_user,c.oid,'UPDATE') AS column_update,
            has_any_column_privilege(current_user,c.oid,'INSERT,REFERENCES') AS column_insert,
            has_any_column_privilege(current_user,c.oid,'SELECT') AS column_read,
            has_schema_privilege(current_user,n.oid,'USAGE WITH GRANT OPTION')
                OR has_any_column_privilege(current_user,c.oid,
                    'SELECT WITH GRANT OPTION,INSERT WITH GRANT OPTION,UPDATE WITH GRANT OPTION') AS delegation
            FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
            WHERE n.nspname=%s AND c.relname=%s AND c.relkind IN ('r','p')
            """, (schema, table)).fetchone()
        if (not privilege or privilege["schema_read"] != (not unprovisioned)
                or privilege["table_read"] != ("SELECT" in expected)
                or privilege["forbidden"] or (unprovisioned and privilege["column_read"])
                or privilege["table_insert"] != ("INSERT" in expected)
                or privilege["table_update"] != ("UPDATE" in expected)
                or ("UPDATE" not in expected and privilege["column_update"])
                or ("INSERT" not in expected and privilege["column_insert"])):
            raise PermissionError("scoped execution table privileges mismatch")
        if (scheduler or strict_delegation) and privilege["delegation"]:
            raise PermissionError("CoreWork scheduler privilege delegation denied" if scheduler else "Scoped execution privilege delegation denied")
    return role_oid


@contextmanager
def scoped_chat_outbox_connection(session_db, *, sealed_workspace_ref=False):
    """Open only the dedicated outbox login for a verified request's native scope."""
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured
    from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB

    if (not scoped_development_sessiondb_configured()
            or not isinstance(session_db, VerifiedPostgreSQLSessionDB)
            or session_db.read_only or session_db._closed or session_db._revalidate is None
            or not session_db._bound_user
            or session_db.scope.source_store_id != "workspace-native-" + session_db.scope.workspace_id):
        raise PermissionError("current scoped Workspace writer required")

    with session_db._revalidate():
        with bound_chat_outbox_connection(
            session_db.scope, session_db.home, session_db._expected_database, session_db._expected_role,
            sealed_workspace_ref=sealed_workspace_ref,
        ) as conn:
            yield conn


@contextmanager
def bound_chat_outbox_connection(scope, home, database, session_role, *, read_only=False, sealed_workspace_ref=False):
    """Open the mapped outbox while the caller holds the verified Identity fence."""
    from storage.hosted_postgres import HostedStorageUnavailable, _row_factory, mapped_store

    schema = scope.storage_schema
    try:
        if sealed_workspace_ref:
            if scope.source_store_id != "workspace-native-" + scope.workspace_id:
                raise ValueError
            ref = "SEMANTIER_SESSIONDB_DEV_EXECUTION_DSN_CHAT_OUTBOX_" + scope.schema.upper()
            credential = runtime_database_credential(ref)
            role = psycopg.conninfo.conninfo_to_dict(credential).get("user")
            mapping = {"schema": schema}
            entry = {"role": role, "dsn_env": ref, "scope": list(scope.identity)}
        else:
            mapping = mapped_store("execution", home / "state.db")
            entry = mapping["chat_outbox"]
        if (mapping["schema"] != schema or set(entry) != {"scope", "role", "dsn_env"}
                or entry["scope"] != list(scope.identity)
                or not isinstance(entry["role"], str) or not entry["role"]
                or entry["role"] == session_role
                or not re.fullmatch(r"SEMANTIER_SESSIONDB_DEV_EXECUTION_DSN_[A-Z0-9_]+", entry["dsn_env"])):
            raise ValueError
        dsn = runtime_database_credential(entry["dsn_env"])
        if not dsn:
            raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError, psycopg.Error, HostedStorageUnavailable):
        raise PermissionError("scoped chat outbox credential unavailable") from None
    with _execution_connection(dsn, scope, entry["role"], "outbox", row_factory=_row_factory) as conn:
        if read_only:
            conn.execute("SET TRANSACTION READ ONLY")
        if (conn.info.host, conn.info.port, conn.info.dbname) != database:
            raise PermissionError("scoped chat outbox database mismatch")
        if scope.pooled:
            from agents.sessiondb_principal import verify_pooled_session_principal

            verify_pooled_session_principal(conn, scope, expected_role=entry["role"], outbox=True)
        else:
            from agents.corework_execution import workspace_corework_ref

            scheduler_credential = runtime_database_credential(workspace_corework_ref(schema))
            scheduler_role = (psycopg.conninfo.conninfo_to_dict(scheduler_credential).get("user")
                              if scheduler_credential and scoped_runtime_credentials_protected() else None)
            _verify_execution_grants(
                conn, schema, {"semantier_effect_outbox": {"SELECT", "INSERT", "UPDATE"}},
                entry["role"], shared_outbox_role=scheduler_role,
            )
        conn.execute(sql.SQL("SET LOCAL search_path TO {},pg_catalog").format(sql.Identifier(schema)))
        yield conn

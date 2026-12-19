"""Explicit DEVELOPMENT provisioning for the scoped Meeting result fence."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re

import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus
from psycopg.rows import tuple_row

from agents.task_process_boundary import runtime_database_credential


def install_development_meeting_result_guard(conn, scope, *, home, domain_schema, domain_role):
    """Install once using the migration connection; return the qualified function name."""
    if os.environ.get("SEMANTIER_ENVIRONMENT") != "development":
        raise PermissionError("development Meeting result guard required")
    if (not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", domain_schema)
            or domain_schema.startswith(("hermes_", "pg_"))):
        raise ValueError("separate Meeting execution schema required")

    with conn.transaction():
        owner = _require_guard_owners(conn, scope, domain_schema, domain_role)
        namespace = _guard_namespace(scope)
        function = sql.Identifier(namespace, "assert_result_origin")
        signature = sql.SQL("{}(text,int,text)").format(function)
        conn.execute(sql.SQL("CREATE SCHEMA {} AUTHORIZATION {}").format(
            sql.Identifier(namespace), sql.Identifier(owner),
        ))
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(
            sql.Identifier(namespace), sql.Identifier(domain_role),
        ))
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(
            sql.Identifier(domain_schema), sql.Identifier(owner),
        ))
        for table, columns in (
            ("semantier_internal_continuations", ("continuation_id", "state", "workspace_id", "workflow_id",
                                                  "session_key", "payload_json", "payload_hash")),
            ("meeting_time_negotiations", ("negotiation_id", "workspace_id", "status", "actor_origin_json",
                                           "creator_user_id", "organization_id")),
            ("meeting_time_negotiation_events", ("negotiation_id",)),
            ("semantier_effect_outbox", ("workflow_id", "state")),
        ):
            conn.execute(sql.SQL("GRANT SELECT ({}) ON {} TO {}").format(
                sql.SQL(", ").join(map(sql.Identifier, columns)), sql.Identifier(domain_schema, table),
                sql.Identifier(owner),
            ))
        conn.execute(_guard_ddl(scope, home, domain_schema, domain_role, function))
        conn.execute(sql.SQL("ALTER FUNCTION {} OWNER TO {}").format(signature, sql.Identifier(owner)))
        conn.execute(sql.SQL("REVOKE ALL ON FUNCTION {} FROM PUBLIC").format(signature))
        conn.execute(sql.SQL("GRANT EXECUTE ON FUNCTION {} TO {}").format(signature, sql.Identifier(domain_role)))
    return function


def development_meeting_recovery_paths():
    """Enumerate only explicitly configured execution stores for the cold scan."""
    mapping = json.loads(os.environ.get("SEMANTIER_AUTHORITY_STORE_MAP", "{}"))
    if not isinstance(mapping, dict):
        raise ValueError("invalid Meeting recovery store mapping")
    return sorted(path for path, entry in mapping.items()
                  if isinstance(entry, dict) and entry.get("owner") == "execution" and "meeting_result" in entry)


def _meeting_result_selection(scope, home):
    from storage.hosted_postgres import HostedStorageUnavailable, enabled, mapped_store

    if (os.environ.get("SEMANTIER_ENVIRONMENT") != "development" or not enabled()
            or os.environ.get("HERMES_DATABASE_URL")):
        raise PermissionError("development Meeting result login required")
    path = Path(home).resolve() / "state.db"
    try:
        mapping = mapped_store("execution", path)
        selection = mapping["meeting_result"]
        if (set(selection) != {"sessiondb_scope", "role", "dsn_env"}
                or selection["sessiondb_scope"] != list(scope.identity)
                or not isinstance(selection["role"], str) or not selection["role"]
                or not re.fullmatch(r"SEMANTIER_SESSIONDB_DEV_MEETING_DSN_[A-Z0-9_]+", selection["dsn_env"])):
            raise ValueError("invalid Meeting result credential mapping")
        dsn, role = runtime_database_credential(selection["dsn_env"]), selection["role"]
        schema = mapping["schema"]
        if not dsn or schema.startswith(("hermes_", "pg_")):
            raise ValueError("independent Meeting result credential required")
    except (KeyError, TypeError, ValueError, AttributeError, HostedStorageUnavailable):
        raise PermissionError("scoped Meeting result credential unavailable") from None
    return dsn, schema, role


@contextmanager
def scoped_weixin_meeting_domain(context):
    """Use the independent Meeting owner for a registered Weixin Workspace."""
    from agents.auth_db_postgres import connection
    from agents.sessiondb_dev_selector import _lock_workspace_registry, _registered_active_workspace_scope
    from agents.task_process_boundary import scoped_runtime_credentials_protected
    from storage.hosted_postgres import enabled, mapped_store, scoped_meeting_store_connection

    if not enabled():
        yield
        return
    if not scoped_runtime_credentials_protected() or os.environ.get("SEMANTIER_ENVIRONMENT") != "development":
        raise PermissionError("Protected Weixin Meeting domain required")

    home = Path(context.hermes_home).resolve()
    path = home / "state.db"
    with connection() as identity:
        _lock_workspace_registry(identity)
        scope = _registered_active_workspace_scope(
            identity, user_id=context.user_id, workspace_id=context.workspace_id,
            organization_id=context.organization_id, home=home,
        )
        database = (identity.info.host, identity.info.port, identity.info.dbname)

    entry = mapped_store("execution", path).get("weixin_meeting")
    if (not isinstance(entry, dict) or set(entry) != {"scope", "role", "dsn_env", "schema"}
            or entry["scope"] != list(scope.identity)
            or any(not isinstance(entry[key], str) for key in ("role", "dsn_env", "schema"))
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", entry["role"])
            or not re.fullmatch(r"SEMANTIER_SESSIONDB_DEV_MEETING_DSN_[A-Z0-9_]+", entry["dsn_env"])
            or not re.fullmatch(r"hermes_[a-f0-9]{40}", scope.schema)
            or entry["schema"] != "weixin_meeting_" + scope.schema.removeprefix("hermes_")):
        raise PermissionError("Scoped Weixin Meeting domain binding unavailable")
    dsn = runtime_database_credential(entry["dsn_env"])
    if not dsn:
        raise PermissionError("Scoped Weixin Meeting domain login unavailable")

    def connect(*, autocommit):
        return _connect_meeting_result(scope, (dsn, entry["schema"], entry["role"]), database, autocommit=autocommit)

    with scoped_meeting_store_connection(path, connect):
        yield


def _connect_meeting_result(scope, selection, expected_database, *, read_only=False, autocommit=False):
    from storage.hosted_postgres import _row_factory

    dsn, schema, role = selection
    read_mode = "on" if read_only else "off"
    try:
        conn = psycopg.connect(
            dsn, row_factory=_row_factory, autocommit=autocommit,
            options=f"-c search_path=pg_catalog -c default_transaction_read_only={read_mode}",
        )
    except psycopg.Error:
        raise PermissionError("scoped Meeting result login unavailable") from None
    try:
        with conn.cursor(row_factory=tuple_row) as cursor:
            if (conn.info.host, conn.info.port, conn.info.dbname) != expected_database:
                raise PermissionError("Meeting result database mismatch")
            if cursor.execute("SELECT current_user,session_user").fetchone() != (role, role):
                raise PermissionError("scoped Meeting result principal mismatch")
            _require_independent_domain_login(cursor, scope, role)
            cursor.execute(sql.SQL("SET search_path TO {}, pg_catalog").format(sql.Identifier(schema)))
            cursor.execute("SET TIME ZONE 'UTC'")
        return conn
    except BaseException:
        conn.close()
        raise


@contextmanager
def open_development_meeting_result_transaction(scope, *, home, expected_database):
    """Borrow the independently configured Meeting login for one scoped transaction."""
    selection = _meeting_result_selection(scope, home)
    with _connect_meeting_result(scope, selection, expected_database) as conn:
        yield conn, selection[1], selection[2]


def _guard_namespace(scope):
    return "meeting_guard_" + scope.schema.removeprefix("hermes_")


def verify_development_meeting_result_guard(conn, scope, *, home, domain_schema, domain_role,
                                            expected_database):
    """Verify the installed guard without requiring an accepted native turn."""
    if os.environ.get("SEMANTIER_ENVIRONMENT") != "development":
        raise PermissionError("development Meeting result guard required")
    if conn.info.transaction_status != TransactionStatus.INTRANS:
        raise ValueError("active Meeting result transaction required")
    if (conn.info.host, conn.info.port, conn.info.dbname) != expected_database:
        raise PermissionError("Meeting guard database mismatch")

    name = _guard_namespace(scope)
    function = sql.Identifier(name, "assert_result_origin")
    signature = sql.SQL("{}(text,int,text)").format(function).as_string(conn)
    expected_body = _guard_ddl(scope, home, domain_schema, domain_role, function).as_string(conn).split("$guard$")[1]
    with conn.cursor(row_factory=tuple_row) as cursor:
        row = cursor.execute("""SELECT current_user,session_user,pg_catalog.current_schema(),
            p.prosrc,p.prosecdef,p.proconfig,p.prorettype='pg_catalog.void'::regtype,
            l.lanname,r.rolcanlogin,r.rolsuper,p.proowner=n.nspowner,
            NOT EXISTS (SELECT 1 FROM pg_catalog.aclexplode(
                COALESCE(p.proacl,pg_catalog.acldefault('f',p.proowner))) a
                WHERE a.grantee<>p.proowner AND (
                    a.grantee<>(SELECT oid FROM pg_catalog.pg_roles WHERE rolname=%s)
                    OR a.privilege_type<>'EXECUTE' OR a.is_grantable)),
            pg_catalog.has_function_privilege(current_user,p.oid,'EXECUTE')
            FROM pg_catalog.pg_proc p
            JOIN pg_catalog.pg_roles r ON r.oid=p.proowner
            JOIN pg_catalog.pg_namespace n ON n.nspname=%s
            JOIN pg_catalog.pg_language l ON l.oid=p.prolang
            WHERE p.oid=pg_catalog.to_regprocedure(%s)""", (domain_role, scope.schema, signature)).fetchone()
    if row is None or tuple(row) != (
        domain_role, domain_role, domain_schema, expected_body, True, ["search_path=pg_catalog"],
        True, "plpgsql", False, False, True, True, True,
    ):
        raise PermissionError("installed Meeting result guard mismatch")
    with conn.cursor(row_factory=tuple_row) as cursor:
        _require_independent_domain_login(cursor, scope, domain_role)
    return function


def assert_development_meeting_result_origin(conn, scope, *, home, domain_schema, domain_role,
                                             expected_database, admission_id, version, holder):
    function = verify_development_meeting_result_guard(
        conn, scope, home=home, domain_schema=domain_schema, domain_role=domain_role,
        expected_database=expected_database,
    )
    conn.execute(sql.SQL("SELECT {}(%s,%s,%s)").format(function), (admission_id, version, holder))


def commit_development_meeting_result(conn, scope, *, store, record, response, context,
                                      home, domain_schema, domain_role, expected_database, holder):
    """Fence the existing durable Meeting owner commit in one domain transaction."""
    payload = json.loads(record.payload_json)
    version = payload["expected_domain_version"]
    if type(version) is not int or version < 1:
        raise ValueError("current Meeting result version required")
    assert_development_meeting_result_origin(
        conn, scope, home=home, domain_schema=domain_schema, domain_role=domain_role,
        expected_database=expected_database, admission_id=record.continuation_id,
        version=version, holder=holder,
    )
    with scoped_development_meeting_reads(
        scope, home=home, expected_database=expected_database,
        expected_owner=(domain_schema, domain_role),
    ):
        return store.commit_api_continuation_result(
            record, response=response, runtime_context=context, connection=conn,
        )


@contextmanager
def scoped_development_meeting_reads(scope, *, home, expected_database, expected_owner=None):
    """Keep Meeting store reads on the source-bound read-only login."""
    from storage.hosted_postgres import scoped_meeting_store_connection

    selection = _meeting_result_selection(scope, home)
    if expected_owner is not None and selection[1:] != expected_owner:
        raise PermissionError("scoped Meeting result selection changed")

    def connect_read(*, autocommit):
        if _meeting_result_selection(scope, home) != selection:
            raise PermissionError("scoped Meeting result selection changed")
        return _connect_meeting_result(
            scope, selection, expected_database, read_only=True, autocommit=autocommit,
        )

    with scoped_meeting_store_connection(Path(home).resolve() / "state.db", connect_read):
        yield


def _require_independent_domain_login(conn, scope, domain_role):
    role = conn.execute("""SELECT rolcanlogin, rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls
                           FROM pg_catalog.pg_roles WHERE rolname=%s""", (domain_role,)).fetchone()
    if role is None or not role[0] or any(role[1:]):
        raise PermissionError("independent Meeting login and NOLOGIN native owner required")
    if conn.execute("""SELECT EXISTS (
        SELECT 1 FROM pg_catalog.pg_roles r WHERE r.rolname<>%s
        AND pg_catalog.pg_has_role(%s,r.oid,'MEMBER')
    ) OR EXISTS (
        SELECT 1 FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
        WHERE n.nspname=%s AND c.relkind IN ('r','p','v','m','f')
        AND (pg_catalog.has_table_privilege(%s,c.oid,'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
             OR pg_catalog.has_any_column_privilege(%s,c.oid,'SELECT,INSERT,UPDATE,REFERENCES'))
    ) OR EXISTS (
        SELECT 1 FROM pg_catalog.pg_namespace n WHERE n.nspname='semantier_identity'
        AND pg_catalog.has_schema_privilege(%s,n.oid,'USAGE')
    )""", (domain_role, domain_role, scope.schema, domain_role, domain_role, domain_role)).fetchone()[0]:
        raise PermissionError("Meeting result login has unrelated authority")


def _require_guard_owners(conn, scope, domain_schema, domain_role):
    native = conn.execute("""SELECT r.rolname, r.rolcanlogin, r.rolsuper,
                                    pg_catalog.has_schema_privilege(%s,n.oid,'USAGE,CREATE')
                             FROM pg_catalog.pg_namespace n
                             JOIN pg_catalog.pg_roles r ON r.oid=n.nspowner
                             WHERE n.nspname=%s""", (domain_role, scope.schema)).fetchone()
    if native is None or any(native[1:]):
        raise PermissionError("independent Meeting login and NOLOGIN native owner required")
    _require_independent_domain_login(conn, scope, domain_role)
    owner = native[0]
    for table in ("sessions", "session_turn_leases", "gateway_routing", "messages"):
        row = conn.execute("""SELECT pg_catalog.pg_get_userbyid(relowner)
                              FROM pg_catalog.pg_class WHERE oid=pg_catalog.to_regclass(%s)""",
                           (f"{scope.schema}.{table}",)).fetchone()
        if row is None or row[0] != owner:
            raise PermissionError("native guard tables must share the migration owner")
    row = conn.execute(sql.SQL("SELECT tenant_id,workspace_id,source_store_id FROM {}").format(
        sql.Identifier(scope.schema, "scope_binding"),
    )).fetchone()
    if row is None or tuple(row) != scope.identity:
        raise PermissionError("native guard scope binding mismatch")
    if not conn.execute("SELECT pg_catalog.has_schema_privilege(%s,%s,'USAGE')",
                        (domain_role, domain_schema)).fetchone()[0]:
        raise PermissionError("Meeting login cannot use the bound execution schema")
    return owner


def _guard_ddl(scope, home, domain_schema, domain_role, function):
    return sql.SQL("""
        CREATE FUNCTION {function}(admission_id text, expected_version int, turn_holder text)
        RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path TO pg_catalog AS $guard$
        DECLARE
            admitted_origin jsonb;
            retained jsonb;
            lease_session text;
            parent_id text;
            current_source text;
            parent_owner text;
            current_config jsonb;
            visited text[];
        BEGIN
            IF session_user IS DISTINCT FROM {domain_role}::name THEN
                RAISE EXCEPTION 'wrong Meeting principal' USING ERRCODE='insufficient_privilege';
            END IF;

            SELECT c.actor_origin_json::jsonb || jsonb_build_object(
                'continuation_id', a.continuation_id, 'payload_hash', a.payload_hash
            ) INTO admitted_origin
            FROM {admissions} a
            JOIN {cases} c ON c.negotiation_id=a.workflow_id
            WHERE a.continuation_id=admission_id AND a.state='PENDING'
                AND a.workspace_id=c.workspace_id
                AND c.status NOT IN ('consented','requester_decided','cancelled','expired','failed')
                AND c.actor_origin_json::jsonb->>'schema_version'='meeting_api_actor_origin.v2'
                AND c.actor_origin_json::jsonb->>'actor_user_id'=c.creator_user_id
                AND c.actor_origin_json::jsonb->>'organization_id'=c.organization_id
                AND a.session_key=c.actor_origin_json::jsonb->>'session_key'
                AND (a.payload_json::jsonb->>'expected_domain_version')::int=expected_version
                AND a.payload_hash=encode(sha256(convert_to(a.payload_json,'UTF8')), 'hex')
                AND expected_version=(SELECT count(*) FROM {events} e WHERE e.negotiation_id=c.negotiation_id)
                AND NOT EXISTS (SELECT 1 FROM {effects} f WHERE f.workflow_id=c.negotiation_id
                                AND f.state IN ('DISPATCHING','EFFECT_UNKNOWN'));
            IF NOT FOUND THEN
                RAISE EXCEPTION 'stale Meeting version' USING ERRCODE='check_violation';
            END IF;

            IF admitted_origin->'sessiondb_scope' IS DISTINCT FROM {fixed_scope}::jsonb THEN
                RAISE EXCEPTION 'foreign native scope' USING ERRCODE='check_violation';
            END IF;

            PERFORM pg_advisory_xact_lock(hashtextextended({canonical_lock}, 0));
            lease_session := admitted_origin->>'session_id';
            visited := ARRAY[lease_session];
            LOOP
                SELECT parent_session_id, source, model_config::jsonb
                INTO parent_id, current_source, current_config
                FROM {sessions} WHERE id=lease_session FOR SHARE;
                EXIT WHEN parent_id IS NULL OR current_source='tool';
                IF parent_id=ANY(visited) THEN
                    RAISE EXCEPTION 'cyclic compression ancestry' USING ERRCODE='check_violation';
                END IF;
                EXIT WHEN parent_id IS NOT DISTINCT FROM current_config->>'_branched_from'
                    OR parent_id IS NOT DISTINCT FROM current_config->>'_delegate_from'
                    OR parent_id IS NOT DISTINCT FROM current_config->>'_reset_from';
                SELECT user_id INTO parent_owner FROM {sessions}
                WHERE id=parent_id AND end_reason='compression' FOR SHARE;
                EXIT WHEN NOT FOUND;
                IF parent_owner IS DISTINCT FROM admitted_origin->'source'->>'user_id' THEN
                    RAISE EXCEPTION 'foreign compression ancestor' USING ERRCODE='check_violation';
                END IF;
                lease_session := parent_id;
                visited := array_append(visited, lease_session);
            END LOOP;
            PERFORM pg_advisory_xact_lock(hashtextextended({lock_prefix} || lease_session, 0));
            PERFORM 1 FROM {sessions}
            WHERE id=admitted_origin->>'session_id' AND user_id=admitted_origin->'source'->>'user_id'
                AND session_key=admitted_origin->>'session_key' AND ended_at IS NULL AND source='api_server'
            FOR SHARE;
            IF NOT FOUND THEN
                RAISE EXCEPTION 'stale native session' USING ERRCODE='check_violation';
            END IF;
            PERFORM 1 FROM {leases}
            WHERE conversation_id=lease_session AND holder=turn_holder
                AND expires_at>extract(epoch FROM clock_timestamp())
            FOR SHARE;
            IF NOT FOUND THEN
                RAISE EXCEPTION 'stale native lease' USING ERRCODE='check_violation';
            END IF;
            SELECT entry_json::jsonb INTO retained FROM {routing}
            WHERE scope={routing_scope} AND session_key=admitted_origin->>'session_key'
            FOR SHARE;
            IF NOT FOUND OR retained->>'session_id' IS DISTINCT FROM admitted_origin->>'session_id'
                OR retained->>'platform' IS DISTINCT FROM 'api_server'
                OR retained->'origin' IS DISTINCT FROM admitted_origin->'source' THEN
                RAISE EXCEPTION 'stale native route' USING ERRCODE='check_violation';
            END IF;
            PERFORM 1 FROM {messages}
            WHERE session_id=admitted_origin->>'session_id'
                AND platform_message_id=admitted_origin->>'continuation_id'
                AND role='user' AND display_kind='hidden' AND active=1
                AND encode(sha256(convert_to(content, 'UTF8')), 'hex')=admitted_origin->>'payload_hash'
            FOR SHARE;
            IF NOT FOUND THEN
                RAISE EXCEPTION 'missing native acceptance' USING ERRCODE='check_violation';
            END IF;
        END
        $guard$
    """).format(
        function=function, domain_role=sql.Literal(domain_role),
        admissions=sql.Identifier(domain_schema, "semantier_internal_continuations"),
        cases=sql.Identifier(domain_schema, "meeting_time_negotiations"),
        events=sql.Identifier(domain_schema, "meeting_time_negotiation_events"),
        effects=sql.Identifier(domain_schema, "semantier_effect_outbox"),
        fixed_scope=sql.Literal(json.dumps(scope.identity)),
        canonical_lock=sql.Literal(scope.schema + "\x1fcanonical-native-writer"),
        lock_prefix=sql.Literal(scope.schema + "\x1f"),
        sessions=sql.Identifier(scope.schema, "sessions"),
        leases=sql.Identifier(scope.schema, "session_turn_leases"),
        routing=sql.Identifier(scope.schema, "gateway_routing"),
        messages=sql.Identifier(scope.schema, "messages"),
        routing_scope=sql.Literal(str((Path(home) / "sessions").resolve())),
    )

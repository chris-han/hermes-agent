"""Validate a SessionDB connection's effective PostgreSQL principal.

This is a building block, not an identity-to-credential selector. The caller
must supply a scope obtained from governed identity and a server-owned role.
"""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import hashlib
import json
import re
import secrets

import psycopg
from psycopg import sql


HISTORY_READER_TABLES = [
    'scope_binding', 'migration_receipts', 'schema_version', 'state_meta',
    'sessions', 'messages', 'system_prompts', 'gateway_routing', 'session_admissions',
]
from psycopg.rows import dict_row

from hermes_state_postgresql import PostgreSQLSessionDB, _SESSIONDB_POOL_REGISTRY


_active_read_batch = ContextVar("verified_session_read_batch", default=None)


def _values(row):
    return tuple(row.values()) if hasattr(row, "values") else tuple(row)


def development_create_receipt_key(session_id):
    return 'semantier.d8.create.v3:' + hashlib.sha256(session_id.encode('utf-8')).hexdigest()


def development_model_lock(config, organization_id):
    model = config.get('model') or {}
    model = model if isinstance(model, dict) else {}
    provider = model.get('provider')
    if provider == 'semantier-cloud':
        if model.get('organization_id') != organization_id or not model.get('account_id') or not model.get('default'):
            raise PermissionError('workspace model account mismatch')
        from agent.semantier_gateway import snapshot_auxiliary_assignments
        binding = {k: model.get(k) for k in ('key_env', 'base_url', 'account_id', 'organization_id', 'capability_revision')}
        return {'provider': provider, 'model': model.get('default') or '',
                'model_options': {'semantier_cloud': binding, 'semantier_auxiliary': snapshot_auxiliary_assignments(config)},
                'route_source': 'raw_request', 'confirmed': True}
    if provider not in (None, '', 'auto') and model.get('default'):
        return {'provider': provider, 'model': model['default'], 'model_options': {},
                'route_source': 'raw_request', 'confirmed': True}
    return None


def verify_session_principal(conn, scope, *, expected_role, history_role_pair=None):
    """Reject selected role, namespace, relation and foreign-scope privileges.

    Verify on every newly authenticated connection, before using the store.
    The caller must not reuse a connection after authority or grants change.
    This check alone does not establish identity binding or a secure boundary.
    """
    if not isinstance(expected_role, str) or not expected_role:
        raise PermissionError("scoped session principal required")
    # A role's connection defaults must not shadow catalog functions or views.
    conn.execute("SET LOCAL search_path TO pg_catalog")
    row = conn.execute("""SELECT current_user, session_user, r.rolcanlogin,
        r.rolsuper, r.rolcreatedb, r.rolcreaterole, r.rolreplication, r.rolbypassrls,
        has_database_privilege(current_user, current_database(), 'CREATE'),
        (SELECT datdba = r.oid FROM pg_catalog.pg_database WHERE datname=current_database())
        FROM pg_catalog.pg_roles r WHERE r.rolname=current_user""").fetchone()
    if row is None:
        raise PermissionError("scoped session principal unavailable")
    current, session, login, *privileged = _values(row)
    if current != expected_role or session != expected_role or not login or any(privileged):
        raise PermissionError("scoped session principal invalid")
    membership = conn.execute("""SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_roles r
        WHERE r.rolname <> current_user AND pg_catalog.pg_has_role(current_user,r.oid,'MEMBER'))""").fetchone()
    if _values(membership)[0]:
        raise PermissionError("scoped session principal has role membership")
    unsafe = conn.execute("""SELECT EXISTS (
        SELECT 1 FROM pg_catalog.pg_namespace n
        WHERE n.nspowner=(SELECT oid FROM pg_catalog.pg_roles WHERE rolname=current_user)
          AND left(n.nspname,3) <> 'pg_' AND n.nspname <> 'information_schema')
        OR EXISTS (SELECT 1 FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
        WHERE c.relowner=(SELECT oid FROM pg_catalog.pg_roles WHERE rolname=current_user)
          AND left(n.nspname,3) <> 'pg_' AND n.nspname <> 'information_schema')
        OR EXISTS (SELECT 1 FROM pg_catalog.pg_proc p JOIN pg_catalog.pg_namespace n ON n.oid=p.pronamespace
        WHERE left(n.nspname,3) <> 'pg_' AND n.nspname <> 'information_schema'
          AND (p.proowner=(SELECT oid FROM pg_catalog.pg_roles WHERE rolname=current_user)
               OR (p.prosecdef AND has_schema_privilege(current_user,n.oid,'USAGE')
                   AND has_function_privilege(current_user,p.oid,'EXECUTE'))))
        OR EXISTS (
        SELECT 1 FROM pg_catalog.pg_namespace n WHERE left(n.nspname,7) = 'hermes_'
        AND (n.nspowner=(SELECT oid FROM pg_catalog.pg_roles WHERE rolname=current_user)
             OR (n.nspname <> %s AND (has_schema_privilege(current_user,n.oid,'USAGE')
                                      OR has_schema_privilege(current_user,n.oid,'CREATE')))
             OR (n.nspname = %s AND has_schema_privilege(current_user,n.oid,'CREATE'))))
        OR EXISTS (SELECT 1 FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
           WHERE left(n.nspname,7) = 'hermes_' AND c.relkind IN ('r','p','v','m','S')
           AND (c.relowner=(SELECT oid FROM pg_catalog.pg_roles WHERE rolname=current_user)
                OR (n.nspname <> %s AND c.relkind IN ('r','p','v','m')
                    AND has_table_privilege(current_user,c.oid,'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER'))
                OR (n.nspname <> %s AND c.relkind='S'
                    AND has_sequence_privilege(current_user,c.oid,'USAGE,SELECT,UPDATE'))))
        OR EXISTS (SELECT 1 FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
          WHERE n.nspname=%s AND c.relname IN ('scope_binding','migration_receipts','schema_version','hosted_room_legacy_imports','benchmark_read_model_schema_metadata')
            AND c.relkind IN ('r','p') AND has_table_privilege(current_user,c.oid,'INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER'))""",
        (scope.schema, scope.schema, scope.schema, scope.schema, scope.schema)).fetchone()
    if _values(unsafe)[0]:
        raise PermissionError("scoped session principal has unsafe privileges")
    from hermes_state_postgresql import postgres_owned_tables
    native_tables = list(postgres_owned_tables())
    extra = conn.execute("""SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_class c
      JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
      WHERE left(n.nspname,3)<>'pg_' AND n.nspname<>'information_schema'
        AND ((c.relkind IN ('r','p','v','m')
              AND NOT (n.nspname=%s AND c.relname=ANY(%s))
              AND has_table_privilege(current_user,c.oid,'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER'))
          OR (c.relkind='S' AND has_sequence_privilege(current_user,c.oid,'USAGE,SELECT,UPDATE')
              AND NOT (n.nspname=%s AND EXISTS (SELECT 1 FROM pg_catalog.pg_depend d
                JOIN pg_catalog.pg_class owner_table ON owner_table.oid=d.refobjid
                WHERE d.objid=c.oid AND d.deptype IN ('a','i') AND owner_table.relnamespace=n.oid
                  AND owner_table.relname=ANY(%s))))))""",
      (scope.schema, native_tables, scope.schema, native_tables)).fetchone()
    if _values(extra)[0]:
        raise PermissionError("scoped session principal has other service privileges")
    # Column grants are independent of table ACLs.
    column_access = conn.execute("""SELECT EXISTS (
      SELECT 1 FROM pg_catalog.pg_attribute a
      JOIN pg_catalog.pg_class c ON c.oid=a.attrelid
      JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
      CROSS JOIN LATERAL pg_catalog.aclexplode(a.attacl) acl
      WHERE a.attnum>0 AND NOT a.attisdropped
        AND left(n.nspname,3)<>'pg_' AND n.nspname<>'information_schema'
        AND ((n.nspname=%s AND c.relname=ANY(%s)
              AND acl.grantee NOT IN (c.relowner, (SELECT oid FROM pg_roles WHERE rolname=current_user)))
          OR ((n.nspname<>%s OR NOT (c.relname=ANY(%s))
               OR c.relname IN ('scope_binding','migration_receipts','schema_version','hosted_room_legacy_imports'))
              AND pg_catalog.has_column_privilege(current_user,c.oid,a.attnum,
                  CASE WHEN n.nspname=%s AND c.relname=ANY(%s)
                       THEN 'INSERT,UPDATE,REFERENCES' ELSE 'SELECT,INSERT,UPDATE,REFERENCES' END))))""",
      (scope.schema, native_tables, scope.schema, native_tables, scope.schema, native_tables)).fetchone()
    if _values(column_access)[0]:
        raise PermissionError("scoped session column privileges are unsafe")
    paired_writer = paired_reader = ''
    history_tables = HISTORY_READER_TABLES
    if history_role_pair is not None:
        paired_writer, paired_reader = history_role_pair
        if (not paired_writer or not paired_reader or paired_writer == paired_reader
                or expected_role not in (paired_writer, paired_reader)):
            raise PermissionError("invalid scoped history role pair")
        reader = conn.execute("""SELECT r.rolcanlogin AND
          NOT (r.rolsuper OR r.rolcreatedb OR r.rolcreaterole OR r.rolreplication OR r.rolbypassrls)
          AND NOT has_database_privilege(r.oid,current_database(),'CREATE')
          AND NOT EXISTS (SELECT 1 FROM pg_roles other WHERE other.oid<>r.oid
            AND (pg_has_role(r.oid,other.oid,'MEMBER')
                 OR (NOT other.rolsuper AND pg_has_role(other.oid,r.oid,'MEMBER'))))
          AND NOT EXISTS (SELECT 1 FROM pg_namespace n
            WHERE left(n.nspname,3)<>'pg_' AND n.nspname<>'information_schema'
              AND (n.nspowner=r.oid OR has_schema_privilege(r.oid,n.oid,'CREATE')
                   OR (left(n.nspname,7)='hermes_' AND n.nspname<>%s
                       AND has_schema_privilege(r.oid,n.oid,'USAGE'))))
          AND NOT EXISTS (SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
            WHERE left(n.nspname,3)<>'pg_' AND n.nspname<>'information_schema'
              AND (c.relowner=r.oid
                   OR (c.relkind='S' AND has_sequence_privilege(r.oid,c.oid,'USAGE,SELECT,UPDATE'))
                   OR (c.relkind IN ('r','p','v','m','f') AND (
                       has_table_privilege(r.oid,c.oid,'INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
                       OR has_any_column_privilege(r.oid,c.oid,'INSERT,UPDATE,REFERENCES')
                       OR (NOT (n.nspname=%s AND c.relname=ANY(%s))
                           AND has_any_column_privilege(r.oid,c.oid,'SELECT'))))))
          AND NOT EXISTS (SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
            WHERE left(n.nspname,3)<>'pg_' AND n.nspname<>'information_schema'
              AND (p.proowner=r.oid OR (p.prosecdef AND has_schema_privilege(r.oid,n.oid,'USAGE')
                   AND has_function_privilege(r.oid,p.oid,'EXECUTE'))))
          FROM pg_roles r WHERE r.rolname=%s""",
          (scope.schema, scope.schema, history_tables, paired_reader)).fetchone()
        if reader is None or not _values(reader)[0]:
            raise PermissionError("scoped history reader has unsafe privileges")
    # A foreign login must not be able to assume this login, and no other
    # grantee (including PUBLIC or a NOLOGIN role) may receive native table or
    # sequence privileges. The schema owner remains the trusted migration owner.
    shared = conn.execute("""SELECT EXISTS (
      SELECT 1 FROM pg_catalog.pg_roles r JOIN pg_catalog.pg_namespace n ON n.nspname=%s
      WHERE r.rolcanlogin AND NOT r.rolsuper AND r.oid<>n.nspowner
        AND r.rolname<>current_user
        AND (pg_has_role(r.oid,current_user,'MEMBER') OR pg_has_role(r.oid,n.nspowner,'MEMBER')))
      OR EXISTS (SELECT 1 FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
        CROSS JOIN LATERAL aclexplode(COALESCE(c.relacl,
          acldefault(CASE WHEN c.relkind='S' THEN 'S'::"char" ELSE 'r'::"char" END,c.relowner))) a
        WHERE n.nspname=%s AND (c.relname=ANY(%s) OR c.relkind='S')
          AND c.relkind IN ('r','p','v','m','S')
          AND a.grantee<>n.nspowner
          AND a.grantee<>(SELECT oid FROM pg_catalog.pg_roles WHERE rolname=current_user)
          AND NOT ((a.grantee IN (SELECT oid FROM pg_roles WHERE rolname=%s))
                   OR (a.grantee IN (SELECT oid FROM pg_roles WHERE rolname=%s)
                       AND c.relkind IN ('r','p','v','m') AND c.relname=ANY(%s)
                       AND a.privilege_type='SELECT' AND NOT a.is_grantable)))""",
        (scope.schema, scope.schema, native_tables, paired_writer, paired_reader, history_tables)).fetchone()
    if _values(shared)[0]:
        raise PermissionError("scoped session data has foreign grants")
    binding = conn.execute(sql.SQL("SELECT tenant_id, workspace_id, source_store_id FROM {}")
                           .format(sql.Identifier(scope.schema, "scope_binding"))).fetchone()
    if binding is None or _values(binding) != scope.identity:
        raise PermissionError("scoped session binding mismatch")


def verify_pooled_session_principal(conn, scope, *, expected_role, outbox=False, history=False,
                                    continuation=False, scheduler=False, tables=None, session_issued_at=None):
    """Require a non-owning effective login and its active pooled writer binding."""
    from hermes_state_postgresql_schema import POOLED_GLOBAL_TABLES

    row = conn.execute("""
        SELECT CURRENT_USER = SESSION_USER
          AND r.rolname = %s AND r.rolcanlogin
          AND NOT (r.rolsuper OR r.rolcreatedb OR r.rolcreaterole OR r.rolreplication OR r.rolbypassrls)
          AND NOT has_database_privilege(r.oid, current_database(), 'CREATE')
          AND NOT EXISTS (SELECT 1 FROM pg_auth_members WHERE r.oid IN (roleid, member))
          AND NOT EXISTS (SELECT 1 FROM pg_namespace n WHERE n.nspowner = r.oid
                         OR has_schema_privilege(r.oid, n.oid, 'CREATE'))
          AND NOT EXISTS (
              SELECT 1 FROM pg_class c
              WHERE c.relnamespace = 'hermes_pooled'::regnamespace AND c.relkind IN ('r','p')
                AND (c.relowner = r.oid OR has_table_privilege(r.oid,c.oid,'TRUNCATE,TRIGGER,REFERENCES')
                     OR (c.relname <> ALL(%s)
                         AND (NOT c.relrowsecurity OR NOT c.relforcerowsecurity)))
          )
          AND NOT has_table_privilege(r.oid,'hermes_pooled.scope_binding','INSERT,UPDATE,DELETE')
          AND NOT EXISTS (
              SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
              WHERE left(n.nspname,3)<>'pg_' AND n.nspname NOT IN ('information_schema','hermes_pooled')
                AND (c.relowner=r.oid
                     OR (c.relkind='S' AND has_sequence_privilege(r.oid,c.oid,'USAGE,SELECT,UPDATE'))
                     OR (c.relkind IN ('r','p','v','m','f') AND (
                         has_table_privilege(r.oid,c.oid,'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
                         OR has_any_column_privilege(r.oid,c.oid,'SELECT,INSERT,UPDATE,REFERENCES'))))
          )
          AND NOT EXISTS (
              SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
              WHERE left(n.nspname,3)<>'pg_' AND n.nspname<>'information_schema'
                AND p.oid<>to_regprocedure('hermes_pooled.session_scope()')
                AND (p.proowner=r.oid OR (p.prosecdef AND has_schema_privilege(r.oid,n.oid,'USAGE')
                     AND has_function_privilege(r.oid,p.oid,'EXECUTE')))
          )
        FROM pg_roles r WHERE r.rolname = CURRENT_USER
    """, (expected_role, sorted(POOLED_GLOBAL_TABLES))).fetchone()
    if row is None or _values(row) != (True,):
        raise PermissionError("unsafe pooled session principal")
    column = ("outbox_role" if outbox else "history_role" if history
              else "continuation_role" if continuation else "corework_role" if scheduler else "writer_role")
    binding = conn.execute(sql.SQL("""
        SELECT tenant_id, workspace_id, source_store_id
        FROM hermes_pooled.scope_binding
        WHERE {} = to_regrole(quote_ident(CURRENT_USER))::oid
          AND (%s::bigint IS NULL OR require_session_after IS NULL
               OR to_timestamp(%s::bigint) > require_session_after)
    """).format(sql.Identifier(column)), (session_issued_at, session_issued_at)).fetchone()
    if binding is None or _values(binding) != scope.identity:
        raise PermissionError("pooled session binding mismatch")
    if scheduler:
        from hermes_state_postgresql_schema import require_pooled_scope_policies

        if not scope.pooled or not isinstance(tables, dict) or not tables:
            raise PermissionError("pooled CoreWork table scope required")
        require_pooled_scope_policies(conn, tables)
        observed = conn.execute("""
            SELECT c.relname,
                   has_table_privilege(current_user,c.oid,'SELECT') AS can_select,
                   has_table_privilege(current_user,c.oid,'INSERT') AS can_insert,
                   has_table_privilege(current_user,c.oid,'UPDATE') AS can_update,
                   has_any_column_privilege(current_user,c.oid,'UPDATE') AS can_update_column,
                   has_table_privilege(current_user,c.oid,'DELETE,TRUNCATE,TRIGGER')
                       OR has_any_column_privilege(current_user,c.oid,'REFERENCES') AS forbidden,
                   has_any_column_privilege(current_user,c.oid,
                       'SELECT WITH GRANT OPTION,INSERT WITH GRANT OPTION,UPDATE WITH GRANT OPTION') AS delegable
            FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
            WHERE n.nspname='hermes_pooled' AND c.relname=ANY(%s) AND c.relkind IN ('r','p')
        """, (list(tables),)).fetchall()
        if len(observed) != len(tables):
            raise PermissionError("pooled CoreWork tables unavailable")
        for raw_row in observed:
            row = _values(raw_row)
            expected = set(tables[row[0]])
            actual = {privilege for privilege, allowed in (
                ("SELECT", row[1]), ("INSERT", row[2]), ("UPDATE", row[3]),
            ) if allowed}
            if actual != expected or (row[4] and "UPDATE" not in expected) or row[5] or row[6]:
                raise PermissionError("pooled CoreWork privileges mismatch")
        unrelated = _values(conn.execute("""
            SELECT EXISTS (
                SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                WHERE n.nspname='hermes_pooled' AND c.relkind IN ('r','p')
                  AND c.relname <> ALL(%s) AND c.relname <> ALL(%s)
                  AND (has_table_privilege(current_user,c.oid,'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
                       OR has_any_column_privilege(current_user,c.oid,'SELECT,INSERT,UPDATE,REFERENCES'))
            )
        """, (list(tables), sorted(POOLED_GLOBAL_TABLES))).fetchone())[0]
        session_source = _values(conn.execute("SELECT hermes_pooled.session_scope()").fetchone())[0]
        if unrelated or session_source != scope.source_store_id:
            raise PermissionError("pooled CoreWork scope isolation failed")
    if history or continuation:
        readable = (HISTORY_READER_TABLES if history else ["scope_binding", "semantier_internal_continuations"])
        unsafe = conn.execute("""
            SELECT EXISTS (
                SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                WHERE n.nspname NOT IN ('pg_catalog','information_schema')
                  AND n.nspname NOT LIKE 'pg_toast%%'
                  AND c.relkind IN ('r','p','v','m','f')
                  AND (has_any_column_privilege(current_user,c.oid,'INSERT,UPDATE,REFERENCES')
                    OR has_table_privilege(current_user,c.oid,'DELETE,TRUNCATE,TRIGGER')
                    OR (NOT (n.nspname='hermes_pooled' AND c.relname=ANY(%s))
                        AND has_any_column_privilege(current_user,c.oid,'SELECT')))
            )
        """, (readable,)).fetchone()
        if _values(unsafe) != (False,):
            raise PermissionError("unsafe pooled reader privileges")
    if outbox:
        grants = conn.execute("""
            SELECT has_table_privilege(current_user,'hermes_pooled.semantier_effect_outbox','SELECT')
               AND has_table_privilege(current_user,'hermes_pooled.semantier_effect_outbox','INSERT')
               AND has_table_privilege(current_user,'hermes_pooled.semantier_effect_outbox','UPDATE')
               AND NOT has_table_privilege(current_user,'hermes_pooled.semantier_effect_outbox',
                            'DELETE,SELECT WITH GRANT OPTION,INSERT WITH GRANT OPTION,UPDATE WITH GRANT OPTION')
               AND NOT EXISTS (
                   SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                   WHERE n.nspname NOT IN ('pg_catalog','information_schema')
                     AND n.nspname NOT LIKE 'pg_toast%'
                     AND c.relkind IN ('r','p','v','m','f')
                     AND NOT (n.nspname='hermes_pooled'
                              AND c.relname IN ('semantier_effect_outbox','scope_binding'))
                     AND (has_table_privilege(current_user,c.oid,'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
                          OR has_any_column_privilege(current_user,c.oid,'SELECT,INSERT,UPDATE,REFERENCES'))
               )
        """).fetchone()
        if _values(grants) != (True,):
            raise PermissionError("unsafe pooled outbox privileges")



class VerifiedPostgreSQLSessionDB(PostgreSQLSessionDB):
    """Verify the effective principal and request authority on every transaction.

    The caller owns identity-to-credential selection. Process-owned pools are
    keyed by selected login and governed scope; this store does not authorize a
    request or reuse its authority decision.
    """

    def __init__(self, dsn, scope, *, home, expected_role, expected_database=None,
                 require_development_genesis=False, read_only=False, revalidate=None, bound_user=None,
                 bound_organization=None, history_role_pair=None, history_snapshot=None, expected_role_oid=None,
                 session_issued_at=None):
        if history_role_pair and expected_role == history_role_pair[1] and not read_only:
            raise PermissionError("history reader requires a read-only handle")
        if history_snapshot is not None and (
            not read_only or not history_role_pair or expected_role != history_role_pair[1]
        ):
            raise PermissionError("history snapshot requires an independent read-only principal")
        self._history_snapshot = history_snapshot
        self._expected_role_oid = expected_role_oid
        self._session_issued_at = session_issued_at
        self._history_role_pair = history_role_pair
        self._expected_role = expected_role
        self._expected_database = expected_database
        self._require_development_genesis = require_development_genesis
        self._revalidate = revalidate
        self._bound_user = bound_user
        self._bound_organization = bound_organization
        super().__init__(dsn, scope, home=home, read_only=read_only)

    def _pool_profile(self):
        # Signed session issuance is verified on each transaction. It does not change the login.
        return ('verified', self._expected_role, self._expected_database,
                self._expected_role_oid, self._history_role_pair,
                bool(self._history_snapshot))

    def create_development_session(self, session_id):
        """Create and receipt a fresh scoped native session in one transaction."""
        return self.prepare_development_session(session_id)['session_id']

    def prepare_development_session(self, session_id, *, request_fingerprint=None, profile_name=None):
        """Return the stable private nonce for a scoped filesystem projection."""
        prefix = self.scope.workspace_id + ':'
        if (not self._require_development_genesis or self._revalidate is None
                or not isinstance(self._bound_user, str) or not self._bound_user
                or not isinstance(session_id, str) or not session_id.startswith(prefix)
                or not re.fullmatch(r'session_[0-9a-f]{12}', session_id[len(prefix):])):
            raise PermissionError('scoped development session identity required')
        key = development_create_receipt_key(session_id)
        if request_fingerprint is None:
            request_fingerprint = hashlib.sha256(session_id.encode('utf-8')).hexdigest()
        if not isinstance(request_fingerprint, str) or not re.fullmatch(r'[0-9a-f]{64}', request_fingerprint):
            raise PermissionError('scoped creation request fingerprint required')
        identity = {'contract': 'd8-development-session-create-v3',
                    'scope': list(self.scope.identity), 'session_id': session_id,
                    'user_id': self._bound_user, 'request_fingerprint': request_fingerprint}
        with self._transaction() as conn:
            digest = hashlib.sha256(session_id.encode('utf-8')).hexdigest()
            old_keys = ['semantier.d8.create.v1:' + digest, 'semantier.d8.create.v2:' + digest]
            if conn.execute(sql.SQL('SELECT 1 FROM {} WHERE key=ANY(%s) LIMIT 1').format(
                    self.table('state_meta')), (old_keys,)).fetchone() is not None:
                raise PermissionError('earlier scoped creation receipt requires reconciliation')
            prior = conn.execute(sql.SQL('SELECT value FROM {} WHERE key=%s').format(self.table('state_meta')),
                                 (key,)).fetchone()
            session = self._session_on_conn(conn, session_id, lock=True)
            if prior is not None:
                try:
                    receipt = json.loads(prior['value'])
                except (TypeError, ValueError):
                    receipt = None
                if (not isinstance(receipt, dict) or set(receipt) != set(identity) | {'projection_nonce'}
                        or any(receipt.get(key) != value for key, value in identity.items())
                        or not isinstance(receipt.get('projection_nonce'), str)
                        or not re.fullmatch(r'[0-9a-f]{64}', receipt['projection_nonce']) or session is None
                        or session['user_id'] != self._bound_user or session['source'] != 'api_server'):
                    raise PermissionError('scoped development creation receipt conflict')
                return {'session_id': session_id, 'projection_nonce': receipt['projection_nonce']}
            if session is not None:
                raise PermissionError('unreceipted session collision')
            receipt = {**identity, 'projection_nonce': secrets.token_hex(32)}
            conn.execute(sql.SQL('INSERT INTO {} (key,value) VALUES (%s,%s)').format(self.table('state_meta')),
                         (key, json.dumps(receipt, sort_keys=True, separators=(',', ':'))))
            self._create_on_conn(conn, session_id, 'api_server', user_id=self._bound_user,
                                 **({'profile_name': profile_name} if profile_name else {}))
        return {'session_id': session_id, 'projection_nonce': receipt['projection_nonce']}

    def prepare_development_branch(self, source_id, child_id, *, source_checkpoint_id,
                                   source_checkpoint_hash, **branch):
        """Stage a native branch without exposing it before external effects complete."""
        prefix = self.scope.workspace_id + ':'
        if (not self._require_development_genesis or self._revalidate is None
                or not source_id.startswith(prefix) or not child_id.startswith(prefix)
                or not isinstance(source_checkpoint_id, str) or not source_checkpoint_id
                or not isinstance(source_checkpoint_hash, str)
                or not re.fullmatch(r'[0-9a-f]{64}', source_checkpoint_hash)
                or not re.fullmatch(r'branch_[0-9a-f]{24}', child_id[len(prefix):])):
            raise PermissionError('scoped development branch required')
        key = 'semantier.d8.branch.pending:' + hashlib.sha256(child_id.encode()).hexdigest()
        with self._transaction() as conn:
            if self._development_session_creation_pending_on_conn(conn, source_id):
                raise PermissionError('branch source is pending')
            source = self._session_on_conn(conn, source_id, lock=True)
            if source is None or source['user_id'] != self._bound_user:
                raise PermissionError('branch source ownership unavailable')
            pending = conn.execute(sql.SQL('SELECT value FROM {} WHERE key=%s').format(
                self.table('state_meta')), (key,)).fetchone()
            expected = {'contract': 'd8-development-branch-v1', 'scope': list(self.scope.identity),
                        'user_id': self._bound_user, 'source_id': source_id, 'child_id': child_id,
                        'source_checkpoint_id': source_checkpoint_id,
                        'source_checkpoint_hash': source_checkpoint_hash,
                        'request_hash': branch['request_hash']}
            child = self._session_on_conn(conn, child_id)
            if pending is None:
                if child is not None:
                    raise PermissionError('unreceipted branch collision')
                receipt = {**expected, 'projection_nonce': secrets.token_hex(32)}
            else:
                try:
                    receipt = json.loads(pending['value'])
                except (TypeError, ValueError):
                    raise PermissionError('scoped branch receipt conflict') from None
                if (child is None or child['user_id'] != self._bound_user
                        or child['parent_session_id'] != source_id or not isinstance(receipt, dict)
                        or set(receipt) != set(expected) | {'projection_nonce'}
                        or any(receipt.get(key) != value for key, value in expected.items())
                        or not isinstance(receipt.get('projection_nonce'), str)
                        or not re.fullmatch(r'[0-9a-f]{64}', receipt['projection_nonce'])):
                    raise PermissionError('scoped branch receipt conflict')
            result = self._branch_on_conn(conn, source_id, child_id, **branch)
            if pending is not None and not result['idempotent']:
                raise PermissionError('scoped branch receipt has no native replay record')
            if pending is None:
                conn.execute(sql.SQL('INSERT INTO {} (key,value) VALUES (%s,%s)').format(self.table('state_meta')),
                             (key, json.dumps(receipt, sort_keys=True, separators=(',', ':'))))
            return {**result, 'projection_nonce': receipt['projection_nonce']}

    def complete_development_branch(self, child_id, request_hash):
        """Verify the hosted checkpoint and locked projection before publishing."""
        from agents.sessiondb_dev_fs import locked_development_projection
        from semantier.effective_context import EffectiveContextCheckpointService, EffectiveContextStore

        prefix = self.scope.workspace_id + ':'
        if (not self._require_development_genesis or self._revalidate is None
                or not child_id.startswith(prefix)
                or not re.fullmatch(r'branch_[0-9a-f]{24}', child_id[len(prefix):])):
            raise PermissionError('scoped development branch required')
        digest = hashlib.sha256(child_id.encode()).hexdigest()
        pending_key = 'semantier.d8.branch.pending:' + digest
        complete_key = 'semantier.d8.branch.complete:' + digest
        with self._transaction() as conn:
            pending = conn.execute(sql.SQL('SELECT value FROM {} WHERE key=%s').format(
                self.table('state_meta')), (pending_key,)).fetchone()
            if pending is None:
                raise PermissionError('scoped branch receipt unavailable')
            receipt = json.loads(pending['value'])
            branch = conn.execute(sql.SQL('SELECT * FROM {} WHERE child_session_id=%s').format(
                self.table('semantier_session_branches')), (child_id,)).fetchone()
            child = self._session_on_conn(conn, child_id, lock=True)
            if (branch is None or child is None or child['user_id'] != self._bound_user
                    or receipt.get('contract') != 'd8-development-branch-v1'
                    or receipt.get('scope') != list(self.scope.identity)
                    or receipt.get('user_id') != self._bound_user or receipt.get('child_id') != child_id
                    or request_hash != receipt.get('request_hash') or request_hash != branch['request_hash']
                    or receipt.get('source_id') != branch['source_session_id']
                    or child['parent_session_id'] != branch['source_session_id']):
                raise PermissionError('scoped branch completion conflict')
            source_id = branch['source_session_id']
            source = self._session_on_conn(conn, source_id, lock=True)
            if (source is None or source['user_id'] != self._bound_user
                    or self._development_session_creation_pending_on_conn(conn, source_id)):
                raise PermissionError('scoped branch source unavailable')
            trajectory = (source_id, source.get('parent_session_id') or source_id,
                          branch['branch_point_message_id'], branch['branch_point_sequence'])
            with locked_development_projection(
                    self.home, session_id=child_id, workspace_id=self.scope.workspace_id,
                    exclusive_writer=True, branch=trajectory) as (payload, index):
                entry = index.get(child_id)
                if (not isinstance(entry, dict) or entry.get('session_id') != child_id
                        or payload.get('session_id') != child_id
                        or payload.get('workspace_id') != self.scope.workspace_id
                        or payload.get('workspace_owner_id') != self.scope.workspace_id
                        or payload.get('origin_user_id') != self._bound_user
                        or payload.get('title') != branch['title']
                        or payload.get('development_projection_nonce') != receipt.get('projection_nonce')):
                    raise PermissionError('scoped branch projection conflict')
                store = EffectiveContextStore()
                service = EffectiveContextCheckpointService(store)
                org, workspace = self._bound_organization, self.scope.workspace_id
                checkpoint_id = receipt['source_checkpoint_id']
                checkpoint = store.get_checkpoint(org, workspace, checkpoint_id)
                if (checkpoint.checkpoint_hash != receipt['source_checkpoint_hash']
                        or checkpoint.session_id not in (source_id, source_id[len(prefix):])):
                    raise PermissionError('scoped branch checkpoint conflict')
                completed = service.branch_checkpoint(
                    organization_id=org, workspace_id=workspace, source_checkpoint_id=checkpoint_id,
                    child_session_id=child_id[len(prefix):], boundary_message_id=branch['branch_point_message_id'],
                    actor_ref=self._bound_user, authority_context_ref='',
                )
                marker = hashlib.sha256(pending['value'].encode()).hexdigest()
                value = json.dumps([marker, completed.checkpoint_id, completed.checkpoint_hash], separators=(',', ':'))
                conn.execute(sql.SQL('INSERT INTO {} (key,value) VALUES (%s,%s) ON CONFLICT ON CONSTRAINT state_meta_pkey DO NOTHING')
                             .format(self.table('state_meta')), (complete_key, value))
                stored = conn.execute(sql.SQL('SELECT value FROM {} WHERE key=%s').format(
                    self.table('state_meta')), (complete_key,)).fetchone()
                if stored['value'] != value:
                    raise PermissionError('scoped branch completion receipt conflict')
            return completed

    def bind_development_api_origin(self, session_id, session_key):
        """Bind the route of a live owned API session without rewriting its peer."""
        if (self.read_only or not self._require_development_genesis or self._revalidate is None
                or not self._bound_user or not session_id.startswith(self.scope.workspace_id + ':')):
            raise PermissionError('API_ORIGIN_SCOPED_SESSION_REQUIRED')
        with self._transaction() as conn:
            self._lock_conversation(conn, session_id)
            if self._development_session_creation_pending_on_conn(conn, session_id):
                raise PermissionError('API_ORIGIN_SCOPED_SESSION_REQUIRED')
            result = conn.execute(sql.SQL(
                "UPDATE {} SET session_key=%s WHERE id=%s AND user_id=%s "
                "AND source='api_server' AND ended_at IS NULL "
                "AND (session_key IS NULL OR session_key='' OR session_key=%s)"
            ).format(self.table('sessions')), (session_key, session_id, self._bound_user, session_key))
            if result.rowcount != 1:
                raise PermissionError('API_ORIGIN_SCOPED_SESSION_REQUIRED')

    def has_governed_scheduled_session(self, session_id):
        """Resolve only the existence of one admitted session under the independent reader."""
        if not self.read_only or not self._history_role_pair or self._expected_role != self._history_role_pair[1]:
            raise PermissionError("independent scheduled session reader required")
        with self._transaction(read_only=True, repeatable_read=True) as conn:
            if self.scope.pooled:
                source_scope = conn.execute("SELECT hermes_pooled.session_scope() AS source_store_id").fetchone()
                if source_scope["source_store_id"] != self.scope.source_store_id:
                    raise PermissionError("current pooled scheduled session scope required")
            row = conn.execute(sql.SQL("SELECT 1 FROM {} WHERE id=%s").format(self.table("sessions")),
                               (session_id,)).fetchone()
            return row is not None and not self._development_session_creation_pending_on_conn(conn, session_id)

    def development_session_creation_pending(self, session_id):
        """Keep receipted creations unavailable until their checked completion."""
        with self._transaction(read_only=True) as conn:
            return self._development_session_creation_pending_on_conn(conn, session_id)

    def _development_session_creation_pending_on_conn(self, conn, session_id):
        digest = hashlib.sha256(session_id.encode('utf-8')).hexdigest()
        old_keys = ['semantier.d8.create.v1:' + digest, 'semantier.d8.create.v2:' + digest]
        branch_pending = 'semantier.d8.branch.pending:' + digest
        branch_complete = 'semantier.d8.branch.complete:' + digest
        key, complete = ('semantier.d8.create.v3:' + digest, 'semantier.d8.complete.v1:' + digest)
        rows = conn.execute(sql.SQL('SELECT key,value FROM {} WHERE key=ANY(%s)').format(
            self.table('state_meta')), (old_keys + [key, complete, branch_pending, branch_complete],)).fetchall()
        values = {row['key']: row['value'] for row in rows}
        if any(old_key in values for old_key in old_keys):
            return True
        if branch_pending in values or branch_complete in values:
            try:
                marker, checkpoint_id, checkpoint_hash = json.loads(values[branch_complete])
                return (not isinstance(checkpoint_id, str) or not checkpoint_id
                        or not isinstance(checkpoint_hash, str) or not re.fullmatch(r'[0-9a-f]{64}', checkpoint_hash)
                        or marker != hashlib.sha256(values[branch_pending].encode()).hexdigest())
            except (KeyError, TypeError, ValueError):
                return True
        if key not in values:
            return complete in values
        expected = hashlib.sha256(values[key].encode('utf-8')).hexdigest()
        return values.get(complete) != expected

    def _import_session_row(self, conn, raw, messages, sid):
        from hermes_state_mutation_retirement import RETIRED_PREFIX

        retired = conn.execute(sql.SQL('SELECT 1 FROM {} WHERE key=%s').format(
            self.table('state_meta')), (RETIRED_PREFIX + sid,)).fetchone()
        if retired or self._development_session_creation_pending_on_conn(conn, sid):
            raise ValueError('scoped import destination is reserved')
        return super()._import_session_row(conn, raw, messages, sid)

    def read_development_export(self, session_id, *, message_limit):
        """Read the receipt, native session metadata and messages from one snapshot."""
        from hermes_state import SessionDB

        with self._transaction(read_only=True, repeatable_read=True) as conn:
            if self._development_session_creation_pending_on_conn(conn, session_id):
                return None
            session = conn.execute(sql.SQL("""
                SELECT s.*, COALESCE(p.prompt,s.system_prompt) AS _system_prompt_resolved,
                            COALESCE(t.prompt,s.tool_names) AS _tool_names_resolved
                FROM {} s LEFT JOIN {} p ON s.system_prompt_hash=p.hash
                          LEFT JOIN {} t ON s.tool_names=t.hash
                WHERE s.id=%s
                """).format(self.table('sessions'), self.table('system_prompts'),
                            self.table('system_prompts')), (session_id,)).fetchone()
            if session is None:
                return None
            messages = conn.execute(sql.SQL('SELECT * FROM {} WHERE session_id=%s ORDER BY id LIMIT %s')
                                    .format(self.table('messages')), (session_id, message_limit)).fetchall()
            return {**SessionDB._session_row_dict(session),
                    'messages': [self._decode_message(row) for row in messages]}

    def finalize_development_session(self, session_id, projection_nonce, *, exclusive_writer=False):
        """Mark a verified workspace projection and model lock complete."""
        from agents.auth_db import is_postgresql
        from agents.auth_db_postgres import locked_workspace_config
        from agents.sessiondb_dev_fs import locked_development_projection

        if (not is_postgresql() or not self._require_development_genesis or self._revalidate is None or self.read_only
                or not isinstance(session_id, str) or not session_id.startswith(self.scope.workspace_id + ':')
                or not re.fullmatch(r'session_[0-9a-f]{12}', session_id[len(self.scope.workspace_id) + 1:])
                or not isinstance(projection_nonce, str) or not re.fullmatch(r'[0-9a-f]{64}', projection_nonce)):
            raise PermissionError('scoped development creation required')
        key = development_create_receipt_key(session_id)
        digest = hashlib.sha256(session_id.encode('utf-8')).hexdigest()
        complete = 'semantier.d8.complete.v1:' + digest
        # The database transaction must outlive descriptor verification so a
        # changed directory rolls the completion marker back.
        with self._revalidate(), locked_workspace_config(self.scope.workspace_id) as config, self._transaction() as conn, locked_development_projection(
                self.home, session_id=session_id, workspace_id=self.scope.workspace_id,
                exclusive_writer=exclusive_writer) as (payload, index):
            entry = index.get(session_id)
            if (not isinstance(payload, dict) or not isinstance(entry, dict)
                    or payload.get('session_id') != session_id or entry.get('session_id') != session_id
                    or payload.get('workspace_id') != self.scope.workspace_id
                    or payload.get('workspace_owner_id') != self.scope.workspace_id
                    or payload.get('origin_user_id') != self._bound_user
                    or payload.get('development_projection_nonce') != projection_nonce):
                raise PermissionError('scoped workspace projection unavailable')
            expected_lock = development_model_lock(config, self._bound_organization)
            prior = conn.execute(sql.SQL('SELECT value FROM {} WHERE key=%s').format(self.table('state_meta')),
                                 (key,)).fetchone()
            session = self._session_on_conn(conn, session_id, lock=True)
            try:
                receipt = json.loads(prior['value'])
                model_config = json.loads(session['model_config'] or '{}')
            except (TypeError, ValueError, KeyError):
                raise PermissionError('scoped creation state unavailable') from None
            if (not isinstance(receipt, dict)
                    or set(receipt) != {'contract', 'scope', 'session_id', 'user_id', 'projection_nonce', 'request_fingerprint'}
                    or receipt.get('projection_nonce') != projection_nonce
                    or receipt.get('scope') != list(self.scope.identity) or receipt.get('user_id') != self._bound_user
                    or receipt.get('session_id') != session_id or receipt.get('contract') != 'd8-development-session-create-v3'
                    or not isinstance(receipt.get('request_fingerprint'), str)
                    or not re.fullmatch(r'[0-9a-f]{64}', receipt['request_fingerprint'])
                    or session['user_id'] != self._bound_user or session['source'] != 'api_server'
                    or payload.get('title') != session['title'] or not isinstance(model_config, dict)):
                raise PermissionError('scoped creation state mismatch')
            actual_lock = model_config.get('browser_model_lock')
            if expected_lock is None:
                if actual_lock:
                    raise PermissionError('unexpected model lock')
            elif (not isinstance(actual_lock, dict)
                  or any(actual_lock.get(k) != v for k, v in expected_lock.items())
                  or session['model'] != expected_lock['model']):
                raise PermissionError('workspace model lock mismatch')
            receipt_hash = hashlib.sha256(prior['value'].encode('utf-8')).hexdigest()
            conn.execute(sql.SQL('INSERT INTO {} (key,value) VALUES (%s,%s) ON CONFLICT ON CONSTRAINT state_meta_pkey DO NOTHING')
                         .format(self.table('state_meta')), (complete, receipt_hash))
            stored = conn.execute(sql.SQL('SELECT value FROM {} WHERE key=%s').format(self.table('state_meta')),
                                  (complete,)).fetchone()
            if stored['value'] != receipt_hash:
                raise PermissionError('scoped completion receipt conflict')

    @contextmanager
    def _canonical_connection(self):
        # Native's bare connection bypasses this store's identity and privilege
        # checks. Its supported read/write owners are overridden below.
        raise PermissionError('unverified canonical connection unavailable')
        yield  # pragma: no cover

    @contextmanager
    def _read_ctx(self):
        from hermes_state_sql import _row_factory
        with self._transaction(read_only=True, row_factory=_row_factory) as conn:
            yield conn

    def _execute_write(self, callback, **kwargs):
        from hermes_state_sql import _row_factory
        with self._transaction(patience_s=kwargs.get('patience_s', self._WRITE_PATIENCE_S),
                               row_factory=_row_factory) as conn:
            return callback(conn)

    def history_read_batch(self):
        """Use one verified, imported snapshot for a synchronous worker read."""
        if self._history_snapshot is None:
            raise PermissionError("independent history snapshot required")
        return self._verified_read_batch(repeatable_read=False)

    def workspace_read_batch(self):
        """Hold the signed Workspace lease across one consistent inventory read."""
        if self._revalidate is None or self._history_snapshot is not None:
            raise PermissionError("signed Workspace snapshot required")
        return self._verified_read_batch(repeatable_read=True)

    @contextmanager
    def _verified_read_batch(self, *, repeatable_read):
        if not self.read_only or _active_read_batch.get() is not None:
            raise PermissionError("independent read-only SessionDB transaction required")
        with self._transaction(read_only=True, repeatable_read=repeatable_read) as conn:
            token = _active_read_batch.set((self, conn))
            try:
                yield conn
            finally:
                _active_read_batch.reset(token)

    @contextmanager
    def _transaction(self, *, read_only=False, patience_s=None, row_factory=dict_row, repeatable_read=False):
        if self._closed:
            raise RuntimeError("Session store closed")
        if self.read_only and not read_only:
            raise PermissionError("Read-only session store")
        active = _active_read_batch.get()
        if active is not None and active[0] is self:
            if not read_only or patience_s is not None or repeatable_read:
                raise PermissionError("verified snapshot only permits nested reads")
            conn = active[1]
            before = conn.row_factory
            conn.row_factory = row_factory
            try:
                yield conn
            finally:
                conn.row_factory = before
            return
        with ExitStack() as stack:
            if self._revalidate is not None:
                stack.enter_context(self._revalidate())
            conn = stack.enter_context(_SESSIONDB_POOL_REGISTRY.connection(
                self._dsn, self.scope, profile=self._pool_profile(), row_factory=row_factory))
            if self._expected_database is not None and (
                conn.info.host, conn.info.port, conn.info.dbname
            ) != self._expected_database:
                raise PermissionError("scoped session database mismatch")
            if repeatable_read or self._history_snapshot is not None:
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                if self._history_snapshot is not None:
                    conn.execute(sql.SQL("SET TRANSACTION SNAPSHOT {}").format(sql.Literal(self._history_snapshot)))
            elif read_only:
                conn.execute("SET TRANSACTION READ ONLY")
            if self._expected_role_oid is not None:
                role = conn.execute(
                    "SELECT pg_catalog.to_regrole(pg_catalog.quote_ident(current_user))::oid",
                ).fetchone()
                if _values(role)[0] != self._expected_role_oid:
                    raise PermissionError("scoped session principal replaced")
            if self.scope.pooled:
                verify_pooled_session_principal(
                    conn, self.scope, expected_role=self._expected_role,
                    history=bool(self._history_role_pair and self._expected_role == self._history_role_pair[1]),
                    session_issued_at=self._session_issued_at,
                )
            else:
                verify_session_principal(conn, self.scope, expected_role=self._expected_role,
                                         history_role_pair=self._history_role_pair)
            if self._require_development_genesis and not self.scope.pooled:
                from agents.sessiondb_dev_genesis import GENESIS_KEY, genesis_payload
                row = conn.execute(sql.SQL('SELECT receipt_json FROM {} WHERE source_digest=%s')
                                   .format(sql.Identifier(self.scope.schema, 'migration_receipts')),
                                   (GENESIS_KEY,)).fetchone()
                if row is None or row['receipt_json'] != genesis_payload(self.scope):
                    raise PermissionError('fresh development session scope required')
            conn.hermes_scope = self.scope
            conn.hermes_storage_schema = self._storage_schema
            conn.hermes_home = self.home
            conn.hermes_read_only = self.read_only or read_only
            if patience_s is not None:
                conn.execute("SELECT set_config('lock_timeout',%s,true)",
                             (str(max(1, int(float(patience_s) * 1000))) + 'ms',))
            if not read_only:
                conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
                             (self.scope.schema + '\x1fcanonical-native-writer',))
            conn.execute(sql.SQL("SET LOCAL search_path TO {},pg_catalog").format(sql.Identifier(self._storage_schema)))
            yield conn

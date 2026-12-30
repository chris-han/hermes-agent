"""Native PostgreSQL identity owner. No SQLite SQL or runtime import fallback.

Opaque legacy payloads remain intact. Snapshot compatibility writes only changed
rows with a compare-and-swap fence; an outer identity mutation transaction keeps
membership, channel and audit mutations together across existing API calls.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime, timezone
import atexit
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from threading import Lock
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

SCHEMA = 'semantier_identity'
VERSION = 1
_current = ContextVar('semantier_identity_connection', default=None)
_read_connection = ContextVar('semantier_identity_read_connection', default=None)
_project_fence_scope = ContextVar('semantier_identity_project_fence_scope', default=None)
_organization_switch = ContextVar('semantier_identity_organization_switch', default=None)
_pool = None
_pool_dsn = None
_pool_lock = Lock()


class IdentityConflict(ValueError):
    """The row changed after it was read; the caller must reload before retrying."""


class SnapshotDict(dict):
    def __init__(self, value, *, original=None, baseline=None):
        super().__init__(value)
        self.original = deepcopy(value if original is None else original)
        self.baseline = deepcopy(value if baseline is None else baseline)


class SnapshotList(list):
    def __init__(self, values, *, keys=None, original=None, identities=None):
        super().__init__(values)
        self.keys = keys or []
        self.original = deepcopy(dict(zip(self.keys, values)) if original is None else original)
        self.identities = identities or {id(v): k for k,v in zip(self.keys, values)}


def retain_snapshot(source, values, *, normalized=False):
    if isinstance(source, SnapshotDict):
        return SnapshotDict(values, original=source.original, baseline=values if normalized else source.baseline)
    if isinstance(source, SnapshotList):
        return SnapshotList(values, original=source.original, identities=source.identities)
    return values


def _dsn():
    from agents.task_process_boundary import runtime_database_credential

    value = runtime_database_credential('SEMANTIER_DATABASE_URL', '').strip()
    if not value:
        raise RuntimeError('PostgreSQL identity requires SEMANTIER_DATABASE_URL')
    return value


def _identity_pool():
    global _pool, _pool_dsn
    dsn = _dsn()
    with _pool_lock:
        if _pool is None or _pool_dsn != dsn:
            if _pool is not None:
                _pool.close()
            from storage.async_postgres_pool import PostgresPool
            _pool = PostgresPool(dsn, name="semantier-identity")
            _pool_dsn = dsn
        return _pool


def close_pool():
    global _pool, _pool_dsn
    with _pool_lock:
        if _pool is not None:
            _pool.close()
        _pool = None
        _pool_dsn = None


atexit.register(close_pool)


@contextmanager
def connection():
    current = _current.get()
    if current is None:
        current = _read_connection.get()
    if current is not None:
        yield current
        return
    with _identity_pool().connection() as c:
        c.execute("SET LOCAL TIME ZONE 'UTC'")
        yield c


@contextmanager
def read_scope():
    """Reuse an Identity connection while each read gets a fresh committed snapshot."""
    with connection() as c:
        c.execute('SET TRANSACTION ISOLATION LEVEL READ COMMITTED READ ONLY')
        _require_auth_schema(c)
        token = _read_connection.set(c)
        try:
            yield
        finally:
            _read_connection.reset(token)


@contextmanager
def write_transaction(*, project_fence_scope=None, organization_switch=None):
    if _read_connection.get() is not None:
        raise RuntimeError('Identity mutation cannot enter an Identity read scope')
    if _current.get() is not None:
        if organization_switch is not None or (
            project_fence_scope is not None and _project_fence_scope.get() != project_fence_scope
        ):
            raise RuntimeError('project continuity fence cannot be added to a nested identity transaction')
        yield
        return
    scopes = () if project_fence_scope is None else (project_fence_scope,)
    if organization_switch is not None:
        if (scopes or not isinstance(organization_switch, tuple) or len(organization_switch) != 3
            or not all(isinstance(value, str) and value for value in organization_switch)
            or organization_switch[1] == organization_switch[2]):
            raise ValueError('Organization selection requires two distinct fenced scopes')
        # Both locks must precede the existing Identity owner lock. Opposite
        # directions use the same order, as do protected project operations.
        scopes = sorted(organization_switch[1:])
    with connection() as c:
        if organization_switch is not None:
            c.execute("SET LOCAL lock_timeout = '2500ms'")
        if scopes:
            from storage.project_continuity_fence import acquire_project_fence
            for scope in scopes:
                acquire_project_fence(c, scope)
        # Existing mutations can change several memberships, channels and events.
        # Serialize their read/decide/write boundary across processes, not just threads.
        c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', ('semantier-identity-mutation',))
        token = _current.set(c)
        scope_token = _project_fence_scope.set(project_fence_scope)
        switch_token = _organization_switch.set(organization_switch)
        try:
            yield
        finally:
            _organization_switch.reset(switch_token)
            _project_fence_scope.reset(scope_token)
            _current.reset(token)


# Explicit owner schema: relational keys/metadata preserve the deployed auth.db
# contract. JSON text retains exact password/channel payloads without translation.
_DDL = '''
CREATE SCHEMA IF NOT EXISTS semantier_identity;
CREATE TABLE IF NOT EXISTS semantier_identity.revoked_sessions(token_hash text PRIMARY KEY, revoked_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS semantier_identity.schema_version(version integer PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS semantier_identity.users(user_id text PRIMARY KEY,payload_json text NOT NULL,updated_at timestamptz);
CREATE UNIQUE INDEX IF NOT EXISTS identity_password_login_unique ON semantier_identity.users(lower(payload_json::jsonb->>'password_login_name')) WHERE nullif(payload_json::jsonb->>'password_login_name','') IS NOT NULL;
CREATE TABLE IF NOT EXISTS semantier_identity.organizations(organization_id text PRIMARY KEY,payload_json text NOT NULL,updated_at timestamptz);
CREATE TABLE IF NOT EXISTS semantier_identity.organization_events(event_id text PRIMARY KEY,organization_id text,created_at timestamptz,payload_json text NOT NULL);
CREATE INDEX IF NOT EXISTS identity_org_events ON semantier_identity.organization_events(organization_id,created_at,event_id);
CREATE TABLE IF NOT EXISTS semantier_identity.gateway_correlations(correlation_key text PRIMARY KEY,platform text,owner_user_id text,status text,updated_at timestamptz,payload_json text NOT NULL);
CREATE TABLE IF NOT EXISTS semantier_identity.weixin_owner_deletions(
    correlation_key text PRIMARY KEY, owner_user_id text NOT NULL,
    owner_workspace_id text NOT NULL, external_user_id text NOT NULL, deleted_at timestamptz NOT NULL
);
CREATE OR REPLACE FUNCTION semantier_identity.record_weixin_owner_deletion() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
BEGIN
    INSERT INTO semantier_identity.weixin_owner_deletions
    SELECT correlation_key, OLD.user_id, OLD.payload_json::jsonb->>'workspace_id',
           OLD.payload_json::jsonb->>'weixin_user_id', clock_timestamp()
    FROM semantier_identity.gateway_correlations
    WHERE platform='weixin' AND status='active' AND owner_user_id=OLD.user_id
      AND payload_json::jsonb->>'owner_workspace_id'=OLD.payload_json::jsonb->>'workspace_id'
      AND payload_json::jsonb->>'linked_external_user_id'=OLD.payload_json::jsonb->>'weixin_user_id'
    ON CONFLICT DO NOTHING;
    RETURN OLD;
END $$;
REVOKE ALL ON FUNCTION semantier_identity.record_weixin_owner_deletion() FROM PUBLIC;
DROP TRIGGER IF EXISTS record_weixin_owner_deletion ON semantier_identity.users;
CREATE TRIGGER record_weixin_owner_deletion AFTER DELETE ON semantier_identity.users
    FOR EACH ROW EXECUTE FUNCTION semantier_identity.record_weixin_owner_deletion();
CREATE OR REPLACE FUNCTION semantier_identity.retire_deleted_weixin_binding(binding_key text) RETURNS boolean
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog AS $$
    WITH retired AS (
        UPDATE semantier_identity.gateway_correlations AS g
        SET status='retired_orphan', updated_at=now(),
            payload_json=(g.payload_json::jsonb || jsonb_build_object(
                'status','retired_orphan', 'retired_at', now(), 'owner_deleted_at', d.deleted_at
            ))::text
        FROM semantier_identity.weixin_owner_deletions AS d
        WHERE g.correlation_key=binding_key AND d.correlation_key=g.correlation_key
          AND g.platform='weixin' AND g.status='active' AND g.owner_user_id=d.owner_user_id
          AND g.payload_json::jsonb->>'status'='active'
          AND g.payload_json::jsonb->>'owner_workspace_id'=d.owner_workspace_id
          AND g.payload_json::jsonb->>'linked_external_user_id'=d.external_user_id
          AND NOT EXISTS (SELECT 1 FROM semantier_identity.users AS u WHERE u.user_id=d.owner_user_id)
        RETURNING 1
    ) SELECT EXISTS(SELECT 1 FROM retired);
$$;
REVOKE ALL ON FUNCTION semantier_identity.retire_deleted_weixin_binding(text) FROM PUBLIC;
CREATE TABLE IF NOT EXISTS semantier_identity.weixin_runtime_accounts(account_id text PRIMARY KEY,owner_user_id text,owner_workspace_id text,external_user_id text,runtime_session_state text,runtime_session_updated_at timestamptz,saved_at timestamptz,payload_json text NOT NULL);
CREATE TABLE IF NOT EXISTS semantier_identity.weixin_sync_state(account_id text PRIMARY KEY,get_updates_buf text NOT NULL,updated_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS semantier_identity.weixin_context_tokens(account_id text NOT NULL,user_id text NOT NULL,context_token text NOT NULL,updated_at timestamptz NOT NULL,PRIMARY KEY(account_id,user_id));
CREATE TABLE IF NOT EXISTS semantier_identity.gateway_pairing_pending(scope text NOT NULL,platform text NOT NULL,code text NOT NULL,user_id text NOT NULL,user_name text,created_at timestamptz NOT NULL,PRIMARY KEY(scope,platform,code));
CREATE TABLE IF NOT EXISTS semantier_identity.gateway_pairing_approved(scope text NOT NULL,platform text NOT NULL,user_id text NOT NULL,user_name text,approved_at timestamptz NOT NULL,PRIMARY KEY(scope,platform,user_id));
CREATE TABLE IF NOT EXISTS semantier_identity.gateway_pairing_limits(scope text NOT NULL,key text NOT NULL,value double precision NOT NULL,deadline_at timestamptz,PRIMARY KEY(scope,key));
ALTER TABLE semantier_identity.gateway_pairing_limits ADD COLUMN IF NOT EXISTS deadline_at timestamptz;
CREATE TABLE IF NOT EXISTS semantier_identity.weixin_login_states(state text PRIMARY KEY,status text,created_at timestamptz,updated_at timestamptz,payload_json text NOT NULL);
CREATE TABLE IF NOT EXISTS semantier_identity.feishu_link_states(state text PRIMARY KEY,status text,created_at timestamptz,updated_at timestamptz,payload_json text NOT NULL);
CREATE TABLE IF NOT EXISTS semantier_identity.feishu_bot_configs(owner_user_id text PRIMARY KEY,owner_workspace_id text,app_id text,domain text,saved_at timestamptz,updated_at timestamptz,payload_json text NOT NULL);
CREATE TABLE IF NOT EXISTS semantier_identity.user_settings(user_id text PRIMARY KEY,settings_json text NOT NULL,updated_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS semantier_identity.workspace_configs(workspace_id text PRIMARY KEY,config_json text NOT NULL,updated_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS semantier_identity.imports(source_path text PRIMARY KEY,source_fingerprint text NOT NULL,imported_at timestamptz NOT NULL DEFAULT now(),table_counts jsonb NOT NULL,source_store_id text);
ALTER TABLE semantier_identity.imports ADD COLUMN IF NOT EXISTS source_store_id text;
ALTER TABLE semantier_identity.imports ADD COLUMN IF NOT EXISTS receipt_json jsonb;
CREATE TABLE IF NOT EXISTS semantier_identity.gateway_projection_intents(user_id text PRIMARY KEY REFERENCES semantier_identity.users,organization_id text NOT NULL REFERENCES semantier_identity.organizations,account_id text NOT NULL,proxy_user_id text UNIQUE NOT NULL,proxy_team_id text NOT NULL,proxy_key_alias text UNIQUE NOT NULL,proxy_key_hash text UNIQUE,status text NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','complete')),attempts integer NOT NULL DEFAULT 0,last_error text,updated_at timestamptz NOT NULL DEFAULT now());
'''

# Exact table metadata is shared by the narrowly scoped importer and row owner.
_TABLES = {
    'revoked_sessions': ('token_hash', 'revoked_at'),
    'users': ('user_id', 'payload_json', 'updated_at'),
    'organizations': ('organization_id', 'payload_json', 'updated_at'),
    'organization_events': ('event_id', 'organization_id', 'created_at', 'payload_json'),
    'gateway_correlations': ('correlation_key', 'platform', 'owner_user_id', 'status', 'updated_at', 'payload_json'),
    'weixin_runtime_accounts': ('account_id', 'owner_user_id', 'owner_workspace_id', 'external_user_id', 'runtime_session_state', 'runtime_session_updated_at', 'saved_at', 'payload_json'),
    'weixin_sync_state': ('account_id', 'get_updates_buf', 'updated_at'),
    'weixin_context_tokens': ('account_id', 'user_id', 'context_token', 'updated_at'),
    'gateway_pairing_pending': ('scope', 'platform', 'code', 'user_id', 'user_name', 'created_at'),
    'gateway_pairing_approved': ('scope', 'platform', 'user_id', 'user_name', 'approved_at'),
    'gateway_pairing_limits': ('scope', 'key', 'value'),
    'weixin_login_states': ('state', 'status', 'created_at', 'updated_at', 'payload_json'),
    'feishu_link_states': ('state', 'status', 'created_at', 'updated_at', 'payload_json'),
    'feishu_bot_configs': ('owner_user_id', 'owner_workspace_id', 'app_id', 'domain', 'saved_at', 'updated_at', 'payload_json'),
    'user_settings': ('user_id', 'settings_json', 'updated_at'),
    'workspace_configs': ('workspace_id', 'config_json', 'updated_at'),
}
_KEYS = {'weixin_context_tokens': ('account_id', 'user_id'), 'gateway_pairing_pending': ('scope','platform','code'), 'gateway_pairing_approved': ('scope','platform','user_id'), 'gateway_pairing_limits': ('scope','key')}


def migrate():
    with connection() as c:
        c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', ('semantier-identity-migrate',))
        c.execute(_DDL)
        c.execute('INSERT INTO semantier_identity.schema_version VALUES(%s,now()) ON CONFLICT DO NOTHING', (VERSION,))
    return {'schema': SCHEMA, 'version': VERSION}


def install_scoped_identity_user_guard(c):
    """Install the split owner lock pairing for scoped SessionDB membership reads."""
    c.execute("""
    CREATE OR REPLACE FUNCTION semantier_identity.guard_scoped_identity_user()
    RETURNS trigger LANGUAGE plpgsql SET search_path TO pg_catalog AS $$
    BEGIN
        PERFORM pg_advisory_xact_lock(hashtextextended('semantier-scoped-identity-user:' || OLD.user_id, 0));
        IF TG_OP = 'DELETE' THEN
            RETURN OLD;
        END IF;
        RETURN NEW;
    END;
    $$;
    DROP TRIGGER IF EXISTS guard_scoped_identity_user ON semantier_identity.users;
    CREATE TRIGGER guard_scoped_identity_user BEFORE UPDATE OR DELETE ON semantier_identity.users
    FOR EACH ROW EXECUTE FUNCTION semantier_identity.guard_scoped_identity_user();
    """)


_SCOPED_IDENTITY_GUARD_SQL = """
    SELECT 1 FROM pg_catalog.pg_trigger
    WHERE tgrelid = 'semantier_identity.users'::regclass
      AND tgname = 'guard_scoped_identity_user'
      AND tgfoid = pg_catalog.to_regprocedure('semantier_identity.guard_scoped_identity_user()')
      AND tgenabled IN ('O', 'A') AND tgtype = 27
"""
_SCOPED_IDENTITY_LOCK_SQL = "SELECT pg_catalog.pg_advisory_xact_lock_shared(pg_catalog.hashtextextended(%s,0))"


def require_scoped_identity_user_guard(c):
    """Require the installed mutation guard in the current Identity transaction."""
    guard = c.execute(_SCOPED_IDENTITY_GUARD_SQL).fetchone()
    if guard is None or c.info.transaction_status != psycopg.pq.TransactionStatus.INTRANS:
        raise PermissionError('protected scoped Identity user guard unavailable')


def lock_scoped_identity_user(c, user_id):
    """Take a shared membership lock with no grants to lock or mutate user rows."""
    require_scoped_identity_user_guard(c)
    c.execute(_SCOPED_IDENTITY_LOCK_SQL, ('semantier-scoped-identity-user:' + user_id,))


async def lock_scoped_identity_users_async(c, user_ids):
    """Use the same Identity membership guard on an existing async transaction."""
    guard = await (await c.execute(_SCOPED_IDENTITY_GUARD_SQL)).fetchone()
    if guard is None or c.info.transaction_status != psycopg.pq.TransactionStatus.INTRANS:
        raise PermissionError('protected scoped Identity user guard unavailable')
    for user_id in sorted(set(user_ids)):
        await c.execute(_SCOPED_IDENTITY_LOCK_SQL, ('semantier-scoped-identity-user:' + user_id,))


def install_split_password_verifiers(c):
    """Separate password custody before admitting any users to a fresh split database."""
    c.execute("LOCK TABLE semantier_identity.users IN ACCESS EXCLUSIVE MODE")
    if c.execute("SELECT 1 FROM semantier_identity.users LIMIT 1").fetchone() is not None:
        raise ValueError("Split password verifier installation requires a fresh Identity database")
    _install_split_password_storage(c)


def require_split_password_storage(c):
    """Check the installed verifier custody objects without reading user records."""
    row = c.execute("""
        SELECT EXISTS (
            SELECT 1 FROM pg_catalog.pg_trigger AS t
            JOIN pg_catalog.pg_attribute AS payload
              ON payload.attrelid = t.tgrelid
              AND payload.attname = 'payload_json' AND NOT payload.attisdropped
            WHERE t.tgrelid = pg_catalog.to_regclass('semantier_identity.users')
              AND t.tgname = 'extract_password_verifier' AND NOT t.tgisinternal
              AND t.tgtype = 23 AND t.tgenabled IN ('O', 'A')
              AND t.tgattr::text = payload.attnum::text
              AND t.tgfoid = pg_catalog.to_regprocedure('semantier_identity.extract_password_verifier()')
        ) AND EXISTS (
            SELECT 1 FROM pg_catalog.pg_constraint AS v
            WHERE v.conrelid = pg_catalog.to_regclass('semantier_identity.users')
              AND v.conname = 'split_user_payload_has_no_password'
              AND v.contype = 'c' AND v.convalidated
        ) AND EXISTS (
            SELECT 1 FROM pg_catalog.pg_attribute AS v
            WHERE v.attrelid = pg_catalog.to_regclass('semantier_identity.users')
              AND v.attname = 'password_verifier' AND NOT v.attisdropped
              AND v.atttypid = 'pg_catalog.text'::pg_catalog.regtype
        ) AS ready
    """).fetchone()
    if not row or row["ready"] is not True:
        raise RuntimeError("split Identity password storage is incomplete; canonical Identity schema required")


def _install_split_password_storage(c, *, retained=False):
    store_verifier = sql.SQL("NEW.password_verifier := user_payload->>'password_hash';")
    if retained:
        store_verifier = sql.SQL("""
            IF NEW.retained_identity THEN
                NEW.quarantined_password_verifier := user_payload->>'password_hash';
            ELSE
                {}
            END IF;
        """).format(store_verifier)
    c.execute(sql.SQL("""
        ALTER TABLE semantier_identity.users ADD COLUMN password_verifier text,
            ADD CONSTRAINT split_user_payload_has_no_password
                CHECK (NOT (payload_json::jsonb ? 'password_hash'));
        CREATE FUNCTION semantier_identity.extract_password_verifier()
        RETURNS trigger LANGUAGE plpgsql SET search_path TO pg_catalog AS $$
        DECLARE user_payload jsonb := NEW.payload_json::jsonb;
        BEGIN
            IF user_payload ? 'password_hash' THEN
                {}
                NEW.payload_json := (user_payload - 'password_hash')::text;
            END IF;
            RETURN NEW;
        END;
        $$;
        CREATE TRIGGER extract_password_verifier
            BEFORE INSERT OR UPDATE OF payload_json ON semantier_identity.users
            FOR EACH ROW EXECUTE FUNCTION semantier_identity.extract_password_verifier();
    """).format(store_verifier))


def quarantine_retained_password_verifiers(c, *, app_role: str, inference_role: str, identity_role: str) -> None:
    """Move legacy material into protected custody without making it usable for login."""
    if c.autocommit or len({app_role, inference_role, identity_role}) != 3:
        raise ValueError("Retained password custody requires a transaction and distinct principals")

    with c.transaction():
        c.execute("LOCK TABLE semantier_identity.users IN ACCESS EXCLUSIVE MODE")
        c.execute("""
            ALTER TABLE semantier_identity.users
                ADD COLUMN quarantined_password_verifier text,
                ADD COLUMN retained_identity boolean NOT NULL DEFAULT true;
            ALTER TABLE semantier_identity.users ALTER COLUMN retained_identity SET DEFAULT false;
        """)
        c.execute("""
            UPDATE semantier_identity.users
            SET quarantined_password_verifier = payload_json::jsonb->>'password_hash',
                payload_json = (payload_json::jsonb - 'password_hash')::text
            WHERE payload_json::jsonb ? 'password_hash'
        """)
        _install_split_password_storage(c, retained=True)
        c.execute("""
            ALTER TABLE semantier_identity.users ADD CONSTRAINT retained_user_has_no_split_verifier
            CHECK (NOT retained_identity OR password_verifier IS NULL)
        """)
        for role in (app_role, inference_role):
            result = c.execute("""
                SELECT EXISTS (
                    SELECT 1 FROM pg_roles AS reachable
                    WHERE pg_has_role(%(role)s, reachable.oid, 'MEMBER')
                      AND (reachable.oid = %(identity)s::regrole
                        OR reachable.rolsuper OR reachable.rolcreaterole
                        OR reachable.rolname IN ('pg_read_all_data', 'pg_write_all_data')
                        OR has_any_column_privilege(reachable.oid, 'semantier_identity.users', 'INSERT,UPDATE')
                        OR has_table_privilege(reachable.oid, 'semantier_identity.users', 'DELETE,TRUNCATE,TRIGGER')
                        OR has_column_privilege(reachable.oid, 'semantier_identity.users', 'password_verifier', 'SELECT,REFERENCES')
                        OR has_column_privilege(reachable.oid, 'semantier_identity.users', 'quarantined_password_verifier', 'SELECT,REFERENCES'))
                ) AS unsafe
            """, {"role": role, "identity": identity_role}).fetchone()
            unsafe = result["unsafe"] if isinstance(result, dict) else result[0]
            if unsafe:
                raise PermissionError("Untrusted principal retains Identity user authority")


def load_password_users():
    """Read password proof under the issuer principal, retaining combined compatibility."""
    with connection() as c:
        split = c.execute("""
            SELECT EXISTS (SELECT FROM pg_catalog.pg_attribute
            WHERE attrelid = 'semantier_identity.users'::regclass
              AND attname = 'password_verifier' AND NOT attisdropped) AS enabled
        """).fetchone()['enabled']
        if not split:
            return [
                json.loads(row['payload_json'])
                for row in c.execute(
                    "SELECT payload_json FROM semantier_identity.users ORDER BY user_id",
                ).fetchall()
            ]
        rows = c.execute("""
            SELECT payload_json, password_verifier
            FROM semantier_identity.users WHERE password_verifier IS NOT NULL ORDER BY user_id
        """).fetchall()
        return [
            {**json.loads(row['payload_json']), 'password_hash': row['password_verifier']}
            for row in rows
        ]



_CHANNEL_CUSTODY_TABLES = frozenset({
    "feishu_bot_configs", "feishu_link_states", "gateway_pairing_pending",
    "weixin_context_tokens", "weixin_runtime_accounts", "weixin_sync_state",
})


def grant_identity_verification_reads(c, role_name, *, channel_reads=False):
    """Grant existing context and revocation readers access without Identity writes."""
    role = sql.Identifier(role_name)
    c.execute(sql.SQL("GRANT USAGE ON SCHEMA semantier_identity TO {}").format(role))
    excluded = {"users", "weixin_login_states"}
    if not channel_reads:
        excluded.update(_CHANNEL_CUSTODY_TABLES)
    identity_reads = sql.SQL(", ").join(
        sql.Identifier(SCHEMA, name) for name in (
            *(name for name in _TABLES if name not in excluded),
            "schema_version", "workspace_runtime_bindings", "gateway_projection_intents",
        )
    )
    c.execute(sql.SQL("GRANT SELECT ON {} TO {}").format(identity_reads, role))
    c.execute(sql.SQL(
        "GRANT SELECT (user_id, payload_json, updated_at) ON semantier_identity.users TO {}"
    ).format(role))



def grant_wingman_profile_verification_reads(conn, role_name):
    """Let the scoped Application resolve a profile without allocator authority."""
    conn.execute(sql.SQL(
        "GRANT SELECT (user_id, workspace_id, organization_id, materialized, "
        "bot_id, tenant_id, source_store_id, schema_name, hermes_home) "
        "ON semantier_identity.winman_profile_bindings TO {}"
    ).format(sql.Identifier(role_name)))


def grant_installed_device_diagnostic_reads(conn, role_name):
    """Let Client Operations validate one installed Gateway credential read-only."""
    role = sql.Identifier(role_name)
    conn.execute(sql.SQL("GRANT USAGE ON SCHEMA semantier_gateway TO {}").format(role))
    columns = {
        "tokens": (
            "token_id", "user_id", "organization_id", "workspace_id", "permissions",
            "account_id", "currency", "model_scope", "token_hash", "revoked_at", "expires_at",
        ),
        "device_connections": ("token_id", "status", "context"),
        "account_access": (
            "organization_id", "account_id", "currency", "user_id", "status",
        ),
        "grants": ("organization_id", "user_id", "permissions"),
    }
    for table, names in columns.items():
        conn.execute(sql.SQL("GRANT SELECT ({}) ON {} TO {}").format(
            sql.SQL(", ").join(map(sql.Identifier, names)),
            sql.Identifier("semantier_gateway", table),
            role,
        ))


def grant_protected_password_identity(c, role_name, *, billing_schema="semantier_billing"):
    """Grant the embedded-SDK password issuer its atomic provisioning path.

    Run as the migration operator against a dedicated login. This grant does
    not replace role provisioning or remove privileges already assigned.
    """
    role = sql.Identifier(role_name)
    c.execute(sql.SQL("GRANT USAGE ON SCHEMA semantier_gateway, semantier_billing TO {}").format(role))
    grant_identity_verification_reads(c, role_name)
    grants = (
        "GRANT SELECT ON semantier_identity.users TO {}",
        "GRANT SELECT, INSERT, UPDATE, DELETE ON semantier_identity.weixin_login_states TO {}",
        "GRANT INSERT ON semantier_identity.gateway_correlations TO {}",
        "GRANT SELECT ON semantier_identity.weixin_owner_deletions TO {}",
        "GRANT EXECUTE ON FUNCTION semantier_identity.retire_deleted_weixin_binding(text) TO {}",
        "GRANT INSERT, UPDATE ON semantier_identity.users, semantier_identity.organizations, semantier_identity.user_settings, semantier_identity.workspace_configs TO {}",
        "GRANT INSERT ON semantier_identity.revoked_sessions, semantier_identity.gateway_projection_intents, semantier_identity.organization_events TO {}",
        "GRANT UPDATE (updated_at) ON semantier_identity.gateway_projection_intents TO {}",
        "GRANT EXECUTE ON FUNCTION semantier_identity.provision_workspace_storage(text,text) TO {}",
        "GRANT SELECT, INSERT ON semantier_gateway.grants, semantier_gateway.account_scopes, semantier_gateway.account_access TO {}",
        "GRANT SELECT ON semantier_gateway.account_projections, semantier_gateway.deployments, semantier_gateway.physical_models, semantier_gateway.physical_model_versions TO {}",
        "GRANT SELECT ON semantier_billing.accounts, semantier_billing.financial_policy_events, semantier_billing.credit_grants TO {}",
        "GRANT INSERT (organization_id, account_id, currency, funding, budget_limit), UPDATE (display_name, budget_limit) ON semantier_billing.accounts TO {}",
        "GRANT INSERT ON semantier_billing.financial_policy_events, semantier_billing.commerce_account_bindings TO {}",
        "GRANT SELECT (user_id, intent_ref, status, expires_at) ON semantier_gateway.device_connections TO {}",
    )
    for statement in grants:
        c.execute(sql.SQL(statement).format(role))
    schema = sql.Identifier(billing_schema)
    c.execute(sql.SQL("""
        CREATE OR REPLACE VIEW {}.identity_customer_prices WITH (security_barrier=true) AS
        SELECT version_id, kind, payload FROM {}.prices WHERE kind='customer'
    """).format(schema, schema))
    c.execute(sql.SQL("""
        CREATE OR REPLACE VIEW {}.identity_published_offers WITH (security_barrier=true) AS
        SELECT revision, published, jsonb_build_object(
            'offers', COALESCE((SELECT jsonb_agg(jsonb_build_object(
                'id', offer->'id', 'state', offer->'state', 'provider_id', offer->'provider_id',
                'name', offer->'name', 'source_model_id', offer->'source_model_id',
                'modality', offer->'modality', 'publication_revision', offer->'publication_revision',
                'customer_price_version', offer->'customer_price_version'))
                FROM jsonb_array_elements(payload->'offers') AS offer), '[]'::jsonb),
            'providers', COALESCE((SELECT jsonb_object_agg(id, jsonb_build_object(
                'id', provider->'id', 'name', provider->'name', 'aliases', provider->'aliases'))
                FROM jsonb_each(payload->'providers') AS providers(id, provider)), '{{}}'::jsonb)
        ) AS payload
        FROM {}.platform_offer_configurations WHERE published
    """).format(schema, schema))
    c.execute(sql.SQL(
        "GRANT USAGE ON SCHEMA {} TO {}"
    ).format(schema, role))
    c.execute(sql.SQL(
        "GRANT SELECT ON {}.identity_customer_prices, {}.identity_published_offers, "
        "{}.platform_model_price_publications TO {}"
    ).format(schema, schema, schema, role))



def ensure_auth_db(*, json_loader=None):
    # Legacy JSON is deliberately ignored in hosted mode: import is an explicit
    # operator action, and an outage/missing schema never creates local authority.
    if _read_connection.get() is None:
        with connection() as c:
            _require_auth_schema(c)


def _require_auth_schema(c):
    row = c.execute('SELECT max(version) AS version FROM semantier_identity.schema_version').fetchone()
    if row['version'] != VERSION:
        raise RuntimeError('unsupported PostgreSQL identity schema; explicit migration required')
    if c.execute("SELECT to_regprocedure('semantier_identity.provision_workspace_storage(text,text)') IS NOT NULL AS ready").fetchone()['ready'] is not True:
        raise RuntimeError('workspace storage provisioning migration required')
    c.execute('SELECT 1 FROM semantier_identity.workspace_runtime_bindings LIMIT 0')
    c.execute('SELECT 1 FROM semantier_identity.revoked_sessions LIMIT 0')
    for name in _TABLES:
        if name in _CHANNEL_CUSTODY_TABLES or name == 'weixin_login_states':
            exists = c.execute(
                "SELECT to_regclass(%s) IS NOT NULL AS ready", (f"{SCHEMA}.{name}",),
            ).fetchone()['ready']
            if not exists:
                raise RuntimeError(f"Identity channel table migration required: {name}")
        else:
            c.execute(sql.SQL('SELECT 1 FROM {}.{} LIMIT 0').format(
                sql.Identifier(SCHEMA), sql.Identifier(name),
            ))


def _stamp(value):
    if value is None or value == '':
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc)
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    # Explicit import normalization for legacy naive UTC values.
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _payload_row(table, key, value):
    row = {k: value.get(k) for k in _TABLES[table]}
    row[_TABLES[table][0]] = key
    row['payload_json'] = _json(value)
    for name in _TABLES[table]:
        if name.endswith('_at') or name == 'runtime_session_updated_at':
            row[name] = _stamp(row[name])
    return row


def _insert(c, table, row, *, upsert=False):
    columns = _TABLES[table]
    query = sql.SQL('INSERT INTO {}.{} ({}) VALUES ({})').format(sql.Identifier(SCHEMA), sql.Identifier(table), sql.SQL(',').join(map(sql.Identifier,columns)), sql.SQL(',').join(sql.Placeholder() for _ in columns))
    if upsert:
        keys = _KEYS.get(table, columns[:1])
        query += sql.SQL(' ON CONFLICT ({}) DO UPDATE SET {}').format(sql.SQL(',').join(map(sql.Identifier,keys)), sql.SQL(',').join(sql.SQL('{}=excluded.{}').format(sql.Identifier(k),sql.Identifier(k)) for k in columns if k not in keys))
    c.execute(query, tuple(row.get(k) for k in columns))


def _load_map(table):
    key = _TABLES[table][0]
    with connection() as c:
        rows = c.execute(sql.SQL('SELECT {},payload_json FROM {}.{} ORDER BY {}').format(sql.Identifier(key),sql.Identifier(SCHEMA),sql.Identifier(table),sql.Identifier(key))).fetchall()
    return SnapshotDict({r[key]: json.loads(r['payload_json']) for r in rows})


def _project_identity_context(user):
    return (
        user.get('organization_id'),
        user.get('default_organization_id') or user.get('organization_id'),
        user.get('workspace_id'),
        user.get('workspace_slug'),
        user.get('membership_status'),
        user.get('member_role'),
    )


_ORGANIZATION_SELECTION_FIELDS = frozenset({
    'default_organization_id', 'organization_id', 'organization_name', 'membership_status',
    'member_role', 'sharing_enabled', 'dataset_type', 'industry_code', 'dataset_key',
    'active_dataset_version_id', 'can_invite_members', 'can_change_settings', 'updated_at',
})


def _require_membership_fence(connection, key, before, after, *, blind):
    """Refuse uncovered changes; return true only for a selection-only write."""
    from storage.project_continuity_fence import project_fence_enabled
    if not project_fence_enabled():
        return
    row = connection.execute('SELECT payload_json FROM semantier_identity.users WHERE user_id=%s', (key,)).fetchone()
    actual = json.loads(row['payload_json']) if row else None
    switch = _organization_switch.get()
    if switch is not None:
        user_id, source, target = switch
        if (blind or key != user_id or not actual or after is None
            or (actual.get('default_organization_id') or actual.get('organization_id')) != source
            or after.get('default_organization_id') != target or after.get('organization_id') != target
            or {k: v for k, v in actual.items() if k not in _ORGANIZATION_SELECTION_FIELDS}
               != {k: v for k, v in after.items() if k not in _ORGANIZATION_SELECTION_FIELDS}):
            raise IdentityConflict('fenced organization selection cannot change identity or memberships')
        return True
    if actual is None:
        return  # New user registration does not revoke an existing membership.
    if blind and _project_fence_scope.get() is None:
        raise IdentityConflict('unscoped blind user replacement is not fenced')
    if after is None:
        raise IdentityConflict('user deletion is not qualified under the project fence')
    context_changed = _project_identity_context(actual) != _project_identity_context(after)
    if not context_changed and actual.get('organization_memberships') == after.get('organization_memberships'):
        return
    scope = _project_fence_scope.get()
    if scope is None:
        raise IdentityConflict('membership change requires a scoped project fence')
    def membership_map(user):
        return {str(m.get('organization_id')): (m.get('membership_status'), m.get('member_role'))
                for m in (user.get('organization_memberships') or ()) if isinstance(m, dict) and m.get('organization_id')}
    old, new = membership_map(actual), membership_map(after)
    changed = {org for org in old.keys() | new.keys() if old.get(org) != new.get(org)}
    if context_changed:
        changed.update(str(value) for user in (actual, after)
                       for value in _project_identity_context(user)[:2] if value)
    if not changed or changed != {scope}:
        raise IdentityConflict('membership change does not match fenced organization')


def _save_map(table, values):
    original = getattr(values, 'original', {})
    baseline = getattr(values, 'baseline', original)
    key_column = _TABLES[table][0]
    with connection() as c:
        for key in sorted(set(original) | set(values)):
            before, after = original.get(key), values.get(key)
            if baseline.get(key) == after:
                continue
            selection_only = table == 'users' and _require_membership_fence(
                c, key, before, after, blind=not isinstance(values, SnapshotDict))
            if before is None:
                _insert(c,table,_payload_row(table,key,after),upsert=not isinstance(values,SnapshotDict))
                continue
            predicate = sql.SQL('{}=%s AND payload_json::jsonb=%s::jsonb').format(sql.Identifier(key_column))
            if after is None:
                result = c.execute(sql.SQL('DELETE FROM {}.{} WHERE ').format(sql.Identifier(SCHEMA),sql.Identifier(table)) + predicate, (key,_json(before)))
            else:
                row = _payload_row(table,key,after)
                cols = [k for k in _TABLES[table] if k != key_column]
                query = sql.SQL('UPDATE {}.{} SET {} WHERE ').format(sql.Identifier(SCHEMA),sql.Identifier(table),sql.SQL(',').join(sql.SQL('{}=%s').format(sql.Identifier(k)) for k in cols)) + predicate
                result = c.execute(query,tuple(row[k] for k in cols)+(key,_json(before)))
            if result.rowcount != 1:
                raise IdentityConflict('identity row changed; reload before retrying')
            membership_fields=('organization_memberships','organization_id','membership_status','member_role')
            if (table == 'users' and after is not None and not selection_only
                and any(before.get(field) != after.get(field) for field in membership_fields)):
                from agents.model_gateway.account_sync_policy import enqueue_membership_change
                enqueue_membership_change(c,key)


def load_users(): return _load_map('users')
def save_users(users):
    from storage.project_continuity_fence import project_fence_enabled
    if project_fence_enabled() and _current.get() is None and isinstance(users, SnapshotDict):
        current = load_users()
        scopes = set()
        for key, after in users.items():
            if users.baseline.get(key) == after:
                continue
            actual = current.get(key)
            if not isinstance(actual, dict) or not isinstance(after, dict):
                continue
            old_members = {str(m.get('organization_id')): (m.get('membership_status'), m.get('member_role'))
                           for m in (actual.get('organization_memberships') or ()) if isinstance(m, dict) and m.get('organization_id')}
            new_members = {str(m.get('organization_id')): (m.get('membership_status'), m.get('member_role'))
                           for m in (after.get('organization_memberships') or ()) if isinstance(m, dict) and m.get('organization_id')}
            scopes.update(org for org in old_members.keys() | new_members.keys() if old_members.get(org) != new_members.get(org))
            if _project_identity_context(actual) != _project_identity_context(after):
                scopes.update(str(value) for user in (actual, after)
                              for value in _project_identity_context(user)[:2] if value)
        if len(scopes) > 1:
            raise IdentityConflict('membership changes have ambiguous project fence scope')
        if scopes:
            with write_transaction(project_fence_scope=next(iter(scopes))):
                return _save_map('users', users)
    return _save_map('users', users)
def load_organizations(): return _load_map('organizations')
def save_organizations(organizations): return _save_map('organizations',organizations)
def load_weixin_login_states(): return _load_map('weixin_login_states')
def save_weixin_login_states(states): return _save_map('weixin_login_states',states)
def load_feishu_link_states(): return _load_map('feishu_link_states')
def save_feishu_link_states(states): return _save_map('feishu_link_states',states)


def _load_list(table):
    values = _load_map(table)
    return SnapshotList(list(values.values()), keys=list(values), original=values.original)


def _save_list(table, values):
    identities = getattr(values,'identities',{})
    mapped = {}
    for value in values:
        key = value.get('event_id') if table == 'organization_events' else identities.get(id(value))
        key = key or uuid4().hex
        mapped[key] = value
    if isinstance(values,SnapshotList):
        mapped = SnapshotDict(mapped,original=values.original,baseline=values.original)
    _save_map(table,mapped)


def load_organization_events():
    values = _load_list('organization_events')
    values.sort(key=lambda e: (e.get('created_at') or '',e.get('event_id') or ''))
    return values


def save_organization_events(events):
    # Events are append-only even when an old caller submits a retained list.
    with connection() as c:
        for event in events:
            key=event['event_id']
            existing=c.execute('SELECT payload_json FROM semantier_identity.organization_events WHERE event_id=%s',(key,)).fetchone()
            if existing:
                if json.loads(existing['payload_json']) != event:
                    raise IdentityConflict('organization event history is immutable')
            else:
                _insert(c,'organization_events',_payload_row('organization_events',key,event))


def load_gateway_correlations(): return _load_list('gateway_correlations')
def save_gateway_correlations(correlations): return _save_list('gateway_correlations',correlations)


def observe_protected_weixin_session(token_hash, user_id, workspace_id, organization_id):
    """Record the first authenticated context read of a newly issued Weixin session."""
    now = datetime.now(timezone.utc)
    with connection() as c:
        c.execute("""
            UPDATE semantier_identity.weixin_login_states
            SET updated_at=%s, payload_json=(payload_json::jsonb || %s::jsonb)::text
            WHERE status='confirmed' AND payload_json::jsonb->>'session_token_hash'=%s
              AND payload_json::jsonb->>'signed_user_id'=%s
              AND payload_json::jsonb->>'signed_workspace_id'=%s
              AND coalesce(payload_json::jsonb->>'signed_organization_id',%s)=%s
              AND payload_json::jsonb->>'session_observed_at' IS NULL
              AND created_at >= %s - interval '10 minutes'
        """, (now, _json({'session_observed_at': now.isoformat(), 'signed_organization_id': organization_id}),
              token_hash, user_id, workspace_id, organization_id, organization_id, now))


def insert_gateway_correlation(correlation):
    with connection() as c:
        key = uuid4().hex
        _insert(c, 'gateway_correlations', _payload_row('gateway_correlations', key, correlation))


def deleted_weixin_owner(binding_key, binding):
    """Verify deletion evidence for this exact retained binding."""
    with connection() as c:
        return c.execute("""
            SELECT 1 FROM semantier_identity.weixin_owner_deletions AS d
             WHERE d.correlation_key=%s AND d.owner_user_id=%s AND d.owner_workspace_id=%s
               AND d.external_user_id=%s AND NOT EXISTS (
                    SELECT 1 FROM semantier_identity.users AS u WHERE u.user_id=d.owner_user_id)
        """, (binding_key, binding.get('owner_user_id'), binding.get('owner_workspace_id'),
              binding.get('linked_external_user_id'))).fetchone() is not None


def retire_deleted_weixin_binding(binding_key):
    with connection() as c:
        retired = c.execute("SELECT semantier_identity.retire_deleted_weixin_binding(%s) AS retired",
                            (binding_key,)).fetchone()
        if not retired['retired']:
            raise IdentityConflict('Deleted Weixin binding changed')


def insert_password_user(user):
    try:
        with connection() as c:
            _insert(c,'users',_payload_row('users',user['user_id'],user))
    except psycopg.errors.UniqueViolation as exc:
        raise ValueError('login name already in use') from exc


def _one_payload(table, key):
    values = _load_map(table)
    return values.get(key)


def load_weixin_runtime_accounts(): return list(_load_map('weixin_runtime_accounts').values())
def get_weixin_runtime_account(account_id): return _one_payload('weixin_runtime_accounts',account_id.strip())


def save_weixin_runtime_account(account):
    from agents.auth_db import _weixin_runtime_account_row
    row=_weixin_runtime_account_row(account)
    if row is None: raise ValueError('weixin runtime account requires account_id')
    with connection() as c:
        _insert(c,'weixin_runtime_accounts',_payload_row('weixin_runtime_accounts',row[0],json.loads(row[-1])),upsert=True)


def delete_weixin_runtime_accounts_for_user(user_id):
    with connection() as c: c.execute('DELETE FROM semantier_identity.weixin_runtime_accounts WHERE owner_user_id=%s',(user_id,))


def update_weixin_runtime_account_state(account_id, *, runtime_session_state, runtime_session_updated_at, runtime_session_error=None):
    with write_transaction():
        account=get_weixin_runtime_account(account_id)
        if account is None: return None
        account.update(runtime_session_state=runtime_session_state,runtime_session_updated_at=runtime_session_updated_at)
        if runtime_session_error: account['runtime_session_error']=runtime_session_error
        else: account.pop('runtime_session_error',None)
        save_weixin_runtime_account(account)
        return account


def save_feishu_bot_config(config):
    from agents.auth_db import _feishu_bot_config_row
    row=_feishu_bot_config_row(config)
    if row is None: raise ValueError('feishu bot config requires owner_user_id')
    with connection() as c:
        _insert(c,'feishu_bot_configs',_payload_row('feishu_bot_configs',row[0],json.loads(row[-1])),upsert=True)


def get_feishu_bot_config_for_user(owner_user_id): return _one_payload('feishu_bot_configs',owner_user_id.strip())
def list_feishu_bot_configs(): return list(_load_map('feishu_bot_configs').values())


def get_feishu_bot_config_for_workspace(owner_workspace_id):
    with connection() as c:
        row=c.execute('SELECT payload_json FROM semantier_identity.feishu_bot_configs WHERE owner_workspace_id=%s ORDER BY updated_at DESC,owner_user_id LIMIT 1',(owner_workspace_id.strip(),)).fetchone()
        return json.loads(row['payload_json']) if row else None


def delete_feishu_bot_config_for_user(owner_user_id):
    with connection() as c: c.execute('DELETE FROM semantier_identity.feishu_bot_configs WHERE owner_user_id=%s',(owner_user_id,))


def _config(table, key, column):
    with connection() as c:
        row=c.execute(sql.SQL('SELECT {} FROM {}.{} WHERE {}=%s').format(sql.Identifier(column),sql.Identifier(SCHEMA),sql.Identifier(table),sql.Identifier(_TABLES[table][0])),(key,)).fetchone()
        return json.loads(row[column]) if row else {}


def get_user_settings_for_user(user_id): return _config('user_settings',user_id.strip(),'settings_json')
def get_workspace_config(workspace_id): return _config('workspace_configs',workspace_id.strip(),'config_json')


def lock_workspace_config(c, workspace_id, *, shared):
    function = 'pg_advisory_xact_lock_shared' if shared else 'pg_advisory_xact_lock'
    c.execute(sql.SQL('SELECT pg_catalog.{}(pg_catalog.hashtextextended(%s,0))').format(
        sql.Identifier(function)), ('semantier-workspace-config:' + workspace_id,))


@contextmanager
def locked_workspace_config(workspace_id):
    """Hold the current configuration stable through a scoped completion."""
    workspace_id = workspace_id.strip()
    if not workspace_id:
        raise ValueError('workspace ID required')
    with connection() as c:
        if c.execute('SHOW transaction_isolation').fetchone()['transaction_isolation'] != 'read committed':
            raise PermissionError('read committed identity transaction required')
        lock_workspace_config(c, workspace_id, shared=True)
        row = c.execute('SELECT config_json FROM semantier_identity.workspace_configs WHERE workspace_id=%s FOR SHARE',
                        (workspace_id,)).fetchone()
        config = json.loads(row['config_json']) if row else {}
        if not isinstance(config, dict):
            raise PermissionError('workspace configuration unavailable')
        yield config


def upsert_user_settings_for_user(user_id,updates):
    if not user_id.strip(): raise ValueError('user_id required')
    with connection() as c:
        row=c.execute('''INSERT INTO semantier_identity.user_settings VALUES(%s,%s,now()) ON CONFLICT(user_id) DO UPDATE SET settings_json=(semantier_identity.user_settings.settings_json::jsonb || excluded.settings_json::jsonb)::text,updated_at=now() RETURNING settings_json''',(user_id.strip(),_json(updates))).fetchone()
        return json.loads(row['settings_json'])


def save_workspace_config(workspace_id,config):
    if not workspace_id.strip() or not isinstance(config,dict): raise ValueError('workspace config must be a JSON object with workspace_id')
    with connection() as c:
        lock_workspace_config(c, workspace_id, shared=False)
        _insert(c,'workspace_configs',{'workspace_id':workspace_id,'config_json':_json(config),'updated_at':datetime.now(timezone.utc)},upsert=True)
    return config


def claim_feishu_message_link(state,app_id,now):
    with connection() as c:
        row=c.execute('''UPDATE semantier_identity.feishu_link_states SET status='consuming',payload_json=jsonb_set(payload_json::jsonb,'{status}','"consuming"')::text WHERE state=%s AND status='pending' AND payload_json::jsonb->>'link_mode'='bot_message' AND payload_json::jsonb->>'bot_app_id'=%s AND created_at + ((payload_json::jsonb->>'expire_in')::double precision * interval '1 second') > %s RETURNING payload_json''',(state,app_id,_stamp(now))).fetchone()
        return json.loads(row['payload_json']) if row else None


def _owns_personal_account(membership, organization_id):
    return (membership.get("organization_id") == organization_id
            and membership.get("membership_status") == "active"
            and membership.get("member_role") == "owner")


def _validate_signup_mode(user, *, insert_user, development_owner):
    from agents.identity_values import DEVELOPMENT_OWNER_LOGIN

    if development_owner and (not insert_user or user.get("password_login_name") != DEVELOPMENT_OWNER_LOGIN):
        raise ValueError("DEVELOPMENT owner requires a new reserved personal signup")


def _personal_sync_owner():
    if (os.environ.get("SEMANTIER_RUNTIME_MODE") == "tasks"
            or os.environ.get("SEMANTIER_MODEL_GATEWAY_EXECUTION_BACKEND") == "embedded_sdk"):
        from agents.model_gateway.account_sync_store import seed_personal_access

        return seed_personal_access
    from agents.model_gateway.account_sync_store import seed_personal_sync

    return seed_personal_sync


def provision_personal_signup(user, *, insert_user=True, development_owner=False):
    """Create or repair only this canonical user's private personal account.

    Every local identity/access/desired/outbox mutation joins one real PG
    transaction. Existing business selections, revoked membership/access,
    financial history and passwords are never replaced by login repair.
    """
    from agents.gateway_identity import _resolve_current_membership
    _validate_signup_mode(user, insert_user=insert_user, development_owner=development_owner)
    seed_personal_sync = _personal_sync_owner()
    uid=user['user_id']; org='personal-'+uid
    billing=os.environ.get('SEMANTIER_MODEL_GATEWAY_BILLING_SCHEMA','semantier_billing')
    from storage.project_continuity_fence import project_fence_enabled
    scope = org if project_fence_enabled() else None
    with write_transaction(project_fence_scope=scope), connection() as c:
        if insert_user:
            insert_password_user(user)
        row=c.execute('SELECT payload_json FROM semantier_identity.users WHERE user_id=%s FOR UPDATE',(uid,)).fetchone()
        if row is None:raise ValueError('Canonical signup user required')
        canonical=json.loads(row['payload_json'])
        user.clear();user.update(canonical)
        membership=_resolve_current_membership(user)
        selected=membership.get('organization_id')
        if selected and not _owns_personal_account(membership, org):
            return user
        organization=c.execute('SELECT payload_json FROM semantier_identity.organizations WHERE organization_id=%s FOR UPDATE',(org,)).fetchone()
        if organization and json.loads(organization['payload_json']).get('created_by')!=uid:
            raise IdentityConflict('Personal organization ownership conflict')
        now=datetime.now(timezone.utc).isoformat()
        name=str(user.get('name') or user.get('workspace_slug') or uid)+"'s workspace"
        if development_owner and organization is not None:
            raise IdentityConflict('DEVELOPMENT bootstrap cannot reclassify an existing organization')
        if organization is None:
            payload={'organization_id':org,'kind':'personal','display_name':name,'created_by':uid,
                     'created_at':now,'updated_at':now,'allow_self_join':False,
                     'dataset_type':'DEVELOPMENT' if development_owner else 'REAL'}
            _insert(c,'organizations',_payload_row('organizations',org,payload))
        if not selected:
            personal={'organization_id':org,'organization_name':name,'membership_status':'active',
                      'member_role':'owner','sharing_enabled':False,'joined_at':now,'updated_at':now}
            user.update(organization_id=org,default_organization_id=org,organization_name=name,
                        membership_status='active',member_role='owner',organization_memberships=[personal],updated_at=now)
            c.execute('UPDATE semantier_identity.users SET payload_json=%s,updated_at=%s WHERE user_id=%s',(_json(user),_stamp(now),uid))
        retained=c.execute('SELECT organization_id,account_id FROM semantier_identity.gateway_projection_intents WHERE user_id=%s FOR UPDATE',(uid,)).fetchone()
        if retained and retained['organization_id']!=org:
            raise IdentityConflict('Personal account binding conflict')
        aid=retained['account_id'] if retained else 'account-'+uid
        account=c.execute(sql.SQL("SELECT funding FROM {}.accounts WHERE organization_id=%s AND account_id=%s AND currency='CNY' FOR UPDATE").format(sql.Identifier(billing)),(org,aid)).fetchone()
        if account and account['funding']!='SEMANTIER_CREDITS':
            raise IdentityConflict('Personal account funding conflict')
        if account is None:
            other=c.execute(sql.SQL('SELECT 1 FROM {}.accounts WHERE organization_id=%s LIMIT 1').format(sql.Identifier(billing)),(org,)).fetchone()
            if other:
                # Existing financial identities without a trusted default are
                # operator/selector work, never a reason to invent an account.
                return user
            c.execute(sql.SQL("INSERT INTO {}.accounts(organization_id,account_id,currency,funding,budget_limit) VALUES(%s,%s,'CNY','SEMANTIER_CREDITS',0)").format(sql.Identifier(billing)),(org,aid))
            event={'currency':'CNY','funding':'SEMANTIER_CREDITS','budget_limit':'0','wallet':'0'}
            c.execute(sql.SQL("INSERT INTO {}.financial_policy_events(event_id,organization_id,actor_user_id,operation,target,payload) VALUES(%s,%s,%s,'account.create',%s,%s::jsonb)").format(sql.Identifier(billing)),(uuid4().hex,org,'server-provisioning',aid,_json(event)))
        # Persist presentation identity only for the canonical personal account.
        # Retained financial values and existing explicitly assigned names survive.
        account_name=(str(canonical.get('name') or canonical.get('workspace_slug') or uid)+"'s billing account")[:200]
        c.execute(sql.SQL("UPDATE {}.accounts SET display_name=%s WHERE organization_id=%s AND account_id=%s AND currency='CNY' AND display_name IS NULL").format(sql.Identifier(billing)),(account_name,org,aid))
        default_budget_changed=False
        if account is not None:
            # Repair funded, untouched signup defaults during authenticated login;
            # a customer's budget.update is authoritative even when set to zero.
            funded=c.execute(sql.SQL("SELECT wallet,budget_spent,budget_limit,blocked FROM {}.accounts WHERE organization_id=%s AND account_id=%s AND currency='CNY' FOR UPDATE").format(sql.Identifier(billing)),(org,aid)).fetchone()
            if funded and not funded['blocked'] and funded['wallet']>0:
                created=c.execute(sql.SQL("SELECT 1 FROM {}.financial_policy_events WHERE organization_id=%s AND target=%s AND operation='account.create' AND payload->>'budget_limit'='0' LIMIT 1").format(sql.Identifier(billing)),(org,aid)).fetchone()
                overridden=c.execute(sql.SQL("SELECT 1 FROM {}.financial_policy_events WHERE organization_id=%s AND target=%s AND operation='budget.update' LIMIT 1").format(sql.Identifier(billing)),(org,aid)).fetchone()
                if created and not overridden:
                    ceiling=funded['budget_spent']+funded['wallet']
                    if ceiling>funded['budget_limit']:
                        c.execute(sql.SQL("UPDATE {}.accounts SET budget_limit=%s WHERE organization_id=%s AND account_id=%s AND currency='CNY'").format(sql.Identifier(billing)),(ceiling,org,aid))
                        default_budget_changed=True
                        event={'prior_limit':str(funded['budget_limit']),'limit':str(ceiling),'currency':'CNY','basis':'credited_wallet_not_additional_credit'}
                        c.execute(sql.SQL("INSERT INTO {}.financial_policy_events(event_id,organization_id,actor_user_id,operation,target,payload) VALUES(%s,%s,'server-provisioning','budget.default_credit',%s,%s::jsonb)").format(sql.Identifier(billing)),(uuid4().hex,org,aid,_json(event)))
        permissions=['billing:manage','billing:read','model:invoke','usage:read_org','usage:read_self']
        c.execute('INSERT INTO semantier_gateway.grants VALUES(%s,%s,%s::jsonb) ON CONFLICT DO NOTHING',(org,uid,_json(permissions)))
        if os.environ.get('SEMANTIER_COMMERCE_ENVIRONMENT')=='DEVELOPMENT' and os.environ.get('SEMANTIER_ENVIRONMENT')=='development':
            c.execute(sql.SQL("INSERT INTO {}.commerce_account_bindings VALUES(%s,%s,'CNY','local-development','DEVELOPMENT') ON CONFLICT DO NOTHING").format(sql.Identifier(billing)),(org,aid))
        # Retain the v1 allocation proof/history; it is no longer a wake-up for
        # the superseded user-level native credential projector.
        c.execute('''INSERT INTO semantier_identity.gateway_projection_intents(user_id,organization_id,account_id,proxy_user_id,proxy_team_id,proxy_key_alias)
            VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING''',(uid,org,aid,'semantier-user-'+uid,'semantier-team-'+org,'semantier-key-'+uid))
        seed_personal_sync(c,user_id=uid,organization_id=org,account_id=aid,
                           currency='CNY',funding='SEMANTIER_CREDITS',billing_schema=billing)
        if default_budget_changed and os.environ.get("SEMANTIER_RUNTIME_MODE") != "tasks":
            # The legacy seed is insert-only; publish the current policy intent
            # in the same PostgreSQL transaction as the credit-budget repair.
            from agents.model_gateway.account_sync_policy import enqueue_membership_change
            enqueue_membership_change(c,uid)
        if os.environ.get("SEMANTIER_RUNTIME_MODE") == "tasks" or os.environ.get("SEMANTIER_MODEL_GATEWAY_EXECUTION_BACKEND") == "embedded_sdk":
            from agents.task_bootstrap import allocate_signup_storage
            allocate_signup_storage(c,user)
        else:
            from agents.workspace_storage_provisioning import allocate_signup_storage
            existing = None
            from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured

            # The scoped DEVELOPMENT lane can reuse an existing canonical
            # allocation without allocator authority. Validate any retained
            # static map exactly as the allocator does before this lookup.
            if (not insert_user and os.environ.get('SEMANTIER_ENVIRONMENT') == 'development'
                    and scoped_development_sessiondb_configured()):
                if os.environ.get('HERMES_STATE_SCOPE_MAP'):
                    from agents.workspace_storage_provisioning import _retained_static_schema
                    existing = _retained_static_schema(c, user)
                if existing is None:
                    from agents.workspace_binding_lookup import existing_allocated_workspace
                    existing = existing_allocated_workspace(c, user)
            if existing is None:
                allocate_signup_storage(c,user)
    return user


def personal_signup_repair_supported():
    """Report whether this login principal owns the complete signup repair seam.

    A read-only scoped Application may authenticate an existing canonical user,
    but must not borrow Identity/Billing write authority to repair that user's
    account. Check the required grants before login attempts the atomic repair.
    """
    requirements = (
        ('semantier_identity.users', 'SELECT'),
        ('semantier_identity.users', 'UPDATE'),
        ('semantier_identity.organizations', 'SELECT'),
        ('semantier_identity.organizations', 'UPDATE'),
        ('semantier_identity.organizations', 'INSERT'),
        ('semantier_identity.gateway_projection_intents', 'SELECT'),
        ('semantier_identity.gateway_projection_intents', 'UPDATE'),
        ('semantier_identity.gateway_projection_intents', 'INSERT'),
        ('semantier_billing.accounts', 'SELECT'),
        ('semantier_billing.accounts', 'UPDATE'),
        ('semantier_billing.accounts', 'INSERT'),
        ('semantier_billing.financial_policy_events', 'SELECT'),
        ('semantier_billing.financial_policy_events', 'INSERT'),
        ('semantier_gateway.grants', 'INSERT'),
        ('semantier_gateway.account_scopes', 'SELECT'),
        ('semantier_gateway.account_scopes', 'INSERT'),
        ('semantier_gateway.account_access', 'SELECT'),
        ('semantier_gateway.account_access', 'INSERT'),
    )
    if (os.environ.get('SEMANTIER_ENVIRONMENT') == 'development'
            and os.environ.get('SEMANTIER_COMMERCE_ENVIRONMENT') == 'DEVELOPMENT'):
        requirements += (('semantier_billing.commerce_account_bindings', 'INSERT'),)
    with connection() as c:
        permissions = c.execute(
            "SELECT COALESCE(bool_and(COALESCE(has_table_privilege("
            "current_user, to_regclass(table_name), privilege), false)), false) "
            "AS has_required_permissions "
            "FROM unnest(%s::text[], %s::text[]) AS required(table_name, privilege)",
            ([table for table, _ in requirements], [privilege for _, privilege in requirements]),
        ).fetchone()['has_required_permissions']
        workspace_owner = c.execute(
            "SELECT COALESCE(has_function_privilege(current_user, "
            "to_regprocedure('semantier_identity.provision_workspace_storage(text,text)'), "
            "'EXECUTE'), false) AS has_workspace_owner"
        ).fetchone()['has_workspace_owner']
    return bool(permissions and workspace_owner)


def import_sqlite(path, *, source_store_id=None):
    """Explicit read-only snapshot import. No source change or implicit merging."""
    path=Path(path).resolve()
    if not path.is_file(): raise ValueError('identity import source missing')
    source_store_id=str(path) if source_store_id is None else source_store_id
    if not isinstance(source_store_id,str) or not source_store_id:
        raise ValueError('explicit identity source_store_id required')
    source=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    source.row_factory=sqlite3.Row
    try:
        source.execute('BEGIN')
        names={r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        unknown=names-set(_TABLES)-{'sqlite_sequence'}
        if unknown: raise ValueError('unsupported identity source tables: '+','.join(sorted(unknown)))
        tables={name:[dict(r) for r in source.execute('SELECT * FROM "'+name+'"')] for name in sorted(names & set(_TABLES))}
        for name, rows in tables.items():
            for row in rows:
                if set(row)!=set(_TABLES[name]): raise ValueError('identity source schema drift: '+name)
        canonical={name:sorted(rows,key=lambda r:_json(r)) for name,rows in tables.items()}
        fingerprint=hashlib.sha256(_json(canonical).encode()).hexdigest()
    finally:
        source.close()
    counts={k:len(v) for k,v in tables.items()}
    def table_fingerprint(name,rows):
        columns=_TABLES[name]
        def scalar(value):
            return value.astimezone(timezone.utc).isoformat() if isinstance(value,datetime) else value
        values=sorted(_json([scalar(row.get(key)) for key in columns]) for row in rows)
        return hashlib.sha256(_json({'columns':columns,'rows':values}).encode()).hexdigest()
    receipt={'source_store_id':source_store_id,'source_fingerprint':fingerprint,'table_counts':counts,
             'source_table_fingerprints':{name:table_fingerprint(name,rows) for name,rows in tables.items()},
             'normalized_source_table_fingerprints':{},'target_table_fingerprints':{},'metadata_normalizations':[]}
    with write_transaction(),connection() as c:
        prior=c.execute('SELECT source_fingerprint,coalesce(source_store_id,source_path) AS source_store_id,receipt_json FROM semantier_identity.imports').fetchall()
        if prior:
            if len(prior)!=1 or prior[0]['source_store_id']!=source_store_id or prior[0]['source_fingerprint']!=fingerprint:
                raise ValueError('identity import source changed or namespace bound to another source')
            return {**(prior[0]['receipt_json'] or {'source_store_id':source_store_id,'source_fingerprint':fingerprint,'table_counts':counts}),'status':'already_imported'}
        for name,rows in tables.items():
            if c.execute(sql.SQL('SELECT 1 FROM {}.{} LIMIT 1').format(sql.Identifier(SCHEMA),sql.Identifier(name))).fetchone():
                raise ValueError('identity import target collision: '+name)
            for row in rows:
                if name == 'workspace_configs':
                    lock_workspace_config(c, row['workspace_id'], shared=False)
                elif name == 'revoked_sessions':
                    lock_session_revocation(c, row['token_hash'], shared=False)
                raw_row_hash=table_fingerprint(name,[row])
                for key,value in row.items():
                    if key.endswith('_at') or key=='runtime_session_updated_at':
                        normalized=_stamp(value)
                        if value is not None and value!='' and str(value)!=normalized.isoformat():
                            receipt['metadata_normalizations'].append({'table':name,'column':key,'source_row_sha256':raw_row_hash,'basis':'scalar_timestamp_to_utc_timestamptz'})
                        row[key]=normalized
                _insert(c,name,row)
            actual=c.execute(sql.SQL('SELECT {} FROM {}.{}').format(sql.SQL(',').join(map(sql.Identifier,_TABLES[name])),sql.Identifier(SCHEMA),sql.Identifier(name))).fetchall()
            expected_hash=table_fingerprint(name,rows);actual_hash=table_fingerprint(name,actual)
            if expected_hash!=actual_hash:raise ValueError('identity target canonical fingerprint mismatch: '+name)
            receipt['normalized_source_table_fingerprints'][name]=expected_hash
            receipt['target_table_fingerprints'][name]=actual_hash
        c.execute('INSERT INTO semantier_identity.imports(source_path,source_fingerprint,table_counts,source_store_id,receipt_json) VALUES(%s,%s,%s::jsonb,%s,%s::jsonb)',(str(path),fingerprint,_json(counts),source_store_id,_json(receipt)))
    return {**receipt,'status':'imported'}


def get_weixin_sync_buf(account_id):
    with connection() as c:
        row=c.execute('SELECT get_updates_buf FROM semantier_identity.weixin_sync_state WHERE account_id=%s',(account_id,)).fetchone()
        return row['get_updates_buf'] if row else ''


def save_weixin_sync_buf(account_id,sync_buf):
    with connection() as c:
        c.execute('INSERT INTO semantier_identity.weixin_sync_state VALUES(%s,%s,now()) ON CONFLICT(account_id) DO UPDATE SET get_updates_buf=excluded.get_updates_buf,updated_at=now()',(account_id,sync_buf))


def get_weixin_context_token(account_id,user_id):
    with connection() as c:
        row=c.execute('SELECT context_token FROM semantier_identity.weixin_context_tokens WHERE account_id=%s AND user_id=%s',(account_id,user_id)).fetchone()
        return row['context_token'] if row else None


def save_weixin_context_token(account_id,user_id,context_token):
    with connection() as c:
        c.execute('INSERT INTO semantier_identity.weixin_context_tokens VALUES(%s,%s,%s,now()) ON CONFLICT(account_id,user_id) DO UPDATE SET context_token=excluded.context_token,updated_at=now()',(account_id,user_id,context_token))


def delete_weixin_context_token(account_id,user_id):
    with connection() as c:
        c.execute('DELETE FROM semantier_identity.weixin_context_tokens WHERE account_id=%s AND user_id=%s',(account_id,user_id))


def merge_workspace_config(workspace_id, updates):
    """Patch owned config sections atomically without replacing other owners."""
    if not workspace_id.strip() or not isinstance(updates, dict):
        raise ValueError('Workspace configuration patch required')
    with connection() as c:
        lock_workspace_config(c, workspace_id.strip(), shared=False)
        row = c.execute("""INSERT INTO semantier_identity.workspace_configs(workspace_id,config_json,updated_at)
            VALUES(%s,%s,now()) ON CONFLICT(workspace_id) DO UPDATE SET
            config_json=(semantier_identity.workspace_configs.config_json::jsonb || excluded.config_json::jsonb)::text,
            updated_at=now() RETURNING config_json""", (workspace_id.strip(), _json(updates))).fetchone()
        return json.loads(row['config_json'])


def lock_session_revocation(c, token_hash: str, *, shared: bool) -> None:
    """Serialize this session's revocation with scoped SessionDB transactions."""
    function = 'pg_advisory_xact_lock_shared' if shared else 'pg_advisory_xact_lock'
    c.execute(sql.SQL('SELECT pg_catalog.{}(pg_catalog.hashtextextended(%s,0))').format(
        sql.Identifier(function)), ('semantier-session-revocation:' + token_hash,))


def revoke_session(token_hash: str) -> None:
    with connection() as c:
        lock_session_revocation(c, token_hash, shared=False)
        c.execute("INSERT INTO semantier_identity.revoked_sessions(token_hash,revoked_at) VALUES(%s,now()) ON CONFLICT DO NOTHING", (token_hash,))


def is_session_revoked(token_hash: str) -> bool:
    with connection() as c:
        return c.execute("SELECT 1 FROM semantier_identity.revoked_sessions WHERE token_hash=%s", (token_hash,)).fetchone() is not None

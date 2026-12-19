"""Governed identity and native PostgreSQL scope for a user's Wingman profile.

Installation uses the migration owner. Runtime may only request the profile for
its already authenticated workspace; the database chooses every identifier and
path, and the application role cannot write the binding directly.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import psycopg
from psycopg import sql


@dataclass(frozen=True)
class WingmanProfileScope:
    bot_id: str
    profile_home: Path


PRE_PROJECTS_PROFILE_CONTRACT_HASH = "2fe7927a9847f641e66f4c241ad6f90f7b26cdd056bfd5f9abd93268bb05ca7f"


def install_profile_provisioning(dsn: str, *, app_role: str = "semantier_app", expected_prior_template_hash=None) -> None:
    """Install the narrowly scoped profile allocator with migration credentials."""
    from hermes_state_postgresql import postgres_scope_schema_sql

    template = postgres_scope_schema_sql()
    template_hash = hashlib.sha256(template.encode() + b"\0" + Path(__file__).read_bytes()).hexdigest()
    with psycopg.connect(dsn) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('winman-profile-install'))")
        conn.execute("""CREATE TABLE IF NOT EXISTS semantier_identity.winman_profile_contract (
            singleton integer PRIMARY KEY CHECK(singleton=1), template_hash text NOT NULL, app_role text NOT NULL);
            CREATE TABLE IF NOT EXISTS semantier_identity.winman_profile_bindings (
            user_id text PRIMARY KEY REFERENCES semantier_identity.workspace_runtime_bindings(user_id),
            workspace_id text NOT NULL, organization_id text NOT NULL, bot_id text UNIQUE NOT NULL,
            tenant_id text NOT NULL, source_store_id text UNIQUE NOT NULL,
            schema_name text UNIQUE NOT NULL, hermes_home text UNIQUE NOT NULL,
            materialized boolean NOT NULL DEFAULT false,
            stage_attempt text, stage_device bigint, stage_inode bigint,
            CHECK ((stage_device IS NULL) = (stage_inode IS NULL)),
            CHECK ((stage_device IS NULL) = (stage_attempt IS NULL)),
            created_at timestamptz NOT NULL DEFAULT now())""")
        placement = conn.execute("""
            SELECT COALESCE((to_jsonb(c)->>'version')::integer,1)
            FROM semantier_identity.workspace_provisioning_contract c WHERE singleton=1
        """).fetchone()
        if placement == (2,):
            conn.execute("""
                ALTER TABLE semantier_identity.winman_profile_bindings
                    DROP CONSTRAINT IF EXISTS winman_profile_bindings_schema_name_key;
                CREATE UNIQUE INDEX IF NOT EXISTS winman_profile_bindings_dedicated_schema
                    ON semantier_identity.winman_profile_bindings(schema_name)
                    WHERE schema_name <> 'hermes_pooled';
            """)
        prior = conn.execute("SELECT template_hash,app_role FROM semantier_identity.winman_profile_contract WHERE singleton=1").fetchone()
        if expected_prior_template_hash is not None:
            _upgrade_profile_contract(conn, prior, template_hash, app_role, expected_prior_template_hash)
        elif prior is not None and tuple(prior) != (template_hash, app_role):
            raise ValueError("Wingman profile provisioning contract changed; explicit migration required")
        conn.execute("INSERT INTO semantier_identity.winman_profile_contract VALUES(1,%s,%s) ON CONFLICT DO NOTHING", (template_hash, app_role))
        body = sql.SQL(r"""
DECLARE parent record; owned jsonb; prior record; source_id text; target_schema text; bot text;
BEGIN
IF requested_user IS NULL OR requested_workspace IS NULL OR requested_org IS NULL THEN
    RAISE EXCEPTION 'authenticated profile owner required';
END IF;
SELECT * INTO parent FROM semantier_identity.workspace_runtime_bindings
 WHERE user_id=requested_user AND workspace_id=requested_workspace;
SELECT payload_json::jsonb INTO owned FROM semantier_identity.users WHERE user_id=requested_user FOR SHARE;
IF parent.user_id IS NULL OR owned->>'user_id' IS DISTINCT FROM requested_user
 OR owned->>'workspace_id' IS DISTINCT FROM requested_workspace
 OR owned->>'organization_id' IS DISTINCT FROM requested_org
 OR owned->>'membership_status' IS DISTINCT FROM 'active'
 OR NOT EXISTS (SELECT 1 FROM jsonb_array_elements(owned->'organization_memberships') m
                WHERE m->>'organization_id'=requested_org AND m->>'membership_status'='active') THEN
    RAISE EXCEPTION 'current profile owner required';
END IF;
PERFORM pg_advisory_xact_lock(hashtext('winman-profile'),hashtext(requested_user));
source_id := 'winman-native-' || requested_user;
IF parent.schema_name = 'hermes_pooled' THEN
 target_schema := 'hermes_pooled';
ELSE
 target_schema := 'hermes_' || substr(encode(sha256(convert_to(
  '[' || to_json(parent.tenant_id)::text || ',' || to_json(requested_workspace)::text || ',' || to_json(source_id)::text || ']', 'UTF8')), 'hex'),1,40);
END IF;
SELECT * INTO prior FROM semantier_identity.winman_profile_bindings WHERE user_id=requested_user;
IF FOUND THEN
 IF prior.workspace_id IS DISTINCT FROM requested_workspace OR prior.organization_id IS DISTINCT FROM requested_org
   OR prior.tenant_id IS DISTINCT FROM parent.tenant_id
   OR prior.source_store_id IS DISTINCT FROM source_id OR prior.schema_name IS DISTINCT FROM target_schema
   OR prior.bot_id !~ '^bot_[a-f0-9]{{32}}$'
   OR prior.hermes_home IS DISTINCT FROM parent.hermes_home || '/profiles/winman-' || substr(prior.bot_id,5) THEN
   RAISE EXCEPTION 'profile owner binding conflict';
 END IF;
 RETURN QUERY SELECT prior.bot_id,prior.hermes_home,false;
 RETURN;
END IF;
bot := 'bot_' || replace(gen_random_uuid()::text,'-','');
IF target_schema = 'hermes_pooled' THEN
 INSERT INTO hermes_pooled.scope_binding(tenant_id,workspace_id,source_store_id)
 VALUES(parent.tenant_id,requested_workspace,source_id);
ELSE
EXECUTE format('CREATE SCHEMA %I',target_schema);
PERFORM set_config('search_path',format('%I,pg_catalog',target_schema),true);
EXECUTE {template};
EXECUTE format('INSERT INTO %I.scope_binding(singleton,tenant_id,workspace_id,source_store_id) VALUES(1,$1,$2,$3)',target_schema)
 USING parent.tenant_id,requested_workspace,source_id;
EXECUTE format('GRANT USAGE ON SCHEMA %I TO %I',target_schema,{role});
EXECUTE format('GRANT SELECT,INSERT,UPDATE,DELETE ON ALL TABLES IN SCHEMA %I TO %I',target_schema,{role});
EXECUTE format('GRANT USAGE,SELECT ON ALL SEQUENCES IN SCHEMA %I TO %I',target_schema,{role});
EXECUTE format('REVOKE INSERT,UPDATE,DELETE ON %I.scope_binding,%I.migration_receipts,%I.schema_version,%I.hosted_room_legacy_imports FROM %I',target_schema,target_schema,target_schema,target_schema,{role});
END IF;
INSERT INTO semantier_identity.winman_profile_bindings(user_id,workspace_id,organization_id,bot_id,tenant_id,source_store_id,schema_name,hermes_home)
 VALUES(requested_user,requested_workspace,requested_org,bot,parent.tenant_id,source_id,target_schema,parent.hermes_home || '/profiles/winman-' || substr(bot,5));
RETURN QUERY SELECT bot,parent.hermes_home || '/profiles/winman-' || substr(bot,5),true;
END
""").format(template=sql.Literal(template), role=sql.Literal(app_role))
        conn.execute(sql.SQL("""CREATE OR REPLACE FUNCTION semantier_identity.provision_winman_profile(
            requested_user text, requested_workspace text, requested_org text)
            RETURNS TABLE(bot_id text, hermes_home text, created boolean) LANGUAGE plpgsql SECURITY DEFINER
            SET search_path=pg_catalog,semantier_identity AS {}""").format(sql.Literal(body.as_string(conn))))
        conn.execute("REVOKE ALL ON FUNCTION semantier_identity.provision_winman_profile(text,text,text) FROM PUBLIC")
        conn.execute(sql.SQL("GRANT EXECUTE ON FUNCTION semantier_identity.provision_winman_profile(text,text,text) TO {}").format(sql.Identifier(app_role)))
        conn.execute("""CREATE OR REPLACE FUNCTION semantier_identity.record_winman_stage(
            requested_user text, requested_workspace text, requested_org text, requested_bot text, requested_attempt text,
            requested_device bigint, requested_inode bigint) RETURNS void LANGUAGE plpgsql SECURITY DEFINER
            SET search_path=pg_catalog,semantier_identity AS $$
            DECLARE binding record;
            BEGIN
              IF requested_attempt IS NULL OR requested_attempt !~ '^[a-f0-9]{32}$' OR requested_device IS NULL OR requested_inode IS NULL OR requested_device < 0 OR requested_inode <= 0 THEN
                RAISE EXCEPTION 'invalid stage identity';
              END IF;
              SELECT * INTO binding FROM semantier_identity.provision_winman_profile(requested_user,requested_workspace,requested_org);
              IF binding.bot_id IS DISTINCT FROM requested_bot THEN
                RAISE EXCEPTION 'profile owner bot mismatch';
              END IF;
              UPDATE semantier_identity.winman_profile_bindings
                SET stage_attempt=requested_attempt, stage_device=requested_device, stage_inode=requested_inode
                WHERE user_id=requested_user AND NOT materialized
                  AND (stage_device IS NULL OR (stage_attempt=requested_attempt AND stage_device=requested_device AND stage_inode=requested_inode));
              IF NOT FOUND THEN RAISE EXCEPTION 'stage identity conflict'; END IF;
            END $$""")
        conn.execute("REVOKE ALL ON FUNCTION semantier_identity.record_winman_stage(text,text,text,text,text,bigint,bigint) FROM PUBLIC")
        conn.execute(sql.SQL("GRANT EXECUTE ON FUNCTION semantier_identity.record_winman_stage(text,text,text,text,text,bigint,bigint) TO {}").format(sql.Identifier(app_role)))
        conn.execute("""CREATE OR REPLACE FUNCTION semantier_identity.activate_winman_profile(
            requested_user text, requested_workspace text, requested_org text, requested_bot text,
            requested_device bigint, requested_inode bigint) RETURNS void LANGUAGE plpgsql SECURITY DEFINER
            SET search_path=pg_catalog,semantier_identity AS $$
            DECLARE binding record;
            BEGIN
              SELECT * INTO binding FROM semantier_identity.provision_winman_profile(requested_user,requested_workspace,requested_org);
              IF binding.bot_id IS DISTINCT FROM requested_bot THEN RAISE EXCEPTION 'profile owner bot mismatch'; END IF;
              UPDATE semantier_identity.winman_profile_bindings SET materialized=true
                WHERE user_id=requested_user AND stage_device=requested_device AND stage_inode=requested_inode;
              IF NOT FOUND THEN RAISE EXCEPTION 'stage identity conflict'; END IF;
            END $$""")
        conn.execute("REVOKE ALL ON FUNCTION semantier_identity.activate_winman_profile(text,text,text,text,bigint,bigint) FROM PUBLIC")
        conn.execute(sql.SQL("GRANT EXECUTE ON FUNCTION semantier_identity.activate_winman_profile(text,text,text,text,bigint,bigint) TO {}").format(sql.Identifier(app_role)))
        conn.execute(sql.SQL("REVOKE ALL ON semantier_identity.winman_profile_bindings,semantier_identity.winman_profile_contract FROM {}").format(sql.Identifier(app_role)))
        conn.execute(sql.SQL("GRANT SELECT ON semantier_identity.winman_profile_bindings TO {}").format(sql.Identifier(app_role)))


def _upgrade_profile_contract(conn, prior, current_hash, app_role, expected_prior):
    """Explicit known-predecessor upgrade after native migration and writer fencing."""
    from hermes_state_postgresql import SessionScope, require_scope_ready
    if expected_prior != PRE_PROJECTS_PROFILE_CONTRACT_HASH or prior is None or tuple(prior) not in {(expected_prior,app_role),(current_hash,app_role)}:
        raise ValueError("Unsupported prior Wingman profile contract")
    caller, owner = conn.execute("SELECT current_user,pg_get_userbyid(nspowner) FROM pg_namespace WHERE nspname='semantier_identity'").fetchone()
    if caller != owner or caller == app_role:
        raise ValueError("Profile upgrade requires the migration schema owner")
    if conn.execute("SELECT has_database_privilege(%s,current_database(),'CONNECT')",(app_role,)).fetchone()[0]:
        raise ValueError("Fence application CONNECT before profile upgrade")
    if conn.execute("SELECT 1 FROM pg_stat_activity WHERE datname=current_database() AND usename=%s",(app_role,)).fetchone():
        raise ValueError("Quiesce profile application connections before upgrade")
    conn.execute('LOCK TABLE semantier_identity.winman_profile_bindings IN ACCESS EXCLUSIVE MODE')
    rows = conn.execute("""SELECT p.user_id,p.workspace_id,p.organization_id,p.bot_id,p.tenant_id,p.source_store_id,p.schema_name,p.hermes_home,
        b.tenant_id,b.hermes_home,u.payload_json FROM semantier_identity.winman_profile_bindings p
        JOIN semantier_identity.workspace_runtime_bindings b ON b.user_id=p.user_id AND b.workspace_id=p.workspace_id
        JOIN semantier_identity.users u ON u.user_id=p.user_id""").fetchall()
    if len(rows) != conn.execute('SELECT count(*) FROM semantier_identity.winman_profile_bindings').fetchone()[0]:
        raise ValueError('Retained profile parent owner missing')
    import json
    import re
    for user, workspace, org, bot, tenant, source, schema, home, parent_tenant, parent_home, payload in rows:
        owned = json.loads(payload)
        scope = SessionScope(tenant,workspace,source)
        if (owned.get('user_id'),owned.get('workspace_id')) != (user,workspace) or tenant != parent_tenant or source != 'winman-native-'+user or schema != scope.schema or not re.fullmatch('bot_[a-f0-9]{32}',bot) or home != parent_home+'/profiles/winman-'+bot[4:]:
            raise ValueError('Retained profile identity differs from canonical parent')
        require_scope_ready(conn,scope)
    conn.execute("""CREATE TABLE IF NOT EXISTS semantier_identity.winman_profile_contract_history (
        prior_template_hash text NOT NULL,template_hash text NOT NULL,app_role text NOT NULL,
        upgraded_at timestamptz NOT NULL DEFAULT now(),PRIMARY KEY(prior_template_hash,template_hash))""")
    conn.execute(sql.SQL('REVOKE ALL ON semantier_identity.winman_profile_contract_history FROM PUBLIC,{}').format(sql.Identifier(app_role)))
    if tuple(prior) == (current_hash,app_role):
        if not conn.execute('SELECT 1 FROM semantier_identity.winman_profile_contract_history WHERE prior_template_hash=%s AND template_hash=%s AND app_role=%s',(expected_prior,current_hash,app_role)).fetchone():
            raise ValueError('Current profile contract lacks exact upgrade history')
        return
    conn.execute('INSERT INTO semantier_identity.winman_profile_contract_history(prior_template_hash,template_hash,app_role) VALUES(%s,%s,%s)',(expected_prior,current_hash,app_role))
    conn.execute('UPDATE semantier_identity.winman_profile_contract SET template_hash=%s WHERE singleton=1',(current_hash,))


def ensure_profile_scope(context) -> WingmanProfileScope:
    """Resolve current user authority before requesting its fixed profile allocation."""
    return _allocate_profile_scope(context, require_absent=True)


def _allocate_profile_scope(context, *, require_absent: bool) -> WingmanProfileScope:
    from agents.auth_db_postgres import connection
    _require_current_profile_owner(context)
    with connection() as conn:
        row = conn.execute("SELECT * FROM semantier_identity.provision_winman_profile(%s,%s,%s)",
                           (context.user_id, context.workspace_id, context.organization_id)).fetchone()
        from agents.core_file_scope import reject_links
        profile_home = Path(row["hermes_home"])
        reject_links(profile_home)
        # Allocation alone cannot prove that an existing native profile belongs
        # to this binding, including on a retry after an interrupted creation.
        if require_absent and profile_home.exists():
            raise PermissionError("reserved Wingman profile path already occupied")
    return WingmanProfileScope(bot_id=row["bot_id"], profile_home=profile_home)


def _require_current_profile_owner(context) -> None:
    from agents.auth_session import RequestContext
    from agents.gateway_identity import get_user_record, resolve_workspace_paths
    from contracts.knowledge_classification import RuntimeContextDTO
    from services.runtime_context_transition_service import RuntimeAuthorityResolver
    from services.runtime_errors import RuntimeContextError

    if not isinstance(context, RequestContext) or not context.authenticated or not context.organization_id:
        raise PermissionError("authenticated profile owner required")
    user = get_user_record(context.user_id)
    if not user or user.get("workspace_id") != context.workspace_id:
        raise PermissionError("profile owner workspace mismatch")
    root, home = resolve_workspace_paths(context.workspace_id)
    if context.workspace_root != root or context.hermes_home != home:
        raise PermissionError("profile owner path mismatch")
    actor = RuntimeContextDTO(organization_id=context.organization_id, workspace_id=context.workspace_id, actor_id=context.user_id)
    try:
        RuntimeAuthorityResolver.require_current_actor(actor_context=actor)
        _, org = RuntimeAuthorityResolver._current_identity_context(actor)
    except RuntimeContextError as exc:
        raise PermissionError("current profile owner required") from exc
    if org.get("membership_status") != "active":
        raise PermissionError("current profile membership required")


def authorize_wingman_author(context, bot_id: str) -> WingmanProfileScope:
    """Resolve an existing active Bot for its current owner without provisioning."""
    from agents.auth_db_postgres import connection
    from agents.core_file_scope import reject_links
    from hermes_constants import named_profile_is_live
    from hermes_state_backend import resolve_postgres_scope

    _require_current_profile_owner(context)
    with connection() as conn:
        row = conn.execute("""SELECT bot_id,hermes_home,schema_name FROM semantier_identity.winman_profile_bindings
            WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND bot_id=%s AND materialized""",
            (context.user_id, context.workspace_id, context.organization_id, bot_id)).fetchone()
    if not row:
        raise PermissionError("active Wingman author required")
    home = Path(row["hermes_home"])
    reject_links(home)
    if not named_profile_is_live(home):
        raise PermissionError("live Wingman author required")
    try:
        scope = resolve_postgres_scope(home)
    except ValueError as exc:
        raise PermissionError("current Wingman author scope required") from exc
    if (scope.workspace_id != context.workspace_id or scope.source_store_id != "winman-native-" + context.user_id
            or scope.storage_schema != row["schema_name"]):
        raise PermissionError("Wingman author scope mismatch")
    return WingmanProfileScope(bot_id=row["bot_id"], profile_home=home)


def record_profile_stage(context, staged_home: Path) -> tuple[WingmanProfileScope, tuple[int, int]]:
    """Record a native-created stage under the authenticated owner's workspace."""
    from agents.auth_db_postgres import connection
    from agents.core_file_scope import reject_links
    from hermes_constants import named_profile_is_live

    scope = ensure_profile_scope(context)
    staged_home = Path(staged_home)
    attempt = staged_home.parent.parent.name
    expected_home = context.hermes_home / ".winman-stage" / attempt / "profiles" / scope.profile_home.name
    if staged_home != expected_home:
        raise PermissionError("staged profile owner path mismatch")
    reject_links(staged_home)
    if not named_profile_is_live(staged_home):
        raise PermissionError("live staged native profile required")
    stat = staged_home.stat()
    identity = (stat.st_dev, stat.st_ino)
    with connection() as conn:
        conn.execute("SELECT semantier_identity.record_winman_stage(%s,%s,%s,%s,%s,%s,%s)",
                     (context.user_id, context.workspace_id, context.organization_id,
                      scope.bot_id, attempt, *identity))
    return scope, identity


def activate_profile(context) -> WingmanProfileScope:
    """Activate a published native profile only for its current authorized owner."""
    from agents.auth_db_postgres import connection
    from hermes_constants import named_profile_is_live

    scope = _allocate_profile_scope(context, require_absent=False)
    if not named_profile_is_live(scope.profile_home):
        raise PermissionError("live published native profile required")
    stat = scope.profile_home.stat()
    with connection() as conn:
        conn.execute("SELECT semantier_identity.activate_winman_profile(%s,%s,%s,%s,%s,%s)",
                     (context.user_id, context.workspace_id, context.organization_id,
                      scope.bot_id, stat.st_dev, stat.st_ino))
    return scope

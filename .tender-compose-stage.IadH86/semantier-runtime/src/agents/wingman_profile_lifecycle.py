"""Authenticated orchestration of the native Wingman profile lifecycle."""

from agents.auth_db_postgres import connection
from agents.core_file_scope import reject_links
from agents.wingman_profile_publish import publish_staged_profile
from agents.wingman_profile_scope import _allocate_profile_scope, activate_profile, record_profile_stage


def is_original_wingman_title(title, revision):
    """Recognize the original title stamped at managed profile provisioning."""
    return title == "Winman" and type(revision) is int and revision == 1


def read_wingman_profile_labels(home):
    """Read labels from the already authorized managed profile."""
    from tui_gateway.methods_profiles import _read_profile_yaml

    meta = _read_profile_yaml(home)
    ui_meta = meta.get("ui_meta")
    bot_ui = ui_meta.get("hermes-bots") if isinstance(ui_meta, dict) else None
    title = str(bot_ui.get("title") or "").strip() if isinstance(bot_ui, dict) else ""
    display_name = str(meta.get("display_name") or "").strip()
    revisions = meta.get("_ui_meta_revisions")
    revision = revisions.get("hermes-bots") if isinstance(revisions, dict) else None
    if is_original_wingman_title(title, revision):
        title = "Wingman"
        if display_name == "Winman":
            display_name = "Wingman"
    return display_name, title


def materialize_wingman_profile(context):
    """Create or recover a profile while preserving occupied user paths."""
    from gateway.execution_boundary import current_execution_boundary
    from hermes_cli.profiles import _profile_lifecycle_lock, create_profile, write_profile_meta
    from hermes_constants import get_default_hermes_root, reset_profile_owner_root_override, set_profile_owner_root_override

    if current_execution_boundary() is not None:
        raise PermissionError("profile provisioning requires the authenticated host owner")
    scope = _allocate_profile_scope(context, require_absent=False)
    from tui_gateway.server import _configure_ui_meta
    with _profile_lifecycle_lock(context.hermes_home):
        scope = _allocate_profile_scope(context, require_absent=False)
        with connection() as conn:
            row = conn.execute("SELECT stage_attempt,stage_device,stage_inode,materialized FROM semantier_identity.winman_profile_bindings WHERE user_id=%s AND bot_id=%s",
                               (context.user_id, scope.bot_id)).fetchone()
        if row["materialized"]:
            return activate_profile(context)

        from uuid import uuid4
        attempt = row["stage_attempt"] or uuid4().hex
        owner = context.hermes_home / ".winman-stage" / attempt
        stage = owner / "profiles" / scope.profile_home.name
        reject_links(owner)
        if row["stage_device"] is None:
            if stage.exists() or scope.profile_home.exists():
                raise PermissionError("unowned Wingman profile path already occupied")
            owner.mkdir(mode=0o700, parents=True, exist_ok=False)
            token = set_profile_owner_root_override(owner)
            try:
                if get_default_hermes_root() != owner:
                    raise PermissionError("staging profile owner mismatch")
                create_profile(scope.profile_home.name, no_alias=True, no_skills=True)
            finally:
                reset_profile_owner_root_override(token)
            # Fresh native profiles may seed the launch profile's model block.
            # Cloud model routing is resolved separately by Semantier.
            (stage / "config.yaml").unlink(missing_ok=True)
            write_profile_meta(stage, display_name="Wingman")
            applied = {}
            _configure_ui_meta(stage, {"name": scope.profile_home.name,
                "ui_meta": {"hermes-bots": {"title": "Wingman"}},
                "ui_meta_expected_revisions": {"hermes-bots": 0}}, applied)
            if not applied.get("ui_meta"):
                raise RuntimeError("native Bot profile metadata initialization failed")
            _, identity = record_profile_stage(context, stage)
        else:
            identity = (row["stage_device"], row["stage_inode"])
        publish_staged_profile(stage, scope.profile_home, expected_identity=identity)
        return activate_profile(context)

def reconcile_profile_device(context, *, migration_dsn, expected_identity):
    """Operator-only remount recovery; never adopt a different published inode.

    The deployment owner must first verify the retained volume's provenance.
    Runtime/app callers keep the existing device/inode guard and cannot write
    this binding. No profile, namespace, credential or alias is recreated.
    """
    import re
    import psycopg
    from psycopg.rows import dict_row
    from gateway.execution_boundary import current_execution_boundary
    from hermes_cli.profiles import _profile_lifecycle_lock
    from hermes_constants import named_profile_is_live
    from hermes_state_postgresql import SessionScope
    from agents.wingman_profile_scope import _require_current_profile_owner, WingmanProfileScope

    if current_execution_boundary() is not None:
        raise PermissionError('profile recovery requires the host operator')
    _require_current_profile_owner(context)
    identity_sql = 'SELECT current_database(),inet_server_addr(),inet_server_port()'
    with connection() as app:
        database = tuple(app.execute(identity_sql).fetchone().values())
    with _profile_lifecycle_lock(context.hermes_home):
        with psycopg.connect(migration_dsn, row_factory=dict_row) as conn:
            if tuple(conn.execute(identity_sql).fetchone().values()) != database:
                raise PermissionError('profile recovery database mismatch')
            if not conn.execute("SELECT has_table_privilege(current_user, 'semantier_identity.winman_profile_bindings', 'UPDATE') AS allowed").fetchone()['allowed']:
                raise PermissionError('profile recovery requires migration authority')
            conn.execute('SELECT user_id FROM semantier_identity.users WHERE user_id=%s FOR SHARE', (context.user_id,))
            _require_current_profile_owner(context)
            row = conn.execute('''SELECT b.*,w.tenant_id AS owner_tenant,w.hermes_home AS owner_home
                FROM semantier_identity.winman_profile_bindings b
                JOIN semantier_identity.workspace_runtime_bindings w
                  ON w.user_id=b.user_id AND w.workspace_id=b.workspace_id
                WHERE b.user_id=%s AND b.workspace_id=%s AND b.organization_id=%s AND b.materialized
                FOR UPDATE OF b''', (context.user_id, context.workspace_id, context.organization_id)).fetchone()
            if not row or not re.fullmatch(r'bot_[a-f0-9]{32}', row['bot_id']):
                raise PermissionError('existing published Wingman required')
            home = context.hermes_home / 'profiles' / ('winman-' + row['bot_id'][4:])
            scope = SessionScope(row['owner_tenant'], context.workspace_id, 'winman-native-' + context.user_id, pooled=row['schema_name'] == 'hermes_pooled')
            if (row['hermes_home'] != str(home) or row['owner_home'] != str(context.hermes_home)
                    or (row['tenant_id'], row['source_store_id'], row['schema_name'])
                    != (scope.tenant_id, scope.source_store_id, scope.storage_schema)
                    or (row['stage_device'], row['stage_inode']) != expected_identity):
                raise PermissionError('published profile recovery identity mismatch')
            reject_links(home)
            if not home.is_dir() or not named_profile_is_live(home):
                raise PermissionError('live published Wingman required')
            stat = home.stat()
            if stat.st_ino != row['stage_inode'] or stat.st_dev != context.hermes_home.stat().st_dev:
                raise PermissionError('published profile directory changed')
            conn.execute('''UPDATE semantier_identity.winman_profile_bindings SET stage_device=%s
                WHERE user_id=%s AND bot_id=%s AND stage_device=%s AND stage_inode=%s''',
                (stat.st_dev, context.user_id, row['bot_id'], *expected_identity))
    return WingmanProfileScope(bot_id=row['bot_id'], profile_home=home)

"""Semantier-owned Workspace-to-schema adapter for the native PostgreSQL provider.

The canonical authority remains ``semantier_identity.workspace_runtime_bindings``.
The validation rules are adapted from the maintained ``resolve_postgres_scope``;
this module changes only the result type at the Hermes provider boundary.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from persistence.postgresql.migration import PostgreSQLScope


def resolve_profile_scope(profile_scope) -> PostgreSQLScope:
    if profile_scope.pin is not None:
        raise ValueError("hosted StorePin does not carry a Semantier Workspace binding")
    key = str(Path(profile_scope.profile_dir).expanduser().resolve())
    mappings = json.loads(os.environ.get("HERMES_STATE_SCOPE_MAP", "{}"))
    if not isinstance(mappings, dict):
        raise ValueError("explicit governed PostgreSQL session home mapping required")
    item = mappings.get(key)
    if item is not None:
        if not isinstance(item, dict) or set(item) != {"tenant_id", "workspace_id", "source_store_id"}:
            raise ValueError("invalid governed PostgreSQL session home mapping")
        return PostgreSQLScope(**item)

    dsn = os.environ.get("HERMES_DATABASE_URL", "").strip()
    if not dsn:
        raise ValueError("explicit governed PostgreSQL session home mapping required")
    import psycopg

    row = None
    try:
        with psycopg.connect(dsn) as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            row = conn.execute("""SELECT b.tenant_id,b.workspace_id,b.source_store_id,b.schema_name
                FROM semantier_identity.workspace_runtime_bindings b
                JOIN semantier_identity.users u ON u.user_id=b.user_id
                 AND u.payload_json::jsonb->>'user_id'=u.user_id
                 AND u.payload_json::jsonb->>'workspace_id'=b.workspace_id
                WHERE b.hermes_home=%s""", (key,)).fetchone()
            if row is None and conn.execute(
                "SELECT to_regclass('semantier_identity.winman_profile_bindings') IS NOT NULL"
            ).fetchone()[0]:
                row = conn.execute("""SELECT b.tenant_id,b.workspace_id,b.source_store_id,b.schema_name,
                    b.stage_device,b.stage_inode
                    FROM semantier_identity.winman_profile_bindings b
                    JOIN semantier_identity.workspace_runtime_bindings w
                      ON w.user_id=b.user_id AND w.workspace_id=b.workspace_id
                    JOIN semantier_identity.users u ON u.user_id=b.user_id
                    WHERE b.hermes_home=%s AND b.materialized AND b.bot_id ~ '^bot_[a-f0-9]{32}$'
                      AND b.hermes_home=w.hermes_home || '/profiles/winman-' || substr(b.bot_id,5)
                      AND b.tenant_id=w.tenant_id
                      AND b.source_store_id='winman-native-' || b.user_id
                      AND u.payload_json::jsonb->>'user_id'=b.user_id
                      AND u.payload_json::jsonb->>'workspace_id'=b.workspace_id
                      AND u.payload_json::jsonb->>'organization_id'=b.organization_id
                      AND u.payload_json::jsonb->>'membership_status'='active'
                      AND EXISTS (SELECT 1 FROM jsonb_array_elements(
                          u.payload_json::jsonb->'organization_memberships') m
                          WHERE m->>'organization_id'=b.organization_id
                            AND m->>'membership_status'='active')""", (key,)).fetchone()
    except psycopg.errors.UndefinedTable:
        row = None
    if row is None:
        raise ValueError(f"explicit governed PostgreSQL session home mapping required for {key!r}; mapped homes={sorted(mappings)}")

    scope = PostgreSQLScope(row[0], row[1], row[2])
    if scope.schema != row[3]:
        raise ValueError("governed PostgreSQL namespace binding conflict")
    if len(row) > 4:
        try:
            profile = Path(key)
            stat = profile.stat()
            if not profile.is_dir() or (stat.st_dev, stat.st_ino) != (row[4], row[5]):
                raise ValueError("governed Wingman profile identity conflict")
        except OSError as exc:
            raise ValueError("governed Wingman profile identity conflict") from exc
    return scope

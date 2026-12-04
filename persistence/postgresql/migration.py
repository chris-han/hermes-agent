from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PostgreSQLScope:
    tenant_id: str
    workspace_id: str
    source_store_id: str

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in self.identity):
            raise ValueError("explicit governed PostgreSQL scope required")

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.tenant_id, self.workspace_id, self.source_store_id

    @property
    def schema(self) -> str:
        digest = hashlib.sha256(json.dumps(self.identity, separators=(",", ":")).encode()).hexdigest()
        return "hermes_" + digest[:40]


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scope_binding (
    singleton integer PRIMARY KEY CHECK (singleton = 1),
    tenant_id text NOT NULL, workspace_id text NOT NULL, source_store_id text NOT NULL,
    native_schema_version integer NOT NULL CHECK (native_schema_version = 1)
);
CREATE TABLE IF NOT EXISTS runtime_authority (
    singleton integer PRIMARY KEY CHECK (singleton = 1),
    epoch bigint NOT NULL, instance_id text NOT NULL, updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS sessions (
    id text PRIMARY KEY, source text NOT NULL, profile_name text,
    runtime_revision bigint NOT NULL DEFAULT 0, runtime_generation bigint NOT NULL DEFAULT 0,
    started_at double precision NOT NULL, ended_at double precision, end_reason text
);
CREATE TABLE IF NOT EXISTS session_admissions (
    seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    admission_id text NOT NULL UNIQUE, request_id text NOT NULL, principal_id text NOT NULL,
    target_session_id text NOT NULL REFERENCES sessions(id), payload_json jsonb NOT NULL,
    payload_digest text NOT NULL, intent text NOT NULL CHECK (intent IN ('queue','steer','redirect')),
    status text NOT NULL CHECK (status IN ('queued','started','unknown','terminal')),
    outcome text, owner_epoch bigint, generation bigint, queued_owner_epoch bigint,
    transcript_mark bigint NOT NULL DEFAULT 0, result_json jsonb,
    UNIQUE (principal_id, target_session_id, request_id)
);
CREATE TABLE IF NOT EXISTS worker_executions (
    execution_id text PRIMARY KEY,
    session_id text NOT NULL REFERENCES sessions(id) ON DELETE RESTRICT,
    kind text NOT NULL CHECK (kind IN ('cron','child','compute','kanban')),
    owner_epoch bigint NOT NULL,
    generation bigint NOT NULL,
    status text NOT NULL CHECK (status IN ('registered','running','unknown','terminal')),
    adoption_digest text NOT NULL,
    last_sequence bigint NOT NULL DEFAULT 0 CHECK (last_sequence >= 0)
);
CREATE TABLE IF NOT EXISTS worker_receipts (
    execution_id text NOT NULL REFERENCES worker_executions(execution_id) ON DELETE RESTRICT,
    sequence bigint NOT NULL CHECK (sequence > 0),
    payload_digest text NOT NULL,
    result_json text NOT NULL,
    PRIMARY KEY (execution_id, sequence)
);
CREATE INDEX IF NOT EXISTS session_admissions_fifo
    ON session_admissions(target_session_id, seq);
"""


def provision_scope(dsn: str, scope: PostgreSQLScope, *, app_role: str | None = None) -> None:
    """Migration-owner operation for an isolated already-authorized scope."""
    import psycopg
    from psycopg import sql

    if not re.fullmatch(r"hermes_[0-9a-f]{40}", scope.schema):
        raise ValueError("invalid governed PostgreSQL schema")
    with psycopg.connect(dsn) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(scope.schema)))
        connection.execute(sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(sql.Identifier(scope.schema)))
        connection.execute(SCHEMA_SQL)
        connection.execute(
            "INSERT INTO scope_binding VALUES (1,%s,%s,%s,1) ON CONFLICT (singleton) DO NOTHING", scope.identity,
        )
        row = connection.execute(
            "SELECT tenant_id,workspace_id,source_store_id,native_schema_version FROM scope_binding"
        ).fetchone()
        if tuple(row) != (*scope.identity, 1):
            raise ValueError("governed PostgreSQL scope binding conflict")
        if app_role is not None:
            role = sql.Identifier(app_role)
            schema = sql.Identifier(scope.schema)
            connection.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(schema, role))
            grants = {
                "scope_binding": "SELECT",
                "runtime_authority": "SELECT, INSERT, UPDATE",
                "sessions": "SELECT, INSERT, UPDATE",
                "session_admissions": "SELECT, INSERT, UPDATE",
                "worker_executions": "SELECT, INSERT, UPDATE",
                "worker_receipts": "SELECT, INSERT",
            }
            for table, privileges in grants.items():
                connection.execute(sql.SQL("GRANT {} ON {} TO {}").format(
                    sql.SQL(privileges), sql.Identifier(scope.schema, table), role,
                ))
            connection.execute(sql.SQL("GRANT USAGE ON ALL SEQUENCES IN SCHEMA {} TO {}").format(schema, role))

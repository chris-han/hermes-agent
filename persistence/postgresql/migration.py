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
    native_schema_version integer NOT NULL CHECK (native_schema_version = 3)
);
ALTER TABLE scope_binding DROP CONSTRAINT IF EXISTS scope_binding_native_schema_version_check;
UPDATE scope_binding SET native_schema_version=3 WHERE native_schema_version<>3;
ALTER TABLE scope_binding ADD CONSTRAINT scope_binding_native_schema_version_check CHECK (native_schema_version = 3);
CREATE TABLE IF NOT EXISTS runtime_epoch (
    singleton bigint PRIMARY KEY CHECK (singleton = 1),
    epoch bigint NOT NULL CHECK (epoch > 0),
    instance_id text NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id text PRIMARY KEY, source text NOT NULL, profile_name text,
    created_source text, user_id text, session_key text, chat_id text, chat_type text,
    model text, cwd text, origin_json text, system_prompt text, tool_names jsonb, thread_id text, git_repo_root text, display_name text,
    input_tokens bigint NOT NULL DEFAULT 0, output_tokens bigint NOT NULL DEFAULT 0,
    cache_read_tokens bigint NOT NULL DEFAULT 0, cache_write_tokens bigint NOT NULL DEFAULT 0,
    reasoning_tokens bigint NOT NULL DEFAULT 0, api_call_count bigint NOT NULL DEFAULT 0,
    estimated_cost_usd double precision, actual_cost_usd double precision,
    cost_status text, cost_source text, pricing_version text,
    billing_provider text, billing_base_url text, billing_mode text, prompt_cache_clock text,
    runtime_revision bigint NOT NULL DEFAULT 0, runtime_generation bigint NOT NULL DEFAULT 0,
    started_at double precision NOT NULL, ended_at double precision, end_reason text,
    parent_session_id text REFERENCES sessions(id) ON DELETE SET NULL,
    lineage_kind text NOT NULL DEFAULT 'none', model_config jsonb NOT NULL DEFAULT '{}'::jsonb,
    title text, title_source text,
    last_activity_at double precision, last_activity_description text, last_activity_provenance text,
    compression_failure_cooldown_until double precision, compression_failure_error text,
    compression_fallback_streak integer NOT NULL DEFAULT 0, compression_ineffective_count integer NOT NULL DEFAULT 0,
    compression_recovery_deadline double precision,
    archived boolean NOT NULL DEFAULT false, auto_archived boolean NOT NULL DEFAULT false,
    pinned boolean NOT NULL DEFAULT false, hidden boolean NOT NULL DEFAULT false,
    last_read_at double precision, project_id text,
    retired boolean NOT NULL DEFAULT false,
    handoff_state text, handoff_platform text, handoff_error text
);
ALTER TABLE sessions
    ADD COLUMN IF NOT EXISTS created_source text,
    ADD COLUMN IF NOT EXISTS user_id text,
    ADD COLUMN IF NOT EXISTS session_key text,
    ADD COLUMN IF NOT EXISTS chat_id text,
    ADD COLUMN IF NOT EXISTS chat_type text,
    ADD COLUMN IF NOT EXISTS model text,
    ADD COLUMN IF NOT EXISTS cwd text,
    ADD COLUMN IF NOT EXISTS origin_json text,
    ADD COLUMN IF NOT EXISTS system_prompt text,
    ADD COLUMN IF NOT EXISTS tool_names jsonb,
    ADD COLUMN IF NOT EXISTS thread_id text,
    ADD COLUMN IF NOT EXISTS git_repo_root text,
    ADD COLUMN IF NOT EXISTS display_name text,
    ADD COLUMN IF NOT EXISTS input_tokens bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS output_tokens bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS cache_read_tokens bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS cache_write_tokens bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS reasoning_tokens bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS api_call_count bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS estimated_cost_usd double precision,
    ADD COLUMN IF NOT EXISTS actual_cost_usd double precision,
    ADD COLUMN IF NOT EXISTS cost_status text,
    ADD COLUMN IF NOT EXISTS cost_source text,
    ADD COLUMN IF NOT EXISTS pricing_version text,
    ADD COLUMN IF NOT EXISTS billing_provider text,
    ADD COLUMN IF NOT EXISTS billing_base_url text,
    ADD COLUMN IF NOT EXISTS billing_mode text,
    ADD COLUMN IF NOT EXISTS prompt_cache_clock text,
    ADD COLUMN IF NOT EXISTS parent_session_id text REFERENCES sessions(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS lineage_kind text NOT NULL DEFAULT 'none',
    ADD COLUMN IF NOT EXISTS model_config jsonb NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS title text,
    ADD COLUMN IF NOT EXISTS title_source text,
    ADD COLUMN IF NOT EXISTS last_activity_at double precision,
    ADD COLUMN IF NOT EXISTS last_activity_description text,
    ADD COLUMN IF NOT EXISTS last_activity_provenance text,
    ADD COLUMN IF NOT EXISTS compression_failure_cooldown_until double precision,
    ADD COLUMN IF NOT EXISTS compression_failure_error text,
    ADD COLUMN IF NOT EXISTS compression_fallback_streak integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS compression_ineffective_count integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS compression_recovery_deadline double precision,
    ADD COLUMN IF NOT EXISTS archived boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS auto_archived boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS pinned boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS hidden boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS last_read_at double precision,
    ADD COLUMN IF NOT EXISTS project_id text,
    ADD COLUMN IF NOT EXISTS retired boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS handoff_state text,
    ADD COLUMN IF NOT EXISTS handoff_platform text,
    ADD COLUMN IF NOT EXISTS handoff_error text;
CREATE TABLE IF NOT EXISTS session_admissions (
    seq bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    admission_id text NOT NULL UNIQUE, request_id text NOT NULL, principal_id text NOT NULL,
    target_session_id text NOT NULL REFERENCES sessions(id) ON DELETE RESTRICT,
    lineage_json text NOT NULL DEFAULT '[]', payload_json text NOT NULL,
    payload_digest text NOT NULL, intent text NOT NULL CHECK (intent IN ('queue','steer','redirect')),
    status text NOT NULL CHECK (status IN ('queued','started','unknown','terminal')),
    outcome text, owner_epoch bigint, generation bigint, queued_owner_epoch bigint,
    transcript_mark bigint NOT NULL DEFAULT 0, result_json jsonb,
    replaces_admission_id text,
    UNIQUE (principal_id, target_session_id, request_id)
);
ALTER TABLE session_admissions
    ADD COLUMN IF NOT EXISTS lineage_json text NOT NULL DEFAULT '[]',
    ADD COLUMN IF NOT EXISTS queued_owner_epoch bigint,
    ADD COLUMN IF NOT EXISTS transcript_mark bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS result_json jsonb;
ALTER TABLE session_admissions ADD COLUMN IF NOT EXISTS replaces_admission_id text;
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
CREATE TABLE IF NOT EXISTS session_mutation_receipts (
    principal_id text NOT NULL, session_id text NOT NULL, request_id text NOT NULL,
    digest text NOT NULL, result_json jsonb NOT NULL,
    PRIMARY KEY (principal_id, session_id, request_id)
);
CREATE TABLE IF NOT EXISTS state_meta (
    key text PRIMARY KEY, value text NOT NULL
);
CREATE TABLE IF NOT EXISTS gateway_routing (
    scope text NOT NULL DEFAULT '', session_key text NOT NULL, entry_json text NOT NULL,
    updated_at double precision NOT NULL, PRIMARY KEY(scope,session_key)
);
CREATE TABLE IF NOT EXISTS session_turn_leases (
    session_id text PRIMARY KEY,
    holder text NOT NULL, expires_at double precision NOT NULL
);
ALTER TABLE session_turn_leases DROP CONSTRAINT IF EXISTS session_turn_leases_session_id_fkey;
CREATE TABLE IF NOT EXISTS compression_locks (
    session_id text PRIMARY KEY,
    holder text NOT NULL, expires_at double precision NOT NULL
);
ALTER TABLE compression_locks DROP CONSTRAINT IF EXISTS compression_locks_session_id_fkey;
CREATE TABLE IF NOT EXISTS gateway_hygiene_state (
    session_key text PRIMARY KEY, failure_streak integer NOT NULL CHECK (failure_streak >= 0)
);
CREATE TABLE IF NOT EXISTS session_model_usage (
    session_id text NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    model text NOT NULL, billing_provider text NOT NULL DEFAULT '', billing_base_url text NOT NULL DEFAULT '',
    billing_mode text NOT NULL DEFAULT '', task text NOT NULL DEFAULT '', api_call_count bigint NOT NULL DEFAULT 0,
    input_tokens bigint NOT NULL DEFAULT 0, output_tokens bigint NOT NULL DEFAULT 0,
    cache_read_tokens bigint NOT NULL DEFAULT 0, cache_write_tokens bigint NOT NULL DEFAULT 0,
    reasoning_tokens bigint NOT NULL DEFAULT 0, estimated_cost_usd double precision NOT NULL DEFAULT 0,
    actual_cost_usd double precision NOT NULL DEFAULT 0, cost_status text, cost_source text,
    first_seen double precision, last_seen double precision,
    PRIMARY KEY(session_id,model,billing_provider,billing_base_url,billing_mode,task)
);
CREATE TABLE IF NOT EXISTS async_delegations (
    delegation_id text PRIMARY KEY, origin_session text NOT NULL, origin_ui_session_id text NOT NULL,
    parent_session_id text, state text NOT NULL, dispatched_at double precision NOT NULL,
    updated_at double precision NOT NULL, completed_at double precision, delivery_state text NOT NULL DEFAULT 'pending',
    delivery_attempts integer NOT NULL DEFAULT 0, owner_pid bigint, owner_started_at bigint,
    task_json text NOT NULL, origin_session_id text NOT NULL DEFAULT '', event_json text, result_json text,
    delivered_at double precision, delivery_claim text, delivery_claimed_at double precision,
    owner_execution_id text
);
ALTER TABLE async_delegations ADD COLUMN IF NOT EXISTS owner_execution_id text;
CREATE TABLE IF NOT EXISTS delivery_obligations (
    obligation_id text PRIMARY KEY, session_key text NOT NULL, platform text NOT NULL, chat_id text NOT NULL,
    thread_id text, content text NOT NULL, state text NOT NULL, attempts integer NOT NULL DEFAULT 0,
    created_at double precision NOT NULL, updated_at double precision NOT NULL, owner_pid bigint,
    owner_started_at bigint, last_error text, adapter_profile text NOT NULL DEFAULT 'default'
);
CREATE TABLE IF NOT EXISTS resumable_subagents (
    subagent_id text PRIMARY KEY, state text NOT NULL, pinned boolean NOT NULL DEFAULT false, stop_cause text,
    owner_pid bigint, owner_started_at bigint, record_json text NOT NULL, created_at double precision NOT NULL,
    updated_at double precision NOT NULL, expires_at double precision
);
CREATE TABLE IF NOT EXISTS session_retirements (
    session_id text PRIMARY KEY, expires boolean NOT NULL DEFAULT false
);
CREATE TABLE IF NOT EXISTS messages (
    id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY, session_id text NOT NULL REFERENCES sessions(id) ON DELETE RESTRICT,
    role text NOT NULL, content_json text NOT NULL, timestamp double precision NOT NULL,
    tool_calls_json text, tool_name text, tool_call_id text, display_kind text, display_metadata_json text, api_content text,
    message_uid text, absorbed_message_uids text, db_row_snapshot text,
    compressed_summary boolean NOT NULL DEFAULT false, active boolean NOT NULL DEFAULT true,
    compacted boolean NOT NULL DEFAULT false, finish_reason text
);
CREATE TABLE IF NOT EXISTS conversation_generations (
    source text NOT NULL, session_key text NOT NULL, generation bigint NOT NULL CHECK (generation > 0),
    PRIMARY KEY(source, session_key)
);
ALTER TABLE messages ADD COLUMN IF NOT EXISTS api_content text;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS message_uid text;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS absorbed_message_uids text;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS db_row_snapshot text;
CREATE TABLE IF NOT EXISTS retired_media_candidates (
    kind text NOT NULL CHECK (kind IN ('media','spillover')), candidate_key text NOT NULL, value_json text NOT NULL,
    PRIMARY KEY(kind,candidate_key)
);
CREATE INDEX IF NOT EXISTS session_admissions_fifo
    ON session_admissions(target_session_id, seq);
"""


def provider_owned_tables() -> tuple[str, ...]:
    """Tables this schema slice provisions and is allowed to access."""
    return tuple(re.findall(r"CREATE TABLE IF NOT EXISTS ([a-z_]+)", SCHEMA_SQL))


def provision_scope(dsn: str, scope: PostgreSQLScope, *, app_role: str | None = None) -> None:
    """Migration-owner operation for an isolated already-authorized scope."""
    import psycopg
    from psycopg import sql

    if not re.fullmatch(r"hermes_[0-9a-f]{40}", scope.schema):
        raise ValueError("invalid governed PostgreSQL schema")
    with psycopg.connect(dsn) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(scope.schema)))
        connection.execute(sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(sql.Identifier(scope.schema)))
        if connection.execute(
            "SELECT to_regclass(%s) IS NOT NULL", (f"{scope.schema}.runtime_authority",),
        ).fetchone()[0]:
            if connection.execute(
                "SELECT to_regclass(%s) IS NOT NULL", (f"{scope.schema}.runtime_epoch",),
            ).fetchone()[0]:
                raise ValueError("conflicting PostgreSQL authority epoch tables")
            connection.execute(sql.SQL("ALTER TABLE {} RENAME TO runtime_epoch").format(
                sql.Identifier(scope.schema, "runtime_authority"),
            ))
        connection.execute(SCHEMA_SQL)
        connection.execute(
            "INSERT INTO scope_binding VALUES (1,%s,%s,%s,3) ON CONFLICT (singleton) DO NOTHING", scope.identity,
        )
        row = connection.execute(
            "SELECT tenant_id,workspace_id,source_store_id,native_schema_version FROM scope_binding"
        ).fetchone()
        if tuple(row) != (*scope.identity, 3):
            raise ValueError("governed PostgreSQL scope binding conflict")
        if app_role is not None:
            role = sql.Identifier(app_role)
            schema = sql.Identifier(scope.schema)
            connection.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(schema, role))
            grants = {
                "scope_binding": "SELECT",
                "runtime_epoch": "SELECT, INSERT, UPDATE",
                "sessions": "SELECT, INSERT, UPDATE",
                "session_admissions": "SELECT, INSERT, UPDATE",
                "worker_executions": "SELECT, INSERT, UPDATE",
                "worker_receipts": "SELECT, INSERT, UPDATE",
                "session_mutation_receipts": "SELECT, INSERT",
                "state_meta": "SELECT, INSERT, UPDATE, DELETE",
                "gateway_routing": "SELECT, INSERT, UPDATE, DELETE",
                "session_turn_leases": "SELECT, INSERT, UPDATE, DELETE",
                "compression_locks": "SELECT, INSERT, UPDATE, DELETE",
                "gateway_hygiene_state": "SELECT, INSERT, UPDATE, DELETE",
                "async_delegations": "SELECT, INSERT, UPDATE, DELETE",
                "delivery_obligations": "SELECT, INSERT, UPDATE, DELETE",
                "resumable_subagents": "SELECT, INSERT, UPDATE, DELETE",
                "session_model_usage": "SELECT, INSERT, UPDATE, DELETE",
                "session_retirements": "SELECT, INSERT, UPDATE",
                "messages": "SELECT, INSERT, UPDATE, DELETE",
                "conversation_generations": "SELECT, INSERT, UPDATE",
                "retired_media_candidates": "SELECT, INSERT, DELETE",
            }
            for table, privileges in grants.items():
                connection.execute(sql.SQL("GRANT {} ON {} TO {}").format(
                    sql.SQL(privileges), sql.Identifier(scope.schema, table), role,
                ))
            connection.execute(sql.SQL("GRANT USAGE ON ALL SEQUENCES IN SCHEMA {} TO {}").format(schema, role))

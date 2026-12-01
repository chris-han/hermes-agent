"""Allow the protected Application to check current task authority by scope."""

import os

from psycopg import sql
from psycopg.errors import InsufficientPrivilege, UndefinedTable

from agents.model_gateway.account_sync_store import self_account_query


def split_inference():
    return os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") == "1"


def install_task_authority(connection, *, application_role, billing_schema):
    """Run through the canonical migration owner, in its existing transaction."""
    if connection.execute("SELECT current_setting('is_superuser')").fetchone()[0] != "off":
        raise ValueError("Task authority must be owned by the canonical non-superuser migration role")
    subject_accounts = self_account_query(billing_schema, schema_parameter=sql.Literal(billing_schema),
                                          user_parameter=sql.SQL("g.user_id"))
    connection.execute(sql.SQL("""
        CREATE OR REPLACE VIEW semantier_identity.task_invocation_scope
        WITH (security_barrier = true) AS
            SELECT b.user_id, b.workspace_id, g.organization_id, contract.workspace_root,
                (SELECT CASE WHEN count(*) = 1 AND bool_and(
                    a.organization_id = g.organization_id AND a.binding_valid
                ) THEN min(a.account_id) END
                FROM ({}) AS a) AS canonical_account_id
            FROM semantier_gateway.grants g
            JOIN semantier_identity.workspace_runtime_bindings b USING (user_id)
            CROSS JOIN semantier_identity.workspace_provisioning_contract contract
            WHERE contract.singleton = 1 AND g.permissions ? 'model:invoke' AND EXISTS (
                SELECT 1 FROM semantier_gateway.account_access x
                WHERE x.user_id = g.user_id AND x.organization_id = g.organization_id AND x.status = 'ACTIVE'
            )
    """).format(subject_accounts))
    connection.execute("REVOKE ALL ON semantier_identity.task_invocation_scope FROM PUBLIC")
    connection.execute(sql.SQL("GRANT SELECT ON semantier_identity.task_invocation_scope TO {}").format(
        sql.Identifier(application_role)))


def task_invocation_scope(connection, context, *, account_id=None):
    """Read the current scope for an already verified Application context."""
    try:
        return connection.execute(
            """SELECT workspace_root FROM semantier_identity.task_invocation_scope
                WHERE user_id=%s AND workspace_id=%s AND organization_id=%s
                  AND (%s::text IS NULL OR canonical_account_id=%s)""",
            (context.user_id, context.workspace_id, context.organization_id, account_id, account_id),
        ).fetchone()
    except (UndefinedTable, InsufficientPrivilege) as exc:
        from fastapi import HTTPException

        raise HTTPException(503, "Protected task authority is unavailable") from exc

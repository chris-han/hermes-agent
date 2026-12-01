"""Opt-in development transaction fence; not a Project authority or grant."""
import os

from storage.hosted_postgres import enabled, in_transaction, is_postgres


def project_fence_enabled() -> bool:
    value = os.environ.get("SEMANTIER_PROJECT_CONTINUITY_DEV_FENCE", "0")
    if value not in {"0", "1"}:
        raise RuntimeError("invalid project continuity development fence setting")
    if value == "1" and os.environ.get("SEMANTIER_ENVIRONMENT") != "development":
        raise RuntimeError("project continuity fence requires development environment")
    return value == "1"


def require_project_fence() -> None:
    if not project_fence_enabled():
        raise RuntimeError("project continuity fence is disabled")
    if not enabled():
        raise RuntimeError("project continuity fence requires PostgreSQL")


def acquire_project_fence(connection, organization_id: str) -> None:
    require_project_fence()
    if not is_postgres(connection) or not in_transaction(connection):
        raise RuntimeError("project continuity fence requires an active PostgreSQL transaction")
    if not isinstance(organization_id, str) or not organization_id or not organization_id.isascii():
        raise ValueError("project continuity fence requires an ASCII organization scope")
    isolation_row = connection.execute(
        "SELECT current_setting('transaction_isolation') AS isolation"
    ).fetchone()
    isolation = isolation_row["isolation"] if isinstance(isolation_row, dict) else isolation_row[0]
    if isolation != "read committed":
        raise RuntimeError("project continuity fence requires READ COMMITTED isolation")
    connection.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
        ("semantier:project-continuity:v1:" + organization_id,),
    )

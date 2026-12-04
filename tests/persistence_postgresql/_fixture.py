"""Task-owned PostgreSQL fixture helpers shared by the real-provider suites."""

from __future__ import annotations


def clear_task_schemas(migration_dsn: str, expected_database: str) -> None:
    """Clear only native test schemas in the explicitly named disposable task database."""
    import psycopg
    from psycopg import sql
    import pytest

    with psycopg.connect(migration_dsn) as connection:
        actual_database = connection.execute("SELECT current_database()").fetchone()[0]
        if actual_database != expected_database or not actual_database.startswith("hermes_authlife_"):
            pytest.fail("PostgreSQL fixture must target its named disposable Hermes task database")
        schemas = connection.execute(
            "SELECT nspname FROM pg_catalog.pg_namespace "
            "WHERE left(nspname, 7) = 'hermes_' OR nspname = 'semantier_identity'"
        ).fetchall()
        for (schema_name,) in schemas:
            connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name))
            )

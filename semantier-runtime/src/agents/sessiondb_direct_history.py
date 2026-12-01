"""Authorized native history reads under a single signed transcript lease."""

from .sessiondb_dev_execution import require_no_pending_api_continuation
from .sessiondb_principal import VerifiedPostgreSQLSessionDB


def read_with_continuation(context, selected, read):
    """Read in process and verify transcript and continuation roles before return.

    The continuation table belongs to a separate SQL login. Give that login
    the same transaction snapshot without exporting either credential to a
    child process, then check both logins against the current catalog.
    """
    pair = selected._history_role_pair
    if not pair or selected._expected_role != pair[1]:
        raise PermissionError("independent history reader required")
    with selected.workspace_read_batch() as connection:
        pin = connection.execute(
            "SELECT pg_catalog.pg_export_snapshot() AS snapshot, "
            "pg_catalog.to_regrole(pg_catalog.quote_ident(current_user))::oid AS role_oid"
        ).fetchone()
        result, lineage = read()
        if result is None:
            return None
        original_role = require_no_pending_api_continuation(
            context, selected, lineage, snapshot=pin["snapshot"],
        )
        if original_role != require_no_pending_api_continuation(context, selected, lineage):
            raise PermissionError("scoped continuation principal changed")
        # A repeatable-read catalog can predate privilege or principal changes.
        # Keep the existing authentication lease during this independent read.
        with VerifiedPostgreSQLSessionDB(
            selected._dsn, selected.scope, home=selected.home, expected_role=selected._expected_role,
            expected_database=selected._expected_database, require_development_genesis=True,
            read_only=True, history_role_pair=pair, expected_role_oid=pin["role_oid"],
        ):
            return result

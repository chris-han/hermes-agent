"""SQLite-RPC v0.1 connection seam for the native Coordination Association store."""
from __future__ import annotations

import sqlite3
from urllib.parse import urlsplit


class _NamedRows:
    def __init__(self, cursor):
        self.cursor = cursor
        self.lastrowid = cursor.lastrowid

    def fetchone(self):
        row = self.cursor.fetchone()
        return None if row is None else dict(zip(self.cursor.description, row, strict=True))

    def fetchall(self):
        return [dict(zip(self.cursor.description, row, strict=True)) for row in self.cursor.fetchall()]


class _CoordinationConnection:
    def __init__(self, connection):
        self.connection = connection
        self._outcome_unknown = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # The owner already commits/rolls back its own unit of work.
        self.connection.close()

    def execute(self, sql, parameters=None):
        from sqlite_rpc.errors import ConstraintError, SqliteRpcError, UncertainCommit

        command = sql.strip().upper()
        if command == "COMMIT":
            # The released protocol attaches UncertainCommit only to the dedicated
            # commit operation, not to an arbitrary SQL statement.
            try:
                self.connection.commit()
            except UncertainCommit:
                self._outcome_unknown = True
                raise
            return None
        if command == "ROLLBACK":
            if not self._outcome_unknown:
                try:
                    self.connection.rollback()
                except SqliteRpcError:
                    # Rollback here is cleanup for the original failed operation.
                    # Never replace that classification with a dead connection.
                    pass
            return None
        try:
            return _NamedRows(self.connection.execute(sql, parameters))
        except ConstraintError as exc:
            raise sqlite3.IntegrityError(str(exc)) from exc


def connect_local_coordination(endpoint: str, credential: str | None) -> _CoordinationConnection:
    address = urlsplit(endpoint)
    if (address.scheme != "sqlite-rpc" or address.hostname != "127.0.0.1"
            or not address.port or address.username is not None
            or address.path or address.query or address.fragment):
        raise ValueError("COORDINATION_SQLITE_RPC_REQUIRES_EXPLICIT_LOOPBACK_ENDPOINT")
    if not credential:
        raise ValueError("COORDINATION_SQLITE_RPC_CREDENTIAL_REQUIRED")
    try:
        from sqlite_rpc import connect
    except ModuleNotFoundError as error:
        if error.name != "sqlite_rpc":
            raise
        raise ValueError("COORDINATION_SQLITE_RPC_PACKAGE_NOT_INSTALLED") from error
    connection = connect(endpoint, credential)
    try:
        # The server owns its connection policy. A set-form PRAGMA opens
        # an implicit transaction over v0.1.0 and would obscure Work's BEGIN.
        cursor = connection.execute("PRAGMA busy_timeout")
        try:
            if cursor.fetchone() != (30000,):
                raise ValueError("COORDINATION_SQLITE_RPC_EXPECTS_30000MS_BUSY_TIMEOUT")
        finally:
            cursor.close()
        if connection.in_transaction:
            raise ValueError("COORDINATION_SQLITE_RPC_EXPECTED_IDLE_CONNECTION")
    except BaseException:
        connection.close()
        raise
    return _CoordinationConnection(connection)

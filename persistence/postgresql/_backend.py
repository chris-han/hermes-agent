from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Optional

from persistence import ProfileScope
from persistence.core.admin import AdminUnsupported


class PostgreSQLBackend:
    """Backend assembly for already-provisioned governed PostgreSQL scopes."""

    def __init__(self, stores: Mapping[str, Path], *, read_only: bool = False,
                 read_patience_s: Optional[float] = None, check_drift: bool = False) -> None:
        self._stores = dict(stores)
        self._read_only = read_only
        self._read_patience_s = read_patience_s
        self._check_drift = check_drift
        self._closed = False

    def open(self, scope: ProfileScope):
        if self._closed:
            raise RuntimeError("PostgreSQL persistence backend is closed")
        dsn = os.environ.get("HERMES_DATABASE_URL", "").strip()
        if not dsn:
            raise ValueError("HERMES_DATABASE_URL required for PostgreSQL persistence")
        from ._store import PostgreSQLStore

        return PostgreSQLStore(dsn=dsn, scope=scope, read_only=self._read_only,
                               read_patience_s=self._read_patience_s, check_drift=self._check_drift)

    def open_store_admin(self, target, *, read_only: bool = True):
        return AdminUnsupported()

    def open_profile_repair(self, scope, *, read_only: bool):
        return AdminUnsupported()

    def reopen(self) -> None:
        if self._closed:
            raise RuntimeError("PostgreSQL persistence backend is closed")

    def close(self) -> None:
        self._closed = True

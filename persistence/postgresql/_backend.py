from __future__ import annotations

import os
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from persistence import IsolationUnsupported, PersistenceCapabilities, ProfileScope, ScopePinRefused
from persistence.core.admin import AdminUnsupported
from persistence.core.context import StorePin, bound_store_pin

from .migration import PostgreSQLScope


class PostgreSQLBackend:
    """Backend assembly for already-provisioned governed PostgreSQL scopes."""

    def __init__(self, stores: Mapping[str, Path], *, read_only: bool = False,
                 read_patience_s: Optional[float] = None, check_drift: bool = False,
                 scope_resolver: Optional[Callable[[ProfileScope], PostgreSQLScope]] = None,
                 pinned_resolver: Optional[Callable[[StorePin], AbstractContextManager[tuple[PostgreSQLScope, str, Callable[[Any], None]]]]] = None) -> None:
        self._stores = dict(stores)
        self._read_only = read_only
        self._read_patience_s = read_patience_s
        self._check_drift = check_drift
        self._scope_resolver = scope_resolver
        self._pinned_resolver = pinned_resolver
        self._closed = False
        self._stores = []
        self.capabilities = PersistenceCapabilities(
            full_text_search=False, substring_search=False, transactional_claims=False,
            cross_process=True, remote=True, reopen_durability=True, authority_fences=True,
            durable_admissions=True, receipted_writes=False, physical_admin=False, scope_pinning=False,
        )

    def open(self, scope: ProfileScope):
        if self._closed:
            raise RuntimeError("PostgreSQL persistence backend is closed")
        if scope.pin != bound_store_pin():
            raise ScopePinRefused("PostgreSQL scope does not match the bound StorePin")
        revalidate = nullcontext
        if scope.pin is not None:
            if self._pinned_resolver is None:
                raise ScopePinRefused("PostgreSQL provider requires a governed StorePin resolver")
            with self._pinned_resolver(scope.pin) as selection:
                governed_scope, dsn, _ = selection
            if governed_scope.tenant_id != scope.pin.tenant:
                raise ScopePinRefused("PostgreSQL store belongs to another tenant")

            @contextmanager
            def revalidate():
                with self._pinned_resolver(scope.pin) as current:
                    if current[:2] != selection[:2]:
                        raise ScopePinRefused("PostgreSQL StorePin binding or credential changed")
                    yield current[2]

        else:
            if self._scope_resolver is None:
                raise ValueError("Semantier PostgreSQL scope resolver required; paths do not authorize a database scope")
            governed_scope = self._scope_resolver(scope)
            dsn = os.environ.get("HERMES_DATABASE_URL", "").strip()
        if not dsn:
            raise ValueError("HERMES_DATABASE_URL required for PostgreSQL persistence")
        from ._store import PostgreSQLStore

        store = PostgreSQLStore(dsn=dsn, scope=scope, governed_scope=governed_scope, read_only=self._read_only,
                                read_patience_s=self._read_patience_s, check_drift=self._check_drift,
                                revalidate=revalidate)
        self._stores.append(store)
        return store

    def open_store_admin(self, target, *, read_only: bool = True):
        return AdminUnsupported()

    def open_profile_repair(self, scope, *, read_only: bool):
        return AdminUnsupported()

    def assert_isolating(self) -> None:
        raise IsolationUnsupported("PostgreSQL provider does not yet establish hosted StorePin isolation")

    def reopen(self) -> None:
        if self._closed:
            raise RuntimeError("PostgreSQL persistence backend is closed")

    def close(self) -> None:
        self._closed = True
        for store in self._stores:
            store.close()

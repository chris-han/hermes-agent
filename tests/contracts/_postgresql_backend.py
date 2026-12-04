"""The selected native PostgreSQL provider over the disposable contract scopes."""

from __future__ import annotations

import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Sequence

from persistence import ProfileScope
from tests.persistence_postgresql._fixture import clear_task_schemas


class _ContractBackend:
    def __init__(self, backend) -> None:
        self._backend = backend
        self.capabilities = backend.capabilities
        self._stores = []

    def open(self, scope: ProfileScope):
        store = self._backend.open(scope)
        # Match the SQLite/reference contract seams for local policy receipt
        # setup. These are fixture hooks; runtime clients do not call them.
        store.owner_profile = scope.name
        def seed_local_receipt(session_id, receipt):
            from persistence.core.canonical import canonical_json
            with store._write() as connection:
                connection.execute(
                    "INSERT INTO state_meta(key,value) VALUES(%s,%s) "
                    "ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value",
                    ("gateway.local_policy.v1:" + str(session_id), canonical_json(dict(receipt))),
                )
        store.runtime.seed_local_receipt = seed_local_receipt
        self._stores.append(store)
        return store

    def begin_epoch(self, scope: ProfileScope, instance_id: str) -> int:
        return self.open(scope).runtime.begin_epoch(instance_id=instance_id)

    def reopen(self) -> None:
        self._backend.reopen()

    def open_store_admin(self, target, *, read_only: bool = True):
        return self._backend.open_store_admin(target, read_only=read_only)

    def open_profile_repair(self, scope, *, read_only: bool):
        return self._backend.open_profile_repair(scope, read_only=read_only)

    def assert_isolating(self) -> None:
        return self._backend.assert_isolating()

    def close(self) -> None:
        for store in self._stores:
            executor = getattr(store, "executor", None)
            if executor is not None:
                executor.shutdown(wait=True)
        self._backend.close()


@contextmanager
def _open_postgresql_backend(scopes: Sequence[ProfileScope]) -> Iterator[_ContractBackend]:
    fixture_path = os.environ.get("HERMES_PG_TEST_FIXTURE")
    if not fixture_path:
        raise RuntimeError("HERMES_PG_TEST_FIXTURE is required for the PostgreSQL contract backend")
    fixture = json.loads(Path(fixture_path).read_text())
    migration_dsn = fixture["dsns"]["semantier_migrate"]
    app_dsn = fixture["dsns"]["semantier_app"]
    expected_database = fixture["task_database"]
    clear_task_schemas(migration_dsn, expected_database)

    from persistence.postgresql.migration import PostgreSQLScope, provision_scope
    from plugins.persistence import backend_factory

    run_id = uuid.uuid4().hex
    scope_map = {}
    for scope in scopes:
        governed = PostgreSQLScope(
            tenant_id=f"contract-{run_id}-{scope.name}",
            workspace_id="contract-workspace",
            source_store_id=f"contract-{run_id}-{scope.name}",
        )
        provision_scope(migration_dsn, governed, app_role=fixture["app_role"])
        key = str(Path(scope.profile_dir).expanduser().resolve())
        mapping = {
            "tenant_id": governed.tenant_id,
            "workspace_id": governed.workspace_id,
            "source_store_id": governed.source_store_id,
        }
        scope_map[key] = mapping
        # Fake contract homes need not exist on disk; preserve their literal key
        # alongside the normalized form used by the provider resolver.
        scope_map[str(scope.profile_dir)] = mapping

    previous = {key: os.environ.get(key) for key in ("HERMES_DATABASE_URL", "HERMES_STATE_SCOPE_MAP")}
    os.environ["HERMES_DATABASE_URL"] = app_dsn
    os.environ["HERMES_STATE_SCOPE_MAP"] = json.dumps(scope_map)
    backend = None
    contract_backend = None
    try:
        # Resolve through the same trusted native provider registry used by production assembly.
        factory = backend_factory("postgresql")
        backend = factory({}, settings={}, read_only=False, read_patience_s=None, check_drift=False)
        contract_backend = _ContractBackend(backend)
        yield contract_backend
    finally:
        if contract_backend is not None:
            contract_backend.close()
        elif backend is not None:
            backend.close()
        clear_task_schemas(migration_dsn, expected_database)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def register(register_backend: Callable[..., None], scopes: Sequence[ProfileScope]) -> None:
    """Opt in only when an explicit disposable task fixture is configured."""
    fixture_path = os.environ.get("HERMES_PG_TEST_FIXTURE")
    if fixture_path and Path(fixture_path).is_file():
        register_backend("postgresql", lambda: _open_postgresql_backend(scopes))

import json
from pathlib import Path

import pytest


def test_postgresql_provider_is_native_and_never_falls_back_to_sqlite(monkeypatch, tmp_path: Path):
    import persistence_assembly as assembly

    observed = {}

    class Backend:
        def __init__(self, stores, **kwargs):
            observed.update(stores=stores, kwargs=kwargs)

    monkeypatch.setattr("persistence.postgresql.PostgreSQLBackend", Backend)
    backend = assembly._assemble(
        "postgresql", {"profile-key": tmp_path / "state.db"}, read_only=True,
        read_patience_s=1.5, check_drift=True,
    )

    assert isinstance(backend, Backend)
    assert observed["stores"] == {"profile-key": tmp_path / "state.db"}
    assert observed["kwargs"]["read_only"] is True
    assert observed["kwargs"]["read_patience_s"] == 1.5
    assert callable(observed["kwargs"]["scope_resolver"])
    from plugins.persistence import resolve
    assert resolve("postgresql") == "postgresql"


def test_postgresql_provider_requires_explicit_database_url(monkeypatch, tmp_path: Path):
    from persistence import ProfileScope
    from persistence.postgresql import PostgreSQLBackend
    from persistence.postgresql.migration import PostgreSQLScope

    monkeypatch.delenv("HERMES_DATABASE_URL", raising=False)
    scope = ProfileScope(profile_dir=tmp_path, name="named-worker")
    backend = PostgreSQLBackend({scope.hermes_home_key: tmp_path / "state.db"},
                                scope_resolver=lambda _: PostgreSQLScope("tenant", "workspace", "store"))

    with pytest.raises(ValueError, match="HERMES_DATABASE_URL required"):
        backend.open(scope)


def test_selected_core_store_does_not_claim_full_gateway_protocol(monkeypatch, tmp_path: Path):
    """The partial provider must not masquerade as a connected Gateway store."""
    from persistence import ProfileScope
    from persistence.core.backend import PersistenceStore
    from persistence.postgresql import PostgreSQLBackend
    from persistence.postgresql.migration import PostgreSQLScope

    monkeypatch.setenv("HERMES_DATABASE_URL", "postgresql://fixture.invalid/database")
    scope = ProfileScope(profile_dir=tmp_path, name="named-worker")
    monkeypatch.setenv("HERMES_STATE_SCOPE_MAP", json.dumps({str(tmp_path.resolve()): {
        "tenant_id": "tenant-dev", "workspace_id": "workspace-dev", "source_store_id": "provider-test",
    }}))
    store = PostgreSQLBackend(
        {scope.hermes_home_key: tmp_path / "state.db"},
        scope_resolver=lambda _: PostgreSQLScope("tenant-dev", "workspace-dev", "provider-test"),
    ).open(scope)

    # The backend refuses before constructing an unscoped store. The full protocol additionally
    # requires worker_executions and the other named repositories; this candidate does not expose
    # them and therefore cannot be represented as connected Gateway conformance evidence.
    assert "worker_executions" in PersistenceStore.__annotations__
    assert not isinstance(store, PersistenceStore)
    assert not store.capabilities.scope_pinning
    # Durable admission and receipt lifecycle are independently qualified; they do
    # not imply the complete Gateway protocol or hosted scope pinning.
    assert store.capabilities.durable_admissions
    assert store.capabilities.receipted_writes


def test_hosted_pin_is_refused_before_path_or_database_scope_resolution(monkeypatch, tmp_path):
    from persistence import ProfileScope, ScopePinRefused, StorePin
    from persistence.postgresql import PostgreSQLBackend

    scope = ProfileScope(profile_dir=tmp_path, name="hosted", pin=StorePin("tenant", "agent"))
    backend = PostgreSQLBackend({})
    with pytest.raises(ScopePinRefused, match="StorePin"):
        backend.open(scope)


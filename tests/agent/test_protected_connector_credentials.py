"""Existing encrypted Vault, synthetic active native authority; no provider network."""
from dataclasses import dataclass, replace
import os
from types import ModuleType
import sys

import pytest

from agent.protected_connector_credentials import (
    NativeCredentialEdit, NativeCredentialObservation, ProtectedConnectorCredentials, RegisteredConnectorIssuer,
)
from agent.vault_store import VaultStore


@dataclass(frozen=True)
class Selection:
    plugin_id: str = "fixture/plugin"
    release_version: str = "0.1.0"
    package_ref: str = "1"*40
    content_hash: str = "2"*64
    generation: str = "generation"
    operation: str = "fixture.settings"

    def subject(self):
        return "actor", "workspace", "org"


@pytest.fixture
def private_vault(tmp_path, monkeypatch):
    if os.name != "nt":
        yield VaultStore(tmp_path / "vault")
        return

    from hermes_cli.config_home import create_desktop_owned_directory
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home = tmp_path / "private"
    create_desktop_owned_directory(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("SEMANTIER_MANAGED_RUNTIME", "1")
    token = set_hermes_home_override(str(home))
    try:
        store = VaultStore()
        create_desktop_owned_directory(store._base)
        with store._locked():
            store._write_all([])
        assert store.windows_publishing_preflight("default")
        yield store
    finally:
        reset_hermes_home_override(token)


def fixture(vault, monkeypatch):
    selection, active = [Selection()], object()
    partition = {"actor": "actor", "workspace": "workspace", "organization": "org",
                 "adapter": selection[0].plugin_id, "version": selection[0].release_version,
                 "package_ref": selection[0].package_ref, "tree": selection[0].content_hash,
                 "generation": selection[0].generation, "profile": "default", "connection": "fixture",
                 "entry": "3"*64}
    live, revision, cut = [True], [None], [None]
    edits = [NativeCredentialEdit("set", {"fixture": "value"})]
    calls = []

    def require(handle):
        if handle is not active or not live[0]:
            raise PermissionError
        return selection[0]

    def issue(pair, context, final):
        assert context == "fixture-provider" and pair == {"fixture": "value"}
        if cut[0]:
            cut[0]()
        final()
        calls.append("issued")
        return {"opaque_test_outcome": "safe"}

    issuer = RegisteredConnectorIssuer(lambda pair, context: pair == {"fixture": "value"}
                                      and context == "fixture-provider", issue, "fixture.settings")
    module = ModuleType("agents.native_protected_operation")
    module.require_current_native_operation = require
    module.current_native_credential_issuer = lambda handle: (require(handle), issuer)[1]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    owner = ProtectedConnectorCredentials(vault, current_binding=lambda _: NativeCredentialObservation(
        partition, revision[0], "fixture-provider"),
        settings_observation=lambda _: edits[0])
    result = owner.edit_current(active)
    assert result["status"] == "set"
    revision[0] = result["revision"]
    return owner, active, selection, partition, live, revision, cut, calls, vault


def test_encrypted_vault_no_generic_raw_secret_exposure_and_revoke(private_vault, monkeypatch):
    owner, active, sel, partition, live, rev, cut, calls, vault = fixture(private_vault, monkeypatch)
    assert not vault.list_items()
    sel[0] = replace(sel[0], operation="fixture.effect")
    assert owner.current_pair(active, partition, rev[0]) is None
    assert owner.current_pair(active, partition, rev[0], issue=True) == {"opaque_test_outcome": "safe"}
    assert calls == ["issued"]
    cut[0] = lambda: live.__setitem__(0, False)
    with pytest.raises(PermissionError):
        owner.current_pair(active, partition, rev[0], issue=True)
    assert calls == ["issued"]


def test_foreign_partition_or_stale_revision_never_issues(private_vault, monkeypatch):
    owner, active, sel, partition, _live, rev, _cut, calls, _ = fixture(private_vault, monkeypatch)
    sel[0] = replace(sel[0], operation="fixture.effect")
    for bad_partition, bad_revision in (({**partition, "actor": "foreign"}, rev[0]),
                                        (partition, "native_pair_" + "4"*32)):
        with pytest.raises(PermissionError):
            owner.current_pair(active, bad_partition, bad_revision, issue=True)
    assert not calls


@pytest.mark.parametrize("entry", ["current_pair", "edit_current"])
def test_provider_failure_retains_no_exception_with_secret_material(private_vault, monkeypatch, entry):
    owner, active, _, partition, _, revisions, _, calls, _ = fixture(private_vault, monkeypatch)

    class PrivateProviderFailure(Exception):
        pass

    def unavailable(_active):
        raise PrivateProviderFailure("sensitive fixture detail")

    monkeypatch.setattr(owner, "_binding", unavailable)
    args = (active, partition, revisions[0]) if entry == "current_pair" else (active,)
    with pytest.raises(PermissionError, match="^PROTECTED_CONNECTOR_CREDENTIAL_UNAVAILABLE$") as denied:
        getattr(owner, entry)(*args)
    assert denied.value.__context__ is None
    assert denied.value.__cause__ is None
    assert not calls

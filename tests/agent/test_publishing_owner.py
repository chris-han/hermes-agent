"""File authority controls. Policy inputs below are symbolic, not Windows identities."""

import os

import pytest

from agent.vault_store import VaultStore


def test_no_implicit_windows_proof(tmp_path):
    store = VaultStore(tmp_path / "vault")
    assert not store.windows_publishing_preflight("default")
    assert not store._base.exists()


@pytest.mark.parametrize(
    "owner,aces,expected",
    [
        ("owner", [("owner", 1), ("system", 1)], True),
        ("owner", [("owner", 1), ("admins", 1)], True),
        ("other", [("owner", 1)], False),
        ("owner", [("other", 1)], False),
        ("owner", [("owner", 1), ("other", 1)], False),
        ("owner", [], False),
        ("owner", [("owner", 0)], False),
    ],
)
def test_owner_allowlist_decision(owner, aces, expected):
    from agent.vault_store import _private_acl

    assert _private_acl("owner", owner, {"system", "admins"}, aces) is expected


@pytest.mark.skipif(
    os.name != "nt", reason="Requires real Windows security descriptors"
)
def test_native_windows_existing_profile(tmp_path, monkeypatch):
    from hermes_cli.config_home import create_desktop_owned_directory
    from hermes_constants import set_hermes_home_override, reset_hermes_home_override

    home = tmp_path / "profile-home"
    create_desktop_owned_directory(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    token = set_hermes_home_override(str(home))
    try:
        monkeypatch.setenv("SEMANTIER_MANAGED_RUNTIME", "1")
        store = VaultStore()
        assert store._base == home / "vault"
        create_desktop_owned_directory(store._base)
        for target in (store._vault_path, store._key_path, store._base / ".vault.lock"):
            target.write_bytes(b"synthetic inert bytes")
        assert not store.windows_publishing_preflight("other")
        assert store.windows_publishing_preflight("default")
        assert not store._private_publishing_files()
        os.link(store._key_path, home / "alias")
        assert not store.windows_publishing_preflight("default")
    finally:
        reset_hermes_home_override(token)


def test_official_windows_inheritance_requires_effective_private_owner():
    from agent.vault_store import _private_inheritance
    assert _private_inheritance("self", [("self", 3), ("system", 3)])
    for flags in [0, 1, 2, 7, 11]:
        assert not _private_inheritance("self", [("self", flags), ("system", 3)])


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows file handles and private NTFS")
def test_official_windows_replace_and_alias_refusal(tmp_path, monkeypatch):
    from hermes_cli.config_home import create_desktop_owned_directory
    from hermes_constants import set_hermes_home_override, reset_hermes_home_override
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
        with store._official_locked({"profile": "default"}):
            store._write_official([{"kind": "synthetic"}], "default")
        assert store._read_all() == [{"kind": "synthetic"}]
        os.link(store._vault_path, home / "alias")
        with pytest.raises(PermissionError):
            with store._official_locked({"profile": "default"}):
                pytest.fail("aliased vault accepted")
    finally:
        reset_hermes_home_override(token)

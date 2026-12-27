"""Synthetic canaries only. No gateway, login, network or real credential."""

from dataclasses import replace
import hashlib
import json
import os
import stat

import pytest

from agent import vault_store as vault


def fingerprint(label):
    return hashlib.sha256(label.encode()).hexdigest()


def pair(seed="first"):
    return "wx" + fingerprint(seed)[:16], fingerprint(seed + "-synthetic")[:32]


@pytest.fixture
def setup(tmp_path):
    if os.name != "posix":
        pytest.skip("POSIX private-file contract only")
    owner = vault.PublishingScope(
        "local",
        "profile",
        "actor",
        "org",
        "workspace",
        "wechat-official",
        "adapter",
        "1.0.0",
        fingerprint("tree"),
        "install",
    )
    return vault.VaultStore(tmp_path / "vault"), owner


def test_private_round_trip(setup, tmp_path, caplog, capsys):
    store, owner = setup
    assert store.publishing_status(owner) == "unset"
    app, secret = pair()
    assert store.set_publishing_pair(owner, app, secret) == "set"
    other = vault.VaultStore(tmp_path / "vault")
    assert other.publishing_status(owner) == "set"
    assert other.list_items() == [] and not other.has_items()
    (row,) = other._read_all()
    assert "secret" not in row and "identifier" not in row
    assert other.get_meta(row["id"]) is None
    assert not other.remove_item(row["id"])
    with pytest.raises(vault.VaultError) as error:
        other.resolve_secret(row["id"])
    login = other.add_item(
        "login",
        "sample",
        dict(identifier_type="username", identifier="user", password="dummy"),
        "https://example.invalid",
    )
    assert other.list_items() == [login]
    assert other.remove_item(login.id)
    assert store.publishing_status(owner) == "set"
    assert not (tmp_path / ".env").exists()
    out, err = capsys.readouterr()
    for value in (app, secret):
        assert value not in caplog.text + out + err + str(error.value) + json.dumps(
            login.to_dict()
        )
        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert value.encode() not in path.read_bytes()
    if os.name == "posix":
        for path in (store._key_path, store._vault_path):
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert store.clear_publishing_pair(owner) == "unset"
    assert not other._read_all()
    assert other.set_publishing_pair(owner, *pair("restored")) == "set"
    assert store.publishing_status(owner) == "set"


@pytest.mark.parametrize(
    "field",
    [
        "connection",
        "profile",
        "actor",
        "organization",
        "workspace",
        "platform",
        "adapter",
        "version",
        "tree",
        "generation",
    ],
)
def test_scope_isolation(setup, field):
    store, owner = setup
    assert store.set_publishing_pair(owner, *pair()) == "set"
    foreign = replace(owner, **{field: fingerprint("other")})
    assert store.publishing_status(foreign) in ("unset", "unavailable")
    assert store.clear_publishing_pair(foreign) in ("unset", "unavailable")
    assert store.publishing_status(owner) == "set"
    assert (
        store.set_publishing_pair(replace(owner, **{field: ""}), *pair())
        == "unavailable"
    )


@pytest.mark.parametrize(
    "bad",
    [
        ("", pair()[1]),
        (pair()[0], ""),
        (" ", "a"),
        ("wrong", pair()[1]),
        (pair()[0], "\n"),
        (None, 1),
    ],
)
def test_invalid_replacement_never_writes(setup, bad):
    store, owner = setup
    assert store.set_publishing_pair(owner, *pair()) == "set"
    frozen = store._vault_path.read_bytes()
    assert store.set_publishing_pair(owner, *bad) == "invalid"
    assert store._vault_path.read_bytes() == frozen
    assert store.publishing_status(owner) == "set"


def test_no_autofill_kind_and_safe_failure(setup, monkeypatch, caplog):
    store, owner = setup
    with pytest.raises(vault.VaultError):
        store.add_item("publishing_pair", "test", {})

    def failure(*args, **kwargs):
        raise OSError(pair()[1])

    monkeypatch.setattr(vault, "atomic_write_bytes", failure)
    assert store.set_publishing_pair(owner, *pair()) == "unavailable"
    assert pair()[1] not in caplog.text
    assert store.publishing_status(owner) == "unset"


def test_corrupt_or_ambiguous_private_record_fails_closed(setup):
    store, owner = setup
    assert store.set_publishing_pair(owner, *pair()) == "set"
    (row,) = store._read_all()
    store._write_all([dict(row, pair={"app_id": pair()[0]})])
    assert store.publishing_status(owner) == "invalid"
    store._write_all([row, row])
    assert store.publishing_status(owner) == "unavailable"
    assert store.clear_publishing_pair(owner) == "unavailable"
    assert store.set_publishing_pair(owner, *pair("different")) == "unavailable"


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and permission checks")
def test_shared_key_refused_before_decrypt(setup):
    store, owner = setup
    assert store.set_publishing_pair(owner, *pair()) == "set"
    store._key_path.chmod(0o640)
    assert store.publishing_status(owner) == "unavailable"
    assert store.clear_publishing_pair(owner) == "unavailable"


def test_replacement_error_preserves_prior_bytes(setup, monkeypatch):
    store, owner = setup
    assert store.set_publishing_pair(owner, *pair()) == "set"
    original = store._vault_path.read_bytes()

    def fail(*args, **kwargs):
        raise PermissionError(pair()[0])

    monkeypatch.setattr(vault, "atomic_write_bytes", fail)
    assert store.set_publishing_pair(owner, *pair("new")) == "unavailable"
    assert store._vault_path.read_bytes() == original


def test_browser_backend_cannot_resolve_pair(setup, monkeypatch):
    from agent.vault_backends import local

    store, owner = setup
    monkeypatch.setattr(local, "_store", lambda: store)
    store.set_publishing_pair(owner, *pair())
    (row,) = store._read_all()
    backend = local.LocalLoginBackend()
    assert not backend.list_items()
    assert backend.get_meta(row["id"]) is None
    with pytest.raises(vault.VaultError):
        backend.resolve_secret(row["id"])


def test_physical_scope_and_concurrent_pair_isolation(setup, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    store, owner = setup
    other = replace(owner, profile="other")
    with ThreadPoolExecutor(2) as pool:
        jobs = [
            pool.submit(store.set_publishing_pair, target, *pair(seed))
            for target, seed in ((owner, "first"), (other, "second"))
        ]
        assert [job.result() for job in jobs] == ["set", "set"]
    assert store.clear_publishing_pair(owner) == "unset"
    assert store.publishing_status(other) == "set"
    assert vault.VaultStore(tmp_path / "separate").publishing_status(other) == "unset"
    assert store.set_publishing_pair(other, *pair("rotated")) == "set"
    assert len(store._read_all()) == 1
    assert store.list_items() == []


def test_linked_key_and_corrupt_ciphertext_denied(setup, tmp_path):
    store, owner = setup
    store.set_publishing_pair(owner, *pair())
    private = tmp_path / "key"
    store._key_path.rename(private)
    store._key_path.symlink_to(private)
    assert store.publishing_status(owner) == "unavailable"
    store._key_path.unlink()
    private.rename(store._key_path)
    store._vault_path.write_bytes(b"corrupted")
    assert store.publishing_status(owner) == "unavailable"
    assert store.set_publishing_pair(owner, *pair("new")) == "unavailable"
    assert store._vault_path.read_bytes() == b"corrupted"

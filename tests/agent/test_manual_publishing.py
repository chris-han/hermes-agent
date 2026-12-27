"""Private local controls only. No Windows, device, IPC, live account or provider."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest

from agent import vault_store as vault

pytestmark = pytest.mark.skipif(os.name != "posix", reason="isolated POSIX file tests")


def digest(label):
    return hashlib.sha256(label.encode()).hexdigest()


def pair():
    return "wx" + digest("synthetic-id")[:16], digest("synthetic-key")[:32]


@pytest.fixture
def manual(tmp_path):
    store = vault.VaultStore(tmp_path / "private")
    facts = dict(
        actor="fixture",
        organization="org",
        workspace="workspace",
        adapter="chris-han/semantier-skills/plugins/wechat_article_generation",
        generation="installed",
        tree=digest("package"),
        package_ref="b" * 40,
        entry=digest("entry"),
        version="0.6.1",
        platform="wechat-official",
        project="p_12345678",
        revision=1,
        continuity=digest("session"),
        purpose="publishing.wechat_official.setup",
    )

    def observe(nonce):
        return ("local", "default", dict(facts, nonce=nonce))

    return store, facts, observe


def test_manual_save(manual, tmp_path, caplog):
    store, _, observe = manual
    editor = store._manual_wechat_settings(observe)
    assert editor.status == "unset"
    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(lambda _: editor.save(*pair()), range(2)))
    assert sorted(outcomes) == ["set", "unavailable"]
    cold = vault.VaultStore(store._base)
    assert cold._manual_wechat_settings(observe).status == "set"
    assert cold.list_items() == []
    for value in pair():
        assert value not in caplog.text
        assert all(
            value.encode() not in p.read_bytes()
            for p in tmp_path.rglob("*")
            if p.is_file()
        )


@pytest.mark.parametrize(
    "key",
    [
        "actor",
        "organization",
        "workspace",
        "project",
        "revision",
        "continuity",
        "platform",
        "purpose",
        "adapter",
        "generation",
        "tree",
        "version",
        "package_ref",
        "entry",
    ],
)
def test_changed_binding_burns_edit(manual, key):
    store, facts, observe = manual
    editor = store._manual_wechat_settings(observe)
    old = facts[key]
    facts[key] = 2 if key == "revision" else digest("other")
    assert editor.save(*pair()) == "unavailable"
    facts[key] = old
    assert editor.save(*pair()) == "unavailable"
    assert store._manual_wechat_settings(observe).status == "unset"


@pytest.mark.parametrize(
    "case",
    ["cancel", "expiry", "revoke", "nonce", "target", "file", "unknown", "invalid"],
)
def test_interrupted_edit(manual, case, monkeypatch):
    store, _, observe = manual
    live = True

    def current(nonce):
        if not live:
            if case == "revoke":
                raise PermissionError
            if case == "nonce":
                return observe("0" * 64)
            if case == "target":
                return ("different", *observe(nonce)[1:])
        return observe(nonce)

    editor = store._manual_wechat_settings(current)
    live = False

    def lose_write_ack():
        write = store._write_all

        def lost(*args):
            write(*args)
            raise TimeoutError

        monkeypatch.setattr(store, "_write_all", lost)

    interrupt = {
        "cancel": editor.cancel,
        "expiry": lambda: monkeypatch.setattr(vault.time, "monotonic", lambda: editor._deadline),
        "file": lambda: store._base.chmod(0o755),
        "unknown": lose_write_ack,
    }.get(case)
    if interrupt:
        interrupt()
    if case == "invalid":
        assert editor.save("", "") == "invalid"
    else:
        assert editor.save(*pair()) == "unavailable"
    assert editor.save(*pair()) == "unavailable"
    if case != "file":
        assert store._manual_wechat_settings(observe).status == (
            "set" if case == "unknown" else "unset"
        )


def test_observer_failure_closes_without_disclosure(manual, caplog):
    store, _, observe = manual

    def failed(_nonce):
        raise RuntimeError("synthetic-observer-failure")

    editor = store._manual_wechat_settings(failed)
    assert editor.status == editor.save(*pair()) == "unavailable"
    assert store._manual_wechat_settings(observe).status == "unset"
    assert "synthetic-observer-failure" not in caplog.text


def test_other_edit_invalidates_target(manual):
    store, _, observe = manual
    first = store._manual_wechat_settings(observe)
    other = store._manual_wechat_settings(observe)
    assert other.save(*pair()) == "set"
    assert first.save(*pair()) == "unavailable"


@pytest.mark.parametrize("action", ["set", "clear", "status"])
def test_initial_snapshot_rejects_replacement_at_unlock(manual, monkeypatch, action):
    store, _, observe = manual
    other = vault.VaultStore(store._base)
    # Cover a different pair with the same status, and a first-time save.
    if action != "status":
        assert other._manual_wechat_settings(observe).save(*pair()) == "set"
    writer = other._manual_wechat_settings(observe)
    locked = store._locked
    replaced = []

    @contextmanager
    def replace_after_unlock():
        with locked():
            yield
        # Force the other owner to commit before the initial reader resumes.
        if not replaced:
            future = pool.submit(writer.save, pair()[0], digest("replacement")[:32])
            replaced.append(future.result(timeout=5))

    with ThreadPoolExecutor(1) as pool, monkeypatch.context() as patch:
        patch.setattr(store, "_locked", replace_after_unlock)
        if action == "status":
            status = store._manual_wechat_status(observe)
        else:
            edit = store._manual_wechat_settings(observe, action=action)

    assert replaced == ["set"]
    ciphertext = other._vault_path.read_bytes()
    if action == "status":
        assert status == "unavailable"
    else:
        for _ in range(2):
            assert (edit.clear() if action == "clear" else edit.save(*pair())) == "unavailable"
    assert other._vault_path.read_bytes() == ciphertext
    assert vault.VaultStore(store._base)._manual_wechat_status(observe) == "set"


def test_cancel_during_revalidation(manual):
    store, _, observe = manual
    editor = None

    def cancelled(nonce):
        if editor:
            editor.cancel()
        return observe(nonce)

    editor = store._manual_wechat_settings(cancelled)
    assert editor.save(*pair()) == "unavailable"
    assert store._manual_wechat_settings(observe).status == "unset"


def test_replace_encrypted_pair_with_stable_owner(manual):
    store, _, observe = manual
    assert store._manual_wechat_settings(observe).save(*pair()) == "set"
    cold = vault.VaultStore(store._base)
    edit = cold._manual_wechat_settings(observe)
    assert edit.status == "set"
    assert edit.save(pair()[0], digest("replacement")[:32]) == "set"
    assert edit.save(*pair()) == "unavailable"
    assert store._manual_wechat_settings(observe).status == "set"


@pytest.mark.parametrize("change", ["revoke", "continuity", "generation", "cancel", "expiry", "competing"])
def test_revalidate_after_encrypted_read(manual, monkeypatch, change):
    store, facts, observe = manual
    assert store._manual_wechat_settings(observe).save(*pair()) == "set"
    before = store._vault_path.read_bytes()
    checks = []
    read_completed = False
    original_read = store._read_all

    def interrupted_read():
        nonlocal read_completed
        result = original_read()
        read_completed = True
        return result

    def current(nonce):
        if read_completed:
            checks.append(nonce == editor._nonce)
            if change == "revoke":
                raise PermissionError
            if change in ("continuity", "generation"):
                facts[change] = digest("other")
            if change == "cancel":
                editor.cancel()
            if change == "expiry":
                monkeypatch.setattr(vault.time, "monotonic", lambda: editor._deadline)
            if change == "competing":
                # The live owner must not be queried under either local lock.
                other = vault.VaultStore(store._base)
                assert other.clear_publishing_pair(editor._binding[0]) == "unset"
        return observe(nonce)

    editor = store._manual_wechat_settings(current)
    monkeypatch.setattr(store, "_read_all", interrupted_read)
    assert editor.save(pair()[0], digest("replacement")[:32]) == "unavailable"
    assert checks == [True]
    assert editor.save(*pair()) == "unavailable"
    if change == "competing":
        assert vault.VaultStore(store._base).publishing_status(editor._binding[0]) == "unset"
    else:
        assert store._vault_path.read_bytes() == before


def test_revoked_during_first_read_writes_nothing(manual, monkeypatch):
    store, _, observe = manual
    allowed = True
    original_read = store._read_all

    def interrupt():
        nonlocal allowed
        result = original_read()
        allowed = False
        return result

    def current(nonce):
        if not allowed:
            raise PermissionError
        return observe(nonce)

    editor = store._manual_wechat_settings(current)
    monkeypatch.setattr(store, "_read_all", interrupt)
    assert editor.save(*pair()) == "unavailable"
    allowed = True
    assert editor.save(*pair()) == "unavailable"
    assert not store._key_path.exists()
    assert not store._vault_path.exists()


def test_missing_effective_owner_denies_before_initialization(manual, monkeypatch):
    store, _, observe = manual
    requested = []

    def current(nonce):
        requested.append(True)
        return observe(nonce)

    with monkeypatch.context() as missing:
        missing.delattr(vault.os, "geteuid")
        editor = store._manual_wechat_settings(current)

    assert editor.status == "unavailable"
    assert not requested
    assert not store._base.exists()


def test_manual_clear_is_explicit_private_and_scoped(manual, caplog):
    store, facts, observe = manual
    assert store._manual_wechat_settings(observe).save(*pair()) == "set"
    facts["workspace"] = "another"
    assert store._manual_wechat_settings(observe).save(*pair()) == "set"
    facts["workspace"] = "workspace"
    edit = store._manual_wechat_settings(observe, action="clear")
    assert edit.status == "set"
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(lambda _: edit.clear(), range(2))) == ["unavailable", "unset"]
    assert edit.save(*pair()) == "unavailable"
    cold = vault.VaultStore(store._base)
    assert cold._manual_wechat_status(observe) == "unset"
    facts["workspace"] = "another"
    assert cold._manual_wechat_status(observe) == "set"
    assert cold.list_items() == []
    for value in pair():
        assert value not in caplog.text
        assert value.encode() not in store._vault_path.read_bytes()


def test_manual_clear_unset_does_not_create_a_key_or_ciphertext(manual):
    store, _, observe = manual
    edit = store._manual_wechat_settings(observe, action="clear")
    assert edit.clear() == "unset"
    assert edit.clear() == "unavailable"
    assert not store._key_path.exists()
    assert not store._vault_path.exists()


@pytest.mark.parametrize("action", ["set", "clear", "invalid"])
def test_manual_clear_requires_matching_intent_and_burns_mismatch(manual, action):
    store, _, observe = manual
    assert store._manual_wechat_settings(observe).save(*pair()) == "set"
    before = store._vault_path.read_bytes()
    edit = store._manual_wechat_settings(observe, action=action)
    if action == "set":
        assert edit.clear() == "unavailable"
        assert edit.save(*pair()) == "unavailable"
    else:
        assert edit.save(*pair()) == "unavailable"
        assert edit.clear() == "unavailable"
    assert store._vault_path.read_bytes() == before


@pytest.mark.parametrize("change", ["revoke", "revision", "generation", "continuity", "cancel", "expiry"])
def test_manual_clear_revalidates_after_read(manual, monkeypatch, change):
    store, facts, observe = manual
    assert store._manual_wechat_settings(observe).save(*pair()) == "set"
    before = store._vault_path.read_bytes()
    calls = []
    read = store._read_all
    after_read = False

    def interrupt():
        nonlocal after_read
        rows = read()
        after_read = True
        return rows

    def live(nonce):
        calls.append(nonce)
        if after_read:
            if change == "revoke":
                raise PermissionError
            if change == "cancel":
                edit.cancel()
            elif change == "expiry":
                monkeypatch.setattr(vault.time, "monotonic", lambda: edit._deadline)
            else:
                facts[change] = 2 if change == "revision" else digest("different")
        return observe(nonce)

    edit = store._manual_wechat_settings(live, action="clear")
    monkeypatch.setattr(store, "_read_all", interrupt)
    assert edit.clear() == "unavailable"
    assert edit.clear() == "unavailable"
    assert after_read and calls == [edit._nonce] * 3
    assert store._vault_path.read_bytes() == before


def test_manual_clear_unknown_requires_cold_status_only(manual, monkeypatch):
    store, _, observe = manual
    assert store._manual_wechat_settings(observe).save(*pair()) == "set"
    edit = store._manual_wechat_settings(observe, action="clear")
    write = store._write_all
    calls = []

    def lost_ack(records):
        calls.append(len(records))
        write(records)
        raise TimeoutError

    monkeypatch.setattr(store, "_write_all", lost_ack)
    assert edit.clear() == "unavailable"
    assert edit.clear() == "unavailable"
    assert vault.VaultStore(store._base)._manual_wechat_status(observe) == "unset"
    assert calls == [0]


def test_manual_status_rechecks_signed_owner_after_read(manual, monkeypatch):
    store, facts, observe = manual
    assert store._manual_wechat_settings(observe).save(*pair()) == "set"
    before = store._vault_path.read_bytes()
    read = store._read_all

    def interrupt():
        records = read()
        facts["continuity"] = digest("another login")
        return records

    monkeypatch.setattr(store, "_read_all", interrupt)
    assert store._manual_wechat_status(observe) == "unavailable"
    assert store._vault_path.read_bytes() == before

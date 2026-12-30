"""The selected offline pack and preview are independent of GPU admission."""
import dataclasses
import hashlib
import threading

import pytest

from gateway.native_duplex import voices


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "models" / "amphionlive-ort-4b"
    root.mkdir(parents=True)
    product = tmp_path / "signed"
    product.mkdir()
    monkeypatch.setattr(voices, "BUNDLED", product)
    body = b"ab" * (110 * 1024 * 10)
    pinned = {}
    for idx, name in enumerate(("clara", "elise")):
        data = bytes([idx]) + body[1:]
        preview = bytes([idx, 10]) * 1024
        clip = (len(preview), sha(preview))
        spec = dataclasses.replace(voices.VOICES[name], digest=sha(data), zh=clip, en=clip)
        pinned[name] = spec
        for lang in ("zh", "en"):
            (product / (name + "-" + lang + ".pcm")).write_bytes(preview)
        source = product if name == "clara" else voices.depot(root)
        source.mkdir(parents=True, exist_ok=True)
        (source / (spec.digest + ".bf16")).write_bytes(data)
    monkeypatch.setattr(voices, "VOICES", pinned)
    return root


def test_concurrent_staging_owns_only_its_verified_partial(library):
    cancelled = threading.Event()
    with voices.stage(library, "elise", lambda _: None, threading.Event()) as current:
        with voices.stage(library, "elise", lambda _: None, cancelled) as stale:
            assert current.path != stale.path
            for item in (current, stale):
                assert item.path.parent == voices.installed(library)
                assert item.path.name.startswith(f".{item.digest}.")
                assert item.path.suffix == ".partial"
            cancelled.set()
            with pytest.raises(InterruptedError):
                stale.commit()
        assert not stale.path.exists() and current.path.is_file()
        current.commit()
    assert voices.state(library, "elise") == "installed"
    assert len(list(voices.installed(library).iterdir())) == 1


def test_offline_one_pack_preview_and_atomic_commit(library):
    root = library
    assert voices.state(root, "clara") == "bundled"
    assert voices.state(root, "elise") == "available"
    assert voices.preview("elise", "zh") == bytes([1, 10]) * 1024
    assert not voices.installed(root).exists()
    seen = []
    with voices.stage(root, "elise", seen.append, threading.Event()) as pending:
        assert voices.state(root, "elise") == "available"
        pending.commit()
    assert seen == sorted(set(seen))
    assert seen[-1] == 2252800 and len(seen) > 1
    assert voices.state(root, "elise") == "installed"
    assert sha(voices.condition(root, "elise")) == voices.VOICES["elise"].digest
    assert len(list(voices.installed(root).iterdir())) == 1
    assert voices.condition(root, "clara")[0] == 0
    assert voices.preview("clara", "en")[0] == 0


@pytest.mark.parametrize("name", ["../../adrian", "Clara", "serena", "default", "unknown", "", None, []])
def test_unknown_unqualified_or_retired_never_implies_a_path(library, name):
    for fn in (lambda: voices.preview(name, "zh"), lambda: voices.condition(library, name)):
        with pytest.raises(ValueError):
            fn()


def test_corrupt_incomplete_absent_and_revoked_assets_are_unavailable(library, monkeypatch):
    root = library
    pack = next(voices.depot(root).iterdir())
    data = pack.read_bytes()
    for damaged in (b"x", bytes(len(data)), data + b"!"):
        pack.write_bytes(damaged)
        assert voices.state(root, "elise") == "unavailable"
        with pytest.raises(ValueError):
            with voices.stage(root, "elise", lambda _: None, threading.Event()):
                pytest.fail("corrupt download")
    pack.unlink()
    assert voices.state(root, "elise") == "unavailable"
    (voices.BUNDLED / "clara-en.pcm").write_bytes(b"bad")
    with pytest.raises(ValueError):
        voices.preview("clara", "en")
    assert voices.state(root, "clara") == "bundled"
    pack.write_bytes(data)
    with voices.stage(root, "elise", lambda _: None, threading.Event()) as pending:
        monkeypatch.delitem(voices.VOICES, "elise")
        with pytest.raises(ValueError):
            pending.commit()
    assert not list(voices.installed(root).iterdir())
    with pytest.raises(ValueError):
        voices.condition(root, "elise")


@pytest.mark.parametrize("at", ["progress", "before_commit", "after_verify"])
def test_cancelled_or_changed_download_never_becomes_a_choice(library, at):
    root = library
    stop = threading.Event()
    def notify(_):
        if at == "progress":
            stop.set()
    with pytest.raises((InterruptedError, ValueError)):
        with voices.stage(root, "elise", notify, stop) as pending:
            if at == "before_commit":
                stop.set()
            else:
                pending.path.write_bytes(b"changed")
            pending.commit()
    assert not list(voices.installed(root).iterdir())
    assert voices.state(root, "elise") == "available"


def test_links_and_installed_corruption_do_not_fall_back(library, tmp_path):
    root = library
    with voices.stage(root, "elise", lambda _: None, threading.Event()) as pending:
        pending.commit()
    path = next(voices.installed(root).iterdir())
    alias = tmp_path / "outside"
    alias.hardlink_to(path)
    assert voices.state(root, "elise") == "unavailable"
    alias.unlink()
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        voices.condition(root, "elise")
    assert voices.state(root, "elise") == "unavailable"
    assert voices.condition(root, "clara")


def test_worker_reads_only_verified_active_packs_at_idle_boundary(library):
    from types import SimpleNamespace
    from gateway.native_duplex.model import Model
    from gateway.native_duplex.speech import FAST_BYTES, PLAY_BYTES

    updates = []
    talker = SimpleNamespace(initialize=lambda f: f(SimpleNamespace(condition=updates.append)))
    model = object.__new__(Model)
    model.root = library
    model.conversation = SimpleNamespace(active=False, talker=talker)
    model.select_voice("clara")
    assert model.conversation.play_bytes == FAST_BYTES
    with pytest.raises(ValueError):
        model.select_voice("elise")
    with voices.stage(library, "elise", lambda _: None, threading.Event()) as pending:
        pending.commit()
    model.conversation.active = True
    with pytest.raises(RuntimeError):
        model.select_voice("elise")
    assert len(updates) == 1
    model.conversation.active = False
    with pytest.raises(ValueError):
        model.select_voice("elise", 1.1)
    model.select_voice("elise", 1.0)
    assert model.conversation.play_bytes == PLAY_BYTES
    assert [m[0] for m in updates] == [0, 1]


def test_signed_bundle_exact_includes_default_and_clips_only(library, tmp_path):
    from scripts.bundles.native import stage_live_voices, verify_live_voices

    product = tmp_path / "app"
    stage_live_voices(product, voices.BUNDLED)
    verify_live_voices(product)
    folder = product / "semantier-runtime/assets/live-voices"
    assert {f.name for f in folder.iterdir()} == {f.name for f in voices.BUNDLED.iterdir()}
    clip = folder / "clara-en.pcm"
    clip.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        verify_live_voices(product)
    clip.write_bytes((voices.BUNDLED / clip.name).read_bytes())
    (folder / "optional.bf16").write_bytes(b"bulky")
    with pytest.raises(ValueError):
        verify_live_voices(product)


@pytest.fixture
def profile(library, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr("hermes_cli.profiles.profile_matches_home", lambda key, _: key == "me")
    monkeypatch.setattr("gateway.native_duplex.settings.model_root", lambda: library)
    monkeypatch.setattr("tools.voice_live._voice_section", dict)
    owner = SimpleNamespace(profile_id=str(library.parent), instance_id="instance", epoch=11,
                            retiring=False, runner=SimpleNamespace(_draining=False))
    actor = SimpleNamespace(profile_id=owner.profile_id, capabilities={
        "session:read", "session:submit", "session:control",
    })
    connection = SimpleNamespace(authority=owner, actor=actor, native_owner=True)
    hello = dict(type="voice.catalog", locale="zh-CN", profile="me",
                 epoch="01234567-1234-1234-1234-123456789abc", action="list", voice="")
    return connection, hello


class Socket:
    def __init__(self, reply=None):
        self.sent = []
        self.reply = reply

    async def send_json(self, msg):
        self.sent.append(msg)

    async def send_bytes(self, data):
        self.sent.append(data)

    async def receive(self):
        if self.reply:
            return self.reply()
        return {"type": "websocket.disconnect"}


@pytest.mark.asyncio
async def test_settings_list_and_preview_do_not_create_a_service_or_download(profile, library):
    from gateway.native_duplex.settings import serve_catalog

    conn, hello = profile
    runner = conn.authority.runner
    ws = Socket()
    await serve_catalog(runner, ws, conn, hello)
    status, = ws.sent
    assert status["rate"] == 1.2
    assert status["selected"] == "clara" and status["reason"] == "idle"
    assert status["voices"][0]["label"] == "Clara"
    assert status["voices"][0]["style"] == "清晰 · 从容 · 节奏平稳"
    english = Socket()
    await serve_catalog(runner, english, conn, {**hello, "locale": "en-US"})
    assert english.sent[0]["voices"][1]["style"] == "Bright · Lively · Varied pitch"
    assert status["profile"] == "me" and status["instance"] == "instance"
    assert [v["state"] for v in status["voices"]] == ["bundled", "available"]
    ws = Socket()
    await serve_catalog(runner, ws, conn, {**hello, "action": "preview", "voice": "elise"})
    assert ws.sent[1] == voices.preview("elise", "zh")
    assert not hasattr(runner, "_native_voice")
    assert not voices.installed(library).exists()
    conn.native_owner = False
    with pytest.raises(PermissionError):
        await serve_catalog(runner, Socket(), conn, hello)


@pytest.mark.asyncio
async def test_preview_uses_saved_rate_after_signed_clip_verification(profile, monkeypatch):
    from gateway.native_duplex.settings import serve_catalog
    from gateway.native_duplex.speech import FAST_BYTES, PLAY_BYTES

    conn, hello = profile
    runner = conn.authority.runner
    monkeypatch.setattr("tools.voice_live._voice_section", lambda: {"local_duplex_rate": 1.0})
    ws = Socket()
    await serve_catalog(runner, ws, conn, hello)
    assert ws.sent[0]["rate"] == 1.0
    clip = b"\xf0\x00" * (FAST_BYTES // 2)
    path = voices.BUNDLED / "clara-zh.pcm"
    path.write_bytes(clip)
    request = {**hello, "action": "preview", "voice": "clara"}
    ws = Socket()
    with pytest.raises(ValueError):
        await serve_catalog(runner, ws, conn, request)
    assert ws.sent == []
    voices.VOICES["clara"] = dataclasses.replace(voices.VOICES["clara"], zh=(len(clip), sha(clip)))
    await serve_catalog(runner, ws, conn, request)
    envelope, pcm = ws.sent
    assert envelope["size"] == len(pcm) == PLAY_BYTES
    assert envelope["sha256"] == sha(pcm)
    assert pcm == b"\xf0\x00" * (PLAY_BYTES // 2)
    assert not hasattr(runner, "_native_voice")


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["cancel", "revoked", "wrong-epoch", "denied", "commit"])
async def test_only_current_authorized_confirmed_transfer_commits(profile, library, action):
    import json
    from gateway.native_duplex.settings import serve_catalog

    conn, hello = profile
    request = {**hello, "action": "download", "voice": "elise"}
    if action == "denied":
        conn.actor.capabilities.remove("session:control")

    def reply():
        if action == "revoked":
            conn.authority.epoch += 1
        return {"type": "websocket.receive", "text": json.dumps({
            "type": "voice.commit", "epoch": "old" if action == "wrong-epoch" else hello["epoch"],
        })}

    ws = Socket(None if action == "cancel" else reply)
    if action in ("revoked", "wrong-epoch", "denied"):
        with pytest.raises(PermissionError):
            await serve_catalog(conn.authority.runner, ws, conn, request)
    else:
        await serve_catalog(conn.authority.runner, ws, conn, request)
    if action == "commit":
        assert [s["received"] for s in ws.sent if s["type"] == "voice.progress"][-1] == 2252800
        assert ws.sent[-1]["type"] == "voice.installed"
        assert voices.state(library, "elise") == "installed"
    else:
        assert voices.state(library, "elise") == "available"
    assert not list(voices.installed(library).glob("*.partial"))


def test_configuration_does_not_authorize_or_install_missing_assets(library, monkeypatch):
    from gateway.session_tui_config import _set_profile_leaf
    from hermes_state_runtime import RuntimeStoreError

    monkeypatch.setattr("gateway.native_duplex.assets.model_root", lambda: library)
    cfg = {"voice": {"other": "unchanged"}}
    key = "voice.local_duplex_voice"
    with pytest.raises(RuntimeStoreError):
        _set_profile_leaf(cfg, key, "elise")
    assert cfg == {"voice": {"other": "unchanged"}}
    _set_profile_leaf(cfg, key, "clara")
    with voices.stage(library, "elise", lambda _: None, threading.Event()) as pending:
        pending.commit()
    _set_profile_leaf(cfg, key, "elise")
    assert cfg["voice"] == {"other": "unchanged", "local_duplex_voice": "elise"}
    for wrong in ("VIVIAN", " elise ", None, True, 1, "bad"):
        with pytest.raises(RuntimeStoreError):
            _set_profile_leaf(cfg, key, wrong)


def test_product_voice_identity_and_style_are_distinct_from_source_identifiers():
    assert voices.DEFAULT == "clara"
    assert {name: choice.label for name, choice in voices.VOICES.items()} == {
        "clara": "Clara", "elise": "Elise", "adrian": "Adrian", "nora": "Nora", "iris": "Iris",
    }
    for locale in ("style_zh", "style_en"):
        descriptions = {getattr(choice, locale) for choice in voices.VOICES.values()}
        assert len(descriptions) == len(voices.VOICES)
        assert all(len(text.split(" · ")) == 3 for text in descriptions)

"""Native engine and language remain scoped. A settings read is never voice readiness."""
import pytest

from gateway.session_tui_config import _set_profile_leaf
from hermes_state_runtime import RuntimeStoreError
from tools import voice_live


def test_local_engine_never_resolves_remote_credentials_or_offers_webrtc(monkeypatch):
    monkeypatch.setattr(voice_live, "_voice_section", lambda: {
        "voice_chat_mode": "local-duplex", "local_duplex_language": "zh",
    })
    monkeypatch.setattr(voice_live, "_resolve_credentials", lambda _: pytest.fail("remote voice"))
    status = voice_live.resolve_gpt_live_status()
    assert status["mode"] == "local-duplex" and not status["available"]
    assert status["preference"] == "zh" and "api_key" not in status
    assert status["inputMode"] == "conversation"
    with pytest.raises(ValueError, match="local"):
        voice_live.create_webrtc_session("not an offer")


def test_local_engine_persists_scoped_language_choice_and_rejects_unknown():
    cfg = {"voice": {"other": "unchanged"}}
    for key, value in (("voice_chat_mode", "local-duplex"),
                       ("local_duplex_language", "en"), ("local_duplex_language", "follow-ui")):
        assert _set_profile_leaf(cfg, "voice." + key, value) == {"value": value}
    assert cfg == {"voice": {"other": "unchanged", "voice_chat_mode": "local-duplex",
                             "local_duplex_language": "follow-ui"}}
    for key, value in (("local_duplex_language", "de"), ("voice_chat_mode", "anything"),
                       ("local_duplex_language", False)):
        with pytest.raises(RuntimeStoreError):
            _set_profile_leaf(cfg, "voice." + key, value)


@pytest.mark.asyncio
async def test_live_rate_is_numeric_and_scoped_and_reset_preserves_voice(tmp_path):
    from types import SimpleNamespace

    from gateway.native_duplex.settings import selected_rate
    from gateway.run import _profile_runtime_scope
    from gateway.session_contract import SessionRef
    from gateway.session_tui_config import config_set
    from hermes_cli.config import get_config_path, read_user_config_raw

    first, other = tmp_path / "first", tmp_path / "other"
    for home in first, other:
        home.mkdir()
        (home / "config.yaml").write_text("voice:\n  local_duplex_voice: elise\n")
    actor = SimpleNamespace(profile_id=str(first), capabilities={"session:read", "session:control"})
    conn = SimpleNamespace(authority=SimpleNamespace(profile_id=str(first)), actor=actor, native_owner=True)
    ref = SessionRef(str(first), "")
    key = "voice.local_duplex_rate"

    async def save(rate):
        return await config_set(conn, ref, {"key": key, "value": rate})

    conn.native_owner = False
    with pytest.raises(RuntimeStoreError, match="permission_denied"):
        await save(1)
    conn.native_owner = True
    with pytest.raises(RuntimeStoreError, match="profile_mismatch"):
        await config_set(conn, ref, {"key": key, "value": 1, "profile": "other"})
    with _profile_runtime_scope(first):
        assert selected_rate() == 1.2
    assert await save(1) == {"key": key, "value": 1.0}
    for bad in (False, True, "1", "1.2", None, {}, [], 1.1, 0, float("nan"), float("inf")):
        with pytest.raises(RuntimeStoreError):
            await save(bad)
    with _profile_runtime_scope(other):
        assert selected_rate() == 1.2
    with _profile_runtime_scope(first):
        assert selected_rate() == 1.0
        assert read_user_config_raw(get_config_path())["voice"] == {
            "local_duplex_voice": "elise", "local_duplex_rate": 1.0,
        }
    assert await save(1.2) == {"key": key, "value": 1.2}
    with _profile_runtime_scope(first):
        assert selected_rate() == 1.2


def test_waveform_selects_one_action_without_changing_language_or_engine(monkeypatch):
    from gateway.native_duplex.session import _settings

    cfg = {"voice": {"voice_chat_mode": "local-duplex", "local_duplex_language": "zh"}}
    monkeypatch.setattr(voice_live, "_voice_section", lambda: cfg["voice"])
    monkeypatch.setattr(voice_live, "_resolve_credentials", lambda _: pytest.fail("remote voice"))
    for value in ("dictation", "conversation"):
        assert _set_profile_leaf(cfg, "voice.input_mode", value) == {"value": value}
        status = voice_live.resolve_gpt_live_status()
        assert (status["inputMode"], status["mode"], status["preference"]) == (value, "local-duplex", "zh")
        if value == "dictation":
            with pytest.raises(PermissionError):
                _settings()
        else:
            assert _settings() == "zh"
    for invalid in ("listening", "", False, "local-duplex"):
        with pytest.raises(RuntimeStoreError):
            _set_profile_leaf(cfg, "voice.input_mode", invalid)
    assert cfg["voice"]["input_mode"] == "conversation"


def test_default_ordinary_input_remains_dictation_and_explicit_selection_wins(monkeypatch):
    voice = {"voice_chat_mode": "chained"}
    monkeypatch.setattr(voice_live, "_voice_section", lambda: voice)
    monkeypatch.setattr(voice_live, "_resolve_credentials", lambda _: ("", ""))
    assert voice_live.resolve_gpt_live_status()["inputMode"] == "dictation"
    voice["input_mode"] = "conversation"
    assert voice_live.resolve_gpt_live_status()["inputMode"] == "conversation"


def test_language_resolution_never_substitutes_english_for_unknown_ui():
    from gateway.native_duplex.session import effective_language
    assert effective_language("ZH-hant-TW", "follow-ui") == "zh"
    assert effective_language("en_IN", "follow-ui") == "en"
    assert effective_language("fr-FR", "follow-ui") is None
    assert effective_language("de", "en") == "en"
    assert effective_language("en", "zh") == "zh"
    assert effective_language("zh", "xx") is None

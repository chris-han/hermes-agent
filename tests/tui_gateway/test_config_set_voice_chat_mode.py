"""`config.set voice.voice_chat_mode` is how the composer's voice menu swaps engines.

The renderer's radio row writes through this key and then re-reads the resolved status; if
the key were unlisted the handler would answer 4002 and the menu would show a switch that
never lands on disk.
"""

import pytest
import hermes_yaml as yaml

from tui_gateway import server


@pytest.fixture
def config_home(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    yield tmp_path / "config.yaml"
    server._cfg_cache = server._cfg_sig = server._cfg_path = None


def _set(value):
    return server._methods["config.set"](1, {"key": "voice.voice_chat_mode", "value": value})


def test_engine_choice_reaches_the_config_file_and_round_trips(config_home):
    assert _set("gpt-live")["result"] == {"key": "voice.voice_chat_mode", "value": "gpt-live"}
    assert yaml.safe_load(config_home.read_text(encoding="utf-8-sig"))["voice"]["voice_chat_mode"] == "gpt-live"

    assert _set("Chained ")["result"]["value"] == "chained"
    assert yaml.safe_load(config_home.read_text(encoding="utf-8-sig"))["voice"]["voice_chat_mode"] == "chained"


def test_unknown_engine_is_refused_rather_than_written(config_home):
    answer = _set("realtime")

    assert answer["error"]["code"] == 4002
    assert not config_home.exists()


def test_native_voice_default_and_explicit_choices_survive_profile_reload(config_home, monkeypatch):
    from hermes_cli import config
    from tools.voice_live import resolve_gpt_live_status

    monkeypatch.setattr(config, "get_hermes_home", lambda: config_home.parent)
    assert _set("local-duplex")["result"]["value"] == "local-duplex"
    status = resolve_gpt_live_status()
    assert (status["mode"], status["inputMode"], status["preference"]) == (
        "local-duplex", "conversation", "follow-ui",
    )
    for key, value in (("voice.input_mode", "dictation"), ("voice.local_duplex_language", "zh")):
        assert server._methods["config.set"](1, {"key": key, "value": value})["result"]["value"] == value

    saved = yaml.safe_load(config_home.read_text(encoding="utf-8-sig"))
    assert saved["voice"] == {
        "voice_chat_mode": "local-duplex", "input_mode": "dictation", "local_duplex_language": "zh",
    }
    restored = resolve_gpt_live_status()
    assert (restored["mode"], restored["inputMode"], restored["preference"]) == ("local-duplex", "dictation", "zh")

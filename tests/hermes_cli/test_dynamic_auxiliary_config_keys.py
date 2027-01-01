"""Dynamic plugin auxiliary schema recognition uses only active-profile registration."""

from hermes_cli.config import _validate_config_key
from hermes_cli import plugins


def test_registered_auxiliary_selection_fields_only(monkeypatch):
    entries = [{"key": "context_aware_next_prompt"}]
    monkeypatch.setattr(plugins, "get_plugin_auxiliary_tasks", lambda: list(entries))
    for field in ("provider", "model"):
        assert _validate_config_key("auxiliary.context_aware_next_prompt." + field) == (True, None)
    for key in (
        "auxiliary.context_aware_next_prompt.api_key",
        "auxiliary.context_aware_next_prompt.model.extra",
        "auxiliary.unregistered_task.provider",
    ):
        assert _validate_config_key(key)[0] is False
    # A disabled plugin or another profile's registration is absent from this
    # profile's existing registry. Raw stale config must not become schema.
    entries.clear()
    assert _validate_config_key("auxiliary.context_aware_next_prompt.model")[0] is False


def test_discovery_failure_preserves_built_in_schema(monkeypatch):
    def unavailable():
        raise RuntimeError("synthetic plugin discovery unavailable")

    monkeypatch.setattr(plugins, "get_plugin_auxiliary_tasks", unavailable)
    assert _validate_config_key("auxiliary.context_aware_next_prompt.provider")[0] is False
    assert _validate_config_key("auxiliary.vision.provider") == (True, None)
    assert _validate_config_key("auxiliary.vision.extra_body.reasoning") == (True, None)


def test_native_config_set_get_registered_task_no_phantom_notice(monkeypatch, tmp_path, capsys):
    from hermes_cli.config import get_config_value, set_config_value, unset_config_value

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins, "get_plugin_auxiliary_tasks", lambda: [
        {"key": "context_aware_next_prompt", "plugin": "synthetic-test-owner",
         "plugin_key": "synthetic-test-owner", "inherit_from": None,
         "display_name": "Synthetic Test", "description": "No provider invocation",
         "defaults": {"provider": "auto", "model": "", "base_url": "", "api_key": "",
                      "timeout": 60, "extra_body": {}}},
    ])
    (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
    for field, value in (("provider", "synthetic-provider"), ("model", "synthetic-model")):
        key = "auxiliary.context_aware_next_prompt." + field
        set_config_value(key, value)
        captured = capsys.readouterr()
        assert "not a recognized config key" not in captured.out + captured.err
        get_config_value(key)
        captured = capsys.readouterr()
        assert value in captured.out
        assert "not a recognized config key" not in captured.err
        unset_config_value(key)

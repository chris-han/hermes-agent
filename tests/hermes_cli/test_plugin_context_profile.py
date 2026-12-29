"""Profile identity exposed to plugin callbacks."""

from pathlib import Path

from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


class TestPluginContextProfileName:
    """ctx.profile_name resolves from HERMES_HOME in every context."""

    def _ctx(self):
        return PluginContext(PluginManifest(name="test-plugin", source="user"), PluginManager())

    def test_default_profile(self, tmp_path, monkeypatch):
        """HERMES_HOME at the root resolves to 'default'."""
        home = tmp_path / ".hermes"
        home.mkdir()
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.setenv("HERMES_HOME", str(home))
        assert self._ctx().profile_name == "default"

    def test_named_profile(self, tmp_path, monkeypatch):
        """A profile directory acquires its name when the config marker exists."""
        prof = tmp_path / ".hermes" / "profiles" / "coder"
        prof.mkdir(parents=True)
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.setenv("HERMES_HOME", str(prof))
        assert self._ctx().profile_name == "default"
        (prof / "config.yaml").write_text("{}\n", encoding="utf-8")
        assert self._ctx().profile_name == "coder"

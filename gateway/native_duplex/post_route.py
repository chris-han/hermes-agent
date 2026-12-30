"""Typed native post-session STT route: no file, command or remote fallback."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from inspect import getfile
from pathlib import Path

# Only the distribution-owned, reviewed local PCM adapter is admitted in this
# increment. A plugin's self-declared capability is not a network sandbox.
_DEFAULT_MODEL = "sensevoice-small-int8"
# Exact reviewed Semantier Runtime adapter 0.2.1 sources (LF normalization
# only covers Windows checkout line endings). Optional launcher copies are user
# plugins; manifest identity/self-report alone is not sufficient for PCM.
_SENSEVOICE_SOURCE = {
    "provider.py": "30b37fa09586657c0426daed3e2df2bee85d2245baebe1445fc5363b5a27844f",
    "plugin.yaml": "a0817b72119c962d3d6eecdab6540266878f87a5f71cb32865d159d10469c806",
    "__init__.py": "0660b2640450eedfc4b92eef718b352550ffcea8eae541a540ae1e43be0d1b19",
}


@dataclass(frozen=True)
class PostRoute:
    provider: object
    model: str
    language: str | None


def _qualified_owner(manager, provider, name):
    from hermes_cli.plugins import get_bundled_plugins_dir
    from hermes_constants import get_hermes_home

    registrations = [handle for owned in manager._ownership_ledger.values() for handle in owned
                     if handle.active and handle.kind == "transcription_provider" and handle.key == name]
    if len(registrations) != 1:
        return False
    loaded = manager._plugins.get(registrations[0].plugin_key)
    if loaded is None or not loaded.enabled:
        return False
    manifest = loaded.manifest
    if manifest.name != "sensevoice_stt" or manifest.version != "0.2.1" or not manifest.path:
        return False
    try:
        path = Path(manifest.path).resolve()
        implementation = Path(getfile(type(provider))).resolve()
        home = get_hermes_home().resolve()
        bundled = manifest.source == "bundled" and path == get_bundled_plugins_dir().resolve() / "sensevoice_stt"
        restored = manifest.source == "user" and path == home / "plugins" / "sensevoice_stt"
        if not (bundled or restored) or implementation != path / "provider.py":
            return False
        for filename, pin in _SENSEVOICE_SOURCE.items():
            source = path / filename
            if (source.resolve() != source or source.stat().st_size > 128 * 1024
                    or sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != pin):
                return False
        return True
    except (OSError, TypeError, ValueError):
        return False


def projection(config):
    """The local Live selector is independent of dictation and auxiliary models."""
    from agent.transcription_registry import get_provider, snapshot_registration
    from hermes_cli.plugins import _ensure_plugins_discovered
    from tools.transcription_tools import is_stt_enabled

    enabled = config.get("post_session", True) is True
    stt_enabled = is_stt_enabled(config)
    selected = config.get("post_model", _DEFAULT_MODEL)
    name = "sensevoice"
    manager = _ensure_plugins_discovered()
    provider = get_provider(name)
    choices, route = [], None
    if (provider is not None and provider.local_pcm_capable
            and snapshot_registration(name, scope=manager.scope_key) is provider
            and _qualified_owner(manager, provider, name)):
        available = bool(provider.is_available())
        choices = [{"provider": name, "model": item["id"],
                    "label": item.get("display") or item["id"], "available": available}
                   for item in provider.list_models() if item["id"] == _DEFAULT_MODEL]
        if available and choices and enabled and stt_enabled and selected == _DEFAULT_MODEL:
            route = PostRoute(provider, selected, None)
    return ({"enabled": enabled, "stt_enabled": stt_enabled, "selected_provider": name,
             "provider": name, "model": selected if isinstance(selected, str) else "",
             "available": route is not None, "local_choices": choices,
             "retain_original": False}, route)


def configured():
    from hermes_cli.config import load_config
    cfg = load_config().get("stt") or {}
    return projection(cfg)


def capture_policy():
    # Capture must not add a new failure mode to live duplex Start.
    from hermes_cli.config import load_config
    from tools.transcription_tools import is_stt_enabled
    try:
        cfg = load_config().get("stt") or {}
        if not isinstance(cfg, dict):
            return "unavailable"
        if not is_stt_enabled(cfg) or cfg.get("post_session", True) is not True:
            return "disabled"
        return "capture" if cfg.get("post_model", _DEFAULT_MODEL) == _DEFAULT_MODEL else "unavailable"
    except (OSError, ValueError, RuntimeError, TypeError):
        return "unavailable"

"""Typed native post-session STT route: no file, command or remote fallback."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from inspect import getfile
from pathlib import Path

# Only the distribution-owned, reviewed local PCM adapter is admitted in this
# increment. A plugin's self-declared capability is not a network sandbox.
_LOCAL_PCM_PROVIDERS = ("sensevoice",)
# Exact reviewed Semantier Runtime adapter 0.2.1 sources (LF normalization
# only covers Windows checkout line endings). Optional launcher copies are user
# plugins; manifest identity/self-report alone is not sufficient for PCM.
_SENSEVOICE_SOURCE = {
    "provider.py": "b9f993ad8fe91aeb87163762e979262c38c81dc1d2c73d3d628098819d87897a",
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
    """Use the canonical STT resolver and registry, never an auxiliary chat slot."""
    from agent.transcription_registry import get_provider, snapshot_registration
    from hermes_cli.plugins import _ensure_plugins_discovered
    from tools.transcription_tools import (_get_provider, _get_stt_section,
        _resolve_command_stt_provider_config, is_stt_enabled, _BUILTIN_MODEL_KEYS, _builtin_model_name)

    stt_enabled = is_stt_enabled(config)
    post_enabled = config.get("post_session", True) is True
    enabled = stt_enabled and post_enabled
    effective = _get_provider(config)
    selected = str(config.get("provider") or "")
    manager = _ensure_plugins_discovered()
    choices = []
    route = None
    for name in _LOCAL_PCM_PROVIDERS:
        provider = get_provider(name)
        if (provider is None or not provider.local_pcm_capable
                or snapshot_registration(name, scope=manager.scope_key) is not provider
                or not _qualified_owner(manager, provider, name)
                or _resolve_command_stt_provider_config(name, config) is not None):
            continue
        models = provider.list_models()
        available = bool(provider.is_available())
        choices.extend({"provider": name, "model": entry["id"],
                        "label": entry.get("display") or entry["id"], "available": available}
                       for entry in models)
        if effective == name:
            section = _get_stt_section(config, name)
            model = section.get("model") or provider.default_model()
            if available and enabled and model in {entry["id"] for entry in models}:
                route = PostRoute(provider, model, section.get("language") or None)
    if effective in _BUILTIN_MODEL_KEYS:
        model = _builtin_model_name(effective, config, None)
    else:
        model = _get_stt_section(config, effective).get("model") or next((item["model"] for item in choices
            if item["provider"] == effective), "")
    return ({"enabled": post_enabled, "stt_enabled": stt_enabled, "selected_provider": selected, "provider": effective,
             "model": model, "available": route is not None, "local_choices": choices,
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
        # Unknown/nonlocal explicit routes must not collect audio merely to
        # discard it later. The unset managed route may resolve to SenseVoice;
        # no registry/model initialization belongs on Start.
        if not isinstance(cfg, dict):
            return "unavailable"
        if not is_stt_enabled(cfg) or cfg.get("post_session", True) is not True:
            return "disabled"
        if "provider" in cfg and cfg.get("provider") not in _LOCAL_PCM_PROVIDERS:
            return "unavailable"
        return "capture"
    except (OSError, ValueError, RuntimeError, TypeError):
        return "unavailable"

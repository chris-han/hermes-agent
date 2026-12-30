"""Project enabled names and validated renderer declarations for both hosts."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any


def _plugin_enabled_names(config: dict[str, Any]) -> set[str]:
    plugins = config.get("plugins")
    if not isinstance(plugins, dict):
        return set()
    return {
        name
        for name in _normalize_string_list(plugins.get("enabled"))
        if name
    }


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [_normalize_text(item) for item in value if _normalize_text(item)]
    single = _normalize_text(value)
    return [single] if single else []


def _renderer_module_descriptor(
    plugin_dir: Path, meta: dict[str, Any]
) -> dict[str, str | list[str] | dict[str, str]] | None:
    """Bind a declared first-party renderer module to its exact installed bytes."""
    declaration = meta.get("renderer_module")
    if not isinstance(declaration, dict):
        return None
    relative = declaration.get("path")
    sdk_contract = _normalize_text(declaration.get("sdk_contract"))
    expected_digest = _normalize_text(declaration.get("sha256"))
    routes = declaration.get("routes", [])
    contribution_routes = declaration.get("contribution_routes", [])
    labels = declaration.get("labels", {})
    if (
        not isinstance(labels, dict)
        or any(not isinstance(k, str) or not re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*", k)
               or not isinstance(v, str) or not v.strip() or not v.isprintable() or len(v) > 100
               for k, v in labels.items())
        or not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or "\x00" in relative
        or not re.fullmatch(r"[A-Za-z0-9_./-]+\.js", relative)
        or not sdk_contract
        or not re.fullmatch(r"hermes\.plugin-sdk\.v[1-9][0-9]*", sdk_contract)
        or not expected_digest
        or not re.fullmatch(r"[a-f0-9]{64}", expected_digest)
        or any(
            not isinstance(paths, list)
            or any(not isinstance(route, str)
                   or not re.fullmatch(r"(?:/[a-z0-9][a-z0-9_-]*)+", route)
                   for route in paths)
            or len(set(paths)) != len(paths)
            for paths in (routes, contribution_routes)
        )
    ):
        return None

    relative_path = Path(relative)
    if relative_path.is_absolute() or any(
        part in {"", ".", ".."} for part in relative_path.parts
    ):
        return None
    root = plugin_dir.resolve()
    candidate = plugin_dir / relative_path
    current = plugin_dir
    for part in relative_path.parts:
        current = current / part
        if current.is_symlink():
            return None
    try:
        resolved = candidate.resolve(strict=True)
        if not resolved.is_file() or not resolved.is_relative_to(root):
            return None
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    except (OSError, RuntimeError, ValueError):
        return None
    if digest != expected_digest:
        return None
    return {
        "path": relative_path.as_posix(),
        "sha256": digest,
        "sdkContract": sdk_contract,
        "routes": routes,
        **({"contributionRoutes": contribution_routes} if contribution_routes else {}),
        **({"labels": labels} if labels else {}),
    }

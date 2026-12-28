"""Generic web API extension loading for installed/repo plugins."""

from __future__ import annotations

import importlib
import importlib.util
import json
import re
import threading
from types import ModuleType
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request, Response


def _repo_plugin_root() -> Path:
    return Path(__file__).resolve().parents[3] / "semantier-skills" / "plugins"


def _repo_core_plugin_root() -> Path:
    return Path(__file__).resolve().parents[2] / "plugins"


def _plugin_roots() -> list[Path]:
    roots: list[Path] = []
    raw = os.environ.get("SEMANTIER_WEBAPI_PLUGIN_ROOTS")
    if raw:
        for item in raw.split(os.pathsep):
            item = item.strip()
            if item:
                roots.append(Path(item).expanduser().resolve())
    roots.append(_repo_plugin_root())
    roots.append(_repo_core_plugin_root())
    deduped: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        deduped.append(root)
    return deduped


def _load_manifest(plugin_dir: Path) -> dict[str, Any]:
    manifest_path = plugin_dir / "plugin.yaml"
    if not manifest_path.exists():
        return {}
    loaded = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _import_declared_module(plugin_root: Path, module_name: str):
    if str(plugin_root) not in sys.path:
        sys.path.insert(0, str(plugin_root))
    return importlib.import_module(module_name)


@lru_cache(maxsize=1)
def _webapi_extension_modules() -> tuple[Any, ...]:
    modules: list[Any] = []
    for plugin_root in _plugin_roots():
        if not plugin_root.exists():
            continue
        for plugin_dir in sorted(item for item in plugin_root.iterdir() if item.is_dir()):
            manifest = _load_manifest(plugin_dir)
            webapi = manifest.get("webapi")
            if not isinstance(webapi, dict) or webapi.get("enabled") is not True:
                continue
            module_name = str(webapi.get("module") or "").strip()
            if not module_name:
                continue
            try:
                modules.append(_import_declared_module(plugin_root, module_name))
            except Exception:
                continue
    return tuple(modules)


# The hosted application path uses the same Hermes dashboard plugin_api.py
# contract as the native plugin host. Only the already approved immutable
# publisher snapshot is importable here, never a caller-selected directory.
_APPLICATION_API_LOCK = threading.RLock()
_APPLICATION_NAMESPACE = re.compile(r"[a-z0-9][a-z0-9_-]*")
_APPLICATION_OPERATION = re.compile(r"[a-z][a-z0-9_.-]*")
_APPLICATION_PATH = re.compile(r"[A-Za-z0-9_~.:-]+")


@lru_cache(maxsize=32)
def _application_api(source: Path, name: str, digest: str) -> APIRouter:
    from hermes_cli.semantier_plugin_catalog import unique_catalog_object

    dashboard = source / "dashboard"
    descriptor = json.loads((dashboard / "manifest.json").read_bytes(), object_pairs_hook=unique_catalog_object)
    if descriptor.get("name") != name or descriptor.get("api") != "plugin_api.py":
        raise ValueError("Invalid Hermes dashboard API declaration")
    api_file = dashboard / "plugin_api.py"
    if not api_file.is_file() or api_file.is_symlink():
        raise ValueError("Missing verified application API")
    # Namespace by the verified immutable content, not by mutable plugin name.
    # Relative imports resolve only inside this publisher release. API module
    # source is executed directly; a pre-existing bytecode cache cannot replace it.
    prefix = "_semantier_application_" + digest.removeprefix("sha256:")
    with _APPLICATION_API_LOCK:
        for qualified, directory in ((prefix, source), (prefix + ".dashboard", dashboard)):
            package = ModuleType(qualified)
            package.__path__ = [str(directory)]
            sys.modules.setdefault(qualified, package)
        module_name = prefix + ".dashboard.plugin_api"
        spec = importlib.util.spec_from_file_location(module_name, api_file)
        if spec is None:
            raise ValueError("Invalid application API module")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            exec(compile(api_file.read_bytes(), str(api_file), "exec"), module.__dict__)
            if not isinstance(getattr(module, "router", None), APIRouter):
                raise ValueError("Missing Hermes dashboard API router")
            return module.router
        except BaseException:
            sys.modules.pop(module_name, None)
            raise


class _ApplicationApiResponse(Response):
    def __init__(self, plugin_router: APIRouter, path: str):
        super().__init__()
        self.plugin_router = plugin_router
        self.plugin_path = path

    async def __call__(self, scope, receive, send):
        # Preserve the actual signed request, query, context and response,
        # changing only the API path relative to the selected plugin namespace.
        relative = dict(scope, path=self.plugin_path, raw_path=self.plugin_path.encode(), root_path="", path_params={})
        relative.pop("route", None)
        relative.pop("endpoint", None)

        async def private_send(message):
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() not in (b"cache-control", b"set-cookie", b"location")]
                headers.append((b"cache-control", b"private, no-store"))
                message = dict(message, headers=headers)
            await send(message)

        await self.plugin_router(relative, receive, private_send)


async def _signed_application_api(name: str, operation: str, path: str, request: Request):
    from agents.webapi.deps import require_authenticated_context, require_hosted_csrf
    from agents.webapi.system_skill_service import require_application_operation

    actor = require_authenticated_context(request)
    if (
        not _APPLICATION_NAMESPACE.fullmatch(name)
        or not _APPLICATION_OPERATION.fullmatch(operation)
        or request.headers.getlist("x-semantier-application") != [name]
        or not path
        or any(not _APPLICATION_PATH.fullmatch(part) or part in {".", ".."} for part in path.split("/"))
    ):
        raise HTTPException(403, "Application operation unavailable")
    if request.method == "POST":
        require_hosted_csrf(request)
    source, declaration = require_application_operation(request, actor, operation)
    try:
        plugin_router = _application_api(source, name, declaration["release"]["content_hash"])
    except (OSError, ValueError, TypeError, ImportError) as exc:
        raise HTTPException(409, "Application API unavailable") from exc
    return _ApplicationApiResponse(plugin_router, f"/v1/{operation}/{path}")


def include_plugin_webapi_routers(router: APIRouter) -> None:
    for module in _webapi_extension_modules():
        plugin_router = getattr(module, "router", None)
        if isinstance(plugin_router, APIRouter):
            router.include_router(plugin_router)
    router.add_api_route("/api/plugins/{name}/v1/{operation}/{path:path}", _signed_application_api, methods=["GET", "HEAD", "POST"], include_in_schema=False)


def plugin_route_policy_entries() -> dict[tuple[str, str], str]:
    entries: dict[tuple[str, str], str] = {}
    for module in _webapi_extension_modules():
        raw = getattr(module, "ROUTE_POLICY_MAP", {})
        if isinstance(raw, dict):
            entries.update(raw)
    return entries


def plugin_route_authz_class_entries() -> dict[tuple[str, str], str]:
    entries: dict[tuple[str, str], str] = {}
    for module in _webapi_extension_modules():
        raw = getattr(module, "ROUTE_AUTHZ_CLASS_MAP", {})
        if isinstance(raw, dict):
            entries.update(raw)
    return entries


__all__ = [
    "include_plugin_webapi_routers",
    "plugin_route_authz_class_entries",
    "plugin_route_policy_entries",
]

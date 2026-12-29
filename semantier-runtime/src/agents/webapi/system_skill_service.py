from __future__ import annotations

import asyncio
import base64
import logging
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import threading
import time
from typing import Any
import uuid

import httpx
from fastapi import File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect

from agents.auth_db import (
    auth_db_path,
    get_feishu_bot_config_for_user,
    get_user_settings_for_user,
    get_weixin_runtime_account,
    save_workspace_config,
    upsert_user_settings_for_user,
    save_weixin_runtime_account,
    update_weixin_runtime_account_state,
)
from agents.route_policy import (
    RouteAuthorizationClass,
    classify_authorization_class,
    forwarded_upstream_allowed,
)
from agents import company_dataset_imports
from agents.workspace_uploads import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    WorkspaceUploadError,
    save_workspace_upload,
)
from agents.auth_session import (
    RequestContext,
    VT_BROWSER_SESSION_COOKIE,
    VT_SESSION_COOKIE,
    auth_context_payload,
    browser_session_nonce,
    browser_session_nonce_hash,
    create_vt_session_token,
    decode_vt_session_token,
    request_context_from_request,
    request_user_agent_hash,
    session_grace_window_seconds,
    session_cookie_max_age,
    session_issue_time,
)
from agents.webapi.deps import ensure_repo_hermes_agent_on_path as _ensure_repo_hermes_agent_on_path
import importlib
import importlib.util
import sys
import yaml

def _compat_attr(name: str):
    compat_module = sys.modules.get("agents.webapi_gateway")
    if compat_module is not None and name in vars(compat_module):
        return getattr(compat_module, name)
    return globals()[name]

_MARKETPLACE_PLUGIN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_INSTALL_LOCK_RELATIVE_PATH = Path(".semantier") / "install-lock.json"


def _repo_local_marketplace_root() -> Path:
    return Path(__file__).resolve().parents[3] / "semantier-skills"


def _read_yaml_file(path: Path) -> dict[str, Any]:
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _directory_content_hash(root: Path) -> str:
    digest = hashlib.sha256()
    # Match the native installer's host-independent relative path ordering.
    for path in sorted((item for item in root.rglob("*") if item.is_file()),
                       key=lambda item: item.relative_to(root).parts):
        if "__pycache__" in path.parts:
            continue
        try:
            relative = path.relative_to(root).as_posix()
            data = path.read_bytes()
        except OSError:
            continue
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


def _pinned_plugin_release(source_dir: Path, identifier: str, selection: dict | None):
    """Bind the selected catalog release to the package shipped on this host."""
    catalog = source_dir.parent.parent / "marketplace" / "index.json"
    entries = json.loads(catalog.read_text())["skills"] if catalog.is_file() else []
    path = f"plugins/{source_dir.name}"
    matches = [row for row in entries if row.get("path") == path and "package_ref" in row]
    manifest = _read_yaml_file(source_dir / "plugin.yaml")
    if not matches and selection is None and manifest.get("exact_market_release") is not True:
        return None
    if len(matches) != 1 or not isinstance(selection, dict):
        raise HTTPException(409, "Selected plugin release unavailable on this host")
    row = matches[0]
    expected = {key: row.get(key) for key in ("id", "source", "path", "version", "package_ref", "content_hash")}
    if (selection != expected or row.get("type") != "plugin" or identifier != expected["id"]
            or expected["source"] != "custom-marketplace"
            or not re.fullmatch(r"[a-f0-9]{40}", str(expected["package_ref"]))
            or manifest.get("name") != source_dir.name or str(manifest.get("version")) != expected["version"]
            or expected["content_hash"] != _directory_content_hash(source_dir)):
        raise HTTPException(409, "Selected plugin release does not match deployed package")
    return expected


def bundled_plugin_catalog() -> dict[str, Any]:
    """Project the exact shipped Marketplace; Hosted Workspace has no public egress.

    This is a read-only view of the existing package owner, not an additional
    catalog or a network fallback. Pinned rows must verify against the deployed
    source using the same release validator used by installation. Preserve the
    already-supported unpinned bundled entries without manufacturing a pin.
    """
    try:
        root = _repo_local_marketplace_root()
        _ensure_repo_hermes_agent_on_path()
        from hermes_cli.semantier_plugin_catalog import unique_catalog_object
        catalog = json.loads((root / "marketplace" / "index.json").read_text(encoding="utf-8"), object_pairs_hook=unique_catalog_object)
        if catalog.get("source") != "static-index" or not isinstance(catalog.get("skills"), list):
            raise ValueError("Invalid bundled Marketplace index")
        rows = []
        seen = set()
        for row in catalog["skills"]:
            if not isinstance(row, dict):
                raise ValueError("Invalid Marketplace row")
            if row.get("type") != "plugin":
                continue
            name = row.get("name")
            if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name)
                    or row.get("source") != "custom-marketplace"
                    or row.get("repo") != "https://github.com/chris-han/semantier-skills"
                    or row.get("path") != f"plugins/{name}"
                    or row.get("id") != f"chris-han/semantier-skills/plugins/{name}"
                    or name in seen):
                raise ValueError("Invalid bundled plugin identity")
            source_dir, resolved_name = _resolve_repo_local_plugin_source(row["id"], row["path"])
            if resolved_name != name:
                raise ValueError("Bundled plugin source identity differs")
            if "package_ref" in row or "content_hash" in row:
                selection = {key: row.get(key) for key in ("id", "source", "path", "version", "package_ref", "content_hash")}
                if _pinned_plugin_release(source_dir, row["id"], selection) != selection:
                    raise ValueError("Bundled plugin release differs")
                if "native" in row:
                    _ensure_repo_hermes_agent_on_path()
                    from hermes_cli.semantier_plugin_catalog import verify_native_release
                    verify_native_release(row, selection, source_dir)
            seen.add(name)
            rows.append(row)
        return {"ok": True, "skills": rows}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, HTTPException):
        raise HTTPException(503, "Bundled Semantier plugin catalog unavailable") from None


def _read_install_lock(target_home: Path) -> dict[str, Any]:
    lock_path = target_home / _INSTALL_LOCK_RELATIVE_PATH
    try:
        loaded = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        loaded = {}
    lock = loaded if isinstance(loaded, dict) else {}
    lock.setdefault("version", 1)
    for section in ("plugins", "skills", "tools"):
        if not isinstance(lock.get(section), dict):
            lock[section] = {}
    return lock


def _write_install_lock(target_home: Path, lock: dict[str, Any]) -> None:
    lock_path = target_home / _INSTALL_LOCK_RELATIVE_PATH
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps(lock, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _record_repo_local_plugin_install(
    *,
    target_home: Path,
    plugin_name: str,
    source_dir: Path,
    identifier: str,
    package_path: str,
    release: dict | None = None,
    application_scope=None,
) -> None:
    manifest = _read_yaml_file(source_dir / "plugin.yaml")
    now = datetime.now(timezone.utc).isoformat()
    lock = _read_install_lock(target_home)
    entry = {
        "type": "plugin",
        "identifier": identifier,
        "source": "repo-local-marketplace",
        "path": package_path.strip().strip("/") or f"plugins/{plugin_name}",
        "version": str(manifest.get("version") or "").strip() or None,
        "content_hash": _directory_content_hash(source_dir),
        "updated_at": now,
    }
    if release is not None:
        entry["release"] = release
    if application_scope:
        entry.update(application_scope)
    lock["plugins"][plugin_name] = {
        key: value for key, value in entry.items() if value is not None
    }
    _write_install_lock(target_home, lock)


def _remove_repo_local_plugin_install_record(*, target_home: Path, plugin_name: str) -> None:
    lock = _read_install_lock(target_home)
    lock.get("plugins", {}).pop(plugin_name, None)
    _write_install_lock(target_home, lock)


def _infer_marketplace_package_type(identifier: str, package_type: str) -> str:
    normalized = package_type.strip().lower()
    if normalized in {"plugin", "skill"}:
        return normalized
    if "/plugins/" in identifier:
        return "plugin"
    return "skill"


def _resolve_repo_local_plugin_source(identifier: str, package_path: str) -> tuple[Path, str]:
    normalized_path = package_path.strip().strip("/")
    if not normalized_path and "/plugins/" in identifier:
        normalized_path = identifier.split("/", 2)[-1]
    plugin_name = _plugin_name_from_marketplace_path(normalized_path)

    marketplace_root = _repo_local_marketplace_root().resolve()
    source_dir = (marketplace_root / normalized_path).resolve()
    try:
        source_dir.relative_to(marketplace_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="plugin marketplace path escapes repository root") from exc

    if not source_dir.exists() or not source_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"plugin source not found: {normalized_path}")
    if not (source_dir / "plugin.yaml").exists():
        raise HTTPException(status_code=400, detail=f"plugin manifest missing at {normalized_path}")

    return source_dir, plugin_name


def _plugin_name_from_marketplace_path(package_path: str) -> str:
    normalized_path = package_path.strip().strip("/")
    if not normalized_path:
        raise HTTPException(status_code=400, detail="plugin marketplace path required")
    if "\\" in normalized_path:
        raise HTTPException(status_code=400, detail="invalid plugin marketplace path")
    if ".." in normalized_path.split("/"):
        raise HTTPException(status_code=400, detail="invalid plugin marketplace path")
    if not normalized_path.startswith("plugins/"):
        raise HTTPException(status_code=400, detail="plugin marketplace path must start with 'plugins/'")

    plugin_name = normalized_path.rsplit("/", 1)[-1].strip()
    if not plugin_name or not _MARKETPLACE_PLUGIN_ID_RE.fullmatch(plugin_name):
        raise HTTPException(status_code=400, detail="invalid plugin marketplace path")
    return plugin_name


def _install_repo_local_plugin(
    *,
    target_home: Path,
    source_dir: Path,
    plugin_name: str,
    force: bool,
) -> None:
    _ensure_repo_hermes_agent_on_path()
    from agents.launcher import _workspace_bootstrap_lock
    from agents.semantier_agent import _hermes_home_bound
    from hermes_cli.plugins_cmd import dashboard_set_agent_plugin_enabled, _toggle_plugin_toolset

    with _workspace_bootstrap_lock(target_home):
        target_plugins_dir = target_home / "plugins"
        target_plugins_dir.mkdir(parents=True, exist_ok=True)
        target_dir = target_plugins_dir / plugin_name

        if target_dir.exists():
            if force:
                shutil.rmtree(target_dir)

        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

        with _hermes_home_bound(target_home):
            # The gateway may have discovered plugins before this package existed.
            # Refresh registration so enablement can expose its actual toolset.
            from hermes_cli.plugins import discover_plugins
            discover_plugins(force=True)
            result = dashboard_set_agent_plugin_enabled(plugin_name, enabled=True)
            if not result.get("ok"):
                raise HTTPException(
                    status_code=500,
                    detail=str(result.get("error") or f"failed to enable plugin '{plugin_name}'"),
                )
            # Enablement can admit a package that discovery initially skipped.
            # Register its tools before resolving the actual platform toolset.
            discover_plugins(force=True)
            _toggle_plugin_toolset(plugin_name, enable=True)
            _sync_plugin_skill_external_dir(
                target_home=target_home,
                plugin_dir=target_dir,
                enabled=True,
            )
            _remove_materialized_plugin_skill(target_home=target_home, plugin_dir=target_dir)


def _uninstall_repo_local_plugin(
    *,
    target_home: Path,
    plugin_name: str,
) -> None:
    _ensure_repo_hermes_agent_on_path()
    from agents.launcher import _workspace_bootstrap_lock
    from agents.semantier_agent import _hermes_home_bound
    from hermes_cli.plugins_cmd import dashboard_set_agent_plugin_enabled

    with _workspace_bootstrap_lock(target_home):
        target_dir = target_home / "plugins" / plugin_name
        if not target_dir.exists() or not target_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"plugin '{plugin_name}' is not installed")

        with _hermes_home_bound(target_home):
            _remove_materialized_plugin_skill(target_home=target_home, plugin_dir=target_dir)
            _sync_plugin_skill_external_dir(
                target_home=target_home,
                plugin_dir=target_dir,
                enabled=False,
            )
            result = dashboard_set_agent_plugin_enabled(plugin_name, enabled=False)
            if not result.get("ok"):
                raise HTTPException(
                    status_code=500,
                    detail=str(result.get("error") or f"failed to disable plugin '{plugin_name}'"),
                )
        shutil.rmtree(target_dir)


@contextmanager
def _preserve_pinned_install(home: Path, target: Path, source: Path):
    """Restore the incumbent package and its profile entries if activation fails."""
    if not home.is_absolute() or home.is_symlink():
        raise ValueError("Pinned plugin install requires a local workspace")
    guard = nullcontext()
    if os.name == "nt":
        from storage.governed_file_io import pinned_windows_directory

        guard = pinned_windows_directory(home, (), allow_flush=True)
    with guard, _plugin_rollback(home, target, source):
        yield


@contextmanager
def _plugin_rollback(home: Path, target: Path, source: Path):
    paths = [target, home / "config.yaml", home / _INSTALL_LOCK_RELATIVE_PATH]
    skill = _plugin_skill_metadata(source)
    if skill:
        paths.append(_materialized_plugin_skill_dir(home, skill_name=skill[0]))
    root = home.resolve(strict=True)
    if any(path.is_symlink() or path.is_junction() or not path.resolve().is_relative_to(root)
           for path in paths):
        raise ValueError("Pinned plugin install path outside the workspace")
    # Exclusive creation inside the locked workspace. Never reuse an existing
    # recovery directory or delete its contents on a name collision.
    backup = home / f".plugin-install-{uuid.uuid4().hex}"
    backup.mkdir(mode=0o700)
    try:
        for index, path in enumerate(paths):
            saved = backup / str(index)
            if path.is_dir():
                shutil.copytree(path, saved, symlinks=True)
            elif path.exists():
                shutil.copy2(path, saved)
    except BaseException:
        shutil.rmtree(backup)
        raise
    try:
        yield
    except BaseException:
        from hermes_cli.plugins import discover_plugins
        from runtime_paths import bind_workspace_env

        with bind_workspace_env(home):
            for index, path in enumerate(paths):
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
                saved = backup / str(index)
                if saved.exists():
                    saved.replace(path)
            discover_plugins(force=True)
        shutil.rmtree(backup)
        raise
    else:
        shutil.rmtree(backup)


@contextmanager
def _plugin_transaction(home, name, workspace_id):
    """Pin the scope before the workspace lock can create its first file."""
    from agents.launcher import _workspace_bootstrap_lock

    with ExitStack() as handles:
        _check_application_paths(home, name, workspace_id, handles=handles)
        with _workspace_bootstrap_lock(home):
            # Another installer may have committed while this one waited.
            _check_application_paths(home, name, workspace_id)
            yield


def install_repo_local_plugin_transaction(
    *,
    target_home: Path,
    source_dir: Path,
    plugin_name: str,
    force: bool,
    workspace_id: str | None,
    identifier: str,
    package_path: str,
    selection: dict | None = None,
    actor=None,
    action="install",
) -> dict | None:
    with _plugin_transaction(target_home, plugin_name, workspace_id):
        target = target_home / "plugins" / plugin_name
        app = _managed_release_row(plugin_name)
        scope = None
        if app:
            source_dir, _ = _managed_release_source(app, selection, actor)
            if (
                identifier != app["id"]
                or package_path != app["path"]
                or force
                or actor.hermes_home != target_home
                or actor.workspace_id != workspace_id
                or actor.member_role not in {"owner", "admin"}
                or action not in {"install", "update", "enable", "disable"}
            ):
                raise HTTPException(403, "Application installation denied")
            release = selection
            scope = dict(
                workspace_id=workspace_id, organization_id=actor.organization_id
            )
            if target.exists() or action in {"enable", "disable"}:
                incumbent = _read_install_lock(target_home)["plugins"].get(
                    plugin_name, {}
                )
                if (
                    any(incumbent.get(k) != v for k, v in scope.items())
                    or not target.is_dir()
                    or target.is_symlink()
                    or target.parent.is_symlink()
                    or any(p.is_symlink() for p in target.rglob("*"))
                    or _directory_content_hash(target) != incumbent.get("content_hash")
                ):
                    raise HTTPException(409, "Application incumbent differs")
                if action in {"enable", "disable"}:
                    if release != incumbent.get("release"):
                        raise HTTPException(409, "Application selection changed")
                    from agents.semantier_agent import _hermes_home_bound
                    from hermes_cli.plugins_cmd import (
                        dashboard_set_agent_plugin_enabled,
                    )

                    with (
                        _preserve_pinned_install(target_home, target, source_dir),
                        _hermes_home_bound(target_home),
                    ):
                        if not dashboard_set_agent_plugin_enabled(
                            plugin_name, enabled=action == "enable"
                        ).get("ok"):
                            raise HTTPException(
                                409, "Application enablement unavailable"
                            )
                        _record_repo_local_plugin_install(
                            target_home=target_home,
                            plugin_name=plugin_name,
                            source_dir=source_dir,
                            identifier=identifier,
                            package_path=package_path,
                            release=release,
                            application_scope=scope,
                        )
                        persist_runtime_config_to_workspace_db(
                            workspace_id=workspace_id, target_home=target_home
                        )
                    return release
                force = True
        else:
            # A retired application must never fall through to legacy package copy.
            prior = _read_install_lock(target_home)["plugins"].get(plugin_name, {})
            if (not isinstance(prior, dict) or prior.get("workspace_id")
                    or action not in {"install", "update"}):
                raise HTTPException(409, "Application selection unavailable")
            release = _pinned_plugin_release(source_dir, identifier, selection)
        if (
            release
            and target.exists()
            and _directory_content_hash(target) != release["content_hash"]
            and not force
        ):
            raise HTTPException(409, "Installed plugin differs from selected package")
        with (
            _preserve_pinned_install(target_home, target, source_dir)
            if release
            else nullcontext()
        ):
            _install_repo_local_plugin(
                target_home=target_home,
                source_dir=source_dir,
                plugin_name=plugin_name,
                force=force,
            )
            if release and _directory_content_hash(target) != release["content_hash"]:
                raise HTTPException(
                    409, "Installed plugin content differs from selected package"
                )
            _record_repo_local_plugin_install(
                target_home=target_home,
                plugin_name=plugin_name,
                source_dir=source_dir,
                identifier=identifier,
                package_path=package_path,
                release=release,
                application_scope=scope,
            )
            persist_runtime_config_to_workspace_db(
                workspace_id=workspace_id,
                target_home=target_home,
            )
        return release


def uninstall_repo_local_plugin_transaction(
    *,
    target_home: Path,
    plugin_name: str,
    workspace_id: str | None,
    actor=None,
) -> None:
    with _plugin_transaction(target_home, plugin_name, workspace_id):
        existing = _read_install_lock(target_home)["plugins"].get(plugin_name, {})
        if existing.get("workspace_id") or _managed_release_row(plugin_name):
            if (
                not actor
                or not actor.authenticated
                or not actor.session_token_hash
                or actor.hermes_home != target_home
                or actor.membership_status != "active"
                or actor.member_role not in {"owner", "admin"}
                or actor.workspace_id != existing.get("workspace_id")
                or actor.organization_id != existing.get("organization_id")
            ):
                raise HTTPException(403, "Application removal denied")
        _uninstall_repo_local_plugin(target_home=target_home, plugin_name=plugin_name)
        _remove_repo_local_plugin_install_record(
            target_home=target_home,
            plugin_name=plugin_name,
        )
        persist_runtime_config_to_workspace_db(
            workspace_id=workspace_id,
            target_home=target_home,
        )


def persist_runtime_config_to_workspace_db(*, workspace_id: str | None, target_home: Path) -> None:
    normalized_workspace_id = str(workspace_id or "").strip()
    if not normalized_workspace_id:
        return
    config_path = target_home / "config.yaml"
    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        loaded = {}
    config = loaded if isinstance(loaded, dict) else {}
    save_workspace_config(normalized_workspace_id, config)


def _plugin_skill_metadata(plugin_dir: Path) -> tuple[str, Path] | None:
    skill_path = plugin_dir / "SKILL.md"
    if not skill_path.exists():
        return None
    try:
        raw = skill_path.read_text(encoding="utf-8")
    except OSError:
        return None
    meta: dict[str, Any] = {}
    if raw.startswith("---\n"):
        end = raw.find("\n---", 4)
        if end != -1:
            try:
                parsed = yaml.safe_load(raw[4:end]) or {}
            except yaml.YAMLError:
                parsed = {}
            if isinstance(parsed, dict):
                meta = parsed
    skill_name = str(meta.get("name") or "").strip() or skill_path.parent.name
    if not skill_name:
        return None
    return skill_name, skill_path


def _materialized_plugin_skill_dir(target_home: Path, *, skill_name: str) -> Path:
    return target_home / "skills" / "productivity" / skill_name


def _sync_plugin_skill_external_dir(*, target_home: Path, plugin_dir: Path, enabled: bool) -> None:
    config_path = target_home / "config.yaml"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        config = {}
    if not isinstance(config, dict):
        config = {}

    skills_cfg = config.get("skills")
    if not isinstance(skills_cfg, dict):
        skills_cfg = {}
        config["skills"] = skills_cfg

    external_dirs = skills_cfg.get("external_dirs")
    if isinstance(external_dirs, str):
        external_dirs = [external_dirs]
    if not isinstance(external_dirs, list):
        external_dirs = []

    plugin_skill_dir = str(plugin_dir.resolve())
    normalized: list[str] = []
    for item in external_dirs:
        text = str(item or "").strip()
        if not text:
            continue
        try:
            resolved = str(Path(text).expanduser().resolve())
        except OSError:
            resolved = text
        if resolved == plugin_skill_dir and not enabled:
            continue
        if resolved not in normalized:
            normalized.append(resolved)

    if enabled and (plugin_dir / "SKILL.md").exists() and plugin_skill_dir not in normalized:
        normalized.append(plugin_skill_dir)

    skills_cfg["external_dirs"] = normalized
    target_home.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _remove_materialized_plugin_skill(*, target_home: Path, plugin_dir: Path) -> None:
    metadata = _plugin_skill_metadata(plugin_dir)
    if metadata is None:
        return
    skill_name, _skill_path = metadata
    target_dir = _materialized_plugin_skill_dir(target_home, skill_name=skill_name)
    if target_dir.exists():
        shutil.rmtree(target_dir)


def _plugin_entry_exists(path, *, directory):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    redirected = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    expected = stat.S_ISDIR(info.st_mode) if directory else (
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    )
    if redirected or not expected:
        raise ValueError("Unsafe plugin path")
    return True


def _check_application_paths(home, name, workspace_id, *, handles=None):
    from agents.gateway_identity import resolve_workspace_paths

    try:
        if not home.is_absolute() or home.resolve(strict=True) != home:
            raise ValueError("Noncanonical plugin home")
        if workspace_id and (home.name != workspace_id or home != resolve_workspace_paths(workspace_id)[1]):
            raise ValueError("Plugin workspace mismatch")
        if name in {".", ".."} or not _MARKETPLACE_PLUGIN_ID_RE.fullmatch(name):
            raise ValueError("Invalid plugin directory")
        for parts in ((), ("plugins",), (".semantier",), ("skills",), ("skills", "productivity")):
            if not _plugin_entry_exists(home.joinpath(*parts), directory=True):
                continue
            if os.name == "nt" and handles is not None:
                from storage.governed_file_io import pinned_windows_directory

                handles.enter_context(pinned_windows_directory(home, parts, allow_flush=True))
        _plugin_entry_exists(home / "plugins" / name, directory=True)
        for rel in ("config.yaml", _INSTALL_LOCK_RELATIVE_PATH, ".semantier-bootstrap.lock"):
            _plugin_entry_exists(home / rel, directory=False)
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "Unsafe application path") from exc


def _managed_release_row(name):
    root = _repo_local_marketplace_root()
    index = root / "marketplace/index.json"
    if not index.exists():
        return None
    _ensure_repo_hermes_agent_on_path()
    from hermes_cli.semantier_plugin_catalog import unique_catalog_object

    doc = json.loads(index.read_bytes(), object_pairs_hook=unique_catalog_object)
    rows = [
        r
        for r in doc["skills"]
        if r.get("path") == f"plugins/{name}"
        or (r.get("type") == "plugin" and r.get("name") == name)
    ]
    if not any("application" in r or "native" in r for r in rows):
        return None
    if (
        len(rows) != 1
        or doc.get("source") != "static-index"
        or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name)
        or index.is_symlink()
        or index.parent.is_symlink()
    ):
        raise HTTPException(409, "Invalid application catalog")
    row = rows[0]
    if (
        row.get("repo") != "https://github.com/chris-han/semantier-skills"
        or row.get("path") != f"plugins/{name}"
        or row.get("id") != f"chris-han/semantier-skills/plugins/{name}"
        or row.get("name") != name
        or row.get("type") != "plugin"
        or row.get("source") != "custom-marketplace"
        or len(set(row) & {"application", "native"}) != 1
        or "local_setup" in row
        or not isinstance(row.get("application", row.get("native")), dict)
    ):
        raise HTTPException(409, "Invalid application owner")
    return row


def _application_row(name):
    row = _managed_release_row(name)
    return row if row and "application" in row else None


def _approved_release_path(row, selection):
    source = _repo_local_marketplace_root()
    for part in ("releases", selection["package_ref"], "plugins", row["name"]):
        source = source / part
        if source.is_symlink() or not source.is_dir():
            raise HTTPException(409, "Missing approved package")
    return source


def _require_managed_actor(ctx, policy):
    if (
        not ctx
        or not ctx.authenticated
        or not ctx.session_token_hash
        or not ctx.user_id
        or not ctx.organization_id
        or not ctx.workspace_id
        or ctx.membership_status != "active"
        or not isinstance(policy.get("roles"), list)
        or ctx.member_role not in policy["roles"]
    ):
        raise HTTPException(403, "Application scope unavailable")


def _managed_release_source(row, selection, ctx):
    if "application" in row:
        return _application_source(row, selection, ctx)
    # Native-only packages use the same approved publisher snapshot, exact
    # content verifier, signed scope and installation generation. No module
    # renderer, operation execution grant or native callback is created here.
    _ensure_repo_hermes_agent_on_path()
    from hermes_cli.semantier_plugin_catalog import (
        approved_native_releases,
        verify_native_release,
    )

    _require_managed_actor(ctx, row["native"])
    try:
        releases, declarations = approved_native_releases(row, with_operations=True)
        if selection not in releases or selection["package_ref"] not in declarations:
            raise ValueError("Selected native release unavailable")
        source = _approved_release_path(row, selection)
        declaration = verify_native_release(row, selection, source)
        return source, declaration
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(409, "Invalid native release") from exc


def _application_source(row, selection, ctx):
    """Only local snapshots from the incumbent publisher. No request chooses a URL or directory."""
    from agents.runtime_inventory import _renderer_module_descriptor

    _ensure_repo_hermes_agent_on_path()
    from hermes_cli.semantier_plugin_catalog import verify_release_tree

    policy = row["application"]
    _require_managed_actor(ctx, policy)
    from hermes_cli.semantier_plugin_catalog import approved_application_releases
    try:
        releases, device_declarations = approved_application_releases(row, with_operations=True)
        if selection not in releases:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise HTTPException(409, "Selected application release unavailable") from None
    source = _approved_release_path(row, selection)
    try:
        manifest = _read_yaml_file(source / "plugin.yaml")
        verify_release_tree(
            selection, manifest, source, strict_manifest=True,
            device_operations=device_declarations.get(selection["package_ref"], ()),
        )
        module = _renderer_module_descriptor(source, manifest)
        operations = policy.get("operations")
        if (
            manifest.get("exact_market_release") is not True
            or not module
            or module["sdkContract"] != "hermes.plugin-sdk.v1"
            or not module["routes"]
            or module["routes"] != policy.get("routes")
            or module.get("contributionRoutes")
            or not isinstance(operations, list)
            or operations != manifest.get("operations", [])
            or any(
                not isinstance(x, str) or not re.fullmatch("[a-z][a-z0-9_.-]*", x)
                for x in operations
            )
        ):
            raise ValueError
    except (KeyError, ValueError, TypeError, OSError) as exc:
        raise HTTPException(409, "Invalid application release") from exc
    return source, dict(
        module, release=selection, operations=operations, firstPartyPinned=True
    )


def installed_managed_release(ctx, name):
    from agents.runtime_inventory import _plugin_enabled_names

    _ensure_repo_hermes_agent_on_path()
    from hermes_cli.semantier_plugin_catalog import verify_release_tree

    home = ctx.hermes_home
    row = _managed_release_row(name)
    if not row:
        return None
    _check_application_paths(home, name, ctx.workspace_id)
    lock = _read_install_lock(home)["plugins"].get(name, {})
    selection = lock.get("release")
    source, module = _managed_release_source(row, selection, ctx)
    installed = home / "plugins" / name
    config = _read_yaml_file(home / "config.yaml")
    if (
        lock.get("identifier") != row["id"]
        or lock.get("source") != "repo-local-marketplace"
        or lock.get("path") != row["path"]
        or lock.get("content_hash") != selection["content_hash"]
        or lock.get("version") != selection["version"]
        or lock.get("workspace_id") != ctx.workspace_id
        or lock.get("organization_id") != ctx.organization_id
        or installed.is_symlink()
        or installed.parent.is_symlink()
        or name not in _plugin_enabled_names(config)
        or name in config["plugins"].get("disabled", [])
    ):
        raise ValueError("Application disabled or scope changed")
    if "native" in row:
        from hermes_cli.semantier_plugin_catalog import verify_native_release

        if verify_native_release(row, selection, installed) != module:
            raise ValueError("Installed native package differs")
    else:
        from hermes_cli.semantier_plugin_catalog import approved_application_releases
        _, device_declarations = approved_application_releases(row, with_operations=True)
        verify_release_tree(
            selection, _read_yaml_file(installed / "plugin.yaml"), installed,
            device_operations=device_declarations.get(selection["package_ref"], ()),
            strict_manifest=True,
        )
    generation = lock.get("updated_at")
    if not isinstance(generation, str) or not generation:
        raise ValueError("Application installation generation unavailable")
    return source, dict(module, generation=generation)


def installed_application(ctx, name):
    if _application_row(name) is None:
        return None
    current = installed_managed_release(ctx, name)
    # The native-only declaration cannot become a renderer capability even if
    # a publisher refresh occurs between the two current catalog reads.
    if not current or current[1].get("firstPartyPinned") is not True or current[1].get("sdkContract") != "hermes.plugin-sdk.v1":
        raise ValueError("Renderer application unavailable")
    return current


def installed_native_operation(ctx, name, operation, generation=None):
    """Read the current exact native capability declaration for a live signed actor.

    This is not native effect admission, gesture evidence, delegation, or a
    capability grant. The original-window/Work owner revalidates identity,
    resource selection, approval and reservation independently before dispatch.
    Returns the verified installed root and an internal declaration only.
    """
    try:
        if not isinstance(operation, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]*", operation):
            raise ValueError
        row = _managed_release_row(name)
        if not row:
            raise ValueError
        source, current = installed_managed_release(ctx, name)
        release = current["release"]
        installed = ctx.hermes_home / "plugins" / name
        if generation is not None and generation != current["generation"]:
            raise ValueError
        if "native" in row:
            operations = current["operations"]
            roles = current["roles"]
            entry = current["entry_sha256"]
        else:
            from hermes_cli.semantier_plugin_catalog import (
                approved_application_releases,
                verify_release_tree,
            )
            _, declarations = approved_application_releases(row, with_operations=True)
            operations = declarations.get(release["package_ref"], ())
            roles = tuple(row["application"]["roles"])
            if operation not in operations:
                raise ValueError
            entry = verify_release_tree(
                release, _read_yaml_file(installed / "plugin.yaml"), installed,
                device_operations=operations, strict_manifest=True,
            )
            if entry != verify_release_tree(
                release, _read_yaml_file(source / "plugin.yaml"), source,
                device_operations=operations, strict_manifest=True,
            ):
                raise ValueError
        if (
            operation not in operations
            or ctx.member_role not in roles
            or not isinstance(entry, str)
            or not re.fullmatch(r"[a-f0-9]{64}", entry)
        ):
            raise ValueError
        return installed, {
            "release": dict(release), "generation": current["generation"],
            "operation": operation, "entry_sha256": entry,
        }
    except (HTTPException, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise HTTPException(403, "Native application operation unavailable") from exc


def require_application_operation(request, actor, operation):
    """An SDK declaration is an extra constraint. Existing owner checks still apply."""
    headers = request.headers
    name = headers.get("x-semantier-application", "")
    try:
        if not re.fullmatch("[a-z0-9][a-z0-9_-]*", name):
            raise ValueError
        source, module = installed_application(actor, name)
        expected = {
            "x-semantier-application": name,
            "x-semantier-installation": module["generation"],
            "x-semantier-user-id": actor.user_id,
            "x-semantier-workspace-id": actor.workspace_id,
            "x-semantier-organization-id": actor.organization_id,
        }
        if operation not in module["operations"] or any(
            headers.getlist(key) != [value] for key, value in expected.items()
        ):
            raise ValueError
        return source, module
    except (HTTPException, OSError, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(403, "Application operation unavailable") from exc

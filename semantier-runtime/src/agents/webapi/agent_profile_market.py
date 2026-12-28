"""Serve published, build-pinned Market profiles through native Hermes import."""

from hashlib import sha256
from io import BytesIO
import json
import os
import re
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import yaml

from fastapi import HTTPException

from agents.auth_session import RequestContext
from agents.core_file_scope import reject_links, require_workspace_path_binding
from agents.webapi.deps import ensure_repo_hermes_agent_on_path
from agents.webapi.system_skill_service import _repo_local_marketplace_root


def _published_entries(root):
    try:
        catalog = json.loads((root / "marketplace" / "index.json").read_text(encoding="utf-8"))
        entries = catalog["agent_profiles"]
        if catalog["source"] != "static-index" or not isinstance(entries, list):
            raise ValueError
        if len({entry["id"] for entry in entries}) != len(entries):
            raise ValueError
        return entries
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "Published Agent Profile catalog unavailable") from None


def _profile_identity(identifier):
    return re.fullmatch(r"chris-han/semantier-skills/profiles/([a-z0-9][a-z0-9-]*)", identifier)


def list_agent_profiles(home: Path):
    results = []
    for entry in _published_entries(_repo_local_marketplace_root()):
        match = _profile_identity(entry["id"])
        if match and entry.get("type") == "agent-profile":
            results.append({
                **entry,
                "installed": (home / "profiles" / match[1] / "profile.yaml").is_file(),
            })
    return results


def _verified_archive(identifier: str) -> tuple[str, bytes]:
    root = _repo_local_marketplace_root()
    entry = next((entry for entry in _published_entries(root) if entry["id"] == identifier), None)
    if entry is None or entry.get("type") != "agent-profile":
        raise HTTPException(404, "Agent Profile is not listed")
    match = _profile_identity(identifier)
    version = entry.get("version", "")
    commit = entry.get("source_commit", "")
    digest = entry.get("sha256", "")
    if (not match or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
            or not re.fullmatch(r"[0-9a-f]{40}", commit) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise HTTPException(503, "Invalid published Agent Profile identity")
    name = match[1]
    release = f"releases/profiles/{name}/{version}/{name}-{version}.tar.gz"
    url = f"https://raw.githubusercontent.com/chris-han/semantier-skills/{commit}/{release}"
    if entry.get("source_path") != f"profiles/{name}" or entry.get("archive_url") != url:
        raise HTTPException(503, "Invalid published Agent Profile archive")
    archive = root / release
    try:
        with archive.open("rb") as handle:
            data = handle.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024 or sha256(data).hexdigest() != digest:
            raise ValueError
    except (OSError, ValueError):
        raise HTTPException(503, "Published Agent Profile archive could not be verified") from None

    return name, data


def _profile_install_home(ctx: RequestContext) -> Path:
    from agents.auth_db import load_users
    from runtime_paths import _workspaces_root

    denied = HTTPException(403, "Current Agent Profile workspace required")
    if (not isinstance(ctx, RequestContext) or not ctx.authenticated or not ctx.user_id
            or not ctx.workspace_id or not ctx.workspace_slug
            or not isinstance(ctx.workspace_root, Path) or not isinstance(ctx.hermes_home, Path)):
        raise denied
    user = load_users().get(ctx.user_id)
    if (not user or user.get("disabled") or user.get("status", "active") != "active"
            or user.get("workspace_id") != ctx.workspace_id
            or user.get("workspace_slug") != ctx.workspace_slug):
        raise denied
    try:
        # The gateway resolver can canonicalize links. Check the lexical path too.
        local = os.environ.get("SEMANTIER_LOCAL_STATE_DIR")
        if local and not os.environ.get("SEMANTIER_WORKSPACES_ROOT", "").strip():
            reject_links(Path(local).expanduser().absolute())
        else:
            reject_links(_workspaces_root().absolute() / ctx.workspace_id)
        home = require_workspace_path_binding(ctx)
        if (home != ctx.workspace_root or home != ctx.hermes_home or home.name != ctx.workspace_id
                or not home.is_dir() or home.resolve(strict=True) != home):
            raise denied
        reject_links(home / "profiles")
    except (OSError, ValueError, RuntimeError):
        raise denied from None
    return home


def install_agent_profile(ctx: RequestContext, identifier: str):
    name, data = _verified_archive(identifier)
    home = _profile_install_home(ctx)
    ensure_repo_hermes_agent_on_path()
    from hermes_constants import (
        get_default_hermes_root, reset_profile_owner_root_override, set_profile_owner_root_override,
    )
    from hermes_cli.profiles import import_profile

    owner = set_profile_owner_root_override(home)
    try:
        if get_default_hermes_root() != home:
            raise HTTPException(403, "Agent Profile owner mismatch")
        with TemporaryDirectory(prefix="semantier-profile-", dir=home) as staging:
            staged = Path(staging) / "profile.tar.gz"
            staged.write_bytes(data)
            try:
                import_profile(str(staged), name)
            except FileExistsError:
                raise HTTPException(409, "Agent Profile already exists") from None
    finally:
        reset_profile_owner_root_override(owner)
    return {"ok": True, "identifier": identifier, "profile": name}


def _read_active_profile_marker(marker: Path) -> str | None:
    try:
        with marker.open(encoding="utf-8-sig") as handle:
            return handle.read(128).strip()
    except FileNotFoundError:
        return None


def selected_market_profile(home: Path) -> str | None:
    """Resolve the existing native activation marker within the workspace."""
    name = _read_active_profile_marker(home / "active_profile")
    # Hosted support is scoped to the published specialist in this delivery.
    if name != "knowledge-formation":
        return None
    _profile_instructions(home, name)
    return name


def hosted_market_profile_selection(home: Path) -> dict:
    name = "knowledge-formation"
    installed = (home / "profiles" / name / "profile.yaml").is_file()
    try:
        active = selected_market_profile(home) or "default"
    except (OSError, ValueError):
        raise HTTPException(409, "Selected Agent Profile is unavailable") from None
    return {"installed": installed, "activeProfile": active}


def activate_hosted_market_profile(home: Path, name: str) -> None:
    if name not in ("default", "knowledge-formation"):
        raise HTTPException(400, "Unsupported hosted Agent Profile")
    marker = home / "active_profile"
    if name == "default":
        if _read_active_profile_marker(marker) == "knowledge-formation":
            marker.unlink(missing_ok=True)
        return

    if not (home / "profiles" / name / "profile.yaml").is_file():
        raise HTTPException(409, "Install the Agent Profile first")
    try:
        _profile_instructions(home, name)
    except (OSError, ValueError):
        raise HTTPException(409, "Installed Agent Profile is unavailable") from None

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=home, delete=False) as staging:
        temporary = Path(staging.name)
        try:
            staging.write(name + "\n")
            staging.close()
            temporary.replace(marker)
        finally:
            temporary.unlink(missing_ok=True)


def _profile_instructions(home: Path, name: str) -> str:
    if name != "knowledge-formation":
        raise PermissionError("Unsupported hosted Agent Profile")
    profiles = home.resolve() / "profiles"
    profile = profiles / name
    paths = [profile / "SOUL.md", profile / "skills" / name / "SKILL.md"]
    texts = []
    for path in paths:
        if path.resolve() != path:
            raise PermissionError("Hosted Agent Profile path escapes its owner")
        with path.open(encoding="utf-8") as handle:
            content = handle.read(65_537)
        if not content.strip() or len(content) > 65_536:
            raise ValueError("Invalid hosted Agent Profile instructions")
        texts.append(content)
    return "\n\n".join(texts)


def installed_profile_instructions(home: Path, name: str) -> str:
    """Read the selected profile's exact installed SOUL and Skill bytes."""
    return _profile_instructions(home, name)


def published_profile_instructions(name: str) -> str:
    """Read only the published prompt assets inside the worker's pinned image."""
    if name != "knowledge-formation":
        raise PermissionError("Unsupported hosted Agent Profile")
    _, data = _verified_archive(f"chris-han/semantier-skills/profiles/{name}")
    paths = (f"{name}/SOUL.md", f"{name}/skills/{name}/SKILL.md")
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as archive:
        texts = []
        for path in paths:
            member = archive.getmember(path)
            if not member.isfile() or not 0 < member.size <= 65_536:
                raise ValueError("Invalid published Agent Profile instructions")
            with archive.extractfile(member) as handle:
                texts.append(handle.read().decode("utf-8"))
    return "\n\n".join(texts)


def effective_hosted_profile_binding(home: Path, name: str) -> dict:
    """Read back the exact installed specialist assets and usable native tools."""
    if name == "default":
        config_path = home.resolve() / "config.yaml"
        if config_path.resolve() != config_path or not config_path.is_file():
            raise ValueError("Default Agent Profile binding is unavailable")
        payload = config_path.read_bytes()
        if not payload or len(payload) > 1_048_576:
            raise ValueError("Default Agent Profile binding is invalid")
        return {
            "profile": "default",
            "distribution_version": None,
            "revision": "sha256:" + sha256(payload).hexdigest(),
            "soul_sha256": None,
            "skill_sha256": None,
            "skills": [],
            "tools": [],
        }
    if name != "knowledge-formation":
        raise PermissionError("Unsupported hosted Agent Profile")
    profile = home.resolve() / "profiles" / name
    paths = {
        "profile": profile / "profile.yaml",
        "distribution": profile / "distribution.yaml",
        "soul": profile / "SOUL.md",
        "skill": profile / "skills" / name / "SKILL.md",
    }
    payloads = {}
    for key, path in paths.items():
        if path.resolve() != path or not path.is_file():
            raise ValueError("Installed Agent Profile binding is incomplete")
        payload = path.read_bytes()
        if not payload or len(payload) > 65_536:
            raise ValueError("Installed Agent Profile binding is invalid")
        payloads[key] = payload
    try:
        distribution = yaml.safe_load(payloads["distribution"]) or {}
        config = yaml.safe_load((home / "config.yaml").read_bytes()) or {}
    except (OSError, yaml.YAMLError, TypeError):
        raise ValueError("Installed Agent Profile binding is unavailable") from None
    enabled = set(((config.get("plugins") or {}).get("enabled") or []))
    disabled = set(((config.get("plugins") or {}).get("disabled") or []))
    toolsets = set(((config.get("platform_toolsets") or {}).get("api_server") or []))
    tools = []
    if "knowledge_formation" in enabled - disabled and "knowledge_formation" in toolsets:
        tools = [
            "form_knowledge_candidate",
            "persist_formed_knowledge_candidate",
            "read_knowledge_candidate",
        ]
    hashes = {key: sha256(value).hexdigest() for key, value in payloads.items()}
    revision = sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "profile": name,
        "distribution_version": distribution.get("version"),
        "revision": "sha256:" + revision,
        "soul_sha256": "sha256:" + hashes["soul"],
        "skill_sha256": "sha256:" + hashes["skill"],
        "skills": [name],
        "tools": tools,
    }

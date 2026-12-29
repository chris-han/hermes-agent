from __future__ import annotations

from datetime import datetime, timezone
import os
import uuid

from fastapi import APIRouter

from fastapi import HTTPException, Request

from agents.auth_session import request_context_from_request
from agents.model_gateway.auth import csrf
from agents.webapi.deps import require_authenticated_context
from agents.webapi.agent_profile_market import (
    activate_hosted_market_profile,
    hosted_market_profile_selection,
    install_agent_profile,
    list_agent_profiles,
)
from agents.hermes_bundled_skill_adapter import (
    GovernedDiagnosticInspectionContext,
    bundled_skill_exposure_enabled,
)
from runtime_paths import platform_runtime_root
from agents.webapi.deps import ensure_repo_hermes_agent_on_path as _ensure_repo_hermes_agent_on_path
from agents.webapi.inventory_service import list_plugins_inventory, list_skills_inventory
from agents.webapi.system_skill_service import (
    _managed_release_row,
    _read_install_lock,
    _managed_release_source,
    _infer_marketplace_package_type,
    bundled_plugin_catalog,
    install_repo_local_plugin_transaction,
    _plugin_name_from_marketplace_path,
    _resolve_repo_local_plugin_source,
    uninstall_repo_local_plugin_transaction,
)

router = APIRouter(tags=["webapi-gateway"])


@router.get("/system/skills/plugin-catalog")
def system_plugin_catalog(request: Request):
    ctx = require_authenticated_context(request)
    catalog = bundled_plugin_catalog()
    for row in catalog["skills"]:
        if "application" not in row and "native" not in row:
            continue
        row.pop("activeRelease", None)
        row.pop("activeEnabled", None)
        locked = _read_install_lock(ctx.hermes_home)["plugins"].get(row["name"])
        if not locked or locked.get("workspace_id") != ctx.workspace_id or locked.get("organization_id") != ctx.organization_id:
            continue
        try:
            from agents.webapi.system_skill_service import installed_managed_release
            _managed_release_source(row, locked.get("release"), ctx)
            row["activeRelease"] = locked["release"]
            row["activeEnabled"] = False
            row["activeEnabled"] = bool(installed_managed_release(ctx, row["name"]))
        except (OSError, HTTPException, ValueError, TypeError, KeyError):
            continue
    return catalog


@router.get("/system/skills/agent-profiles")
def system_agent_profiles(request: Request):
    ctx = require_authenticated_context(request)
    return {"ok": True, "results": list_agent_profiles(ctx.hermes_home)}


@router.get("/system/skills/agent-profiles/selection")
def system_agent_profile_selection(request: Request):
    ctx = require_authenticated_context(request)
    return hosted_market_profile_selection(ctx.hermes_home)


@router.post("/system/skills/agent-profiles/selection")
def system_activate_agent_profile(request: Request, body: dict):
    ctx = require_authenticated_context(request)
    csrf(request)
    if set(body) != {"name"}:
        raise HTTPException(400, "An exact hosted Agent Profile name is required")
    activate_hosted_market_profile(ctx.hermes_home, body["name"])
    return {"ok": True}


@router.post("/system/skills/install")
async def system_skills_install(request: Request):
    ctx = request_context_from_request(request)
    target_home = ctx.hermes_home if ctx.authenticated else platform_runtime_root()
    workspace_hermes_home = ctx.hermes_home if ctx.authenticated else None

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    identifier = str(body.get("identifier") or "").strip()
    if not identifier:
        raise HTTPException(status_code=400, detail="identifier required")

    category = str(body.get("category") or "").strip()
    package_type = str(body.get("package_type") or body.get("packageType") or "").strip()
    package_path = str(body.get("path") or "").strip()
    force = bool(body.get("force"))
    config_payload = body.get("config") if isinstance(body.get("config"), dict) else {}
    if package_type == "agent-profile":
        profile_context = require_authenticated_context(request)
        if force or config_payload or body.get("action") == "update":
            raise HTTPException(status_code=400, detail="Agent Profile installation does not replace an existing profile")
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(install_agent_profile, profile_context, identifier)

    resolved_package_type = _infer_marketplace_package_type(identifier, package_type)

    _ensure_repo_hermes_agent_on_path()
    from rich.console import Console
    from agents.semantier_agent import _hermes_home_bound
    from hermes_cli.config import load_config, save_config
    from hermes_cli.skills_hub import do_install

    if body.get("action") == "update" and resolved_package_type == "skill":
        if not ctx.authenticated:
            raise HTTPException(status_code=401, detail="Authentication required")
        if force:
            raise HTTPException(status_code=400, detail="Forced skill updates are unsupported; preserve local edits")
        name = str(body.get("name") or "").strip()
        from tools.skills_hub import HubLockFile
        from hermes_cli.skills_hub import do_update
        console = Console(record=True, force_terminal=False, no_color=True, width=120)
        with _hermes_home_bound(target_home):
            before = HubLockFile().get_installed(name)
            if not before or before.get("identifier") != identifier:
                raise HTTPException(status_code=409, detail="Update must match the installed skill origin")
            outcome = do_update(name=name, console=console, force=False)
            after = HubLockFile().get_installed(name)
        transcript = console.export_text().strip()
        if outcome is False or not after or after == before:
            raise HTTPException(status_code=409, detail=transcript or "Skill was not updated")
        if (after.get("source"), after.get("identifier")) != (before.get("source"), before.get("identifier")):
            raise HTTPException(status_code=409, detail="Installed skill origin changed")
        return {"ok": True, "identifier": identifier, "installed": after, "output": transcript}

    if resolved_package_type == "plugin":
        source_dir, plugin_name = _resolve_repo_local_plugin_source(identifier, package_path)
        if _managed_release_row(plugin_name):
            csrf(request)
        release = install_repo_local_plugin_transaction(
            target_home=target_home,
            source_dir=source_dir,
            plugin_name=plugin_name,
            force=force,
            workspace_id=ctx.workspace_id,
            identifier=identifier,
            package_path=package_path or f"plugins/{plugin_name}",
            selection=body.get("release"), actor=ctx, action=body.get("action","install"),
        )
        after_inventory = list_plugins_inventory(
            workspace_hermes_home=workspace_hermes_home,
        )
        after_plugins = after_inventory.get("plugins", [])
        installed_record = next(
            (
                item
                for item in after_plugins
                if isinstance(item, dict) and str(item.get("id") or "") == plugin_name
            ),
            None,
        )
        return {
            "ok": True,
            "identifier": identifier,
            "packageType": "plugin",
            "installed": installed_record,
            **({"release": release} if release else {}),
        }

    before_inventory = list_skills_inventory(
        workspace_hermes_home=workspace_hermes_home,
    )
    before_ids = {
        str(item.get("id") or "")
        for item in before_inventory.get("skills", [])
        if isinstance(item, dict)
    }

    console = Console(record=True, force_terminal=False, no_color=True, width=120)
    with _hermes_home_bound(target_home):
        do_install(
            identifier,
            category=category,
            force=force,
            console=console,
            skip_confirm=True,
        )
        if config_payload:
            config = load_config()
            skills_cfg = config.setdefault("skills", {})
            if not isinstance(skills_cfg, dict):
                skills_cfg = {}
                config["skills"] = skills_cfg
            runtime_skill_config = skills_cfg.setdefault("config", {})
            if not isinstance(runtime_skill_config, dict):
                runtime_skill_config = {}
                skills_cfg["config"] = runtime_skill_config
            runtime_skill_config.update(config_payload)
            save_config(config)

    transcript = console.export_text().strip()
    after_inventory = list_skills_inventory(
        workspace_hermes_home=workspace_hermes_home,
    )
    after_skills = after_inventory.get("skills", [])
    new_records = [
        item
        for item in after_skills
        if isinstance(item, dict) and str(item.get("id") or "") not in before_ids
    ]

    if new_records or "Installed:" in transcript:
        return {
            "ok": True,
            "identifier": identifier,
            "installed": new_records[0] if new_records else None,
            "output": transcript,
        }

    if "already installed" in transcript.lower():
        raise HTTPException(status_code=409, detail=transcript or "skill already installed")

    raise HTTPException(
        status_code=400,
        detail=transcript or f"failed to install skill '{identifier}'",
    )


@router.put("/system/skills/toggle")
async def system_skills_toggle(request: Request):
    ctx = request_context_from_request(request)
    target_home = ctx.hermes_home if ctx.authenticated else platform_runtime_root()

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    name = str(body.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="name required")
    enabled = bool(body.get("enabled"))
    workspace_hermes_home = ctx.hermes_home if ctx.authenticated else None
    diagnostic_context = None
    if (
        ctx.authenticated
        and bundled_skill_exposure_enabled()
        and ctx.organization_id
    ):
        request_id = str(request.headers.get("X-Request-Id") or uuid.uuid4())
        diagnostic_context = GovernedDiagnosticInspectionContext(
            user_id=ctx.user_id,
            workspace_id=ctx.workspace_id,
            organization_id=ctx.organization_id,
            role=str(ctx.member_role or ""),
            request_id=request_id,
            inspected_at_utc=datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            audit_actor=ctx.user_id,
            audit_source="webapi:/system/skills/toggle",
        )
    inventory = list_skills_inventory(
        workspace_hermes_home=workspace_hermes_home,
        governed_diagnostic_context=diagnostic_context,
    )
    skill_record = next(
        (
            item
            for item in inventory.get("skills", [])
            if isinstance(item, dict)
            and (
                str(item.get("id") or "") == name
                or str(item.get("name") or "") == name
            )
        ),
        None,
    )
    if skill_record is None:
        raise HTTPException(status_code=404, detail="skill not found")
    if skill_record.get("canModify") is not True:
        raise HTTPException(
            status_code=403,
            detail="Semantier built-in skills cannot be toggled from the skills page",
        )

    _ensure_repo_hermes_agent_on_path()
    from agents.semantier_agent import _hermes_home_bound
    from hermes_cli.skills_config import get_disabled_skills, save_disabled_skills
    from hermes_cli.config import load_config

    with _hermes_home_bound(target_home):
        config = load_config()
        disabled = get_disabled_skills(config)
        if enabled:
            disabled.discard(name)
        else:
            disabled.add(name)
        save_disabled_skills(config, disabled)

    return {"ok": True, "name": name, "enabled": enabled}


@router.post("/system/skills/uninstall")
async def system_skills_uninstall(request: Request):
    ctx = request_context_from_request(request)
    target_home = ctx.hermes_home if ctx.authenticated else platform_runtime_root()
    workspace_hermes_home = ctx.hermes_home if ctx.authenticated else None

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    name = str(body.get("name") or body.get("skillId") or "").strip()
    identifier = str(body.get("identifier") or "").strip()
    package_type = str(body.get("package_type") or body.get("packageType") or "").strip()
    package_path = str(body.get("path") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="name required")
    resolved_package_type = _infer_marketplace_package_type(
        identifier or name,
        package_type,
    )

    if resolved_package_type == "plugin":
        normalized_plugin_name = name
        if package_path.strip():
            normalized_plugin_name = _plugin_name_from_marketplace_path(package_path)
        before_inventory = list_plugins_inventory(
            workspace_hermes_home=workspace_hermes_home,
        )
        before_ids = {
            str(item.get("id") or "")
            for item in before_inventory.get("plugins", [])
            if isinstance(item, dict)
        }
        if (_managed_release_row(normalized_plugin_name) or _read_install_lock(target_home)["plugins"].get(normalized_plugin_name,{}).get("workspace_id")):
            csrf(request)
            if not ctx.authenticated or ctx.member_role not in {"owner","admin"} or ctx.membership_status!="active":
                raise HTTPException(403,"Application removal denied")
        uninstall_repo_local_plugin_transaction(
            target_home=target_home,
            plugin_name=normalized_plugin_name, actor=ctx,
            workspace_id=ctx.workspace_id,
        )
        after_inventory = list_plugins_inventory(
            workspace_hermes_home=workspace_hermes_home,
        )
        after_ids = {
            str(item.get("id") or "")
            for item in after_inventory.get("plugins", [])
            if isinstance(item, dict)
        }
        if normalized_plugin_name in after_ids:
            raise HTTPException(
                status_code=500,
                detail=f"plugin '{normalized_plugin_name}' still present after uninstall",
            )
        return {
            "ok": True,
            "name": normalized_plugin_name,
            "packageType": "plugin",
            "removed": normalized_plugin_name in before_ids,
        }

    _ensure_repo_hermes_agent_on_path()
    from agents.semantier_agent import _hermes_home_bound
    from tools.skills_hub_install import uninstall_skill

    with _hermes_home_bound(target_home):
        ok, message = uninstall_skill(name)

    if not ok:
        raise HTTPException(status_code=400, detail=message)

    return {"ok": True, "name": name, "message": message}

"""Invoke the exact installed native Tutor handler with a single scoped core callback."""

import inspect
import json
import logging
from pathlib import Path
import time

from fastapi import HTTPException

from agents.launcher import _workspace_bootstrap_lock
from agents.semantier_agent import _hermes_home_bound
from agents.webapi.system_skill_service import (
    _directory_content_hash, _pinned_plugin_release, _read_install_lock, _repo_local_marketplace_root,
)


logger = logging.getLogger(__name__)


def invoke_installed_tutor(home, operation, args, core_call):
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.registry import registry

    started = time.monotonic()
    with _workspace_bootstrap_lock(home):
        lock = _read_install_lock(home)["plugins"].get("tutor") or {}
        selection = lock.get("release")
        if not selection:
            raise HTTPException(409, "Exact Tutor installation required")
        release = _pinned_plugin_release(_repo_local_marketplace_root() / "plugins/tutor",
                                         "chris-han/semantier-skills/plugins/tutor", selection)
        installed = home / "plugins/tutor"
        if not installed.is_dir() or _directory_content_hash(installed) != release["content_hash"]:
            raise HTTPException(409, "Tutor installation content mismatch")
        verified_at = time.monotonic()
        # The lock and exact installed-content check above establish the same
        # prepared workspace invariant as the bootstrap path. Avoid repeating
        # filesystem and database bootstrap work on every Tutor operation.
        with _hermes_home_bound(home, prepared=True):
            manager = get_plugin_manager()
            def registered_tutor():
                enabled = any(
                    item["name"] == "tutor" and item["enabled"] and item["version"] == release["version"]
                    for item in manager.list_plugins()
                )
                entry = registry.snapshot_registration(operation, scope=manager.scope_key)
                return enabled, entry

            enabled, entry = registered_tutor()
            if not enabled or entry is None or entry.toolset != "tutor":
                discover_plugins()
                manager = get_plugin_manager()
                enabled, entry = registered_tutor()
            if not enabled or entry is None or entry.toolset != "tutor":
                raise HTTPException(409, "Installed Tutor tool unavailable")
            filename = inspect.getsourcefile(entry.handler)
            if not filename or not Path(filename).resolve().is_relative_to(installed.resolve()):
                raise HTTPException(409, "Tutor handler origin mismatch")
            bound_at = time.monotonic()

            def bound_call(name, arguments, *, grade=None, prepare=None, teach=None):
                if name != operation or arguments != args:
                    raise PermissionError("Tutor invocation binding mismatch")
                if operation == "tutor_teach":
                    if not callable(teach):
                        raise ValueError("Tutor teaching prompt required")
                    return core_call(teach, release)
                if operation == "tutor_practice":
                    if not callable(prepare):
                        raise ValueError("Tutor exercise method required")
                    return core_call(prepare)
                if operation == "tutor_submit":
                    if not callable(grade):
                        raise ValueError("Tutor grading method required")
                    return core_call(grade, release)
                return core_call()

            # The authenticated route has already fixed the exact operation,
            # installed origin, and scoped core callback. Invoke that verified
            # native handler directly instead of paying the generic agent-tool
            # dispatch stack on every latency-bounded Desktop read.
            result = entry.handler(args, tutor_core=bound_call)
            handled_at = time.monotonic()
            value = json.loads(result) if isinstance(result, str) else result
            if not isinstance(value, dict) or "error" in value:
                raise HTTPException(409, "Tutor tool invocation failed")
            logger.warning(
                "Tutor latency stages operation=%s verify=%.3f bind=%.3f handle=%.3f total=%.3f",
                operation,
                verified_at - started,
                bound_at - verified_at,
                handled_at - bound_at,
                handled_at - started,
            )
            return {**value, "release": release}

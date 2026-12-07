"""Authenticated presentation of the DEV follow-up scheduler and task state."""
import asyncio
import json
import os
import time
from types import SimpleNamespace


def scheduled_continuation_readback(context, work):
    """Read the exact retained Native result using the scoped history principal."""
    admitted = work["schedule"].get("winman_continuation_receipt")
    if admitted is None:
        return None
    from agents.sessiondb_dev_selector import open_wingman_session_db
    from agents.wingman_delegation import require_wingman_enabled
    from hermes_state_terminal import RESULT_PREFIX

    require_wingman_enabled(context)
    receipt = admitted["receipt"]
    admission_id = receipt["admission_id"]
    result = {
        "native_admission_id": admission_id, "bot_id": admitted["bot_id"],
        "bot_session_id": admitted["session_id"], "status": receipt["status"], "outcome": receipt["outcome"],
    }
    if (receipt["status"], receipt["outcome"]) != ("terminal", "completed"):
        return result
    with open_wingman_session_db(context) as db:
        if "bot_" + db.home.name.removeprefix("winman-") != admitted["bot_id"]:
            raise PermissionError("Current scheduled Wingman profile required")
        raw = db.get_meta(RESULT_PREFIX + admission_id)
    if raw is None:
        return result
    native_result = json.loads(raw)["result"]
    retained = json.loads(native_result["final_response"])["continuation_receipt"]
    decision = json.loads(retained["content"])
    if decision.get("kind") != "winman.continuation.v1" or decision.get("native_admission_id") != admission_id:
        raise PermissionError("Scheduled Wingman result identity changed")
    result["decision"] = {key: decision[key] for key in ("action", "action_status", "rationale", "effect", "billing")}
    return result


def start_protected_scheduler(app):
    """Attach the existing one-shot domain owner to the isolated combined Runtime."""
    if os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") != "1":
        return None
    from agents.corework_execution import persistent_work_storage, scheduler_storage
    from agents.gateway_identity import resolve_workspace_paths
    from agents.job_store import pin_protected_execution_store, protected_execution_path
    from services.core_one_shot_timer_service import bounded_poll
    from services.core_scheduled_work_service import CoreScheduledWorkService
    from storage.hosted_postgres import mapped_store

    pin_protected_execution_store()
    service = CoreScheduledWorkService(None)

    def scan():
        with scheduler_storage():
            service.recover()
            service.driver.scan()
            service.dispatch_pending()
        app.state.persistent_work_last_scan = time.monotonic()

    workspace = os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK_WORKSPACE")
    if not workspace:
        return asyncio.create_task(bounded_poll(scan, interval=1), name="isolated-persistent-work")
    root, _ = resolve_workspace_paths(workspace)
    binding = mapped_store("execution", root / "state.db")
    owner = binding["corework_scheduler"]["owner"]
    root_binding = mapped_store("execution", protected_execution_path())
    if owner["workspace_id"] != workspace or binding["schema"] == root_binding["schema"]:
        raise PermissionError("distinct persistent Workspace scheduler required")
    context = SimpleNamespace(**owner)

    def scan_workspace():
        with persistent_work_storage(context):
            scoped_service = CoreScheduledWorkService(None)
            scoped_service.recover()
            scoped_service.driver.scan()
            scoped_service.dispatch_pending()
        app.state.persistent_work_workspace_last_scan = time.monotonic()

    async def poll_schedulers():
        async with asyncio.TaskGroup() as group:
            group.create_task(bounded_poll(scan, interval=1), name="isolated-persistent-work")
            group.create_task(bounded_poll(scan_workspace, interval=1), name="workspace-persistent-work")

    return asyncio.create_task(poll_schedulers(), name="protected-persistent-work")


def execution_state(app, context, desired):
    if os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") != "1":
        return "unavailable"
    if not desired["enabled"]:
        return "disabled"
    from agents.corework_execution import persistent_work_storage, persistent_work_workspace

    scan = "persistent_work_workspace_last_scan" if persistent_work_workspace(context) else "persistent_work_last_scan"
    latest = getattr(app.state, scan, None)
    if latest is None or time.monotonic() - latest > 5:
        return "unavailable"
    from agents.sessiondb_dev_selector import _selected_workspace_credential
    from agents.wingman_reminder_projection import _require_protected_runtime

    try:
        from apps.agent_execution import require_ready

        require_ready()
        _require_protected_runtime()
        with persistent_work_storage(context), _selected_workspace_credential(context, wingman_profile=True):
            return "ready"
    except (OSError, PermissionError):
        return "unavailable"


def list_followups(context):
    from agents.corework_execution import persistent_work_storage
    from agents.gateway_identity import read_wingman_desired_state
    from agents.task_api import validate_task_context
    from agents.wingman_reminder_projection import _require_protected_runtime
    from services.core_scheduled_work_service import CoreScheduledWorkService

    _require_protected_runtime()
    context = validate_task_context(context, hosted=True)
    if not read_wingman_desired_state(context)["enabled"]:
        raise PermissionError("Wingman follow-up is disabled")
    with persistent_work_storage(context):
        items = CoreScheduledWorkService(None).list(context)["items"]
    return {"items": [
        {"id": work["id"], "title": work["title"],
         "scheduled_at": work["schedule"]["scheduled_at"],
         "phase": work["schedule"]["phase"],
         "receipt": work["schedule"].get("winman_receipt"),
         "conversation": work["schedule"]["winman_reminder"]["session_key"]}
        for work in items
        if work.get("schedule", {}).get("winman_reminder")
    ]}

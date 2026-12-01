"""Authenticated presentation of the DEV follow-up scheduler and task state."""
import asyncio
import json
import os
import time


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
    from agents.corework_execution import scheduler_storage
    from agents.job_store import pin_protected_execution_store
    from services.core_one_shot_timer_service import bounded_poll
    from services.core_scheduled_work_service import CoreScheduledWorkService

    pin_protected_execution_store()
    service = CoreScheduledWorkService(None)

    def scan():
        service.recover()
        with scheduler_storage():
            service.driver.scan()
        service.dispatch_pending()
        app.state.persistent_work_last_scan = time.monotonic()

    return asyncio.create_task(bounded_poll(scan, interval=1), name="isolated-persistent-work")


def execution_state(app, context, desired):
    if os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") != "1":
        return "unavailable"
    if not desired["enabled"]:
        return "disabled"
    latest = getattr(app.state, "persistent_work_last_scan", None)
    if latest is None or time.monotonic() - latest > 5:
        return "unavailable"
    from agents.corework_execution import scheduler_storage
    from agents.sessiondb_dev_selector import _selected_workspace_credential
    from agents.wingman_reminder_projection import _require_protected_runtime

    try:
        _require_protected_runtime()
        with scheduler_storage(context), _selected_workspace_credential(context, wingman_profile=True):
            return "ready"
    except PermissionError:
        return "unavailable"


def list_followups(context):
    from agents.gateway_identity import read_wingman_desired_state
    from agents.task_api import validate_task_context
    from agents.wingman_reminder_projection import _require_protected_runtime
    from services.core_scheduled_work_service import CoreScheduledWorkService

    _require_protected_runtime()
    context = validate_task_context(context, hosted=True)
    if not read_wingman_desired_state(context)["enabled"]:
        raise PermissionError("Wingman follow-up is disabled")
    return {"items": [
        {"id": work["id"], "title": work["title"],
         "scheduled_at": work["schedule"]["scheduled_at"],
         "phase": work["schedule"]["phase"],
         "receipt": work["schedule"].get("winman_receipt"),
         "conversation": work["schedule"]["winman_reminder"]["session_key"]}
        for work in CoreScheduledWorkService(None).list(context)["items"]
        if work.get("schedule", {}).get("winman_reminder")
    ]}

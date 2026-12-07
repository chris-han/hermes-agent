"""Consume the existing operator-confirmed saved-source handoff in protected DEV."""

import json
import os
from pathlib import Path

from agents.wingman_reminder_projection import _require_protected_runtime, admit_saved_collection_reminder


def admit_confirmed_selection(owner, session_id, source_ref, scheduled_at, *, event=None, issuer=None):
    _require_protected_runtime()
    config = os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK_SELECTION")
    if not config:
        raise PermissionError("Owner-confirmed saved source selection required")
    path = Path(config)
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise PermissionError("Private operator source selection required")
    selection = json.loads(path.read_text(encoding="utf-8"))
    scope = {key: getattr(owner, key) for key in ("user_id", "workspace_id", "organization_id")}
    source_matches = (source_ref == selection["source_digest"] if event is not None
                      else source_ref in ("selected", selection["consent_ref"]))
    if (selection["owner"] != scope or session_id not in (selection["session_id"], selection["session_key"])
            or not source_matches):
        raise PermissionError("Current owner-confirmed source and conversation required")
    from agents.gateway_identity import read_wingman_desired_state

    desired = read_wingman_desired_state(owner)
    if not desired["enabled"]:
        raise PermissionError("Explicit Wingman opt-in required")
    from agents.wingman_reminder_projection import _source_work_id
    from services.core_scheduled_work_service import CoreScheduledWorkService

    followup_ref = selection.get("followup_ref")
    if followup_ref:
        from agents.corework_execution import persistent_work_storage

        original_id = _source_work_id(owner, selection["source_digest"])
        with persistent_work_storage(owner):
            original = CoreScheduledWorkService(None).get(owner, original_id)
        if not original["schedule"].get("winman_receipt"):
            raise PermissionError("An earlier follow-up for this saved source is still active")
    scheduled_arming = None
    if event is not None:
        if issuer is None:
            raise PermissionError("Signed Main scheduling authority required")
        from agents.scheduled_wingman_arming import prepare_main_arming

        arming = prepare_main_arming(owner, selection, scheduled_at, desired["revision"], event)
        permit = issuer(arming)
        scheduled_arming = {"permit": permit.model_dump(mode="json"), "event": event}
    if selection["session_id"] == selection["session_key"] == session_id:
        from agents.sessiondb_dev_selector import open_workspace_session_db

        # A fresh Main command bypasses the normal API turn's origin binding.
        with open_workspace_session_db(owner) as writer:
            writer.bind_development_api_origin(session_id, session_id)
    work, created = admit_saved_collection_reminder(
        owner, source_digest=selection["source_digest"], consent_ref=selection["consent_ref"],
        scheduled_at=scheduled_at, session_id=selection["session_id"], session_key=selection["session_key"],
        bot_id=selection["bot_id"], preference_revision=desired["revision"], followup_ref=followup_ref,
        scheduled_arming=scheduled_arming,
    )
    return {"work": work, "created": created}

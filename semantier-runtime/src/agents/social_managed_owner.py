"""One narrowly typed Social transition on the existing verified worker fence."""

import os
from hashlib import sha256

from fastapi import HTTPException

from contracts.social_draft_receipt import exact_pin

SOCIAL_RECEIPT = "social.draft.receipt"
_ACTIONS = {
    "reserve_import",
    "attest_prefilled",
    "reserve_save",
    "attest_listing",
    "attest_readback",
}
_MUTATIONS = {"reserve_import", "reserve_save"}
_TARGET_KEYS = {
    "session_id",
    "profile_id",
    "window_id",
    "tab_id",
    "guest_id",
    "page_epoch",
    "user_selection",
}


def selected_dev_draft_candidate():
    return (os.environ.get("SEMANTIER_ENVIRONMENT") == "development"
            and os.environ.get("SEMANTIER_SOCIAL_DRAFT_DEV_QUALIFICATION") == "1")


def require_selected_dev_draft_candidate():
    """This plan authorizes a selected Development candidate, not deployment.
    Provider/model credentials and a normal Cloud login cannot enable effects.
    """
    if not selected_dev_draft_candidate():
        raise PermissionError("SOCIAL_DRAFT_DEVELOPMENT_QUALIFICATION_REQUIRED")


def _without_dispatch(value):
    # An exact lost acknowledgement is still durable evidence, never another
    # physical-effect permit. Generic worker receipt replay stays unchanged.
    return {**value, "dispatch": False, "reconcile_only": True}


def commit_social_receipt(context, workers, *, session_id, claim, command):
    """Use the actual signed workspace lease and native worker claim, not a local
    worker-supplied requester. The caller's origin-owned host is responsible
    for the independently observed page and actual one-shot UI approval.
    """
    from agents.sessiondb_dev_selector import WorkerRequestError
    from agents.webapi.project_folder_routes import (
        _require_project_task_with_owner,
        _native_projects_module,
        _require_current_root,
    )
    from agents.webapi.project_file_owner import read_file
    from agents.corework_execution import workspace_execution_storage, scheduler_storage
    from agents.task_process_boundary import scoped_runtime_credentials_protected
    from services.core_work_service import CoreWorkService, canonical

    if (
        not context.authenticated
        or context.membership_status != "active"
        or not context.session_token_hash
        or type(context.session_issued_at) is not int
        or command.get("operation") != SOCIAL_RECEIPT
    ):
        raise PermissionError("SOCIAL_DRAFT_SIGNED_SESSION_REQUIRED")

    require_selected_dev_draft_candidate()
    projects_db = _native_projects_module()

    def retain(db, conn, sid, payload):
        if (
            not isinstance(payload, dict)
            or set(payload)
            != {"pin", "expected_page", "action", "witness", "draft_ref", "approval"}
            or payload["action"] not in _ACTIONS
        ):
            raise WorkerRequestError("invalid_params")
        action = payload["action"]
        if payload["approval"] != ("once" if action in _MUTATIONS else None):
            raise WorkerRequestError("permission_denied")
        page = payload["expected_page"]
        if (
            not isinstance(page, dict)
            or set(page) != _TARGET_KEYS
            or page["session_id"] != sid
            or not all(page[key] is not None for key in _TARGET_KEYS)
            or type(page["page_epoch"]) is not int
            or type(page["user_selection"]) is not int
        ):
            raise WorkerRequestError("invalid_params")
        try:
            selected = exact_pin(payload["pin"], sid)
            task = _require_project_task_with_owner(
                context,
                projects_db,
                conn,
                db,
                selected["project_id"],
                sid,
                selected["project_binding_revision"],
            )
            if task.get("revision") != selected["task_revision"]:
                raise WorkerRequestError("social_draft_task_revision_changed")
            relative = _require_current_root(
                context,
                projects_db,
                conn,
                selected["project_id"],
                selected["project_binding_revision"],
            )
            content = read_file(
                context.workspace_root, relative, selected["relative_path"]
            )
            if (
                len(content) != selected["byte_length"]
                or "sha256:" + sha256(content).hexdigest()
                != selected["artifact_sha256"]
            ):
                raise WorkerRequestError("social_draft_artifact_changed")
        except HTTPException as exc:
            raise WorkerRequestError(
                "permission_denied"
                if exc.status_code in (401, 403, 404)
                else "social_draft_artifact_changed"
            ) from None
        except WorkerRequestError:
            raise
        except ValueError:
            raise WorkerRequestError("invalid_params") from None
        target = "sha256:" + sha256(canonical(page).encode()).hexdigest()
        storage = (
            scheduler_storage(context, workspace=True)
            if scoped_runtime_credentials_protected()
            else workspace_execution_storage(context)
        )
        with storage:
            return CoreWorkService().social_draft_effect(
                context,
                pin=payload["pin"],
                session_ref=sid,
                action=action,
                target=target,
                witness=payload["witness"],
                draft_ref=payload["draft_ref"],
            )

    return workers.persist_social_draft(
        session_id=session_id,
        claim=claim,
        command=command,
        retain=retain,
        replay=_without_dispatch,
    )

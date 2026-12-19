"""Admit a published Wingman document to the existing hosted execution outbox."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os

from fastapi import HTTPException

from agents.job_store import protected_execution_path
from agents.weixin_filehelper_export import admit_filehelper_export
from storage import hosted_postgres as hosted


@dataclass(frozen=True)
class HostedFilehelper:
    user_id: str
    workspace_id: str
    organization_id: str
    account_id: str
    generation: str


def selected_filehelper(context):
    """Resolve the operator-pinned connector only for its authenticated owner."""
    if not hosted.enabled():
        raise HTTPException(503, "Hosted File Transfer is unavailable")
    try:
        document = json.loads(os.environ.get("SEMANTIER_WINMAN_DOCUMENT_FILEHELPER_BINDING") or "{}")
        if not isinstance(document, dict):
            raise ValueError
        selected_document = bool(document) and all(
            document.get(key) == getattr(context, key, None)
            for key in ("user_id", "organization_id", "workspace_id")
        )
        binding = HostedFilehelper(**(
            document if selected_document else json.loads(os.environ.get("SEMANTIER_WINMAN_FILEHELPER_BINDING") or "{}")
        ))
        if any(not isinstance(value, str) or not value or len(value) > 200
               for value in (binding.user_id, binding.workspace_id, binding.organization_id, binding.account_id, binding.generation)):
            raise ValueError
    except (ValueError, TypeError):
        raise HTTPException(503, "Hosted File Transfer is unavailable") from None
    if selected_document or protected_execution_path() is None:
        from agents.managed_model_grant import configured_managed_model_owner
        from agents.wingman_reminder_projection import _require_protected_runtime

        try:
            if os.environ.get("SEMANTIER_MANAGED_PRIVATE_MODEL") != "1":
                raise ValueError
            _require_protected_runtime()
            owner = configured_managed_model_owner()
            if any(getattr(binding, key) != value for key, value in owner.items()):
                raise ValueError
        except (KeyError, ValueError, PermissionError):
            raise HTTPException(503, "Hosted File Transfer is unavailable") from None
    if (context.user_id, context.workspace_id) != (binding.user_id, binding.workspace_id):
        raise HTTPException(403, "This Workspace has no opted-in File Transfer binding")
    if getattr(context, "organization_id", binding.organization_id) != binding.organization_id:
        raise HTTPException(403, "This organization has no opted-in File Transfer binding")
    return binding


@contextmanager
def signed_delivery_outbox(context):
    from agents.sessiondb_dev_execution import scoped_chat_outbox_connection
    from agents.sessiondb_dev_selector import open_workspace_session_db

    with open_workspace_session_db(context) as writer, scoped_chat_outbox_connection(writer, sealed_workspace_ref=True) as connection:
        yield connection


def preflight_delivery(context):
    binding = selected_filehelper(context)
    try:
        with signed_delivery_outbox(context):
            pass
    except PermissionError:
        raise HTTPException(503, "Scoped File Transfer outbox unavailable") from None
    return binding


def admit_published_file(context, binding, admission_id, document):
    """Persist the owner-approved version under the native admission identity."""
    def authorize(account_id, workspace_id, generation, *_):
        return (
            selected_filehelper(context) == binding
            and (account_id, workspace_id, generation)
            == (binding.account_id, binding.workspace_id, binding.generation)
        )

    with signed_delivery_outbox(context) as connection:
        intent = admit_filehelper_export(
            connection, account_id=binding.account_id, workspace_id=binding.workspace_id,
            binding_generation=binding.generation, request_id=admission_id,
            path=document["path"], sha256_hex=document["sha256"], authorize=authorize,
        )
    return {"effect_id": intent.effect_id}


def pending_deliveries(owner, after):
    """Project only this binding's immutable READY intents, one page at a time."""
    import re
    from types import SimpleNamespace

    from agents.weixin_filehelper_export import EXPORT_EFFECT_TYPE, filehelper_binding_id

    if after and not re.fullmatch(r"effect_[0-9a-f]{32}", after):
        raise HTTPException(422, "Invalid File Transfer page")
    binding = selected_filehelper(SimpleNamespace(**owner))
    workflow = filehelper_binding_id(binding.account_id, binding.workspace_id, binding.generation)
    with background_delivery_outbox(binding) as connection:
        rows = connection.execute(
            """SELECT effect_id, semantic_round, canonical_payload FROM semantier_effect_outbox
               WHERE workflow_id=%s AND effect_type=%s AND state='READY' AND effect_id>%s
               ORDER BY effect_id LIMIT 100""",
            (workflow, EXPORT_EFFECT_TYPE, after),
        ).fetchall()
    return [{"effect_id": row[0], "round": row[1], "payload": bytes(row[2]).decode("utf-8")} for row in rows]


def background_filehelper_owner(binding):
    from agents.auth_session import background_identity_context
    from agents.gateway_identity import get_user_record

    account = get_user_record(binding.user_id) or {}
    owner = background_identity_context(
        user_id=binding.user_id, organization_id=binding.organization_id,
        workspace_id=binding.workspace_id, workspace_slug=account.get("workspace_slug"),
    )
    if selected_filehelper(owner) != binding:
        raise PermissionError("Current File Transfer opt-in required")
    return owner


def renew_filehelper_binding(service, binding, incumbent_token, remote_root):
    """Use the existing private issuer for this exact persisted connector consent."""
    owner = background_filehelper_owner(binding)
    if service.binding(owner)["remote_root"] != remote_root:
        raise PermissionError("Current File Transfer root required")
    renewed = service.renew_active_binding(owner, incumbent_token)
    return {
        "userId": renewed["user_id"], "workspaceId": renewed["workspace_id"],
        "remoteRoot": renewed["remote_root"], "token": renewed["token"],
    }


@contextmanager
def background_delivery_outbox(binding):
    """Resolve the existing Main outbox under the opt-in and current Identity fence."""
    from agents.auth_db_postgres import connection
    from agents.gateway_identity import resolve_workspace_paths
    from agents.sessiondb_dev_execution import bound_chat_outbox_connection
    from agents.sessiondb_dev_selector import (
        _lock_workspace_registry, _registered_active_workspace_scope, _scoped_credential,
    )

    background_filehelper_owner(binding)
    _, home = resolve_workspace_paths(binding.workspace_id)
    home = home.resolve()
    with connection() as identity:
        if identity.execute("SHOW transaction_isolation").fetchone()["transaction_isolation"] != "read committed":
            raise PermissionError("Read committed Identity transaction required")
        _lock_workspace_registry(identity)
        scope = _registered_active_workspace_scope(
            identity, user_id=binding.user_id, workspace_id=binding.workspace_id,
            organization_id=binding.organization_id, home=home,
        )
        _, session_role, _ = _scoped_credential(scope, history_worker=False)
        database = (identity.info.host, identity.info.port, identity.info.dbname)
        with bound_chat_outbox_connection(
            scope, home, database, session_role, read_only=True, sealed_workspace_ref=True,
        ) as outbox:
            yield outbox


def admit_managed_owner_copy(context, work, selection):
    """Admit a separate File Transfer effect for a retained Wingman file draft."""
    if (work["input"].get("connector") != "weixin_pc" or not work["input"].get("native_origin")
            or not isinstance(selection, dict) or set(selection) != {"round", "path", "sha256"}
            or type(selection["round"]) is not int or not 1 <= selection["round"] <= 32):
        raise ValueError("An exact Wingman File Transfer selection is required")
    reservation = work.get("execution_reservation", {})
    if reservation.get("state") in {"cancelled", "stopped", "uncertain"}:
        raise PermissionError("The Wingman document task is no longer active")
    draft = reservation.get("weixin_file_drafts", {}).get(str(selection["round"]), {})
    if {key: draft.get(key) for key in selection} != selection:
        raise ValueError("The File Transfer selection differs from the retained document")
    if reservation.get("weixin_text_drafts") or reservation.get("weixin_meeting_replies"):
        from services.weixin_meeting_admission import commit_retained_agreement

        if commit_retained_agreement(context, work=work) is None:
            raise PermissionError("The WeChat meeting must be agreed before sending its document")
    binding = preflight_delivery(context)
    request_id = f'{work["id"]}:owner-file:{selection["round"]}'
    return admit_published_file(context, binding, request_id, selection)

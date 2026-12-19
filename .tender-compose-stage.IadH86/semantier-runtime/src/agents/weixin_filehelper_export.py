"""Dispatch an admitted, version-pinned delivery to the owner's File Transfer."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re
from typing import Callable
from uuid import uuid4

from agents.effect_outbox import (
    AtomicEffectOutbox, COMPLETED, DISPATCHING, EFFECT_UNKNOWN, READY,
    InvalidEffectTransition, derive_effect_identity,
)
from agents.weixin_filehelper_import import FILEHELPER_THREAD_ID
from services.filex_binary_transfer import MAX_FILE_BYTES
from storage import hosted_postgres as hosted

EXPORT_EFFECT_TYPE = "weixin.filehelper.export.v1"


class FilehelperEchoPending(InvalidEffectTransition):
    """A native send must be reconciled before attributing its possible echo."""


def filehelper_binding_id(account_id: str, workspace_id: str, generation: str) -> str:
    if not account_id or not workspace_id or not generation:
        raise ValueError("An active File Transfer binding is required")
    return sha256(json.dumps(
        [account_id, workspace_id, generation], separators=(",", ":"),
    ).encode()).hexdigest()


@dataclass(frozen=True)
class FilehelperSendReceipt:
    account_id: str
    thread_id: str
    message_id: str
    job_id: str


def admit_filehelper_export(
    connection, *, account_id: str, workspace_id: str, binding_generation: str,
    request_id: str, path: str, sha256_hex: str,
    authorize: Callable[[str, str, str, str, str, str], bool],
):
    """Retain the exact selection approved by the current owner."""
    workflow_id = filehelper_binding_id(account_id, workspace_id, binding_generation)
    if (
        not request_id or len(request_id) > 200
        or any(not part or part in {".", ".."} for part in path.split("/"))
        or any(character in path for character in ("\\", ":", "\x00"))
        or re.fullmatch(r"[0-9a-f]{64}", sha256_hex) is None
    ):
        raise ValueError("An exact FileX file version and owner request are required")
    if not authorize(account_id, workspace_id, binding_generation, request_id, path, sha256_hex):
        raise PermissionError("The selected FileX version has no owner delivery approval")
    digest = sha256(request_id.encode()).digest()
    round_number = (int.from_bytes(digest[:8], "big") >> 1) or 1
    payload = json.dumps({
        "account_id": account_id, "workspace_id": workspace_id, "path": path, "sha256": sha256_hex,
    }, sort_keys=True, separators=(",", ":")).encode()
    AtomicEffectOutbox.ensure_schema(connection)
    hosted.begin_write(connection)
    prior = connection.execute(
        hosted.sql_query(
            "SELECT canonical_payload FROM semantier_effect_outbox "
            "WHERE workflow_id=? AND effect_type=? AND semantic_round=?",
            "SELECT canonical_payload FROM semantier_effect_outbox "
            "WHERE workflow_id=%s AND effect_type=%s AND semantic_round=%s",
        ),
        (workflow_id, EXPORT_EFFECT_TYPE, round_number),
    ).fetchall()
    if prior and (len(prior) != 1 or bytes(prior[0][0]) != payload):
        raise ValueError("The owner request was previously admitted for different FileX bytes")
    return AtomicEffectOutbox.enqueue_ready(
        connection, workflow_id=workflow_id, effect_type=EXPORT_EFFECT_TYPE,
        semantic_round=round_number, canonical_payload=payload,
    )


def dispatch_filehelper_export(
    outbox: AtomicEffectOutbox,
    *,
    effect_id: str,
    binding_generation: str,
    authorize: Callable[[str, str, str], bool],
    read_file: Callable[[str], bytes | None],
    send: Callable[[str, str, str, bytes, str], FilehelperSendReceipt | None],
    lookup: Callable[[str, str], FilehelperSendReceipt | None],
) -> FilehelperSendReceipt | None:
    """Send only an authorized outbox intent. Pending sends only query the daemon."""
    intent = outbox.get(effect_id)
    if intent is None or intent.effect_type != EXPORT_EFFECT_TYPE:
        raise PermissionError("A retained Weixin delivery intent is required")
    scope = _delivery_scope(intent)
    account_id, workspace_id = scope["account_id"], scope["workspace_id"]
    if (intent.workflow_id != filehelper_binding_id(account_id, workspace_id, binding_generation)
            or not authorize(account_id, workspace_id, binding_generation)):
        raise PermissionError("The current owner has not authorized this Weixin delivery")

    state, attempt = intent.state, intent.dispatch_attempt_id
    if state == COMPLETED:
        return _verified_receipt(FilehelperSendReceipt(**json.loads(intent.receipt_ref)), account_id)
    if state in {DISPATCHING, EFFECT_UNKNOWN}:
        receipt = lookup(account_id, effect_id)
    elif state == READY:
        path = scope["path"]
        content = read_file(path)
        if (
            content is None or not 0 < len(content) <= MAX_FILE_BYTES
            or sha256(content).hexdigest() != scope["sha256"]
        ):
            raise ValueError("The selected FileX version is unavailable or changed")
        if not authorize(account_id, workspace_id, binding_generation):
            raise PermissionError("The current owner revoked this Weixin delivery")
        attempt = uuid4().hex
        if not outbox.claim_dispatch(effect_id=effect_id, attempt_id=attempt):
            return None
        state = DISPATCHING
        try:
            receipt = send(account_id, FILEHELPER_THREAD_ID, PurePosixPath(path).name, content, effect_id)
        except (TimeoutError, OSError):
            try:
                outbox.mark_effect_unknown(
                    effect_id=effect_id, attempt_id=attempt, failure_detail="Native send outcome unknown",
                )
            except InvalidEffectTransition:
                current = outbox.get(effect_id)
                if current is None or current.state != COMPLETED:
                    raise
            raise
    else:
        raise InvalidEffectTransition("The Weixin delivery is not ready to dispatch")
    if receipt is None:
        return None
    receipt = _verified_receipt(receipt, account_id)
    encoded = json.dumps(asdict(receipt), sort_keys=True, separators=(",", ":"))
    try:
        if state == EFFECT_UNKNOWN:
            outbox.reconcile_unknown_completed(effect_id=effect_id, receipt_ref=encoded)
        else:
            outbox.mark_completed(effect_id=effect_id, attempt_id=attempt, receipt_ref=encoded)
    except InvalidEffectTransition:
        current = outbox.get(effect_id)
        if current is None or current.state != COMPLETED or current.receipt_ref != encoded:
            raise
    return receipt


def is_filehelper_export_echo(
    outbox: AtomicEffectOutbox, *, workflow_id: str, account_id: str,
    workspace_id: str, server_message_id: str | None,
    lookup: Callable[[str, str], FilehelperSendReceipt | None],
) -> bool:
    """Match exact native message identity or freeze processing until it is known."""
    unresolved = False
    for intent in outbox.list_effects(workflow_id=workflow_id, effect_type=EXPORT_EFFECT_TYPE):
        scope = _delivery_scope(intent)
        if (scope["account_id"], scope["workspace_id"]) != (account_id, workspace_id):
            raise PermissionError("Weixin effect belongs to a different File Transfer binding")
        if intent.state == COMPLETED:
            receipt = FilehelperSendReceipt(**json.loads(intent.receipt_ref))
        elif intent.state in {DISPATCHING, EFFECT_UNKNOWN}:
            receipt = lookup(account_id, intent.effect_id)
            if receipt is None:
                unresolved = True
                continue
        else:
            continue
        if _verified_receipt(receipt, account_id).message_id == server_message_id:
            return True
        if server_message_id in (None, "0"):
            unresolved = True
    if unresolved:
        raise FilehelperEchoPending("Native File Transfer echo identity is unresolved")
    return False


def _delivery_scope(intent):
    identity = derive_effect_identity(
        workflow_id=intent.workflow_id,
        effect_type=intent.effect_type,
        semantic_round=intent.semantic_round,
        canonical_payload=intent.canonical_payload,
    )
    if (identity.effect_id, identity.request_hash, identity.idempotency_key) != (
        intent.effect_id, intent.request_hash, intent.idempotency_key
    ):
        raise PermissionError("Weixin delivery intent integrity mismatch")
    scope = json.loads(intent.canonical_payload)
    if (
        not isinstance(scope, dict)
        or set(scope) != {"account_id", "workspace_id", "path", "sha256"}
        or any(not isinstance(value, str) or not value for value in scope.values())
        or re.fullmatch(r"[0-9a-f]{64}", scope["sha256"]) is None
    ):
        raise PermissionError("Invalid Weixin delivery scope")
    return scope

def _verified_receipt(receipt: FilehelperSendReceipt, account_id: str) -> FilehelperSendReceipt:
    if (
        receipt.account_id != account_id
        or receipt.thread_id != FILEHELPER_THREAD_ID
        or not receipt.message_id
        or not receipt.job_id
    ):
        raise PermissionError("Native receipt is outside the admitted File Transfer scope")
    return receipt

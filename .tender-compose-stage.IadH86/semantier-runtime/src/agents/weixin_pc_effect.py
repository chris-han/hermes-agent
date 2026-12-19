"""Dispatch a retained, authorized direct-peer text or file effect."""

from dataclasses import asdict
from hashlib import sha256
import json
import re
from uuid import uuid4

import httpx

from agents.effect_outbox import (
    COMPLETED, DISPATCHING, EFFECT_UNKNOWN, READY, AtomicEffectOutbox, InvalidEffectTransition,
    derive_effect_identity,
)
from agents.weixin_peer_native import WeixinPeerSend
from services.filex_binary_transfer import MAX_FILE_BYTES
from storage import hosted_postgres as hosted


TEXT_EFFECT = "weixin.pc.text.v1"
FILE_EFFECT = "weixin.pc.file.v1"


def weixin_work_effect_scope(context, work_id, native):
    """Derive the outbox workflow from the signed owner, task and native peer."""
    scope = [
        context.organization_id, context.workspace_id, context.user_id,
        work_id, native.account_id, native.peer_id,
    ]
    return "weixin-work:" + sha256(json.dumps(scope, separators=(",", ":")).encode()).hexdigest()


def correlate_weixin_reply(reply, effects, native):
    """Link a native quote to one exact accepted text effect."""
    parent = reply.get("quoted_outgoing_server_id")
    if not parent:
        return reply
    candidates = []
    for effect in effects:
        if effect.effect_type != TEXT_EFFECT or effect.state != COMPLETED:
            continue
        receipt = WeixinPeerSend(**json.loads(effect.receipt_ref))
        if (receipt.account_id, receipt.thread_id, receipt.message_id, receipt.delivery_state) == (
            native.account_id, native.peer_id, parent, "provider_accepted",
        ):
            candidates.append(effect)
    if len(candidates) != 1:
        return reply
    effect = candidates[0]
    return {**reply, "delivery_effect_ref": effect.effect_id, "delivery_round": effect.semantic_round}


def admit_weixin_effect(connection, *, workflow_id, semantic_round, effect_type, payload, authorize):
    """Retain one exact authorized payload for a workflow delivery slot."""
    if effect_type not in {TEXT_EFFECT, FILE_EFFECT}:
        raise ValueError("Unsupported Weixin delivery effect")
    _validate_payload(payload, effect_type)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    identity = derive_effect_identity(
        workflow_id=workflow_id, effect_type=effect_type,
        semantic_round=semantic_round, canonical_payload=canonical,
    )
    AtomicEffectOutbox.ensure_schema(connection)
    if hosted.is_postgres(connection) or not hosted.in_transaction(connection):
        hosted.begin_write(connection)
    if not authorize(identity):
        raise PermissionError("Current Weixin effect authorization required")
    prior = connection.execute(
        hosted.sql_query(
            "SELECT canonical_payload FROM semantier_effect_outbox "
            "WHERE workflow_id=? AND effect_type=? AND semantic_round=?",
            "SELECT canonical_payload FROM semantier_effect_outbox "
            "WHERE workflow_id=%s AND effect_type=%s AND semantic_round=%s",
        ),
        (workflow_id, effect_type, semantic_round),
    ).fetchall()
    if prior and (len(prior) != 1 or bytes(prior[0][0]) != canonical):
        raise ValueError("Weixin delivery slot already retains a different payload")
    return AtomicEffectOutbox.enqueue_ready(
        connection, workflow_id=workflow_id, effect_type=effect_type,
        semantic_round=semantic_round, canonical_payload=canonical,
    )


def dispatch_weixin_text(native, *, outbox, effect_id, authorize, reconcile_only=False):
    return _dispatch(native, outbox, effect_id, authorize, TEXT_EFFECT,
                     reconcile_only=reconcile_only)


def dispatch_weixin_file(native, *, outbox, effect_id, authorize, read_published, reconcile_only=False):
    """Deliver the retained file version using an owner-bound artifact reader."""
    return _dispatch(native, outbox, effect_id, authorize, FILE_EFFECT, read_published,
                     reconcile_only=reconcile_only)


def _dispatch(native, outbox, effect_id, authorize, expected_type, read_published=None, *, reconcile_only=False):
    effect = outbox.get(effect_id)
    if effect is None or effect.effect_type != expected_type:
        raise PermissionError("A retained Weixin delivery effect is required")
    identity = derive_effect_identity(
        workflow_id=effect.workflow_id, effect_type=effect.effect_type,
        semantic_round=effect.semantic_round, canonical_payload=effect.canonical_payload,
    )
    if (effect.effect_id, effect.request_hash, effect.idempotency_key) != (
        identity.effect_id, identity.request_hash, identity.idempotency_key,
    ):
        raise PermissionError("Weixin effect identity changed")
    payload = json.loads(effect.canonical_payload)
    _validate_payload(payload, expected_type)
    if (payload["account_id"], payload["peer_id"]) != (native.account_id, native.peer_id):
        raise PermissionError("Weixin effect is outside the bound peer")
    if not authorize(effect):
        raise PermissionError("Current Weixin effect authorization required")

    def verified(receipt):
        if (receipt.account_id, receipt.thread_id) != (native.account_id, native.peer_id):
            raise PermissionError("Weixin receipt is outside the bound peer")
        return receipt if receipt.delivery_state == "provider_accepted" else None

    state, attempt = effect.state, effect.dispatch_attempt_id
    if state == COMPLETED:
        return verified(WeixinPeerSend(**json.loads(effect.receipt_ref)))
    if state == READY:
        if reconcile_only:
            return None
        content = None
        if expected_type == FILE_EFFECT:
            content = read_published(payload["artifact_ref"])
            if (not isinstance(content, bytes) or not 0 < len(content) <= MAX_FILE_BYTES
                    or sha256(content).hexdigest() != payload["sha256"]):
                raise ValueError("Approved Weixin file version is unavailable or changed")
        attempt = uuid4().hex
        if not outbox.claim_dispatch(effect_id=effect_id, attempt_id=attempt):
            return None
        state = DISPATCHING
        try:
            if not authorize(effect):
                raise PermissionError("Weixin effect authorization was revoked")
            if expected_type == TEXT_EFFECT:
                receipt = native.send_text(payload["text"], effect.idempotency_key)
            else:
                receipt = native.send_file(payload["filename"], content, effect.idempotency_key)
        except (OSError, httpx.HTTPError):
            outbox.mark_effect_unknown(
                effect_id=effect_id, attempt_id=attempt, failure_detail="Native Weixin send outcome unknown",
            )
            raise
    elif state in {DISPATCHING, EFFECT_UNKNOWN}:
        receipt = native.lookup(effect.idempotency_key)
    else:
        raise InvalidEffectTransition("Weixin effect is not dispatchable")
    if receipt is None or verified(receipt) is None:
        return None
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


def _validate_payload(payload, effect_type):
    fields = {"text"} if effect_type == TEXT_EFFECT else {"artifact_ref", "filename", "sha256"}
    if (not isinstance(payload, dict) or set(payload) != {"account_id", "peer_id"} | fields
            or any(not isinstance(payload[key], str) or not payload[key]
                   for key in ("account_id", "peer_id"))):
        raise ValueError("Invalid Weixin delivery payload")
    if effect_type == TEXT_EFFECT:
        text = payload["text"]
        if not isinstance(text, str) or not text.strip() or len(text.encode()) > 65536:
            raise ValueError("Invalid Weixin text effect")
    elif (any(not isinstance(payload[key], str) or not payload[key].strip() for key in fields)
          or not re.fullmatch(r"[0-9a-f]{64}", payload["sha256"])
          or not re.fullmatch(r"[^/\\\x00]{1,255}", payload["filename"])
          or payload["filename"] in {".", ".."}):
        raise ValueError("Invalid Weixin file effect")

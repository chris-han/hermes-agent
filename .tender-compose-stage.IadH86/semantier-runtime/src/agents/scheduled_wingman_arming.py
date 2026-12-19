"""A one-timer authorization issued by protected Identity for scoped Wingman."""

from datetime import datetime, timezone
import hashlib
import json
import os
import re
from typing import Annotated, Literal

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from agents.auth_session import (
    SESSION_VERIFY_KEY_ENV,
    require_protected_session_signer,
    session_cookie_max_age,
    session_issue_time,
)

_DOMAIN = b"semantier.winman.scheduled-arming.ed25519.v1:"
_Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
_Reference = Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9_.:/-]+$")]
_Revision = Annotated[int, Field(strict=True, ge=1)]


class ScheduledWingmanArming(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: _Reference
    workspace_id: _Reference
    organization_id: _Reference
    session_id: _Reference
    work_id: Annotated[str, StringConstraints(pattern=r"^winman-collection-[0-9a-f]{64}$")]
    source_digest: _Digest
    consent_ref: _Reference
    followup_ref: _Reference | None = None
    event_digest: _Digest
    bot_id: Annotated[str, StringConstraints(pattern=r"^bot_[0-9a-f]{32}$")]
    bot_session_id: _Reference
    binding_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
    scheduled_at: AwareDatetime
    timer_revision: _Revision
    preference_revision: _Revision
    payer_id: _Reference
    model: _Reference
    model_revision: _Reference
    supplier_ceiling_cny: Literal["0.01"]


class ScheduledWingmanPermit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    arming: ScheduledWingmanArming
    session_token_hash: _Digest
    session_issued_at: Annotated[int, Field(strict=True, ge=1)]
    expires_at: Annotated[int, Field(strict=True, ge=1)]
    signature: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{128}$")]


def prepare_main_arming(owner, selection, scheduled_at, preference_revision, event):
    """Derive Bot Chat, model and payer from the current signed Main context."""
    from types import SimpleNamespace

    from agents.sessiondb_dev_selector import open_wingman_session_db
    from agents.wingman_chat_context import read_original
    from agents.wingman_delegation import (
        read_delegation_model_pointer, resolve_delegation_origin, resolve_delegation_runtime,
    )
    from agents.wingman_reminder_projection import _source_work_id
    from gateway.session_group_controls import readable_canonical_bot_chat
    from gateway.session_identity import authenticated_subject

    event_digest = _event_digest(event)
    origin = resolve_delegation_origin(owner, selection["session_id"])
    pointer = read_delegation_model_pointer(owner, origin)
    resolve_delegation_runtime(owner, origin, pointer)
    subject = authenticated_subject({"provider": "semantier", "user_id": owner.user_id})
    with open_wingman_session_db(owner) as db:
        if db.home.name != "winman-" + selection["bot_id"].removeprefix("bot_"):
            raise PermissionError("Current selected Wingman profile required")
        canonical = readable_canonical_bot_chat(db, subject)
        if canonical is None:
            raise PermissionError("Open and bind the Wingman Bot Chat from Main before arming")
        bound = read_original(SimpleNamespace(db=db, profile_id=str(db.home)), owner, canonical["id"])
        if bound is None or bound["original_conversation"] != origin:
            raise PermissionError("Current Main and Bot Chat binding required")
        target = db.get_compression_tip(canonical["id"]) or canonical["id"]
    cloud = pointer["semantier_cloud"]
    return ScheduledWingmanArming(
        user_id=owner.user_id, workspace_id=owner.workspace_id, organization_id=owner.organization_id,
        session_id=origin["session_id"], work_id=_source_work_id(
            owner, selection["source_digest"], selection.get("followup_ref"),
        ), source_digest=selection["source_digest"], consent_ref=selection["consent_ref"],
        followup_ref=selection.get("followup_ref"), event_digest=event_digest, bot_id=selection["bot_id"],
        bot_session_id=target, binding_id=bound["binding_id"], scheduled_at=scheduled_at, timer_revision=1,
        preference_revision=preference_revision, payer_id=cloud["account_id"], model=pointer["model"],
        model_revision=cloud["capability_revision"], supplier_ceiling_cny="0.01",
    )


def _event_digest(event):
    if not isinstance(event, str) or not event.strip() or len(event.encode("utf-8")) > 12000:
        raise PermissionError("Bounded scheduled Wingman event required")
    return hashlib.sha256(event.encode("utf-8")).hexdigest()


def _message(arming, session_token_hash, session_issued_at, expires_at):
    body = {
        "arming": arming.model_dump(mode="json"),
        "session_token_hash": session_token_hash,
        "session_issued_at": session_issued_at,
        "expires_at": expires_at,
    }
    return _DOMAIN + json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def issue_scheduled_wingman_permit(context, arming: ScheduledWingmanArming) -> ScheduledWingmanPermit:
    """Sign authenticated owner arming. Runtime still verifies execution authority."""
    from agents.gateway_identity import read_wingman_desired_state
    from agents.wingman_reminder_projection import _source_work_id

    scope = (arming.user_id, arming.workspace_id, arming.organization_id)
    if scope != (context.user_id, context.workspace_id, context.organization_id):
        raise PermissionError("current Wingman arming scope required")
    if (not context.authenticated or context.membership_status != "active" or context.member_role != "owner"
            or not re.fullmatch(r"[0-9a-f]{64}", context.session_token_hash or "")
            or type(context.session_issued_at) is not int
            or not re.fullmatch(re.escape(context.workspace_id) + r":session_[0-9a-f]{12}", arming.session_id)
            or arming.work_id != _source_work_id(context, arming.source_digest, arming.followup_ref)):
        raise PermissionError("current source-bound Wingman owner required")
    desired = read_wingman_desired_state(context)
    if not desired["enabled"] or desired["revision"] != arming.preference_revision:
        raise PermissionError("current Wingman opt-in revision required")

    now = session_issue_time()
    expires_at = context.session_issued_at + session_cookie_max_age()
    if not context.session_issued_at <= now < arming.scheduled_at.timestamp() < expires_at:
        raise PermissionError("scheduled Wingman requires a live authorization at due time")
    arming = arming.model_copy(update={"scheduled_at": arming.scheduled_at.astimezone(timezone.utc)})
    signature = require_protected_session_signer().sign(
        _message(arming, context.session_token_hash, context.session_issued_at, expires_at),
    )
    return ScheduledWingmanPermit(
        arming=arming, session_token_hash=context.session_token_hash,
        session_issued_at=context.session_issued_at, expires_at=expires_at, signature=signature.hex(),
    )


def verify_scheduled_wingman_permit(
    permit: ScheduledWingmanPermit, expected: ScheduledWingmanArming, context, observed_at: datetime, *, due=True,
) -> None:
    """Check due arming and the current owner without minting any session authority."""
    from agents.auth_db import is_session_revoked
    from agents.gateway_identity import read_wingman_desired_state

    if (observed_at.utcoffset() is None or permit.arming != expected
            or (permit.arming.scheduled_at <= observed_at) != due
            or not permit.session_issued_at <= observed_at.timestamp() < permit.expires_at):
        raise PermissionError("current due Wingman arming required")
    try:
        verified = Ed25519PublicKey.from_public_bytes(bytes.fromhex(os.environ.get(SESSION_VERIFY_KEY_ENV, "")))
        verified.verify(bytes.fromhex(permit.signature), _message(
            permit.arming, permit.session_token_hash, permit.session_issued_at, permit.expires_at,
        ))
    except (InvalidSignature, ValueError) as exc:
        raise PermissionError("protected Wingman arming signature required") from exc
    if ((expected.user_id, expected.workspace_id, expected.organization_id)
            != (context.user_id, context.workspace_id, context.organization_id)
            or not context.authenticated or context.membership_status != "active" or context.member_role != "owner"
            or is_session_revoked(permit.session_token_hash)):
        raise PermissionError("current Wingman arming owner required")
    desired = read_wingman_desired_state(context)
    if not desired["enabled"] or desired["revision"] != expected.preference_revision:
        raise PermissionError("current Wingman opt-in revision required")


def read_scheduled_arming(value, binding, scheduled_at, revision, context, observed_at, *, due):
    """Verify the signed permit against the source, event and exact timer revision."""
    from contracts.meeting_delivery import instant

    if not isinstance(value, dict) or set(value) != {"permit", "event"}:
        raise PermissionError("exact scheduled Wingman arming required")
    event = value["event"]
    permit = ScheduledWingmanPermit.model_validate(value["permit"])
    expected = permit.arming.model_copy(update={
        **{key: binding[key] for key in (
            "user_id", "workspace_id", "organization_id", "session_id", "work_id",
            "source_digest", "consent_ref", "bot_id", "preference_revision",
        )},
        "followup_ref": binding.get("followup_ref"),
        "scheduled_at": instant(scheduled_at),
        "timer_revision": revision,
        "event_digest": _event_digest(event),
    })
    verify_scheduled_wingman_permit(permit, expected, context, observed_at, due=due)
    if not due and (context.session_token_hash, context.session_issued_at) != (
            permit.session_token_hash, permit.session_issued_at):
        raise PermissionError("original signed Wingman arming session required")
    return permit

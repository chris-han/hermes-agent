"""Run an accepted CoreWork wake through Wingman's existing native admission."""

import asyncio
from dataclasses import replace
import hashlib

from contracts.meeting_delivery import instant, utc

REQUEST_PREFIX = "scheduled-winman-"
BUSINESS_PREFIX = "winman-scheduled:"
GATEWAY_PATH = "/winman/scheduled-continuations"
MAX_OUTPUT_TOKENS = 256


def accepted_arming(service, context, binding, responsibility, schedule):
    from agents.effect_outbox import derive_effect_identity
    from agents.scheduled_wingman_arming import read_scheduled_arming
    from agents.wingman_reminder_projection import _EFFECT_TYPE, _verify_due_binding
    from services.core_work_service import canonical

    effect = derive_effect_identity(
        workflow_id=responsibility.responsibility_id, effect_type=_EFFECT_TYPE,
        semantic_round=1, canonical_payload=canonical(binding).encode(),
    )
    now = service.clock()
    _verify_due_binding(service, context, effect, binding, observed_at=now)
    retained = schedule["winman_arming"]
    permit = read_scheduled_arming(
        retained, binding, schedule["scheduled_at"], schedule["revision"], context, instant(now), due=True,
    )
    identity = [binding["work_id"], schedule["timer_id"], schedule["revision"], permit.arming.event_digest]
    request_id = REQUEST_PREFIX + hashlib.sha256(canonical(identity).encode()).hexdigest()
    return permit, request_id, retained["event"]


def native_claim(binding, responsibility, request_id):
    return {
        "request_id": request_id,
        "grant": {"work_id": binding["work_id"], "checkpoint": responsibility.checkpoint_version, "comment_version": 0},
    }


def dispatch_scheduled_wingman(context, permit, claim, event):
    from agents.sessiondb_dev_selector import open_wingman_session_db
    from agents.wingman_chat_context import submit_scoped_wingman_chat
    from agents.wingman_reminder_projection import _require_protected_runtime

    _require_protected_runtime()
    # Only this due, verified dispatch receives the retained revocation identity.
    # No session cookie is retained or emitted and browser auth is untouched.
    owner = replace(context, session_token_hash=permit.session_token_hash, session_issued_at=permit.session_issued_at)
    arming = permit.arming

    async def submit():
        with open_wingman_session_db(owner, write=True) as selected:
            return await submit_scoped_wingman_chat(owner, selected, arming.bot_session_id, {
                "text": event, "request_id": claim["request_id"], "binding_id": arming.binding_id,
                "continuation": claim["grant"], "scheduled": True,
            })

    return asyncio.run(submit())


def require_native_arming(context, grant, request_id, event, bot_id, session_id, binding_id, origin_id, pointer):
    """Revalidate the persisted wake against the actual native binding and route."""
    from agents.corework_execution import persistent_work_storage
    from services.core_scheduled_work_service import CoreScheduledWorkService
    from services.core_work_service import lock

    with persistent_work_storage(context), lock(context, grant["work_id"]):
        service = CoreScheduledWorkService(None, clock=utc)
        _, responsibility, schedule = service._load(context, grant["work_id"])
        binding = schedule["winman_reminder"]
        permit, expected_id, expected_event = accepted_arming(service, context, binding, responsibility, schedule)
        if schedule.get("winman_continuation_claim") != {"request_id": request_id, "grant": grant}:
            raise PermissionError("current scheduled Wingman claim required")
        arming = permit.arming
        cloud = pointer["semantier_cloud"]
        if (request_id, event, bot_id, session_id, binding_id, origin_id, pointer["model"],
                cloud["capability_revision"], cloud["account_id"]) != (
                expected_id, expected_event, arming.bot_id, arming.bot_session_id, arming.binding_id,
                arming.session_id, arming.model, arming.model_revision, arming.payer_id):
            raise PermissionError("scheduled Wingman native authority changed")

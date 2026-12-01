"""Admit a Core Meeting from the owner-scoped, retained Weixin offer."""

from functools import wraps
import json
import re

from contracts.meeting_delivery import digest, slot
from services.core_meeting_continuation_service import CoreMeetingContinuationService

CONTRACT = "meeting-weixin-pc-negotiation.v1"


def _with_meeting_domain(operation):
    @wraps(operation)
    def scoped(context, *, store_factory=None, **kwargs):
        if store_factory is not None:
            return operation(context, store_factory=store_factory, **kwargs)
        from agents.sessiondb_dev_meeting_guard import scoped_weixin_meeting_domain

        with scoped_weixin_meeting_domain(context):
            return operation(context, **kwargs)

    return scoped


class WeixinMeetingContinuationService(CoreMeetingContinuationService):
    contract = CONTRACT

    def __init__(self, store, *, work_id, peer_scope):
        super().__init__(store)
        self.work_id = work_id
        self.peer_scope = peer_scope

    def _admission_lineage(self, context, session_key, recipient_conversations=None,
                           reminder_offset_seconds=None):
        super()._admission_lineage(context, session_key, recipient_conversations, reminder_offset_seconds)
        return {"work_id": self.work_id, "peer_scope": self.peer_scope}

    def _admission_bot_binding(self, context):
        return {"channel_generation": digest([context.organization_id, context.workspace_id,
                                               context.user_id, self.work_id, self.peer_scope])}

    def _bot_authority(self, association):
        expected = digest([association["organization_id"], association["workspace_id"],
                           association["principal_id"], self.work_id, self.peer_scope])
        if (association.get("work_id") != self.work_id or association.get("peer_scope") != self.peer_scope
                or association.get("channel_generation") != expected):
            raise PermissionError("The Weixin meeting work or peer binding changed")
        return {"channel_generation": expected}


@_with_meeting_domain
def admit_owner_reviewed_offer(context, *, work, approval, store_factory=None):
    """Reuse the meeting monitor, case, responsibility and admission reservation."""
    if work["input"].get("connector") != "weixin_pc" or not work["input"].get("native_origin"):
        return None
    if not context.authenticated or context.membership_status != "active":
        raise PermissionError("Current Wingman owner required")
    if not isinstance(approval, dict) or type(approval.get("round")) is not int:
        return None
    reservation = work.get("execution_reservation", {})
    draft = reservation.get("weixin_text_drafts", {}).get(str(approval["round"]), {})
    offer = draft.get("meeting_offer")
    if offer is None:
        return None
    if (reservation.get("state") not in ("reserved", "waiting")
            or approval != {key: draft.get(key) for key in ("round", "peer_name", "text")}
            or approval["round"] != 1):
        raise PermissionError("The owner must approve the exact retained meeting offer")

    work_id, peer_scope = work["id"], draft["peer_scope"]
    if not re.fullmatch(r"weixin-work:[a-f0-9]{64}", peer_scope):
        raise PermissionError("The exact Weixin peer binding is required")
    # The participant key identifies the scoped external thread in the domain.
    # It is never used as a Semantier account or authentication identity.
    participant = "weixin:" + peer_scope.removeprefix("weixin-work:")
    event_id = "wingman-weixin:" + work_id
    if store_factory is None:
        from feishu_meeting_coordinator.store import store_for_context
        store_factory = store_for_context
    store = store_factory(context)
    payload = {
        "workspace_id": context.workspace_id, "creator_user_id": context.user_id,
        "platform": "weixin_pc", "event_id": event_id, "event_revision_id": event_id,
        "calendar_id": "wingman-weixin", "creator_delivery_binding": None,
        "meeting_title": offer["title"], "meeting_location": offer["location"], **slot(offer["slot"]),
        "attendees": [{"user_id": participant, "message_user_id": participant, "display_name": draft["peer_name"]}],
        "native_origin": work["input"]["native_origin"], "work_id": work_id, "peer_scope": peer_scope,
    }
    with store._connect() as lock:
        lock.execute("SELECT pg_advisory_lock(hashtextextended(%s,0))", (event_id,))
        monitor = store.start_monitor(payload)
        if digest(json.loads(monitor["payload_json"])) != digest(payload):
            raise PermissionError("The retained Weixin meeting identity changed")
        owner = WeixinMeetingContinuationService(store, work_id=work_id, peer_scope=peer_scope)
        return owner.admit_new_case(context, monitor_id=monitor["monitor_id"],
                                    event_revision_id=event_id, participant_id=participant)


@_with_meeting_domain
def commit_retained_agreement(context, *, work, store_factory=None):
    """Apply the verified work evidence to its pre-existing Core Meeting."""
    from contracts.meeting_delivery import canonical, utc
    from storage import hosted_postgres as pg

    if (not context.authenticated or context.membership_status != "active"
            or work["input"].get("connector") != "weixin_pc" or not work["input"].get("native_origin")):
        raise PermissionError("Current Wingman meeting owner required")
    reservation = work.get("execution_reservation", {})
    if reservation.get("state") in {"cancelled", "stopped", "uncertain"}:
        raise PermissionError("The Weixin meeting work is no longer active")
    drafts = reservation.get("weixin_text_drafts", {})
    opening = drafts.get("1", {})
    if not opening.get("meeting_offer"):
        return None
    accepted = [item for item in reservation.get("weixin_meeting_replies", {}).values() if item.get("agreement")]
    if not accepted:
        return None
    if len(accepted) != 1:
        raise PermissionError("The Weixin task has more than one meeting agreement")
    evidence = accepted[0]
    agreement = evidence["agreement"]
    confirmation = drafts.get(str(evidence["round"]), {})
    peer_scope = opening["peer_scope"]
    if (agreement["owner_user_id"] != context.user_id or confirmation.get("peer_scope") != peer_scope
            or evidence["round"] not in reservation.get("weixin_approved_text_rounds", [])):
        raise PermissionError("The Weixin agreement no longer matches the admitted task")

    if store_factory is None:
        from feishu_meeting_coordinator.store import store_for_context
        store_factory = store_for_context
    store = store_factory(context)
    event_id = "wingman-weixin:" + work["id"]
    with store._connect() as connection:
        match = connection.execute(
            "SELECT negotiation_id FROM meeting_time_negotiations WHERE workspace_id=%s AND organization_id=%s "
            "AND creator_user_id=%s AND event_id=%s AND event_revision_id=%s",
            (context.workspace_id, context.organization_id, context.user_id, event_id, event_id),
        ).fetchone()
    if match is None:
        raise PermissionError("The Weixin agreement has no admitted meeting")
    case_id = match["negotiation_id"]
    owner = WeixinMeetingContinuationService(store, work_id=work["id"], peer_scope=peer_scope)
    selected = {**slot(agreement["slot"]), "location": agreement["location"]}
    receipt = {"case_id": case_id, "work_id": work["id"], "round": evidence["round"],
               "agreement": agreement, "selected": selected}
    with owner._locked(case_id):
        association = owner.binding(case_id)
        if association.get("contract") != CONTRACT:
            raise PermissionError("The meeting is not bound to Weixin delivery")
        owner._bot_authority(association)
        case = store.get_negotiation(case_id)
        payload = json.loads(case["payload_json"])
        if (payload.get("native_origin") != work["input"]["native_origin"]
                or payload.get("work_id") != work["id"] or payload.get("peer_scope") != peer_scope):
            raise PermissionError("The admitted Weixin meeting origin changed")
        with store._connect() as connection:
            pg.begin_write(connection)
            current = connection.execute(
                "SELECT status, event_revision_id FROM meeting_time_negotiations WHERE negotiation_id=%s FOR UPDATE",
                (case_id,),
            ).fetchone()
            prior = connection.execute(
                "SELECT payload_json FROM meeting_time_negotiation_events WHERE negotiation_id=%s "
                "AND event_type='WEIXIN_AGREEMENT_APPLIED'", (case_id,),
            ).fetchone()
            if prior:
                if current["status"] != "consented" or json.loads(prior["payload_json"]).get("receipt") != receipt:
                    raise PermissionError("The retained Weixin agreement changed")
            else:
                owner._authority(association)
                if current["status"] != "pending_decliner_input":
                    raise PermissionError("The admitted Weixin meeting has moved to another state")
                now = utc()
                store._record_negotiation_event(
                    connection, negotiation_id=case_id, event_type="WEIXIN_AGREEMENT_APPLIED",
                    actor_type="participant", actor_id=association["participant_id"],
                    prior_state=current["status"], next_state="consented", payload={"receipt": receipt},
                )
                connection.execute(
                    "UPDATE meeting_time_negotiations SET status='consented', selected_slot_json=%s, "
                    "terminal_authority='core:meeting', terminal_reason='Weixin participants agreed to the exact slot', "
                    "terminal_at=%s, completed_at=%s, updated_at=%s, terminal_event_revision_id=event_revision_id "
                    "WHERE negotiation_id=%s",
                    (canonical(selected).decode(), now, now, now, case_id),
                )
        record = owner.responsibilities.get(association["responsibility_id"])
        if record.lifecycle_state != "TERMINAL":
            owner._run_locked(case_id)
    return {"meeting_id": case_id, "status": "consented", "selected_slot": selected}


def recover_owner_agreements(context, *, after=""):
    """Recover retained agreements for one configured scheduler owner."""
    from agents.corework_execution import scheduler_storage
    from feishu_meeting_coordinator.store import store_for_context
    from services.core_work_service import CoreWorkService

    from agents.sessiondb_dev_meeting_guard import scoped_weixin_meeting_domain

    with scoped_weixin_meeting_domain(context):
        store = store_for_context(context)
        with store._connect() as connection:
            rows = connection.execute(
                "SELECT b.negotiation_id, b.association_json FROM meeting_core_delivery_bindings b "
                "JOIN meeting_time_negotiations n USING (negotiation_id) "
                "JOIN semantier_responsibilities r ON r.responsibility_id=b.association_json::jsonb->>'responsibility_id' "
                "WHERE b.revoked_at IS NULL AND b.association_json::jsonb->>'contract'=%s "
                "AND n.creator_user_id=%s AND n.organization_id=%s AND n.workspace_id=%s "
                "AND (n.status='pending_decliner_input' OR (n.status='consented' AND r.lifecycle_state!='TERMINAL')) "
                "AND b.negotiation_id>%s ORDER BY b.negotiation_id LIMIT 8",
                (CONTRACT, context.user_id, context.organization_id, context.workspace_id, after),
            ).fetchall()
    for row in rows:
        association = json.loads(row["association_json"])
        try:
            with scheduler_storage(context, workspace=True):
                work = CoreWorkService()._load(context, association["work_id"])
            commit_retained_agreement(context, work=work)
        except (KeyError, PermissionError, ValueError):
            # The exact work may have been stopped, revoked, or superseded.
            continue
    return rows[-1]["negotiation_id"] if rows else ""



def start_hosted_agreement_recovery(owner):
    """Recover agreements for the exact hosted Weixin Workspace after restart."""
    import asyncio

    from fastapi import HTTPException
    from agents.gateway_identity import get_user_record
    from agents.wingman_delegation import require_wingman_enabled
    from services.core_one_shot_timer_service import bounded_poll
    from services.core_scheduled_work_service import live_context

    cursor = ""

    def scan():
        nonlocal cursor
        user = get_user_record(owner["user_id"]) or {}
        if not user.get("workspace_slug"):
            return
        try:
            context = live_context({**owner, "workspace_slug": user["workspace_slug"]}, hosted=True)
            require_wingman_enabled(context)
        except (HTTPException, PermissionError):
            return
        cursor = recover_owner_agreements(context, after=cursor)

    return asyncio.create_task(bounded_poll(scan, interval=5), name="weixin-meeting-agreements")

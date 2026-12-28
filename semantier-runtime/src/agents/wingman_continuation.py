"""One protected Wingman decision over the existing source-linked work owner."""

import hashlib
import json
import re


TOOL_NAME = "retain_winman_continuation"
ACTIONS = ("WAIT", "REQUEST_EVIDENCE", "REPLAN", "REMIND", "ESCALATE", "STOP")
TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Retain one internal next-step decision for the admitted work item. "
            "This records a proposal or wait only. It does not send, notify, reschedule or close work."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": [action for action in ACTIONS if action != "STOP"]},
                "rationale": {"type": "string", "description": "Explain the decision and what remains uncertain."},
            },
            "required": ["action", "rationale"],
            "additionalProperties": False,
        },
    },
}


def validate_selection(selection):
    if not isinstance(selection, dict) or set(selection) != {"id", "name", "arguments"}:
        raise ValueError("one native tool selection required")
    if (selection["name"] != TOOL_NAME or not isinstance(selection["id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", selection["id"])):
        raise ValueError("invalid native continuation tool identity")
    args = selection["arguments"]
    if (not isinstance(args, dict) or set(args) != {"action", "rationale"}
            or args["action"] not in ACTIONS or not isinstance(args["rationale"], str)
            or not args["rationale"].strip() or len(args["rationale"].encode()) > 2048):
        raise ValueError("invalid continuation decision")
    if args["action"] == "STOP":
        raise PermissionError("verified settlement evidence required for STOP")
    return args


def capture_native_selection(message):
    """Extract the one model-selected function call for the authority owner."""
    calls = message.tool_calls
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("one native continuation tool call required")
    call = calls[0]
    raw = call.function.arguments
    if not isinstance(raw, str) or len(raw.encode()) > 8192:
        raise ValueError("bounded native arguments required")
    selection = {"id": call.id, "name": call.function.name, "arguments": json.loads(raw)}
    validate_selection(selection)
    return selection


def validate_billing_receipt(receipt):
    if (not isinstance(receipt, dict) or set(receipt) != {"invocation_id", "attempt_id"}
            or any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value)
                   for value in receipt.values())):
        raise ValueError("exact native Billing receipt required")


def validate_grant(grant):
    if (not isinstance(grant, dict) or set(grant) != {"work_id", "checkpoint", "comment_version"}
            or not isinstance(grant["work_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", grant["work_id"])
            or any(type(grant[k]) is not int or grant[k] < 0 for k in ("checkpoint", "comment_version"))):
        raise ValueError("exact work ID and expected versions required")
    return grant


def _load_delegated(core, context, grant, bot_id, origin):
    from agents.gateway_identity import read_wingman_desired_state
    from agents.persistent_work_plugin import require_delegated_binding
    from agents.wingman_reminder_projection import _source_work_id

    row = core._load(context, grant["work_id"])
    schedule = row.get("schedule") or {}
    binding = schedule.get("winman_reminder")
    require_delegated_binding(context, binding, bot_id, origin, read_wingman_desired_state(context))
    if (binding.get("work_id") != grant["work_id"] or not binding.get("consent_ref")
            or not re.fullmatch(r"[a-f0-9]{64}", binding.get("source_digest", ""))
            or _source_work_id(context, binding["source_digest"], binding.get("followup_ref")) != grant["work_id"]):
        raise PermissionError("current source-confirmed responsibility required")
    return row, binding


def profile_work_scopes(core, context):
    """Current source-confirmed assignments to an existing native profile.

    Use the same retained Work and exact source/consent validation as the
    native continuation owner. This is assignment membership, not proof of
    native execution or authority for submitting a new turn.
    """
    from agents import job_store
    from services.core_work_service import canonical

    scopes = {}
    cursor = ""
    limit = 100
    while True:
        rows = job_store.list_managed_work(
            context=context, limit=limit, cursor=cursor, profile_work=True,
        )
        for candidate in rows[:limit]:
            binding = (candidate.get("schedule") or {}).get("winman_reminder")
            if not isinstance(binding, dict):
                continue
            bot_id, origin = binding.get("bot_id"), binding.get("session_id")
            if (
                not isinstance(bot_id, str) or not re.fullmatch(r"bot_[0-9a-f]{32}", bot_id)
                or not isinstance(origin, str) or not origin.startswith(context.workspace_id + ":")
            ):
                continue
            try:
                row, exact = _load_delegated(
                    core, context, {"work_id": candidate["id"]}, bot_id, origin,
                )
            except (KeyError, PermissionError):
                continue
            if exact != binding:
                continue
            record = core.responsibilities.get(row.get("responsibility_id"))
            if (
                record is None or record.workspace_id != context.workspace_id
                or record.responsibility_kind != "managed_work.v1"
                or record.workflow_id != "managed_work.v1"
                or record.domain_ref != row["id"]
                or record.workflow_instance_id != f"{context.organization_id}:{context.user_id}:{row['id']}"
            ):
                continue
            identity = [context.organization_id, context.workspace_id, context.user_id, bot_id, origin]
            scope_ref = "agent_profile_scope_" + hashlib.sha256(canonical(identity).encode()).hexdigest()[:32]
            scope = scopes.setdefault(scope_ref, {
                "scope_ref": scope_ref, "kind": "native_profile", "subagent_id": bot_id,
                "owner_session_ref": origin, "work_ids": [],
            })
            if row["id"] not in scope["work_ids"]:
                scope["work_ids"].append(row["id"])
        if len(rows) <= limit:
            return list(scopes.values())
        cursor = rows[limit-1]["id"]


def _require_open_checkpoint(core, row, checkpoint):
    if ("result_hash" in row or row["schedule"].get("pending_action")
            or row.get("execution_reservation")):
        raise PermissionError("current open responsibility required")
    responsibility = core.responsibilities.get(row.get("responsibility_id"))
    if (responsibility is None or responsibility.lifecycle_state not in {"READY", "WAIT_TIMER"}
            or responsibility.checkpoint_version != checkpoint):
        raise ValueError("stale continuation checkpoint")


def _event_ref(event):
    if not isinstance(event, str) or not event.strip() or len(event) > 12000:
        raise ValueError("bounded continuation event required")
    return hashlib.sha256(event.encode()).hexdigest()


def authorize(context, grant, bot_id, origin, *, event, admission_id=None):
    from agents.sessiondb_dev_selector import _selected_workspace_credential
    from agents.wingman_reminder_projection import reminder_writer_authority
    from services.core_work_service import CoreWorkService, lock

    validate_grant(grant)
    event_ref = _event_ref(event)
    request_id = "winman-continuation:" + event_ref
    with lock(context, grant["work_id"]):
        core = CoreWorkService()
        row, binding = _load_delegated(core, context, grant, bot_id, origin)
        with _selected_workspace_credential(context, wingman_profile=True), reminder_writer_authority(context, binding):
            comments = row.get("comments", [])
            prior = next((item for item in comments if item["request_id"] == request_id), None)
            if prior is not None:
                lineage = json.loads(prior["content"])
                if ((lineage.get("kind"), lineage.get("event_ref"),
                     lineage.get("bot_id"), lineage.get("original_conversation_id"),
                     lineage.get("source_digest"), lineage.get("consent_ref"))
                        != ("winman.continuation.v1", event_ref, bot_id, origin,
                            binding["source_digest"], binding["consent_ref"])):
                    raise PermissionError("continuation receipt scope changed")
                if (prior["version"] != grant["comment_version"] + 1
                        or lineage.get("checkpoint") != grant["checkpoint"]):
                    raise ValueError("stale continuation comment version")
                if admission_id is not None and lineage["native_admission_id"] != admission_id:
                    raise PermissionError("simulated event already retained")
                return prior
            _require_open_checkpoint(core, row, grant["checkpoint"])
            if grant["comment_version"] != len(comments):
                raise ValueError("stale continuation comment version")
            return None


def execute(context, grant, *, bot_id, origin, admission_id, selection, billing, model, revision, event):
    """Validate a host-admitted native selection and append one internal receipt."""
    from agents.job_store import append_managed_comment
    from agents.sessiondb_dev_selector import _selected_workspace_credential
    from agents.wingman_reminder_projection import reminder_writer_authority
    from services.core_work_service import CoreWorkService, canonical, lock

    validate_grant(grant)
    if not isinstance(admission_id, str) or not re.fullmatch(r"[a-f0-9]{32}", admission_id):
        raise PermissionError("current native admission required")
    args = validate_selection(selection)
    validate_billing_receipt(billing)
    event_ref = _event_ref(event)
    request_id = "winman-continuation:" + event_ref
    work_id = grant["work_id"]
    with lock(context, work_id):
        core = CoreWorkService()
        row, binding = _load_delegated(core, context, grant, bot_id, origin)
        with _selected_workspace_credential(context, wingman_profile=True), reminder_writer_authority(context, binding):
            _require_open_checkpoint(core, row, grant["checkpoint"])
            # The same admitted event keeps its effect identity across retries.
            content = canonical({
                "kind": "winman.continuation.v1", "event": event, "event_ref": event_ref,
                "checkpoint": grant["checkpoint"],
                "evidence_state": "UNVERIFIED", "source_digest": binding["source_digest"],
                "consent_ref": binding["consent_ref"], "preference_revision": binding["preference_revision"],
                "bot_id": bot_id, "original_conversation_id": origin, "native_admission_id": admission_id,
                "model": model, "model_revision": revision, "tool": TOOL_NAME, "tool_call_id": selection["id"],
                "billing": billing,
                "action": args["action"], "rationale": args["rationale"],
                "action_status": "WAIT_RECORDED" if args["action"] == "WAIT" else "PROPOSED",
                "effect": "INTERNAL_DECISION_RETAINED",
            })
            return append_managed_comment(
                context=context, work_id=work_id, request_id=request_id, content=content,
                expected_version=grant["comment_version"],
            )

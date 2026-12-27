"""Explicit, deterministic Main SITREP; never enters model or tool dispatch."""
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import re
from uuid import uuid4

from fastapi import HTTPException

from agents.chat_request_effect import ChatRequestEffect
from agents.corework_execution import scheduler_storage
from agents.hermes_boundary_provider import durable_request_metadata
from services.core_work_service import CoreWorkService
from services.fact_revalidation import Question, LIFECYCLE, accepted_start, revalidate

ACTION = "agent_sitrep"
_LEGACY_PREFIX = "Fidelis SITREP — user requested a read-only status report."
_SCOPE = re.compile(r"agent_(?:profile_)?scope_[a-f0-9]{32}")
_DIGEST = re.compile(r"[a-f0-9]{64}")
_WORK_REF = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
READ_TIMEOUT = 7.5


def requested(body):
    message = body.get("message")
    action = body.get("tool_action")
    return ((isinstance(message, str) and (message.strip().split()[:1] == ["/sitrep"]
                                           or message.lstrip().startswith(_LEGACY_PREFIX)))
            or (isinstance(action, dict) and action.get("name") == ACTION))


def parse(body):
    if set(body) - {"message", "requestIdentity", "requestHash", "tool_action"}:
        raise HTTPException(400, "Unsupported SITREP fields")
    action = body.get("tool_action")
    if not isinstance(action, dict) or set(action) != {"name", "arguments"} or action["name"] != ACTION:
        raise HTTPException(400, "SITREP requires its explicit action")
    args = action["arguments"]
    if not isinstance(args, dict) or set(args) != {"target", "membership_sha256"}:
        raise HTTPException(400, "Invalid SITREP scope assertion")
    target, digest = args["target"], args["membership_sha256"]
    if (not isinstance(target, str) or (target != "all" and not _SCOPE.fullmatch(target))
            or not isinstance(digest, str) or not _DIGEST.fullmatch(digest)
            or body.get("message") != f"/sitrep {target} {digest}"):
        raise HTTPException(400, "Invalid SITREP command binding")
    try:
        metadata = durable_request_metadata(body.get("requestIdentity"), body["message"], body.get("requestHash"))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not metadata:
        raise HTTPException(400, "SITREP requires durable request identity")
    return target, digest, metadata


def membership_digest(scopes):
    rows = [[scope["scope_ref"], scope["kind"], scope["subagent_id"], scope.get("delegation_id"),
             scope["owner_session_ref"], sorted(scope["work_ids"])]
            for scope in sorted(scopes, key=lambda s: s["scope_ref"])]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _selected(context, session_id, target, digest):
    with scheduler_storage(context, workspace=True):
        scopes = CoreWorkService().agent_scopes(context)["scopes"]
    selected = sorted((s for s in scopes if target == "all" or s["scope_ref"] == target),
                      key=lambda s: s["scope_ref"])
    if (not selected or any(s["owner_session_ref"] != session_id for s in selected)
            or len({s["scope_ref"] for s in selected}) != len(selected)
            or membership_digest(selected) != digest):
        raise HTTPException(409, "Current SITREP owner or membership changed")
    return selected


def _safe_revision(value):
    return type(value) is int and 0 <= value <= 2**53 - 1


def _work_ref(value):
    return isinstance(value, str) and _WORK_REF.fullmatch(value) is not None


def _qualified_instant(value):
    if not isinstance(value, str) or not re.search(r"(?:Z|[+-]\d{2}:\d{2})$", value, re.I):
        return None
    try:
        instant = datetime.fromisoformat(value.replace("z", "Z"))
        return value if instant.utcoffset() is not None else None
    except ValueError:
        return None


def _record(work, fact=None):
    # Only already-projected owner fields. Never return Work input, tool calls,
    # credentials, arbitrary result content or history as model instructions.
    state = work["status"]
    if state in {"waiting_for_owner", "waiting_for_peer"}:
        state = "waiting"
    schedule = work.get("schedule") or {}
    execution = work.get("execution") or {}
    scheduled_at = (_qualified_instant(schedule.get("scheduled_at"))
                    if _safe_revision(schedule.get("version")) else None)
    if state == "scheduled" and not scheduled_at:
        state = "unknown"
    if state == "running":
        if accepted_start(execution) or (fact and fact.get("owner_state")):
            state = "unknown"
        else:
            state = "start-unconfirmed"
    waiting = None
    if work["status"] == "waiting_for_owner":
        waiting = "user"
    elif work["status"] == "waiting_for_peer":
        witness = work.get("waiting_for") or {}
        if witness.get("kind") in {"work-result", "finish-to-start"} and _work_ref(witness.get("work_id")):
            waiting = witness["work_id"]
    next_step = ("Scheduled trigger " + scheduled_at
                 if scheduled_at and state not in {"completed", "cancelled", "failed"}
                 and schedule.get("phase") == "WAITING" and schedule.get("paused") is False
                 else ("Wait for " + waiting if waiting else None))
    completed = None
    if state == "completed":
        result = work.get("result")
        result_ref = work.get("result_ref")
        if (isinstance(result, dict) and result.get("kind") == "operations_result_check.v1"
                and isinstance(result_ref, dict) and result_ref.get("work_id") == work["id"]
                and _safe_revision(result_ref.get("revision")) and result_ref["revision"] == work["checkpoint_version"]
                and result.get("outcome") == "accepted" and _work_ref(result.get("source_work"))
                and _safe_revision(result.get("source_checkpoint"))):
            completed = f"Retained source result verified: {result['source_work']} @ {result['source_checkpoint']}"
        elif result:
            # CoreWorkService.project already verifies the retained result hash
            # and terminal checkpoint. This establishes the current Work record,
            # not a separate source attribution.
            completed = (f"Retained Work result recorded at checkpoint {work['checkpoint_version']}; "
                         "independent source result not verified.")
        else:
            completed = "Work recorded completed; independent result not recorded."
    return {"ref": work["id"], "title": work["title"], "revision": work["checkpoint_version"],
            "source": "core-work-checkpoint", "state": state, "completed": completed,
            "waitingOn": waiting, "next": next_step}


def _read_scope(context, scope):
    records = []
    with scheduler_storage(context, workspace=True):
        service = CoreWorkService()
        for work_id in sorted(scope["work_ids"]):
            # A missing binding must not be repaired by this read.
            fact, work = revalidate(service, context, Question("work", work_id, LIFECYCLE, "current"), report=True)
            records.append({**_record(work, fact), "fact": fact})
    return records


def _report_text(report):
    def data(value):
        # Chat may render Markdown: isolate owner text in a code span and
        # encode delimiter bytes so a title cannot add an image/link/markup.
        return "`" + json.dumps(value, ensure_ascii=False).replace("`", "\\u0060") + "`"

    lines = [f"SITREP {report['target']} — snapshot as of {report['readback']} (scope reads: {report['status']})"]
    for scope in report["scopes"]:
        reason = " (owner unavailable, current facts unknown)" if scope["status"] == "unavailable" else ""
        lines.append(f"Scope {data(scope['label'])} [{scope['ref']}]: {scope['status']}{reason}")
        for work in scope["records"]:
            fact = work.get("fact") or {}
            note = ""
            if fact.get("predicate") == "execution.active":
                note = f" (activity {fact['verdict']}, {fact['reason']}, checked {fact['checked_at']}"
                if fact.get("last_verified_at"):
                    note += f", start recorded {fact['last_verified_at']}"
                if fact.get("owner_state"):
                    note += f", owner recorded {fact['owner_state']} at {fact['owner_recorded_at']}"
                if fact.get("lease"):
                    note += f", lease {fact['lease']} until {fact['lease_expires_at']}"
                note += ")"
            elif fact.get("verdict") == "UNKNOWN":
                note = f" (record only, transition UNKNOWN, checked {fact['checked_at']})"
            lines.append(f"  {data(work['title'])} [{data(work['ref'])}]"
                         f" @ {work['revision']}: {work['state']}{note}"
                         + (f"; {work['completed']}" if work["completed"] else "")
                         + (f"; {data(work['next'])}" if work["next"] else ""))
    return "\n".join(lines)


async def _bounded(function, *args):
    return await asyncio.wait_for(asyncio.to_thread(function, *args), timeout=READ_TIMEOUT)


async def run(context, session_id, body):
    target, digest, metadata = parse(body)
    request_id = metadata["durable_request_id"]
    try:
        scopes = await _bounded(_selected, context, session_id, target, digest)
    except TimeoutError as exc:
        raise HTTPException(503, "SITREP membership unavailable") from exc
    guard = await asyncio.to_thread(ChatRequestEffect, {
        "user_id": context.user_id, "workspace_id": context.workspace_id,
        "hermes_home": context.hermes_home, "session_id": session_id,
        "request_metadata": metadata,
    }, request_context=context)
    claimed = False
    holder = "agent-sitrep:" + guard.attempt_id
    leased = False
    try:
        replay = await asyncio.to_thread(guard.claim_or_replay)
        if replay is None:
            claimed = True
            readings = []
            for scope in scopes:
                ref = scope["scope_ref"]
                label = "Wingman" if scope["kind"] == "native_profile" else scope["subagent_id"]
                try:
                    records = await _bounded(_read_scope, context, scope)
                    status = "read"
                except Exception:
                    records, status = [], "unavailable"
                readings.append({"ref": ref, "label": label, "status": status, "records": records,
                                 **({"reason": "owner_unavailable"} if status == "unavailable" else {})})
            count = sum(item["status"] == "read" for item in readings)
            report = {"target": target, "request_ref": request_id, "readback": datetime.now(timezone.utc).isoformat(),
                      "status": "verified" if count == len(readings) else "partial" if count else "unavailable",
                      "scopes": readings}
            report["fact_status"] = ("unavailable" if not count else "partial" if count != len(readings)
                                     or any(item["fact"]["verdict"] == "UNKNOWN"
                                            for group in readings for item in group["records"]) else "verified")
            if not await asyncio.to_thread(guard.db.try_acquire_session_turn_lease, session_id, holder, ttl_seconds=120):
                raise HTTPException(409, "Main conversation already has an active turn")
            leased = True
            # Re-read independent membership before any native write. The exact
            # signed scope must still match, even when a source timed out.
            try:
                await _bounded(_selected, context, session_id, target, digest)
            except TimeoutError as exc:
                raise HTTPException(503, "SITREP membership unavailable") from exc
            text = _report_text(report)

            def complete():
                guard.db.append_messages_batch(session_id, [
                    {"role": "user", "content": body["message"], "display_metadata": guard.metadata},
                    {"role": "assistant", "content": text, "display_metadata": {
                        "sitrep_request_id": request_id, "sitrep_report": report, "model_ran": False,
                    }},
                ], turn_lease_holder=holder)
                guard.complete(text, completion_id="chatcmpl-" + uuid4().hex)

            # A cancellation cannot strand an in-flight native write.
            task = asyncio.create_task(asyncio.to_thread(complete))
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise
        native = await asyncio.to_thread(guard.completed_native_row)
        receipt = native.get("display_metadata") or native.get("metadata") or {}
        report = receipt.get("sitrep_report")
        if (receipt.get("sitrep_request_id") != request_id or receipt.get("model_ran") is not False
                or not isinstance(report, dict) or report.get("request_ref") != request_id
                or report.get("target") != target):
            raise HTTPException(409, "Native SITREP receipt changed")
        return {"ok": True, "receipt_kind": "agent-sitrep-v1", "request_id": request_id,
                "model_ran": False, "report": report, "as_of": report["readback"], "replayed": replay is not None}
    except BaseException:
        if claimed:
            await asyncio.to_thread(guard.uncertain)
        raise
    finally:
        if leased:
            await asyncio.to_thread(guard.db.release_session_turn_lease, session_id, holder)
        guard.close()

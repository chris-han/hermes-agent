"""Read one bound Work proposition. No tool input supplies identity or permission."""
from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Literal, NotRequired, TypedDict

LIFECYCLE = "work.recorded_lifecycle"
ACTIVE = "execution.active"
LEASE = "execution.lease_valid"
RESERVATION = "execution.reservation_valid"
PREDICATES = (LIFECYCLE, ACTIVE, LEASE)
STATES = {"ready", "running", "waiting_for_owner", "waiting_for_peer", "scheduled",
          "completed", "cancelled", "failed", "paused"}


class Fact(TypedDict):
    subject: str
    work_id: str
    predicate: str
    policy: str
    scope: str
    source: str
    revision: int | None
    verdict: Literal["CONFIRMED", "REFUTED", "UNKNOWN"]
    reason: str
    observed_at: str | None
    checked_at: str
    last_verified_at: str | None
    freshness: Literal["current", "unverified"]
    owner_state: NotRequired[str]
    owner_recorded_at: NotRequired[str]
    prior_predicate: NotRequired[str]
    run_id: NotRequired[str]
    lease_epoch: NotRequired[int]
    lease: NotRequired[Literal["valid", "expired"]]
    lease_expires_at: NotRequired[str]
    value: NotRequired[str]


@dataclass(frozen=True)
class Question:
    subject: str
    work_id: str
    predicate: str
    policy: Literal["current"]

    @classmethod
    def parse(cls, args):
        if (not isinstance(args, dict) or set(args) != {"subject", "work_id", "predicate", "policy"}
                or not all(isinstance(v, str) and re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", v) for v in args.values()) or args["policy"] != "current"
                or args["work_id"] in (".", "..")):
            raise ValueError("Expected one exact current Work question")
        return cls(**args)


def instant(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("z", "Z"))
        return parsed if parsed.utcoffset() is not None else None
    except ValueError:
        return None


def accepted_start(execution):
    start = execution.get("start") or {}
    if (isinstance(start, dict) and instant(start.get("observed_at"))
            and isinstance(execution.get("run_id"), str)
            and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", execution["run_id"])
            and type(execution.get("lease_epoch")) is int and 0 < execution["lease_epoch"] < 2**53
            and (start.get("source"), execution.get("state")) in {
                ("managed-model-accepted", "reserved"), ("managed-model-accepted", "uncertain"),
                ("managed-model-accepted", "stopped"), ("core-work-result-checked", "started")}):
        return start["observed_at"]


def _answer(question: Question, verdict, reason, *, revision=None, observed=None, source="core_work", **fields) -> Fact:
    return dict(subject=question.subject, work_id=question.work_id, predicate=question.predicate,
                policy=question.policy, scope="authenticated_workspace", source=source,
                revision=revision, verdict=verdict, reason=reason, observed_at=observed,
                checked_at=datetime.now(timezone.utc).isoformat(), last_verified_at=None,
                freshness="unverified" if verdict == "UNKNOWN" else "current", **fields)


def _bound_owner(service, context, work):
    """Read existing evidence only. Never let _bind enter its missing-binding branch."""
    row = service._load(context, work["id"])
    if row.get("id") != work["id"] or not row.get("responsibility_id"):
        raise KeyError("missing binding")
    row, owner = service._bind(context, row)
    if (row["responsibility_id"] != owner.responsibility_id
            or owner.checkpoint_version != work["checkpoint_version"]):
        raise ValueError("owner changed")
    return row, owner


def _schedule_observation(service, context, work):
    # The public projection intentionally omits request history. Read only
    # the time of the matching transition, never the private request itself.
    row, owner = _bound_owner(service, context, work)
    schedule = row["schedule"]
    projected = work["schedule"]
    if (row.get("execution_reservation") or owner.lifecycle_state not in {"WAIT_TIMER", "READY"}
            or schedule.get("pending_action")
            or schedule.get("scope") != {k: getattr(context, k) for k in
                                         ("user_id", "workspace_id", "workspace_slug", "organization_id")}
            or any(schedule.get(k) != projected.get(k) for k in ("version", "paused", "phase", "scheduled_at"))):
        return None
    from contracts.operations_schedule import OPERATIONS_DEV_ATTACH, OPERATIONS_DEV_RESULT_CHECK

    paused = work["status"] == "paused"
    entries = schedule.get("requests") or []
    if schedule.get("paused") is not paused or not entries:
        return None
    entry = entries[-1]
    if type(entry.get("version")) is not int or entry["version"] != schedule["version"]:
        return None
    actions = {"pause"} if paused else {"resume"}
    if not paused and len(entries) == 1 and entry["version"] == 1:
        actions.update({"attach", OPERATIONS_DEV_ATTACH, OPERATIONS_DEV_RESULT_CHECK})
    return entry.get("at") if entry.get("action") in actions else None


def _responsibility_observation(work):
    event = (work.get("history") or [{}])[-1]
    kind = event.get("event_type")
    payload = event.get("payload") or {}
    status = work["status"]
    revision = work["checkpoint_version"]
    if kind == "RESPONSIBILITY_CLAIMED":
        epoch = payload.get("lease_epoch")
        if (status == "running" and type(epoch) is int and epoch > 0
                and epoch == (work.get("execution") or {}).get("lease_epoch")):
            return event.get("created_at")
        return None
    if type(payload.get("checkpoint_version")) is not int or payload["checkpoint_version"] != revision:
        return None
    states = {"completed": "TERMINAL", "failed": "TERMINAL", "waiting_for_peer": "WAIT_EXTERNAL",
              "waiting_for_owner": "REQUIRE_USER", "ready": "READY", "scheduled": "WAIT_TIMER"}
    if ((kind == "RESPONSIBILITY_CHECKPOINT_COMMITTED" and status in states
         and payload.get("lifecycle_state") == states[status])
            or (kind == "RESPONSIBILITY_TERMINATED" and status == "cancelled")
            or (kind == "RESPONSIBILITY_ENSURED" and revision == 0 and status == "ready")):
        return event.get("created_at")


def _lifecycle(service, context, q, work):
    status = work["status"]
    revision = work["checkpoint_version"]
    observed = None
    source = "core_work.responsibility"
    if status in {"paused", "scheduled"} and work.get("schedule"):
        source = "core_work.schedule"
        version = work["schedule"].get("version")
        revision = version if type(version) is int and version > 0 else None
        if revision is not None:
            try:
                observed = _schedule_observation(service, context, work)
            except Exception:
                pass  # Retain the signed projection, without attributing a time.
    else:
        observed = _responsibility_observation(work)
    if instant(observed) and instant(observed) <= datetime.now(timezone.utc):
        return _answer(q, "CONFIRMED", "record_only", revision=revision, value=status,
                       source=source, observed=observed)
    return _answer(q, "UNKNOWN", "transition_unverified", revision=revision, value=status, source=source)


def _reservation(service, context, work):
    row, owner = _bound_owner(service, context, work)
    reservation = row.get("execution_reservation") or {}
    execution = work["execution"]
    if (not isinstance(execution.get("run_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", execution["run_id"])
            or type(execution.get("lease_epoch")) is not int or execution["lease_epoch"] < 1
            or owner.lifecycle_state != "RUNNING"
            or reservation.get("responsibility_id") != owner.responsibility_id
            or type(reservation.get("checkpoint_version")) is not int
            or type(reservation.get("lease_epoch")) is not int
            or reservation.get("checkpoint_version") != owner.checkpoint_version
            or owner.lease_epoch != execution.get("lease_epoch")
            or any(reservation.get(k) != execution.get(k) for k in ("run_id", "lease_epoch", "state", "start"))):
        raise ValueError("owner changed")
    return reservation, owner


def revalidate(service, context, question: Question, *, claim=None, run_id=None,
               report=False) -> tuple[Fact, dict | None]:
    """Internal reservation checks propagate owner failures to the caller holding the Work lock."""
    q = question
    if q.subject == "work" and q.predicate == RESERVATION and claim is not None:
        # The caller holds the existing owner lock. Never mint authority from a prior Fact.
        row = service.validate_execution(context, q.work_id, claim=claim, run_id=run_id)
        return _answer(q, "CONFIRMED", "claim_validated", revision=claim.checkpoint_version,
                       observed=row["execution_reservation"]["reserved_at"], run_id=run_id), None
    if q.subject != "work" or q.predicate not in PREDICATES:
        return _answer(q, "UNKNOWN", "unsupported"), None
    work = service.read_bound_work(context, q.work_id)
    revision = work["checkpoint_version"]
    if work["id"] != q.work_id or type(revision) is not int or revision < 0 or work["status"] not in STATES:
        raise ValueError("unqualified Work record")
    if report and work["status"] == "running":
        q = Question("work", q.work_id, ACTIVE, "current")
    if q.predicate == LIFECYCLE:
        return _lifecycle(service, context, q, work), work
    execution = work.get("execution") or {}
    start = accepted_start(execution)
    fact = _answer(q, "UNKNOWN", "start_unconfirmed", revision=revision)
    if work["status"] != "running" or not execution:
        return fact, work
    try:
        reservation, owner = _reservation(service, context, work)
    except Exception:
        fact["reason"] = "owner_unavailable"
        return fact, work
    now = datetime.now(timezone.utc)
    fact.update(checked_at=now.isoformat(), run_id=reservation["run_id"], lease_epoch=owner.lease_epoch)
    # retain_managed_model_start stores the acceptance inside the fenced
    # reservation. Never copy a projected start across a replacement.
    reserved = instant(reservation.get("reserved_at"))
    stopped = instant(reservation.get("stopped_at"))
    if (start and execution["start"]["source"] == "managed-model-accepted"
            and reserved and reserved <= instant(start) <= now
            and (not stopped or instant(start) <= stopped)):
        fact.update(last_verified_at=start, prior_predicate="execution.start_recorded",
                    reason="no_current_host_witness")
    if (reservation["state"] in {"stopped", "uncertain"} and reserved and stopped
            and reserved <= stopped <= now):
        fact.update(owner_state=reservation["state"], owner_recorded_at=reservation["stopped_at"],
                    reason="owner_" + reservation["state"])
    expiry = instant(owner.lease_expires_at)
    if q.predicate == LEASE:
        fact["reason"] = "lease_unavailable"
    if expiry and owner.lease_owner:
        fact.update(lease_expires_at=owner.lease_expires_at, lease="valid" if expiry > now else "expired")
        if q.predicate == LEASE:
            fact.update(verdict="CONFIRMED" if expiry > now else "REFUTED", freshness="current",
                        observed_at=owner.updated_at, reason="lease_" + fact["lease"])
    return fact, work


def verify_reservation(service, context, work_id, claim, run_id):
    return revalidate(service, context, Question("work", work_id, RESERVATION, "current"),
                      claim=claim, run_id=run_id)[0]


def unavailable(args) -> Fact:
    return _answer(Question.parse(args), "UNKNOWN", "owner_unavailable")


def query(service, context, args) -> Fact:
    question = Question.parse(args)
    try:
        return revalidate(service, context, question)[0]
    except Exception:
        return _answer(question, "UNKNOWN", "owner_unavailable")

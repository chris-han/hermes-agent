"""Project one retained Wingman collection-reminder effect in protected DEVELOPMENT."""

from contextlib import contextmanager
import hashlib
import json
import os
import re
from types import SimpleNamespace
from uuid import uuid4

from agents.effect_outbox import AtomicEffectOutbox, derive_effect_identity
from contracts.meeting_delivery import instant, utc

_EFFECT_TYPE = "winman.collection-reminder.v1"
_TITLE = "核查合同收款状态"
_TEXT = "提醒：请核查合同收款状态。"


def load_effect_binding(effect, effect_id):
    if effect is None or effect.effect_type != _EFFECT_TYPE or effect.semantic_round != 1:
        raise PermissionError("exact collection reminder effect required")
    expected = derive_effect_identity(
        workflow_id=effect.workflow_id, effect_type=_EFFECT_TYPE,
        semantic_round=1, canonical_payload=effect.canonical_payload,
    )
    if effect_id != expected.effect_id or any(
        getattr(effect, field) != getattr(expected, field) for field in vars(expected)
    ):
        raise PermissionError("collection reminder effect identity changed")
    try:
        binding = json.loads(effect.canonical_payload)
        keys = {
            "work_id", "timer_id", "user_id", "organization_id", "workspace_id",
            "session_id", "session_key", "bot_id", "source_digest", "preference_revision",
        }
        if not isinstance(binding, dict):
            raise ValueError
        if "consent_ref" in binding:
            keys.add("consent_ref")
        if "followup_ref" in binding:
            keys.add("followup_ref")
            if "consent_ref" not in binding or not isinstance(binding["followup_ref"], str):
                raise ValueError
        if set(binding) != keys:
            raise ValueError
        if any(not isinstance(binding[key], str) or not 1 <= len(binding[key]) <= 256
               for key in keys - {"preference_revision"}):
            raise ValueError
        if (type(binding["preference_revision"]) is not int or binding["preference_revision"] < 1
                or not re.fullmatch(r"bot_[0-9a-f]{32}", binding["bot_id"])
                or not re.fullmatch(r"[0-9a-f]{64}", binding["source_digest"])
                or not binding["session_id"].startswith(binding["workspace_id"] + ":")):
            raise ValueError
    except (TypeError, ValueError):
        raise PermissionError("exact collection reminder binding required") from None
    return binding


def _verify_due_binding(service, owner, effect, binding, *, observed_at=None):
    from agents.durable_responsibility import READY

    try:
        work = service.core._load(owner, binding["work_id"])
        timer, timer_binding = service._timer_row(binding["timer_id"])
    except KeyError:
        raise PermissionError("retained collection reminder work and timer required") from None
    schedule = work.get("schedule") or {}
    responsibility = service.responsibilities.get(effect.workflow_id)
    if (
        responsibility is None
        or work.get("responsibility_id") != effect.workflow_id
        or responsibility.responsibility_kind != "managed_work.v1"
        or responsibility.workspace_id != owner.workspace_id
        or responsibility.domain_ref != binding["work_id"]
        or responsibility.workflow_instance_id != f"{owner.organization_id}:{owner.user_id}:{binding['work_id']}"
        or responsibility.lifecycle_state != READY
        or work.get("execution_reservation")
        or schedule.get("winman_reminder") != binding
        or schedule.get("phase") != "WOKEN"
        or schedule.get("paused") or schedule.get("pending_action")
        or schedule.get("timer_id") != binding["timer_id"]
        or timer["state"] != "ACCEPTED"
        or timer["responsibility_id"] != effect.workflow_id
        or timer_binding["work_id"] != binding["work_id"]
        or timer_binding["scope"] != schedule["scope"]
        or timer_binding["revision"] != schedule["revision"]
        or timer["scheduled_at"] != schedule["scheduled_at"]
        or instant(timer["scheduled_at"]) > instant(observed_at or utc())
    ):
        raise PermissionError("current accepted collection reminder timer required")
    if "consent_ref" in binding:
        from services.core_work_service import canonical

        original = {key: value for key, value in binding.items() if key != "timer_id"}
        request = {"title": _TITLE, "input": {"instruction": _TITLE}, "scheduled_at": schedule.get("original_scheduled_at", schedule["scheduled_at"])}
        digest = hashlib.sha256(canonical(request).encode()).hexdigest()
        expected = hashlib.sha256(canonical({"request": digest, "reminder": original}).encode()).hexdigest()
        if "winman_arming" in schedule:
            expected = hashlib.sha256(canonical({"request": expected, "arming": schedule["winman_arming"]}).encode()).hexdigest()
        if (work.get("request_hash") != expected
                or binding["work_id"] != _source_work_id(owner, binding["source_digest"], binding.get("followup_ref"))):
            raise PermissionError("admitted collection reminder source changed")
    with service.timers._connect() as conn:
        wake = conn.execute(
            "SELECT accepted FROM semantier_responsibility_wakes WHERE dedupe_key=%s",
            (timer["dedupe_key"],),
        ).fetchone()
    if not wake or not wake["accepted"]:
        raise PermissionError("accepted collection reminder wake receipt required")


@contextmanager
def reminder_writer_authority(owner, binding):
    from agents.auth_db_postgres import connection
    from agents.auth_session import background_identity_context
    from agents.gateway_identity import _wingman_preference, get_user_record, resolve_workspace_paths
    from agents.sessiondb_dev_selector import (
        _lock_workspace_registry, _registered_active_workspace_scope, _registered_wingman_scope,
        _scoped_credential,
    )
    from agents.task_api import validate_task_context
    from fastapi import HTTPException

    _require_protected_runtime()

    account = get_user_record(owner.user_id) or {}
    current = background_identity_context(
        user_id=owner.user_id, organization_id=owner.organization_id,
        workspace_id=owner.workspace_id, workspace_slug=account.get("workspace_slug"),
    )
    try:
        validate_task_context(current, hosted=True)
    except HTTPException:
        raise PermissionError("current collection reminder owner required") from None
    _, home = resolve_workspace_paths(owner.workspace_id)
    with connection() as conn:
        if conn.execute("SHOW transaction_isolation").fetchone()["transaction_isolation"] != "read committed":
            raise PermissionError("read committed identity transaction required")
        _lock_workspace_registry(conn)
        scope = _registered_active_workspace_scope(
            conn, user_id=owner.user_id, workspace_id=owner.workspace_id,
            organization_id=owner.organization_id, home=home.resolve(),
        )
        # The registry above holds a share lock on this account through append.
        row = conn.execute("SELECT payload_json FROM semantier_identity.users WHERE user_id=%s",
                           (owner.user_id,)).fetchone()
        desired = _wingman_preference(json.loads(row["payload_json"]), owner)
        if not desired["enabled"] or desired["revision"] != binding["preference_revision"]:
            raise PermissionError("current collection reminder opt-in required")
        try:
            _, profile_home = _registered_wingman_scope(conn, owner, scope, home.resolve())
        except ValueError:
            raise PermissionError("current collection reminder author required") from None
        if profile_home.name != "winman-" + binding["bot_id"][4:]:
            raise PermissionError("current collection reminder author required")
        credential = _scoped_credential(scope, history_worker=False, require_pair=True)
        yield scope, home.resolve(), (conn.info.host, conn.info.port, conn.info.dbname), credential


def _check_conversation(writer, conn, binding):
    from psycopg import sql

    session_id = binding["session_id"]
    writer._lock_conversation(conn, session_id)
    session = conn.execute(sql.SQL(
        "SELECT user_id, source, ended_at, session_key FROM {} WHERE id=%s FOR SHARE"
    ).format(writer.table("sessions")), (session_id,)).fetchone()
    if (not session or session["user_id"] != binding["user_id"]
            or session["source"] != "api_server" or session["ended_at"] is not None
            or session["session_key"] != binding["session_key"]
            or writer._development_session_creation_pending_on_conn(conn, session_id)):
        raise PermissionError("current owner-bound reminder conversation required")


def _project_message(writer, effect, binding, *, claim=None):
    from hermes_state_messages import internal_result_metadata
    from psycopg import sql

    session_id = binding["session_id"]
    metadata = internal_result_metadata(effect.request_hash, binding["bot_id"], None)
    with writer._transaction() as conn:
        _check_conversation(writer, conn, binding)
        if claim is not None:
            claim()
        rows = conn.execute(sql.SQL(
            "SELECT * FROM {} WHERE session_id=%s AND platform_message_id=%s FOR SHARE"
        ).format(writer.table("messages")), (session_id, effect.effect_id)).fetchall()
        if rows:
            if len(rows) != 1:
                raise PermissionError("collection reminder receipt conflict")
            row = writer._decode_message(rows[0])
            if row["role"] != "assistant" or row["content"] != _TEXT or row.get("display_metadata") != metadata:
                raise PermissionError("collection reminder receipt conflict")
            if effect.state == "COMPLETED" and effect.receipt_ref != str(row["id"]):
                raise PermissionError("collection reminder receipt identity changed")
            return str(row["id"])
        if effect.state == "COMPLETED":
            raise PermissionError("completed collection reminder receipt missing")
        writer._guard_on_conn(conn, session_id)
        return str(writer._append_on_conn(conn, session_id, [{
            "role": "assistant", "content": _TEXT, "platform_message_id": effect.effect_id,
            "display_metadata": metadata,
        }])[0])


def _require_protected_runtime():
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured
    from agents.task_process_boundary import scoped_runtime_credentials_protected

    if (not scoped_runtime_credentials_protected() or not scoped_development_sessiondb_configured()
            or os.environ.get("HERMES_DATABASE_URL")):
        raise PermissionError("protected DEVELOPMENT reminder authority required")


def _source_work_id(owner, source_digest, followup_ref=None):
    from services.core_work_service import canonical

    scope = [owner.organization_id, owner.workspace_id, owner.user_id, source_digest]
    if followup_ref is not None:
        scope.append(followup_ref)
    return "winman-collection-" + hashlib.sha256(canonical(scope).encode()).hexdigest()


def admit_saved_collection_reminder(owner, *, source_digest, consent_ref, scheduled_at,
                                   session_id, session_key, bot_id, preference_revision, followup_ref=None,
                                   scheduled_arming=None):
    """Trusted finite Host handoff of the already owner-confirmed outgoing saved message."""
    from fastapi import HTTPException

    from agents.sessiondb_dev_selector import _selected_workspace_credential
    from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB
    from agents.task_api import validate_task_context
    from services.core_scheduled_work_service import CoreScheduledWorkService

    _require_protected_runtime()
    try:
        owner = validate_task_context(owner, hosted=True)
    except HTTPException:
        raise PermissionError("current collection reminder owner required") from None
    if (not isinstance(source_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", source_digest)
            or not isinstance(consent_ref, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,256}", consent_ref)
            or not isinstance(bot_id, str) or not re.fullmatch(r"bot_[a-f0-9]{32}", bot_id)
            or type(preference_revision) is not int or preference_revision < 1
            or not isinstance(session_id, str) or len(session_id) > 256
            or not session_id.startswith(owner.workspace_id + ":")
            or not isinstance(session_key, str) or not 1 <= len(session_key) <= 256):
        raise PermissionError("exact owner-confirmed saved reminder handoff required")
    if followup_ref is not None and (not isinstance(followup_ref, str)
            or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", followup_ref)):
        raise PermissionError("exact owner-confirmed follow-up identity required")
    work_id = _source_work_id(owner, source_digest, followup_ref)
    binding = dict(work_id=work_id, user_id=owner.user_id, workspace_id=owner.workspace_id,
                   organization_id=owner.organization_id, session_id=session_id,
                   session_key=session_key, bot_id=bot_id, source_digest=source_digest,
                   consent_ref=consent_ref, preference_revision=preference_revision)
    if followup_ref is not None:
        binding["followup_ref"] = followup_ref
    if scheduled_arming is not None:
        from agents.scheduled_wingman_arming import read_scheduled_arming

        read_scheduled_arming(scheduled_arming, binding, scheduled_at, 1, owner, instant(utc()), due=False)
    data = dict(request_id=work_id, title=_TITLE, input={"instruction": _TITLE},
                scheduled_at=scheduled_at)
    @contextmanager
    def authorize():
        with _selected_workspace_credential(owner, history_worker=True), reminder_writer_authority(owner, binding) as selected:
            scope, home, database, (dsn, role, pair) = selected
            with VerifiedPostgreSQLSessionDB(
                dsn, scope, home=home, expected_role=role, expected_database=database,
                require_development_genesis=True, bound_user=owner.user_id,
                bound_organization=owner.organization_id, history_role_pair=pair,
            ) as writer:
                with writer._transaction() as conn:
                    _check_conversation(writer, conn, binding)
                    yield

    from agents.corework_execution import persistent_work_storage

    with persistent_work_storage(owner):
        return CoreScheduledWorkService(None)._create_once(
            owner, data, reminder=binding, scheduled_arming=scheduled_arming, authorize=authorize,
        )



@contextmanager
def reminder_effect_outbox(owner, binding):
    """Use the existing exclusive outbox when CoreWork shares Main's schema."""
    from functools import partial

    from agents import job_store
    from agents.sessiondb_dev_execution import scoped_chat_outbox_connection
    from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB
    from storage.hosted_postgres import mapped_store

    path = job_store._db_path()
    keys = ("user_id", "workspace_id", "organization_id")
    if any(binding.get(key) != getattr(owner, key) for key in keys):
        raise PermissionError("current collection reminder owner required")
    with reminder_writer_authority(owner, binding) as selected:
        scope, home, database, (dsn, role, pair) = selected
        execution_schema = mapped_store("execution", path)["schema"]
        if execution_schema != scope.schema:
            if execution_schema.startswith("hermes_"):
                raise PermissionError("collection reminder execution scope changed")
            yield AtomicEffectOutbox(path)
            return

    @contextmanager
    def revalidate():
        with reminder_writer_authority(owner, binding) as current:
            if current != selected:
                raise PermissionError("collection reminder writer changed")
            yield

    with VerifiedPostgreSQLSessionDB(
        dsn, scope, home=home, expected_role=role, expected_database=database,
        require_development_genesis=True, revalidate=revalidate, bound_user=owner.user_id,
        bound_organization=owner.organization_id, history_role_pair=pair,
    ) as writer:
        yield AtomicEffectOutbox(path, connect=partial(scoped_chat_outbox_connection, writer))


def project_collection_reminder(effect_id, *, owner=None, binding=None):
    from agents import job_store

    _require_protected_runtime()
    if not isinstance(effect_id, str) or not re.fullmatch(r"effect_[0-9a-f]{32}", effect_id):
        raise PermissionError("exact collection reminder effect required")
    if (owner is None) != (binding is None):
        raise PermissionError("current collection reminder owner required")
    if owner is not None:
        from agents.corework_execution import persistent_work_storage

        with persistent_work_storage(owner), reminder_effect_outbox(owner, binding) as box:
            return _project_collection_reminder(box, effect_id, expected_binding=binding)
    return _project_collection_reminder(AtomicEffectOutbox(job_store._db_path()), effect_id)


def _project_collection_reminder(box, effect_id, *, expected_binding=None):
    from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB
    from services.core_scheduled_work_service import CoreScheduledWorkService
    from services.core_work_service import lock

    binding = load_effect_binding(box.get(effect_id), effect_id)
    if expected_binding is not None and expected_binding != binding:
        raise PermissionError("collection reminder binding changed")
    if "consent_ref" not in binding:
        raise PermissionError("admitted collection reminder consent required")
    owner = SimpleNamespace(**{key: binding[key] for key in ("user_id", "workspace_id", "organization_id")})
    with lock(owner, binding["work_id"]):
        effect = box.get(effect_id)
        if load_effect_binding(effect, effect_id) != binding:
            raise PermissionError("collection reminder binding changed")
        service = CoreScheduledWorkService(None, clock=utc)
        _verify_due_binding(service, owner, effect, binding)
        if effect.state not in {"READY", "DISPATCHING", "EFFECT_UNKNOWN", "COMPLETED"}:
            raise PermissionError("collection reminder effect is inactive")
        with reminder_writer_authority(owner, binding) as selected:
            pass
        scope, home, database, (dsn, role, pair) = selected

        @contextmanager
        def revalidate():
            _verify_due_binding(service, owner, effect, binding)
            if box.get(effect_id) != effect:
                raise PermissionError("collection reminder effect changed")
            with reminder_writer_authority(owner, binding) as current:
                if current != selected:
                    raise PermissionError("collection reminder writer changed")
                yield

        def claim():
            nonlocal effect

            if not box.claim_dispatch(effect_id=effect_id, attempt_id=uuid4().hex):
                raise PermissionError("collection reminder dispatch changed")
            effect = box.get(effect_id)
            if load_effect_binding(effect, effect_id) != binding or effect.state != "DISPATCHING":
                raise PermissionError("collection reminder dispatch changed")

        with VerifiedPostgreSQLSessionDB(
            dsn, scope, home=home, expected_role=role, expected_database=database,
            require_development_genesis=True, revalidate=revalidate, bound_user=owner.user_id,
            bound_organization=owner.organization_id, history_role_pair=pair,
        ) as writer:
            receipt = _project_message(writer, effect, binding, claim=claim if effect.state == "READY" else None)
        if effect.state == "DISPATCHING":
            box.mark_completed(effect_id=effect_id, attempt_id=effect.dispatch_attempt_id, receipt_ref=receipt)
        elif effect.state == "EFFECT_UNKNOWN":
            box.reconcile_unknown_completed(effect_id=effect_id, receipt_ref=receipt)
        return receipt

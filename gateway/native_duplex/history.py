"""Native dialogue receipts: one authoritative SessionDB writer, no LLM admission for local turns.

A local voice turn can finish while a Hermes task owns the transcript. Store a
private, redacted receipt first, then project it exactly once at an idle owner
boundary. A crash/reconnect retains text receipts. No microphone audio is persisted.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from datetime import UTC, datetime

from agent.redact import redact_sensitive_text
from hermes_state_local_lineage import local_physical_target
from hermes_state_runtime import _canonical_chain, _epoch
from hermes_state_runtime_workers import runtime_lineage
from hermes_state_sql import statement

from .speech import trusted_text


def _sql(conn, sqlite, postgres, args=()):
    return conn.execute(statement(sqlite=sqlite, postgresql=postgres, connection=conn), args)


_PROGRESS = ("queued", "transcribing")


def _derive_title(db, conn, ref, instant):
    from hermes_state_titles import lineage_title_on_conn

    target = _canonical_chain(conn, local_physical_target(conn, ref.session_id))[-1]
    base = datetime.fromtimestamp(instant, UTC).strftime("Live · %Y-%m-%d %H:%M UTC")
    candidate = lineage_title_on_conn(conn, base)
    if db._set_session_title_in_transaction(conn, target, candidate, source="derived"):
        return candidate
    return None


class DialogueHistory:
    def __init__(self, chat):
        self.chat = chat
        identity = json.dumps([chat.ref.profile_id, chat.ref.session_id, chat.actor.subject],
                              ensure_ascii=False, separators=(",", ":"))
        scope = hashlib.sha256(identity.encode()).hexdigest() + ":"
        self.prefix = "native_voice_turn:" + scope
        self.delivery = "native_voice_delivery:" + scope
        self.latest = "native_voice_last_delivery:" + scope
        self.post_prefix = "native_voice_transcript:" + scope

    def _key(self, origin):
        return self.prefix + self.chat.epoch + ":" + str(origin)

    @staticmethod
    def _row(conn, key):
        row = _sql(conn, "SELECT value FROM state_meta WHERE key=?",
                   "SELECT value FROM state_meta WHERE key=%s", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def last_delivery(self):
        self.chat.verify()
        db = self.chat.owner.db
        key = db.get_meta(self.latest)
        if not key:
            return None
        if not key.startswith(self.delivery):
            raise PermissionError("foreign native delivery")
        return self._playback_view(json.loads(db.get_meta(key)))

    def save_transcript(self, epoch, ended_at, result, *, started_at=None, duration_ms=None,
                        preserve_existing=False, expected_status=None):
        """Separate actor-owned receipt: never a Chat admission or a history rewrite."""
        chat = self.chat
        chat.verify()
        if not isinstance(epoch, str) or not re.fullmatch(r"[0-9a-f]{32}", epoch):
            raise ValueError("invalid native transcript epoch")
        if type(ended_at) not in (int, float) or not math.isfinite(ended_at) or ended_at <= 0:
            raise ValueError("invalid native transcript time")
        if started_at is not None and (type(started_at) not in (int, float)
                                      or not math.isfinite(started_at) or not 0 < started_at <= ended_at):
            raise ValueError("invalid native transcript start")
        if duration_ms is not None and (type(duration_ms) is not int or duration_ms < 0):
            raise ValueError("invalid native transcript duration")
        if preserve_existing and (result["status"] != "cancelled" or result["segments"]):
            raise ValueError("only status-only cancellation may preserve an existing receipt")
        segments = [dict(part, text=redact_sensitive_text(part["text"])) for part in result["segments"]]
        value = dict(status=result["status"], partial=result["partial"], epoch=epoch,
                     ended_at=ended_at, segments=segments, retain_original=False)
        for name, item in (("started_at", started_at), ("duration_ms", duration_ms),
                           ("provider", result.get("provider")), ("model", result.get("model"))):
            if item is not None:
                value[name] = item
        from tui_gateway.contracts.canonical import NativeVoiceSessionRecord
        NativeVoiceSessionRecord.model_validate(value, strict=True)
        from agent.title_generator import _auto_title_enabled

        key = self.post_prefix + epoch
        db = chat.owner.db
        name_session = expected_status is None and _auto_title_enabled()

        def write(conn):
            chat.verify()
            _epoch(conn, chat.term)
            old = self._row(conn, key)
            if expected_status is not None:
                if expected_status not in _PROGRESS or old is None:
                    raise ValueError("missing native transcript job")
                if old["status"] != expected_status:
                    return False, old, None
                if (old["ended_at"] != ended_at or old.get("started_at") != started_at
                        or old.get("duration_ms") != duration_ms):
                    raise ValueError("changed native transcript timing")
            elif old is not None:
                if old != value and not preserve_existing and value["status"] != "queued":
                    raise ValueError("conflicting native transcript receipt")
                return False, old, None
            db.set_meta(key, json.dumps(value, ensure_ascii=False), cursor=conn)
            title = _derive_title(db, conn, chat.ref, started_at or ended_at) if name_session else None
            return True, value, title
        events = chat.owner.sessions[chat.ref.session_id].event_stream
        with events.lock:
            changed, stored, title = db._execute_write(write)
            if title:
                events.publish(chat.ref.session_id, {"session_id": chat.ref.session_id, "title": title},
                               event_type="session.title")
            if changed:
                handle = chat.owner._handle(chat.ref)
                events.publish(chat.ref.session_id, {
                    "session_id": chat.ref.session_id, "revision": handle.revision,
                    "execution_generation": handle.execution_generation,
                    "native_voice_records_changed": True,
                }, event_type="session.updated")
        return stored

    def _playback_view(self, value):
        # Reconnecting while Chat owns the transcript can defer projection.
        # A cursor from that prior socket is no longer a live speaker.
        if value["epoch"] != self.chat.epoch and value["state"] not in ("interrupted", "drained"):
            return dict(value, state="incomplete")
        return value

    def _stage_delivery(self, conn, origin, playback):
        # This is a device cursor for an existing answer, never a transaction
        # result or another copy of the response text.
        chat = self.chat
        request = f"duplex-{chat.epoch}-{origin}"
        row = _sql(conn,
            "SELECT admission_id FROM session_admissions WHERE target_session_id=? AND principal_id=? "
            "AND request_id=? AND owner_epoch=? AND status='terminal' AND outcome='completed'",
            "SELECT admission_id FROM session_admissions WHERE target_session_id=%s AND principal_id=%s "
            "AND request_id=%s AND owner_epoch=%s AND status='terminal' AND outcome='completed'",
            (chat.ref.session_id, chat.actor.subject, request, chat.term)).fetchone()
        if not row:
            raise PermissionError("unbound native result delivery")
        key = self.delivery + f'{chat.epoch}:{origin}:{playback["generation"]}'
        old = self._row(conn, key)
        value = dict(playback, admission=row[0])
        if old == value:
            return
        if old:
            if (old["admission"] != row[0] or old["state"] == "drained"
                    or (old["state"] == "interrupted" and playback["state"] != "interrupted")
                    or old["played_samples"] > playback["played_samples"]
                    or old["queued_samples"] > playback["queued_samples"]):
                raise ValueError("conflicting native result cursor")
        else:
            chat.owner.db.set_meta(self.latest, key, cursor=conn)
        chat.owner.db.set_meta(key, json.dumps(value), cursor=conn)

    def stage(self, origin, user=None, assistant=None, close=False, playback=None):
        chat = self.chat
        if type(origin) is not int or origin < 0 or not chat.epoch:
            raise ValueError("invalid local history origin")
        chat.verify()
        if not chat.active():
            raise PermissionError("native history lease retired")
        if user is not None:
            user = redact_sensitive_text(trusted_text(user))
        if assistant is not None:
            assistant = redact_sensitive_text(trusted_text(assistant))
        key = self._key(origin)
        def store(conn):
            _epoch(conn, chat.term)
            if playback:
                if (playback["epoch"], playback["origin"]) != (chat.epoch, origin):
                    raise PermissionError("foreign playback receipt")
                if playback["kind"] == "result":
                    return self._stage_delivery(conn, origin, playback)
            old = self._row(conn, key)
            value = old or dict(epoch=chat.epoch, origin=origin, time=time.time(), user=None,
                                assistant=None, closed=False)
            if user is not None:
                if value["user"] not in (None, user):
                    raise ValueError("conflicting local history witness")
                value["user"] = user
            if assistant is not None:
                if value["assistant"] is not None and not assistant.startswith(value["assistant"]):
                    raise ValueError("conflicting local history reply")
                value["assistant"] = assistant
            if playback:
                value["playback"] = playback
            value["closed"] = bool(value["closed"] or close)
            chat.owner.db.set_meta(key, json.dumps(value, ensure_ascii=False), cursor=conn)
        chat.owner.db._execute_write(store)

    def pending(self):
        db = self.chat.owner.db
        rows = [(key, json.loads(value)) for key, value in db.list_meta_prefix(self.prefix)]
        for _, value in rows:
            if playback := value.get("playback"):
                value["playback"] = self._playback_view(playback)
        return sorted(rows, key=lambda row: (row[1]["time"], row[1]["origin"]))

    def project(self, *, closed_only=False):
        """Use canonical message transaction only once all owner work is idle."""
        chat = self.chat
        chat.verify()
        db = chat.owner.db
        candidates = self.pending()
        if not candidates:
            return 0
        def write(conn):
            _epoch(conn, chat.term)
            identity = chat.ref.session_id
            targets = runtime_lineage(conn, identity)
            if any(_sql(conn,
                        "SELECT 1 FROM session_admissions WHERE target_session_id=? AND status IN ('queued','started','unknown')",
                        "SELECT 1 FROM session_admissions WHERE target_session_id=%s AND status IN ('queued','started','unknown')",
                        (target,)).fetchone() for target in targets):
                return 0
            target = _canonical_chain(conn, local_physical_target(conn, identity))[-1]
            count = 0
            for key, _ in candidates:
                value = self._row(conn, key)
                if value is None:
                    continue
                if not value["closed"] and (closed_only or value["epoch"] == chat.epoch):
                    continue
                # A native task's canonical admission already writes the user
                # words. Stable request identity, never text guessing/dedup.
                request = f'duplex-{value["epoch"]}-{value["origin"]}'
                admitted = _sql(conn,
                    "SELECT 1 FROM session_admissions WHERE target_session_id=? AND principal_id=? AND request_id=?",
                    "SELECT 1 FROM session_admissions WHERE target_session_id=%s AND principal_id=%s AND request_id=%s",
                    (identity, chat.actor.subject, request)).fetchone()
                messages = []
                if not admitted and value.get("user"):
                    messages.append(dict(role="user", content=value["user"], timestamp=value["time"]))
                if value.get("assistant"):
                    message = dict(role="assistant", content=value["assistant"], timestamp=value["time"])
                    if playback := value.get("playback"):
                        if playback["state"] not in ("drained", "interrupted"):
                            playback["state"] = "incomplete"
                        message["display_metadata"] = {"native_playback": playback}
                    messages.append(message)
                if messages:
                    db._append_messages_in_transaction(conn, target, messages, reject_active_turn_lease=True)
                _sql(conn, "DELETE FROM state_meta WHERE key=?", "DELETE FROM state_meta WHERE key=%s", (key,))
                count += 1
            if count:
                _sql(conn, "UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?",
                     "UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s", (identity,))
            return count
        return self._commit_projection(write)

    def _commit_projection(self, write):
        """A durable transcript commit and its scoped live notification share the owner lock."""
        from hermes_state_errors import SessionActiveWriteGuardError, SessionTurnLeaseLostError
        chat = self.chat
        events = chat.owner.sessions[chat.ref.session_id].event_stream
        try:
            with events.lock:
                chat.verify()
                count = chat.owner.db._execute_write(write)
                if count:
                    handle = chat.owner._handle(chat.ref)
                    events.publish(chat.ref.session_id, {
                        "session_id": chat.ref.session_id, "revision": handle.revision,
                        "execution_generation": handle.execution_generation, "history_changed": True,
                    }, event_type="session.updated")
                return count
        except (SessionActiveWriteGuardError, SessionTurnLeaseLostError):
            # Existing writer owns it. The receipt remains durable for retry.
            return 0


def project_owner_idle(owner, ref, actor=None):
    """Recover only previously authenticated receipts at the existing owner boundary."""
    from types import SimpleNamespace
    from gateway.config import Platform

    live = owner.sessions.get(ref.session_id)
    if (live is None or live.source is None or live.source.platform != Platform.LOCAL
            or owner.retiring or owner.retired or ref.profile_id != owner.profile_id):
        return 0
    principal = live.source.user_id
    if actor is not None:
        owner.authorize(actor, ref, "session:read")
        if actor.subject != principal:
            # Operator-specific receipts are recovered through their own native lease.
            return 0

    def verify():
        if (owner.sessions.get(ref.session_id) is not live or owner.retiring or owner.retired
                or live.source.user_id != principal):
            raise PermissionError("retired native dialogue owner")
    chat = SimpleNamespace(owner=owner, ref=ref, term=owner.epoch, epoch=None,
                           actor=SimpleNamespace(subject=principal), verify=verify)
    service = getattr(owner.runner, "_native_voice", None)
    # Do not close an unfinished receipt while any live native epoch may own it.
    return DialogueHistory(chat).project(closed_only=bool(service and service.lease is not None))

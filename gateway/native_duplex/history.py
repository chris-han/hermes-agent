"""Native dialogue receipts: one authoritative SessionDB writer, no LLM admission for local turns.

A witnessed voice turn can finish while a Hermes task owns the transcript. Store a
private, redacted receipt first, then project it exactly once at an idle owner
boundary. A crash/reconnect retains receipts. No microphone audio is persisted.
"""
from __future__ import annotations

import hashlib
import json
import time

from agent.redact import redact_sensitive_text
from hermes_state_local_lineage import local_physical_target
from hermes_state_runtime import _canonical_chain, _epoch
from hermes_state_runtime_workers import runtime_lineage
from hermes_state_sql import statement

from .speech import trusted_text


def _sql(conn, sqlite, postgres, args=()):
    return conn.execute(statement(sqlite=sqlite, postgresql=postgres, connection=conn), args)


class DialogueHistory:
    def __init__(self, chat):
        self.chat = chat
        identity = json.dumps([chat.ref.profile_id, chat.ref.session_id, chat.actor.subject],
                              ensure_ascii=False, separators=(",", ":"))
        self.prefix = "native_voice_turn:" + hashlib.sha256(identity.encode()).hexdigest() + ":"

    def _key(self, origin):
        return self.prefix + self.chat.epoch + ":" + str(origin)

    @staticmethod
    def _row(conn, key):
        row = _sql(conn, "SELECT value FROM state_meta WHERE key=?",
                   "SELECT value FROM state_meta WHERE key=%s", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def stage(self, origin, user=None, assistant=None, close=False):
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
            value["closed"] = bool(value["closed"] or close)
            chat.owner.db.set_meta(key, json.dumps(value, ensure_ascii=False), cursor=conn)
        chat.owner.db._execute_write(store)

    def pending(self):
        db = self.chat.owner.db
        rows = [(key, json.loads(value)) for key, value in db.list_meta_prefix(self.prefix)]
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
                if value is None or not value.get("user"):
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
                if not admitted:
                    messages.append(dict(role="user", content=value["user"], timestamp=value["time"]))
                if value.get("assistant"):
                    messages.append(dict(role="assistant", content=value["assistant"], timestamp=value["time"]))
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

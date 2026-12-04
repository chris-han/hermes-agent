from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from typing import Any, Mapping, Optional

from persistence import AwaitableStore, PersistenceCapabilities, ProfileScope
from persistence.authority.admissions import (
    ANY_HEAD, AdmissionRecord, AdmissionResult, ClaimedAdmission, raise_gate,
)
from persistence.authority.vocabulary import admission_fingerprint
from persistence.conversation.sessions import NewSession, SessionLineageKind, SessionRecord

from .migration import PostgreSQLScope


def _prototype_fingerprint(session_id: str, payload: Mapping[str, Any], intent: str) -> str:
    encoded = json.dumps(
        {"canonical_target": session_id, "payload": payload, "intent": intent},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _admission(row, *, claimed: bool = False):
    values = dict(row)
    cls = ClaimedAdmission if claimed else AdmissionRecord
    kwargs = dict(
        seq=values["seq"], admission_id=values["admission_id"], request_id=values["request_id"],
        principal_id=values["principal_id"], target_session_id=values["target_session_id"],
        payload=json.loads(values["payload_json"]) if isinstance(values["payload_json"], str) else values["payload_json"], intent=values["intent"], status=values["status"],
        outcome=values["outcome"], owner_epoch=values["owner_epoch"], generation=values["generation"],
    )
    if claimed:
        kwargs.update(transcript_mark=values["transcript_mark"], queued_owner_epoch=values["queued_owner_epoch"])
    return cls(**kwargs)


def _session(row) -> SessionRecord:
    values = dict(row)
    bools = {"expiry_finalized", "archived", "auto_archived", "pinned", "hidden"}
    ints = {
        "message_count", "tool_call_count", "input_tokens", "output_tokens", "cache_read_tokens",
        "cache_write_tokens", "reasoning_tokens", "api_call_count", "git_metadata_generation",
        "compression_fallback_streak", "compression_ineffective_count", "compression_overload_streak",
        "rewind_count", "runtime_revision", "runtime_generation",
    }
    mappings = {"origin", "model_config"}
    data = {}
    for field in dataclasses.fields(SessionRecord):
        name = field.name
        if name == "session_id": data[name] = values["id"]
        elif name == "source": data[name] = values["source"]
        elif name == "profile_name": data[name] = values.get("profile_name")
        elif name == "started_at": data[name] = float(values["started_at"])
        elif name == "lineage_kind": data[name] = SessionLineageKind.NONE
        elif name in bools: data[name] = False
        elif name in ints: data[name] = int(values.get(name) or 0)
        elif name in mappings: data[name] = {}
        else: data[name] = values.get(name)
    return SessionRecord(**data)


class _Sessions:
    def __init__(self, store): self.store = store

    def create(self, spec: NewSession):
        with self.store._write() as connection:
            connection.execute(
                "INSERT INTO sessions(id,source,profile_name,started_at) VALUES(%s,%s,%s,extract(epoch from now())) "
                "ON CONFLICT(id) DO NOTHING",
                (str(spec.session_id), spec.source, spec.profile_name or self.store.scope.name),
            )
        return spec.session_id

    def get(self, session_id):
        with self.store._read() as connection:
            row = connection.execute("SELECT * FROM sessions WHERE id=%s", (str(session_id),)).fetchone()
        return _session(row) if row else None

    def store_owner(self): return self.store.scope.name
    def backfill_session_owners(self, *, stamp=None): return 0


class _Runtime:
    def __init__(self, store): self.store = store

    def begin_epoch(self, *, instance_id: str) -> int:
        from persistence import AuthorityRefusal

        if not isinstance(instance_id, str) or not instance_id or len(instance_id) > 1024:
            raise AuthorityRefusal("invalid_params")
        with self.store._write() as connection:
            row = connection.execute(
                "INSERT INTO runtime_epoch(singleton,epoch,instance_id) VALUES(1,1,%s) "
                "ON CONFLICT(singleton) DO UPDATE SET epoch=runtime_epoch.epoch+1,instance_id=excluded.instance_id "
                "RETURNING epoch", (instance_id,),
            ).fetchone()
        return int(row["epoch"])

    def end_after_settlement(
        self, epoch: int, *, session_id: str, admission_id: str,
        generation: int, admission_epoch: int, reason: str,
    ) -> bool:
        """End a quiet session only while the exact settled admission still owns it."""
        with self.store._write() as connection:
            current = connection.execute(
                "SELECT epoch FROM runtime_epoch WHERE singleton=1"
            ).fetchone()
            if current is None or current["epoch"] != epoch:
                return False
            session = connection.execute(
                "SELECT ended_at,runtime_generation FROM sessions WHERE id=%s FOR UPDATE",
                (session_id,),
            ).fetchone()
            if session is None or session["ended_at"] is not None or session["runtime_generation"] != generation:
                return False
            admission = connection.execute(
                "SELECT target_session_id,status,generation,owner_epoch FROM session_admissions WHERE admission_id=%s",
                (admission_id,),
            ).fetchone()
            if (admission is None or admission["target_session_id"] != session_id
                    or admission["status"] != "terminal" or admission["generation"] != generation
                    or admission["owner_epoch"] != admission_epoch):
                return False
            pending = connection.execute(
                "SELECT 1 FROM session_admissions WHERE target_session_id=%s AND status!='terminal' LIMIT 1",
                (session_id,),
            ).fetchone()
            if pending is not None:
                return False
            connection.execute(
                "UPDATE sessions SET ended_at=extract(epoch from now()),end_reason=%s WHERE id=%s",
                (reason, session_id),
            )
            return True

    def current_epoch(self):
        with self.store._read() as connection:
            row = connection.execute("SELECT epoch FROM runtime_epoch WHERE singleton=1").fetchone()
        return int(row["epoch"]) if row else None


class _Admissions:
    def __init__(self, store): self.store = store

    @staticmethod
    def _epoch(connection, epoch):
        row = connection.execute("SELECT epoch FROM runtime_epoch WHERE singleton=1").fetchone()
        if row is None or int(row["epoch"]) != epoch:
            from persistence import FenceStale, StaleFenceKind
            raise FenceStale(StaleFenceKind.STALE_EPOCH, "runtime_epoch", "singleton")

    def admit(self, *, epoch, principal_id, session_id, request_id, payload, intent="queue", gate=None,
              replaces=None, supersedes=None, api_target=None, rewrite=None, hosted=None, fold=None):
        if any(value is not None for value in (replaces, supersedes, api_target, rewrite, hosted, fold)):
            raise NotImplementedError("typed admission extras are not in the selected core slice")
        digest = admission_fingerprint(canonical_target=session_id, payload={"input": payload, "intent": intent})
        with self.store._write() as connection:
            self._epoch(connection, epoch)
            existing = connection.execute(
                "SELECT * FROM session_admissions WHERE principal_id=%s AND target_session_id=%s AND request_id=%s",
                (principal_id, session_id, request_id),
            ).fetchone()
            if existing:
                if existing["payload_digest"] not in (digest, _prototype_fingerprint(session_id, payload, intent)):
                    from persistence import Conflict
                    raise Conflict("admission", request_id)
                return _admission(existing), False
            if connection.execute("SELECT 1 FROM sessions WHERE id=%s", (session_id,)).fetchone() is None:
                from persistence import NotFound
                raise NotFound("session", session_id)
            raise_gate(gate)
            row = connection.execute(
                "INSERT INTO session_admissions(admission_id,request_id,principal_id,target_session_id,lineage_json,payload_json,payload_digest,intent,status,owner_epoch) "
                "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,'queued',%s) RETURNING *",
                (uuid.uuid4().hex, request_id, principal_id, session_id, json.dumps([session_id]),
                 json.dumps(payload, separators=(",", ":"), ensure_ascii=False), digest, intent, epoch),
            ).fetchone()
        return _admission(row), True

    def claim(self, *, epoch, session_id, gate=None, head=ANY_HEAD):
        with self.store._write() as connection:
            self._epoch(connection, epoch)
            raise_gate(gate)
            from persistence import NotFound, UnknownExecution

            if connection.execute("SELECT 1 FROM sessions WHERE id=%s", (session_id,)).fetchone() is None:
                raise NotFound("session", session_id)
            statuses = connection.execute(
                "SELECT status FROM session_admissions WHERE target_session_id=%s "
                "AND status IN ('started','unknown') UNION ALL "
                "SELECT status FROM worker_executions WHERE session_id=%s AND status!='terminal'",
                (session_id, session_id),
            ).fetchall()
            if any(row["status"] == "unknown" for row in statuses):
                raise UnknownExecution("session", session_id)
            if statuses:
                return None
            row = connection.execute(
                "SELECT * FROM session_admissions WHERE target_session_id=%s AND status='queued' ORDER BY seq FOR UPDATE LIMIT 1",
                (session_id,),
            ).fetchone()
            if head is not ANY_HEAD and head != (None if row is None else row["admission_id"]):
                return False
            if row is None:
                return None
            generation = connection.execute(
                "UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id=%s RETURNING runtime_generation",
                (session_id,),
            ).fetchone()["runtime_generation"]
            row = connection.execute(
                "UPDATE session_admissions SET status='started',owner_epoch=%s,generation=%s,queued_owner_epoch=owner_epoch "
                "WHERE admission_id=%s RETURNING *", (epoch, generation, row["admission_id"]),
            ).fetchone()
        return _admission(row, claimed=True)

    def cancel(self, *, epoch, admission_id):
        from persistence import AuthorityRefusal, NotFound

        with self.store._write() as connection:
            self._epoch(connection, epoch)
            row = connection.execute(
                "SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",
                (admission_id,),
            ).fetchone()
            if row is None:
                raise NotFound("admission", admission_id)
            if row["status"] == "unknown":
                raise AuthorityRefusal("unknown_execution")
            if row["status"] == "started":
                raise AuthorityRefusal("stale_generation")
            if row["status"] == "queued":
                row = connection.execute(
                    "UPDATE session_admissions SET status='terminal',outcome='cancelled' "
                    "WHERE admission_id=%s RETURNING *",
                    (admission_id,),
                ).fetchone()
        return _admission(row)

    def settle(self, *, epoch, admission_id, generation, outcome, result=None, transfers=None, boundary=None):
        from persistence import AuthorityRefusal, FenceStale, NotFound, StaleFenceKind

        if outcome not in ("completed", "interrupted", "rejected", "failed"):
            raise AuthorityRefusal("invalid_params")
        if transfers or boundary:
            raise NotImplementedError("settlement transfers/boundary are not in the selected fixture")
        with self.store._write() as connection:
            self._epoch(connection, epoch)
            admission = connection.execute(
                "SELECT * FROM session_admissions WHERE admission_id=%s", (admission_id,),
            ).fetchone()
            if admission is None:
                raise NotFound("admission", admission_id)
            session_id = admission["target_session_id"]
            session = connection.execute(
                "SELECT runtime_generation FROM sessions WHERE id=%s", (session_id,),
            ).fetchone()
            if session is None:
                raise NotFound("session", session_id)
            if (admission["status"] != "started" or admission["owner_epoch"] != epoch
                    or admission["generation"] != generation or session["runtime_generation"] != generation):
                raise FenceStale(StaleFenceKind.STALE_GENERATION, "admission", admission_id)
            connection.execute(
                "UPDATE worker_executions SET status='terminal' WHERE execution_id=%s "
                "AND session_id=%s AND owner_epoch=%s AND generation=%s AND status!='terminal'",
                ("admission-worker:" + admission_id, session_id, epoch, generation),
            )
            row = connection.execute(
                "UPDATE session_admissions SET status='terminal',outcome=%s,result_json=%s::jsonb "
                "WHERE admission_id=%s RETURNING *",
                (outcome, json.dumps(result), admission_id),
            ).fetchone()
            connection.execute(
                "UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s", (row["target_session_id"],),
            )
        return _admission(row)

    def find(self, *, principal_id, session_id, request_id):
        with self.store._read() as connection:
            row = connection.execute(
                "SELECT * FROM session_admissions WHERE principal_id=%s AND target_session_id=%s AND request_id=%s",
                (principal_id, session_id, request_id),
            ).fetchone()
        return _admission(row) if row else None

    def get(self, *, admission_id):
        with self.store._read() as connection:
            row = connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s", (admission_id,)).fetchone()
        return _admission(row) if row else None

    def list(self, *, session_id, pending_only=True):
        suffix = " AND status IN ('queued','started','unknown')" if pending_only else ""
        with self.store._read() as connection:
            rows = connection.execute(
                "SELECT * FROM session_admissions WHERE target_session_id=%s" + suffix + " ORDER BY seq", (session_id,),
            ).fetchall()
        return [_admission(row) for row in rows]

    def settled_result(self, *, admission_id, epoch=None, generation=None):
        with self.store._read() as connection:
            row = connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s", (admission_id,)).fetchone()
        if row is None or row["status"] != "terminal" or row["result_json"] is None: return None
        return AdmissionResult(record=_admission(row), result=row["result_json"])

    def recover(self, *, epoch):
        with self.store._write() as connection:
            self._epoch(connection, epoch)
            rows = connection.execute(
                "UPDATE session_admissions SET status='unknown' WHERE status='started' AND owner_epoch<>%s RETURNING admission_id",
                (epoch,),
            ).fetchall()
        return len(rows)


class PostgreSQLStore:
    """One profile-bound native PostgreSQL store.

    Repository capabilities are attached as their PostgreSQL implementations land;
    missing capabilities fail visibly instead of routing to a filesystem store.
    """

    def __init__(self, *, dsn: str, scope: ProfileScope, governed_scope: PostgreSQLScope, read_only: bool,
                 read_patience_s: Optional[float], check_drift: bool, revalidate=nullcontext) -> None:
        self.dsn = dsn
        self.scope = scope
        self.read_only = read_only
        self.read_patience_s = read_patience_s
        self.check_drift = check_drift
        self._revalidate = revalidate
        self.governed_scope = governed_scope
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hermes-postgresql")
        self.capabilities = PersistenceCapabilities(
            full_text_search=False, substring_search=False, transactional_claims=False, cross_process=True,
            remote=True, reopen_durability=True, authority_fences=False, durable_admissions=False,
            receipted_writes=False, physical_admin=False, scope_pinning=False,
        )
        self.aio = AwaitableStore(self)
        self.sessions = _Sessions(self)
        self.runtime = _Runtime(self)
        self.admissions = _Admissions(self)
        from ._workers import WorkerExecutions

        self.worker_executions = WorkerExecutions(self)

    @contextmanager
    def _connection(self, *, write: bool):
        import psycopg
        from psycopg import sql
        from psycopg.rows import dict_row
        from persistence import TurnFenceSuperseded, current_turn_fence
        from persistence.core.fences import fence_holds
        from persistence.core.context import bound_store_pin
        from persistence import ScopePinRefused
        if self.scope.pin != bound_store_pin():
            raise ScopePinRefused("PostgreSQL transaction does not match the bound StorePin")
        if self.read_only and write: raise PermissionError("read-only PostgreSQL persistence store")
        fence = current_turn_fence(self.scope.store_key) if write else None
        with self._revalidate() as verify_principal, psycopg.connect(self.dsn, row_factory=dict_row) as connection:
            if not write:
                connection.execute("SET TRANSACTION READ ONLY")
            if verify_principal is not None:
                verify_principal(connection)
            connection.execute(sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(
                sql.Identifier(self.governed_scope.schema)))
            connection.execute("SET LOCAL timezone='UTC'")
            if write:
                connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
                                   (self.governed_scope.schema + "\x1fcanonical-native-writer",))
            binding = connection.execute(
                sql.SQL("SELECT tenant_id,workspace_id,source_store_id,native_schema_version FROM {}")
                .format(sql.Identifier(self.governed_scope.schema, "scope_binding"))
            ).fetchone()
            if binding is None or tuple(binding.values()) != (*self.governed_scope.identity, 1):
                raise ValueError("provisioned governed PostgreSQL scope required")
            if fence is not None:
                epoch_row = connection.execute("SELECT epoch FROM runtime_epoch WHERE singleton=1").fetchone()
                generation_row = None
                if not fence.owner_only:
                    generation_row = connection.execute(
                        "SELECT runtime_generation FROM sessions WHERE id=%s", (fence.session_id,)
                    ).fetchone()
                if not fence_holds(
                    fence,
                    None if epoch_row is None else epoch_row["epoch"],
                    None if generation_row is None else generation_row["runtime_generation"],
                ):
                    raise TurnFenceSuperseded(
                        fence.session_id,
                        f"turn {fence.turn_id!r} no longer holds its PostgreSQL write fence",
                    )
            yield connection

    def _read(self): return self._connection(write=False)
    def _write(self): return self._connection(write=True)

    def ready(self):
        with self._read():
            return True

    def serves_same_store(self, other) -> bool:
        return (
            isinstance(other, PostgreSQLStore)
            and self.dsn == other.dsn
            and self.scope == other.scope
            and self.governed_scope == other.governed_scope
        )

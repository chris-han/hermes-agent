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
from persistence.conversation.sessions import (
    NewSession, SessionLineageKind, SessionRecord, TitleSource,
    sanitize_title,
)

from .migration import PostgreSQLScope

_POLICY_PREFIX = "gateway.local_policy.v1:"
_DEFERRED_PICK_PREFIX = "gateway.deferred_pick.v1."
_VIEWER_CLOSE_PREFIX = "gateway.viewer_close.v1:"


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
        elif name == "lineage_kind": data[name] = SessionLineageKind(values.get(name) or "none")
        elif name == "title_source": data[name] = TitleSource(values[name]) if values.get(name) else None
        elif name in bools: data[name] = bool(values.get(name))
        elif name in ints: data[name] = int(values.get(name) or 0)
        elif name in mappings:
            raw = values.get(name)
            if isinstance(raw, str):
                try: raw = json.loads(raw)
                except (TypeError, ValueError): raw = None
            data[name] = dict(raw) if isinstance(raw, Mapping) else {}
        else: data[name] = values.get(name)
    return SessionRecord(**data)


def _record_retired_media(connection, references):
    for ref in references:
        key="gateway.media.retired.v1."+hashlib.sha256(ref["path"].encode()).hexdigest()
        connection.execute("INSERT INTO retired_media_candidates(kind,candidate_key,value_json) VALUES('media',%s,%s) ON CONFLICT(kind,candidate_key) DO NOTHING",(key,json.dumps(ref,separators=(",",":"),ensure_ascii=False)))


class _Sessions:
    def __init__(self, store): self.store = store

    def create(self, spec: NewSession):
        with self.store._write() as connection:
            connection.execute(
                "INSERT INTO sessions(id,source,profile_name,started_at,parent_session_id,lineage_kind) "
                "VALUES(%s,%s,%s,extract(epoch from now()),%s,%s) "
                "ON CONFLICT(id) DO NOTHING",
                (str(spec.session_id), spec.source, spec.profile_name or self.store.scope.name,
                 None if spec.parent_session_id is None else str(spec.parent_session_id), spec.lineage_kind.value),
            )
        return spec.session_id

    def get(self, session_id):
        with self.store._read() as connection:
            row = connection.execute("SELECT * FROM sessions WHERE id=%s AND NOT retired", (str(session_id),)).fetchone()
        return _session(row) if row else None

    def end(self, session_id, reason):
        with self.store._write() as connection:
            connection.execute(
                "UPDATE sessions SET ended_at=extract(epoch from now()),end_reason=%s "
                "WHERE id=%s AND ended_at IS NULL AND NOT retired",
                (reason, str(session_id)),
            )

    def set_title(self, session_id, title):
        value = sanitize_title(title)
        with self.store._write() as connection:
            row = connection.execute("SELECT title,title_source FROM sessions WHERE id=%s AND NOT retired FOR UPDATE",
                                     (str(session_id),)).fetchone()
            if row is None or (row["title"], row["title_source"]) == (value, "user" if value else None):
                return False
            connection.execute("UPDATE sessions SET title=%s,title_source=%s WHERE id=%s",
                               (value, "user" if value else None, str(session_id)))
            return True

    def set_hidden(self, session_id, hidden):
        with self.store._write() as connection:
            row = connection.execute("UPDATE sessions SET hidden=%s WHERE id=%s AND NOT retired RETURNING id",
                                     (bool(hidden), str(session_id))).fetchone()
        return row is not None

    def set_archived(self, session_id, archived):
        with self.store._write() as connection:
            row=connection.execute("UPDATE sessions SET archived=%s,auto_archived=false WHERE id=%s AND NOT retired RETURNING id",(bool(archived),str(session_id))).fetchone()
        return row is not None

    def delete(self, session_id, *, media_root=None, **kwargs):
        from session_rules.media import hosted_document_references
        with self.store._write() as connection:
            if media_root is not None:
                rows=connection.execute("SELECT request_id,payload_json FROM session_admissions WHERE target_session_id=%s",(str(session_id),)).fetchall()
                refs=[]
                for row in rows:
                    payload=json.loads(row["payload_json"]) if isinstance(row["payload_json"],str) else row["payload_json"]
                    refs.extend(hosted_document_references(row["request_id"],payload,media_root))
                _record_retired_media(connection,refs)
            result=connection.execute("UPDATE sessions SET retired=true WHERE id=%s AND NOT retired RETURNING id",(str(session_id),)).fetchone()
            if result:
                connection.execute("INSERT INTO session_retirements(session_id,expires) VALUES(%s,false) ON CONFLICT(session_id) DO NOTHING",(str(session_id),))
                connection.execute("UPDATE session_admissions SET payload_json='{}' WHERE target_session_id=%s AND status='terminal'",(str(session_id),))
        return result is not None

    def get_by_title(self, title):
        with self.store._read() as connection:
            row = connection.execute("SELECT * FROM sessions WHERE title=%s AND NOT retired ORDER BY started_at DESC LIMIT 1",
                                     (title,)).fetchone()
        return _session(row) if row else None

    def _lineage_ids(self, connection, session_id):
        rows = connection.execute("SELECT id,parent_session_id,end_reason FROM sessions WHERE NOT retired").fetchall()
        by_id = {row["id"]: row for row in rows}
        if session_id not in by_id:
            return [session_id]
        result, frontier = {session_id}, [session_id]
        while frontier:
            current = frontier.pop()
            row = by_id[current]
            parent = by_id.get(row["parent_session_id"])
            candidates = []
            if parent and parent["end_reason"] == "compression":
                candidates.append(parent["id"])
            if row["end_reason"] == "compression":
                candidates.extend(item["id"] for item in rows if item["parent_session_id"] == current)
            for candidate in candidates:
                if candidate not in result:
                    result.add(candidate)
                    frontier.append(candidate)
        return sorted(result)

    def store_owner(self): return self.store.scope.name
    def backfill_session_owners(self, *, stamp=None): return 0


class _Messages:
    def __init__(self, store): self.store=store

    def append(self, session_id, message, **kwargs):
        with self.store._write() as connection:
            row=self._append(connection,session_id,message)
        return int(row["id"])

    @staticmethod
    def _append(connection,session_id,message):
        return connection.execute("INSERT INTO messages(session_id,role,content_json,timestamp,tool_calls_json,tool_name,tool_call_id,display_kind,display_metadata_json,compressed_summary,finish_reason) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (str(session_id),message.role,json.dumps(message.content,separators=(",",":"),ensure_ascii=False),message.timestamp or __import__("time").time(),json.dumps(message.tool_calls,separators=(",",":"),ensure_ascii=False) if message.tool_calls else None,message.tool_name,message.tool_call_id,message.display_kind,json.dumps(message.display_metadata,separators=(",",":"),ensure_ascii=False) if message.display_metadata else None,message.compressed_summary,message.finish_reason)).fetchone()

    @staticmethod
    def _failed_turn(connection,session_id,notice,replace_after=None,display_metadata=None):
        from persistence.conversation.messages import NewMessage
        tail=connection.execute("SELECT * FROM messages WHERE session_id=%s AND active AND role NOT IN ('session_meta','system') ORDER BY id DESC LIMIT 1 FOR UPDATE",(str(session_id),)).fetchone()
        if notice is not None and type(replace_after) is int and tail and tail["role"]=="assistant" and tail["display_kind"]=="failed_turn" and tail["id"]>replace_after:
            connection.execute("UPDATE messages SET content_json=%s,display_metadata_json=%s WHERE id=%s",(json.dumps(notice),json.dumps(display_metadata) if display_metadata else None,tail["id"]))
            return True
        if notice is None and (tail is None or tail["role"]!="user"): return False
        _Messages._append(connection,session_id,NewMessage(role="assistant",content=notice or "The previous turn was interrupted.",display_kind="failed_turn",display_metadata=display_metadata))
        return True

    def read_transcript(self, session_id, request=None):
        from persistence.conversation.messages import TranscriptRead, TranscriptRow
        from persistence.core.conventions import RowVisibility
        request=request or TranscriptRead()
        where="session_id=%s"; params=[str(session_id)]
        if request.view.value=="active": where+=" AND active"
        with self.store._read() as connection:
            rows=connection.execute("SELECT * FROM messages WHERE "+where+" ORDER BY id",params).fetchall()
        selected=rows[request.offset:]
        if request.latest and request.limit is not None: selected=selected[-request.limit:] if request.limit>0 else []
        elif request.limit is not None: selected=selected[:request.limit]
        return tuple(TranscriptRow(id=r["id"],session_id=r["session_id"],role=r["role"],content=json.loads(r["content_json"]),timestamp=r["timestamp"],visibility=RowVisibility.ACTIVE if r["active"] else RowVisibility.REWOUND,tool_calls=json.loads(r["tool_calls_json"]) if r["tool_calls_json"] else None,tool_name=r["tool_name"],tool_call_id=r["tool_call_id"],display_kind=r["display_kind"],display_metadata=json.loads(r["display_metadata_json"]) if r["display_metadata_json"] else None,compressed_summary=r["compressed_summary"],finish_reason=r["finish_reason"]) for r in selected)

    def active_message_ids(self,session_id):
        with self.store._read() as connection: rows=connection.execute("SELECT id FROM messages WHERE session_id=%s AND active ORDER BY id",(str(session_id),)).fetchall()
        return tuple(r["id"] for r in rows)

    @staticmethod
    def _replace_active(connection,session_id,messages):
        connection.execute("UPDATE messages SET active=false WHERE session_id=%s AND active",(str(session_id),))
        from persistence.conversation.messages import NewMessage
        for spec in messages:
            _Messages._append(connection,session_id,NewMessage(**{k:v for k,v in spec.items() if k in NewMessage.__dataclass_fields__}))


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

    @staticmethod
    def _meta_json(value):
        from persistence.core.canonical import canonical_json
        return canonical_json(value)

    @staticmethod
    def _replay_pick(connection, key, digest):
        from persistence import AuthorityRefusal
        row = connection.execute("SELECT value FROM state_meta WHERE key=%s", (key,)).fetchone()
        if row is None:
            return None
        saved = json.loads(row["value"])
        if saved.get("digest") != digest:
            raise AuthorityRefusal("admission_conflict")
        return saved["result"]

    def defer_model_pick(self, epoch, *, key, digest, session_id, pick):
        from persistence import AuthorityRefusal
        from persistence.authority.runtime import parse_mutation
        parsed = parse_mutation(pick.operation, dict(pick.payload))
        pick_data = {
            "principal_id": pick.principal_id, "request_id": pick.request_id,
            "payload": dict(parsed.payload()), "application_id": "deferred-pick:" + pick.request_id,
        }
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            replay = self._replay_pick(connection, key, digest)
            if replay is not None:
                return replay
            old_receipt = connection.execute(
                "SELECT digest,result_json FROM session_mutation_receipts WHERE principal_id=%s AND session_id=%s AND request_id=%s",
                (pick.principal_id, session_id, pick.request_id),
            ).fetchone()
            if old_receipt is not None:
                if old_receipt["digest"] != digest:
                    raise AuthorityRefusal("admission_conflict")
                result = old_receipt["result_json"]
                return json.loads(result) if isinstance(result, str) else result
            session = connection.execute(
                "SELECT runtime_revision,runtime_generation FROM sessions WHERE id=%s", (session_id,),
            ).fetchone()
            if session is None:
                raise AuthorityRefusal("not_found")
            slot_key = _DEFERRED_PICK_PREFIX + session_id
            row = connection.execute("SELECT value FROM state_meta WHERE key=%s", (slot_key,)).fetchone()
            current = json.loads(row["value"]) if row else {}
            if pick.operation == "reasoning":
                current.get("payload", {}).pop("reasoning", None)
                value, picked = {**current, "reasoning": pick_data}, {"effort": parsed.payload()["effort"]}
            else:
                older = "reasoning" in current and "reasoning" not in pick_data["payload"]
                value = {**pick_data, **({"reasoning": current["reasoning"]} if older else {})}
                picked = {"model": pick.shown or pick_data["payload"]["model"]}
            result = {
                "session_id": session_id, "operation": pick.operation, "status": "deferred",
                **picked, "revision": session["runtime_revision"],
                "execution_generation": session["runtime_generation"],
            }
            connection.execute(
                "INSERT INTO state_meta(key,value) VALUES(%s,%s) ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value",
                (slot_key, self._meta_json(value)),
            )
            connection.execute(
                "INSERT INTO state_meta(key,value) VALUES(%s,%s)",
                (key, self._meta_json({"digest": digest, "result": result})),
            )
            connection.execute(
                "INSERT INTO session_mutation_receipts(principal_id,session_id,request_id,digest,result_json) "
                "VALUES(%s,%s,%s,%s,%s)",
                (pick.principal_id, session_id, pick.request_id, digest, json.dumps(result, separators=(",", ":"))),
            )
            return result

    def deferred_pick(self, session_id):
        from persistence.authority.runtime import StoredDeferredPick
        with self.store._read() as connection:
            row = connection.execute(
                "SELECT value FROM state_meta WHERE key=%s", (_DEFERRED_PICK_PREFIX + str(session_id),),
            ).fetchone()
        if row is None:
            return None
        raw = row["value"]
        return StoredDeferredPick(pick=json.loads(raw), stored=raw)

    def forget_deferred_pick(self, session_id, *, stored):
        with self.store._write() as connection:
            connection.execute(
                "DELETE FROM state_meta WHERE key=%s AND value=%s",
                (_DEFERRED_PICK_PREFIX + str(session_id), stored),
            )

    def replace_deferred_pick(self, session_id, *, stored, pick):
        from persistence import AuthorityRefusal
        if not isinstance(pick, Mapping):
            raise AuthorityRefusal("invalid_params")
        value = self._meta_json(dict(pick))
        with self.store._write() as connection:
            connection.execute(
                "UPDATE state_meta SET value=%s WHERE key=%s AND value=%s",
                (value, _DEFERRED_PICK_PREFIX + str(session_id), stored),
            )
        return value

    def mark_deferred_pick_asked(self, session_id, *, stored, confirm):
        from persistence import AuthorityRefusal
        try:
            pick = json.loads(stored)
        except (TypeError, ValueError) as exc:
            raise AuthorityRefusal("invalid_params") from exc
        if not isinstance(pick, dict):
            raise AuthorityRefusal("invalid_params")
        value = self._meta_json({**pick, "awaiting_confirm": confirm})
        with self.store._write() as connection:
            connection.execute(
                "UPDATE state_meta SET value=%s WHERE key=%s AND value=%s",
                (value, _DEFERRED_PICK_PREFIX + str(session_id), stored),
            )

    def prepare_chat_pick(self, epoch, *, key, digest, session_id, params):
        from persistence import AuthorityRefusal, FenceStale, StaleFenceKind
        from persistence.authority.runtime import SessionRuntimeState
        with self.store._read() as connection:
            self.store.admissions._epoch(connection, epoch)
            replay = self._replay_pick(connection, key, digest)
            if replay is not None:
                return replay
            row = connection.execute(
                "SELECT runtime_revision,runtime_generation FROM sessions WHERE id=%s", (session_id,),
            ).fetchone()
        if row is None:
            raise AuthorityRefusal("not_found")
        if row["runtime_revision"] != params.expected_revision:
            raise FenceStale(StaleFenceKind.REVISION_CONFLICT, "session", session_id)
        if row["runtime_generation"] != params.expected_generation:
            raise FenceStale(StaleFenceKind.STALE_GENERATION, "session", session_id)
        return SessionRuntimeState(revision=row["runtime_revision"], generation=row["runtime_generation"])

    def commit_chat_pick(self, epoch, *, key, digest, session_id, params, result):
        from persistence import AuthorityRefusal, FenceStale, StaleFenceKind
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            replay = self._replay_pick(connection, key, digest)
            if replay is not None:
                return replay
            row = connection.execute(
                "SELECT runtime_revision,runtime_generation FROM sessions WHERE id=%s FOR UPDATE", (session_id,),
            ).fetchone()
            if row is None:
                raise AuthorityRefusal("not_found")
            if row["runtime_revision"] != params.expected_revision:
                raise FenceStale(StaleFenceKind.REVISION_CONFLICT, "session", session_id)
            if row["runtime_generation"] != params.expected_generation:
                raise FenceStale(StaleFenceKind.STALE_GENERATION, "session", session_id)
            connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s", (session_id,))
            revision = row["runtime_revision"] + 1
            committed = {**dict(result), "revision": revision}
            connection.execute(
                "INSERT INTO state_meta(key,value) VALUES(%s,%s)",
                (key, self._meta_json({"digest": digest, "result": committed})),
            )
            return committed

    def store_viewer_close(self, epoch, *, session_id, record):
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            connection.execute(
                "INSERT INTO state_meta(key,value) VALUES(%s,%s) ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value",
                (_VIEWER_CLOSE_PREFIX + str(session_id), record),
            )

    def forget_viewer_close(self, epoch, *, session_id, record):
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            result = connection.execute(
                "DELETE FROM state_meta WHERE key=%s AND value=%s",
                (_VIEWER_CLOSE_PREFIX + str(session_id), record),
            )
        return result.rowcount > 0

    def forget_finished_viewer_closes(self, epoch):
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            closes = connection.execute(
                "SELECT key FROM state_meta WHERE key LIKE %s", (_VIEWER_CLOSE_PREFIX + "%",),
            ).fetchall()
            removed = 0
            for close in closes:
                sid = close["key"][len(_VIEWER_CLOSE_PREFIX):]
                saved = connection.execute(
                    "SELECT value FROM state_meta WHERE key=%s", (_POLICY_PREFIX + sid,),
                ).fetchone()
                if saved is None:
                    continue
                try:
                    receipt = json.loads(saved["value"])
                    target = receipt["entry"]["session_id"]
                except (TypeError, ValueError, KeyError):
                    continue
                session = connection.execute(
                    "SELECT ended_at,end_reason FROM sessions WHERE id=%s", (target,),
                ).fetchone()
                if session is None or session["ended_at"] is None or session["end_reason"] == "compression":
                    continue
                busy = connection.execute(
                    "SELECT 1 FROM session_admissions WHERE target_session_id=ANY(%s) AND status IN ('queued','started','unknown') "
                    "UNION ALL SELECT 1 FROM worker_executions WHERE session_id=ANY(%s) AND status IN ('registered','running','unknown') LIMIT 1",
                    ([sid, target], [sid, target]),
                ).fetchone()
                if busy:
                    continue
                removed += connection.execute(
                    "DELETE FROM state_meta WHERE key=%s", (_VIEWER_CLOSE_PREFIX + sid,),
                ).rowcount
            return removed

    def viewer_close(self, session_id):
        with self.store._read() as connection:
            row = connection.execute(
                "SELECT value FROM state_meta WHERE key=%s", (_VIEWER_CLOSE_PREFIX + str(session_id),),
            ).fetchone()
        return row["value"] if row else None

    def viewer_closes(self):
        with self.store._read() as connection:
            rows = connection.execute(
                "SELECT key,value FROM state_meta WHERE key LIKE %s ORDER BY key",
                (_VIEWER_CLOSE_PREFIX + "%",),
            ).fetchall()
        return [(row["key"][len(_VIEWER_CLOSE_PREFIX):], row["value"]) for row in rows]

    def _local_snapshot(self, connection, session_id):
        from persistence import AuthorityRefusal
        row = connection.execute(
            "SELECT value FROM state_meta WHERE key=%s", (_POLICY_PREFIX + str(session_id),),
        ).fetchone()
        if row is None:
            raise AuthorityRefusal("runtime_coordination_required")
        receipt = json.loads(row["value"])
        entry = receipt.get("entry") if isinstance(receipt, dict) else None
        target = entry.get("session_id") if isinstance(entry, dict) else None
        lineage = receipt.get("lineage") if isinstance(receipt, dict) else None
        if (receipt.get("session_id") != str(session_id) or not isinstance(target, str)
                or not isinstance(lineage, list) or str(session_id) not in lineage or target not in lineage):
            raise AuthorityRefusal("storage_unavailable")
        target_row = connection.execute(
            "SELECT runtime_revision FROM sessions WHERE id=%s AND NOT retired", (target,),
        ).fetchone()
        if target_row is None:
            raise AuthorityRefusal("storage_unavailable")
        states = connection.execute(
            "SELECT status FROM session_admissions WHERE target_session_id=ANY(%s) AND status IN ('started','unknown') "
            "UNION ALL SELECT status FROM worker_executions WHERE session_id=ANY(%s) AND status IN ('registered','running','unknown')",
            ([str(session_id), target], [str(session_id), target]),
        ).fetchall()
        if any(row["status"] == "unknown" for row in states):
            raise AuthorityRefusal("unknown_execution")
        if states:
            raise AuthorityRefusal("session_busy")
        return receipt, target, target_row["runtime_revision"]

    def prepare_mutation(self, epoch, *, principal_id, session_id, request_id, expected_revision,
                         command, expected_generation=None, live_guard=None):
        from persistence import AuthorityRefusal, FenceStale, StaleFenceKind
        from persistence.authority.runtime import LocalSnapshot, MutationOutcome, mutation_receipt_key, parse_mutation
        for value in (principal_id, session_id, request_id):
            if not isinstance(value, str) or not value or len(value) > 1024:
                raise AuthorityRefusal("invalid_params")
        if type(expected_revision) is not int or expected_revision < 0:
            raise AuthorityRefusal("invalid_params")
        operation = getattr(command, "operation", None)
        payload_fn = getattr(command, "payload", None)
        parsed = parse_mutation(operation, payload_fn() if callable(payload_fn) else None)
        if expected_generation is not None and (type(expected_generation) is not int or expected_generation < 0):
            raise AuthorityRefusal("invalid_params")
        key, digest = mutation_receipt_key(
            principal_id, session_id, request_id, operation=parsed.operation,
            payload=parsed.payload(), expected_revision=expected_revision,
            expected_generation=expected_generation,
        )
        with self.store._read() as connection:
            self.store.admissions._epoch(connection, epoch)
            receipt = connection.execute(
                "SELECT digest,result_json FROM session_mutation_receipts WHERE principal_id=%s AND session_id=%s AND request_id=%s",
                (principal_id, session_id, request_id),
            ).fetchone()
            if receipt is not None:
                if receipt["digest"] != digest:
                    raise AuthorityRefusal("admission_conflict")
                result = receipt["result_json"]
                if isinstance(result, str):
                    result = json.loads(result)
                return MutationOutcome(result=result, replayed=True, gone=None)
            row = connection.execute(
                "SELECT runtime_revision,runtime_generation FROM sessions WHERE id=%s AND NOT retired",
                (session_id,),
            ).fetchone()
            if row is None:
                raise AuthorityRefusal("not_found")
            if row["runtime_revision"] != expected_revision:
                raise FenceStale(StaleFenceKind.REVISION_CONFLICT, "session", session_id)
            if expected_generation is not None and row["runtime_generation"] != expected_generation:
                raise FenceStale(StaleFenceKind.STALE_GENERATION, "session", session_id)
            if live_guard is not None:
                raise live_guard.refusal()
            receipt_value, target, revision = self._local_snapshot(connection, session_id)
            return LocalSnapshot(receipt=receipt_value, target=target, target_revision=revision)

    def commit_refreshed_policy(self, epoch, *, session_id, old, new, generation):
        from persistence import AuthorityRefusal, FenceStale, StaleFenceKind
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            receipt, target, _ = self._local_snapshot(connection, session_id)
            self._require_idle(connection, [str(session_id), target])
            row = connection.execute(
                "SELECT runtime_generation FROM sessions WHERE id=%s FOR UPDATE", (str(session_id),),
            ).fetchone()
            if receipt.get("policy") != dict(old) or row is None:
                raise FenceStale(StaleFenceKind.REVISION_CONFLICT, "session", str(session_id))
            if type(generation) is not int or row["runtime_generation"] != generation:
                raise FenceStale(StaleFenceKind.STALE_GENERATION, "session", str(session_id))
            receipt["policy"] = dict(new)
            connection.execute(
                "UPDATE state_meta SET value=%s WHERE key=%s",
                (self._meta_json(receipt), _POLICY_PREFIX + str(session_id)),
            )
            connection.execute(
                "UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id=%s", (str(session_id),),
            )
            return generation + 1

    @staticmethod
    def _require_idle(connection, session_ids):
        from persistence import AuthorityRefusal
        states = connection.execute(
            "SELECT status FROM session_admissions WHERE target_session_id=ANY(%s) AND status IN ('queued','started','unknown') "
            "UNION ALL SELECT status FROM worker_executions WHERE session_id=ANY(%s) AND status IN ('registered','running','unknown')",
            (list(session_ids), list(session_ids)),
        ).fetchall()
        if any(row["status"] == "unknown" for row in states):
            raise AuthorityRefusal("unknown_execution")
        if states:
            raise AuthorityRefusal("session_busy")

    def policy_picks(self, session_id):
        with self.store._read() as connection:
            rows = connection.execute(
                "SELECT result_json FROM session_mutation_receipts WHERE session_id=%s", (str(session_id),),
            ).fetchall()
            policy = connection.execute(
                "SELECT value FROM state_meta WHERE key=%s", (_POLICY_PREFIX + str(session_id),),
            ).fetchone()
        result = set()
        for row in rows:
            saved = row["result_json"]
            if isinstance(saved, str):
                saved = json.loads(saved)
            if saved.get("operation") in ("model", "reasoning", "workspace") and saved.get("status") != "deferred":
                result.add(saved["operation"])
        if policy:
            saved = json.loads(policy["value"])
            result.update(saved.get("picks", ()))
        return result

    def mutate(self, epoch, *, principal_id, session_id, request_id, expected_revision,
               command, expected_generation=None, live_guard=None, history=None,
               prepared=None, media_root=None, owner=None):
        from persistence import AuthorityRefusal, FenceStale, StaleFenceKind
        from persistence.authority.runtime import (
            _GENERATION_REQUIRED, Archive, Delete, MutationOutcome, PreparedMutation, Rename,
            SessionGone, Sidebar, mutation_receipt_key, parse_mutation,
        )

        for value in (principal_id, session_id, request_id):
            if not isinstance(value, str) or not value or len(value) > 1024:
                raise AuthorityRefusal("invalid_params")
        if type(expected_revision) is not int or expected_revision < 0:
            raise AuthorityRefusal("invalid_params")
        operation = getattr(command, "operation", None)
        payload_fn = getattr(command, "payload", None)
        parsed = parse_mutation(operation, payload_fn() if callable(payload_fn) else None)
        if expected_generation is not None and (type(expected_generation) is not int or expected_generation < 0):
            raise AuthorityRefusal("invalid_params")
        if parsed.operation in _GENERATION_REQUIRED and expected_generation is None:
            raise AuthorityRefusal("invalid_params")
        if history is not None or (prepared is not None and not isinstance(prepared, PreparedMutation)) or (media_root is not None and not isinstance(command, Delete)):
            raise AuthorityRefusal("invalid_params")
        payload = parsed.payload()
        key, digest = mutation_receipt_key(
            principal_id, session_id, request_id, operation=parsed.operation,
            payload=payload, expected_revision=expected_revision,
            expected_generation=expected_generation,
        )

        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            receipt = connection.execute(
                "SELECT digest,result_json FROM session_mutation_receipts "
                "WHERE principal_id=%s AND session_id=%s AND request_id=%s",
                (principal_id, session_id, request_id),
            ).fetchone()
            if receipt is not None:
                if receipt["digest"] != digest:
                    raise AuthorityRefusal("admission_conflict")
                return MutationOutcome(result=receipt["result_json"], replayed=True, gone=None)

            session = connection.execute(
                "SELECT * FROM sessions WHERE id=%s AND NOT retired FOR UPDATE",
                (session_id,),
            ).fetchone()
            if session is None:
                raise AuthorityRefusal("not_found")
            if session["runtime_revision"] != expected_revision:
                raise FenceStale(StaleFenceKind.REVISION_CONFLICT, "session", session_id)
            if expected_generation is not None and session["runtime_generation"] != expected_generation:
                raise FenceStale(StaleFenceKind.STALE_GENERATION, "session", session_id)
            if live_guard is not None:
                raise live_guard.refusal()

            if prepared is not None:
                from persistence.authority.runtime import LocalSnapshot, ModelPick, ReasoningPick
                if not isinstance(command, (ModelPick, ReasoningPick)) or not isinstance(prepared.snapshot, LocalSnapshot):
                    raise AuthorityRefusal("invalid_params")
                receipt_value, target, target_revision = self._local_snapshot(connection, session_id)
                current_snapshot = {"receipt": receipt_value, "target": target, "target_revision": target_revision}
                supplied_snapshot = {
                    "receipt": dict(prepared.snapshot.receipt), "target": prepared.snapshot.target,
                    "target_revision": prepared.snapshot.target_revision,
                }
                if current_snapshot != supplied_snapshot:
                    raise FenceStale(StaleFenceKind.REVISION_CONFLICT, "session", session_id)
                policy = prepared.values.get("policy")
                if not isinstance(policy, Mapping):
                    raise AuthorityRefusal("invalid_params")
                receipt_value["policy"] = dict(policy)
                connection.execute(
                    "UPDATE state_meta SET value=%s WHERE key=%s",
                    (self._meta_json(receipt_value), _POLICY_PREFIX + session_id),
                )
                connection.execute(
                    "UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id=%s", (session_id,),
                )
                projection = ({"model": payload["model"]} if parsed.operation == "model"
                              else {"effort": payload["effort"]})
                updated_generation = session["runtime_generation"] + 1
                result = {
                    "session_id": session_id, "revision": session["runtime_revision"],
                    "execution_generation": updated_generation, "operation": parsed.operation, **projection,
                }
                connection.execute(
                    "INSERT INTO session_mutation_receipts(principal_id,session_id,request_id,digest,result_json) "
                    "VALUES(%s,%s,%s,%s,%s)",
                    (principal_id, session_id, request_id, digest, json.dumps(result, separators=(",", ":"))),
                )
                return MutationOutcome(result=result, replayed=False, gone=None)

            affected = set()
            projection = {}
            gone = None
            if parsed.operation in ("rename", "archive", "sidebar"):
                lineage = self.store.sessions._lineage_ids(connection, session_id)
                archived_before = bool(session["archived"])
                if "title" in payload:
                    title = sanitize_title(payload["title"])
                    tip = session_id
                    connection.execute("UPDATE sessions SET title=%s,title_source=%s WHERE id=%s",
                                       (title, "user" if title else None, tip))
                    affected.update(lineage)
                    projection["title"] = title
                for field in ("archived", "hidden", "pinned", "unread", "project_membership"):
                    if field not in payload:
                        continue
                    value = payload[field]
                    if field == "unread":
                        connection.execute("UPDATE sessions SET last_read_at=%s WHERE id=ANY(%s)",
                                           (0.0 if value else __import__("time").time(), lineage))
                    elif field == "project_membership":
                        project_id = value.get("project_id") if value.get("state") == "assigned" else ("" if value.get("state") == "detached" else None)
                        connection.execute("UPDATE sessions SET project_id=%s WHERE id=ANY(%s)", (project_id, lineage))
                        projection["project_membership"] = value
                        projection["project_id"] = project_id
                    elif field == "archived":
                        connection.execute("UPDATE sessions SET archived=%s,auto_archived=false WHERE id=ANY(%s)",
                                           (value, lineage))
                        projection[field] = value
                    else:
                        connection.execute(f"UPDATE sessions SET {field}=%s WHERE id=ANY(%s)", (value, lineage))
                        projection[field] = value
                    affected.update(lineage)
                if payload.get("archived") is True and not archived_before:
                    gone = SessionGone(tuple(lineage), "archive")
                if payload.get("archived") is True:
                    bot_rows = connection.execute(
                        "SELECT id FROM sessions WHERE id=ANY(%s) AND title='Bot Chat' AND NOT retired",
                        (lineage,),
                    ).fetchall()
                    if bot_rows:
                        connection.execute(
                            "UPDATE sessions SET title=NULL,title_source=NULL WHERE id=ANY(%s) AND title='Bot Chat'",
                            (lineage,),
                        )
                        connection.execute(
                            "UPDATE sessions SET hidden=false,end_reason=CASE WHEN end_reason IN "
                            "('ws_orphan_reap','idle_timeout','session_reset') THEN NULL ELSE end_reason END "
                            "WHERE id=ANY(%s)", (lineage,),
                        )
                if parsed.operation == "rename" and "title" not in projection:
                    projection["title"] = sanitize_title(payload["title"])
            elif isinstance(parsed, Delete):
                busy = connection.execute(
                    "SELECT 1 FROM session_admissions WHERE target_session_id=%s AND status!='terminal' "
                    "UNION ALL SELECT 1 FROM worker_executions WHERE session_id=%s AND status!='terminal' LIMIT 1",
                    (session_id, session_id),
                ).fetchone()
                if busy is not None:
                    raise AuthorityRefusal("session_busy")
                if media_root is not None:
                    from session_rules.media import hosted_document_references
                    rows=connection.execute("SELECT request_id,payload_json FROM session_admissions WHERE target_session_id=%s",(session_id,)).fetchall()
                    refs=[]
                    for row in rows:
                        saved=json.loads(row["payload_json"]) if isinstance(row["payload_json"],str) else row["payload_json"]
                        refs.extend(hosted_document_references(row["request_id"],saved,media_root))
                    _record_retired_media(connection,refs)
                connection.execute("UPDATE sessions SET retired=true WHERE id=%s", (session_id,))
                connection.execute("INSERT INTO session_retirements(session_id,expires) VALUES(%s,false) ON CONFLICT(session_id) DO NOTHING",(session_id,))
                connection.execute("UPDATE session_admissions SET payload_json='{}' WHERE target_session_id=%s AND status='terminal'",(session_id,))
                projection["deleted_ids"] = [session_id]
                gone = SessionGone((session_id,), "delete")
            else:
                from persistence import CapabilityUnsupported
                raise CapabilityUnsupported(f"runtime.mutate.{parsed.operation}")

            if affected and not isinstance(parsed, Delete):
                connection.execute(
                    "UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=ANY(%s)",
                    (sorted(affected),),
                )
            updated = connection.execute(
                "SELECT runtime_revision,runtime_generation,retired FROM sessions WHERE id=%s",
                (session_id,),
            ).fetchone()
            result = {
                "session_id": session_id,
                "revision": expected_revision + 1 if updated is None or updated["retired"] else updated["runtime_revision"],
                "execution_generation": expected_generation if expected_generation is not None else session["runtime_generation"],
                "operation": parsed.operation,
                **projection,
            }
            connection.execute(
                "INSERT INTO session_mutation_receipts(principal_id,session_id,request_id,digest,result_json) "
                "VALUES(%s,%s,%s,%s,%s)",
                (principal_id, session_id, request_id, digest, json.dumps(result, separators=(",", ":"))),
            )
            return MutationOutcome(result=result, replayed=False, gone=gone)

    def has_mutation_receipt(self, principal_id, session_id, request_id):
        from persistence import AuthorityRefusal
        from persistence.authority.runtime import mutation_receipt_key

        if any(not isinstance(v, str) or not v or len(v) > 1024 for v in (principal_id, session_id, request_id)):
            raise AuthorityRefusal("invalid_params")
        key, _ = mutation_receipt_key(principal_id, session_id, request_id,
                                      operation="", payload={}, expected_revision=0)
        # The key is a digest of the identity, not the operation payload.
        with self.store._read() as connection:
            row = connection.execute(
                "SELECT 1 FROM session_mutation_receipts WHERE principal_id=%s AND session_id=%s AND request_id=%s",
                (principal_id, session_id, request_id),
            ).fetchone()
        return row is not None

    def retired_session(self, session_id):
        with self.store._read() as connection:
            row = connection.execute("SELECT 1 FROM sessions WHERE id=%s AND retired UNION ALL SELECT 1 FROM session_retirements WHERE session_id=%s LIMIT 1", (str(session_id),str(session_id))).fetchone()
        return row is not None

    def seed_retirement(self, session_id, *, expires=False):
        with self.store._write() as connection:
            connection.execute("INSERT INTO session_retirements(session_id,expires) VALUES(%s,%s) ON CONFLICT(session_id) DO UPDATE SET expires=excluded.expires",(session_id,bool(expires)))

    def expiring_retirements(self, session_ids):
        if not session_ids:return set()
        with self.store._read() as connection:
            rows=connection.execute("SELECT session_id FROM session_retirements WHERE session_id=ANY(%s) AND expires",(list(session_ids),)).fetchall()
        return {r["session_id"] for r in rows}

    def first_generation(self, chain, *, pinned=None, start=0):
        from persistence.authority.bindings import api_generation_id, room_session_id, local_session_id, generation_request_id
        if type(start) is not int or start<0: raise ValueError("start must be nonnegative")
        def derive(g):
            if hasattr(chain,"session_id"): return str(api_generation_id(chain.session_id,g))
            if hasattr(chain,"identity"): return str(room_session_id(chain.identity,g))
            return str(local_session_id(chain.profile_id,chain.principal_id,generation_request_id(chain.base_request_id,g)))
        with self.store._read() as connection:
            generation=start
            while True:
                sid=derive(generation)
                retired=connection.execute("SELECT 1 FROM sessions WHERE id=%s AND retired UNION ALL SELECT 1 FROM session_retirements WHERE session_id=%s LIMIT 1",(sid,sid)).fetchone()
                if retired is None:
                    row=connection.execute("SELECT title,source,archived FROM sessions WHERE id=%s",(sid,)).fetchone()
                    from persistence.authority.runtime import GenerationPick,GenerationRow
                    return GenerationPick(generation,sid,None if row is None else GenerationRow(row["title"],row["source"],bool(row["archived"])))
                if pinned and connection.execute("SELECT 1 FROM session_admissions WHERE principal_id=%s AND target_session_id=%s AND request_id=%s",(pinned.principal_id,sid,pinned.request_id)).fetchone():
                    from persistence.authority.runtime import GenerationPick
                    return GenerationPick(generation,sid,None)
                generation+=1

    def end_unless_ledger_busy(self, session_id, *, session_key, end_reason):
        with self.store._write() as connection:
            row = connection.execute("SELECT ended_at FROM sessions WHERE id=%s AND NOT retired FOR UPDATE",
                                     (str(session_id),)).fetchone()
            if row is None or row["ended_at"] is not None:
                return True
            keys = sorted({str(session_id), str(session_key)} if session_key else {str(session_id)})
            busy = connection.execute(
                "SELECT 1 FROM session_admissions WHERE target_session_id=ANY(%s) AND status!='terminal' "
                "UNION ALL SELECT 1 FROM worker_executions WHERE session_id=ANY(%s) AND status!='terminal' LIMIT 1",
                (keys, keys),
            ).fetchone()
            if busy is not None:
                return False
            connection.execute(
                "UPDATE sessions SET ended_at=extract(epoch from now()),end_reason=%s WHERE id=%s AND ended_at IS NULL",
                (end_reason, str(session_id)),
            )
            return True


class _Admissions:
    def __init__(self, store): self.store = store

    @staticmethod
    def _epoch(connection, epoch):
        row = connection.execute("SELECT epoch FROM runtime_epoch WHERE singleton=1").fetchone()
        if type(epoch) is not int or row is None or int(row["epoch"]) != epoch:
            from persistence import FenceStale, StaleFenceKind
            raise FenceStale(StaleFenceKind.STALE_EPOCH, "runtime_epoch", "singleton")

    def admit(self, *, epoch, principal_id, session_id, request_id, payload, intent="queue", gate=None,
              replaces=None, supersedes=None, api_target=None, rewrite=None, hosted=None, fold=None):
        from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
        from persistence.authority.vocabulary import ADMITTED_REQUEST_CONFLICT
        from persistence import AuthorityRefusal
        for value in (principal_id,session_id,request_id):
            if not isinstance(value,str) or not value or len(value)>1024: raise AuthorityRefusal("invalid_params")
        if intent not in ("queue","steer","redirect"): raise AuthorityRefusal("invalid_params")
        try: json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
        except (TypeError,ValueError,UnicodeError) as exc: raise AuthorityRefusal("invalid_params") from exc
        replay=self.retired_replay(epoch=epoch,principal_id=principal_id,session_id=session_id,request_id=request_id,payload=payload,intent=intent)
        if replay is not None:return replay,False
        from persistence.authority.vocabulary import retry_input
        digest = admission_fingerprint(canonical_target=session_id, payload={"input": retry_input(payload), "intent": intent})
        with self.store._write() as connection:
            self._epoch(connection, epoch)
            existing = connection.execute(
                "SELECT * FROM session_admissions WHERE principal_id=%s AND target_session_id=%s AND request_id=%s",
                (principal_id, session_id, request_id),
            ).fetchone()
            if existing:
                if existing["payload_digest"] not in (digest, _prototype_fingerprint(session_id, payload, intent)):
                    raise AuthorityRefusal("admission_conflict",**ADMITTED_REQUEST_CONFLICT)
                if replaces is not None and existing.get("replaces_admission_id") != replaces.admission_id:
                    raise AuthorityRefusal("admission_conflict")
                return _admission(existing), False
            if connection.execute("SELECT 1 FROM sessions WHERE id=%s AND NOT retired", (session_id,)).fetchone() is None:
                raise AuthorityRefusal("not_found")
            queued=connection.execute("SELECT count(*) AS n FROM session_admissions WHERE target_session_id=%s AND status='queued'",(session_id,)).fetchone()["n"]
            if queued>=ADMISSION_QUEUE_MAX: raise AuthorityRefusal("queue_full")
            raise_gate(gate)
            if replaces is not None:
                old=connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",(replaces.admission_id,)).fetchone()
                if old is None or old["status"]!="queued": raise AuthorityRefusal("admission_started")
                connection.execute("UPDATE session_admissions SET status='terminal',outcome='cancelled' WHERE admission_id=%s",(old["admission_id"],))
            if supersedes is not None:
                old=connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",(supersedes,)).fetchone()
                if old is None or old["target_session_id"]!=session_id or old["status"]!="queued":
                    from persistence import FenceStale,StaleFenceKind
                    raise FenceStale(StaleFenceKind.STALE_GENERATION,"admission",supersedes)
                connection.execute("UPDATE session_admissions SET status='terminal',outcome='cancelled' WHERE admission_id=%s",(supersedes,))
            if api_target is not None:
                if principal_id=="api" and connection.execute("SELECT 1 FROM session_admissions WHERE principal_id='api' AND request_id=%s AND target_session_id<>%s UNION ALL SELECT 1 FROM session_admissions WHERE principal_id='api' AND request_id=%s AND target_session_id<>%s LIMIT 1",(request_id,session_id,request_id,session_id)).fetchone():
                    raise AuthorityRefusal("admission_conflict")
            if fold is not None:
                folded=connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",(fold.admission_id,)).fetchone()
                later=connection.execute("SELECT admission_id FROM session_admissions WHERE target_session_id=%s AND status='queued' AND seq>%s",(session_id,folded["seq"] if folded else 0)).fetchall()
                if folded is None or folded["target_session_id"]!=session_id or folded["status"]!="queued" or any(r["admission_id"] not in fold.skip_ids for r in later):
                    from persistence import FenceStale,StaleFenceKind
                    raise FenceStale(StaleFenceKind.STALE_GENERATION,"admission",fold.admission_id)
                from session_rules.automation import folded_payload
                old_payload=json.loads(folded["payload_json"])
                connection.execute("UPDATE session_admissions SET status='terminal',outcome='cancelled',payload_json=%s WHERE admission_id=%s",(json.dumps(folded_payload(old_payload),separators=(",",":"),ensure_ascii=False),fold.admission_id))
            if rewrite is not None:
                from persistence.authority.admissions import ActiveReplace,CarrierRewind,RetryRewriteRefused
                ids=tuple(r["id"] for r in connection.execute("SELECT id FROM messages WHERE session_id=%s AND active ORDER BY id",(rewrite.session_id,)).fetchall())
                if isinstance(rewrite,ActiveReplace):
                    if tuple(ids)!=tuple(rewrite.expected_active_ids): raise RetryRewriteRefused(rewrite.session_id,"active transcript changed")
                    self.store.messages._replace_active(connection,rewrite.session_id,rewrite.messages)
                elif isinstance(rewrite,CarrierRewind):
                    if tuple(ids)!=tuple(rewrite.expected_active_ids): raise RetryRewriteRefused(rewrite.session_id,"active transcript changed")
                    row=connection.execute("SELECT content_json FROM messages WHERE id=%s AND session_id=%s AND active",(rewrite.target_row_id,rewrite.session_id)).fetchone()
                    if row is None or json.loads(row["content_json"])!=rewrite.expected_target_content: raise RetryRewriteRefused(rewrite.session_id,"target content changed")
                    connection.execute("UPDATE messages SET active=false WHERE session_id=%s AND id>%s AND active",(rewrite.session_id,rewrite.target_row_id))
            if hosted is not None: raise AuthorityRefusal("permission_denied")
            row = connection.execute(
                "INSERT INTO session_admissions(admission_id,request_id,principal_id,target_session_id,lineage_json,payload_json,payload_digest,intent,status,owner_epoch,replaces_admission_id) "
                "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,'queued',%s,%s) RETURNING *",
                (uuid.uuid4().hex, request_id, principal_id, session_id, json.dumps([session_id]),
                 json.dumps(payload, separators=(",", ":"), ensure_ascii=False), digest, intent, epoch, None if replaces is None else replaces.admission_id),
            ).fetchone()
        return _admission(row), True

    def retired_replay(self, *, epoch, principal_id, session_id, request_id, payload, intent="queue"):
        from persistence import AuthorityRefusal
        if any(not isinstance(v,str) or not v or len(v)>1024 for v in (principal_id,session_id,request_id)):
            raise AuthorityRefusal("invalid_params")
        with self.store._write() as connection:
            self._epoch(connection,epoch)
            session=connection.execute("SELECT retired FROM sessions WHERE id=%s",(session_id,)).fetchone()
            if session is None or not session["retired"]: return None
            row=connection.execute("SELECT * FROM session_admissions WHERE principal_id=%s AND target_session_id=%s AND request_id=%s",(principal_id,session_id,request_id)).fetchone()
            if row is None: raise AuthorityRefusal("not_found")
            from persistence.authority.vocabulary import retry_input,ADMITTED_REQUEST_CONFLICT
            expected=admission_fingerprint(canonical_target=session_id,payload={"input":retry_input(payload),"intent":intent})
            if row["payload_digest"] not in (expected,_prototype_fingerprint(session_id,payload,intent)):
                raise AuthorityRefusal("admission_conflict",**ADMITTED_REQUEST_CONFLICT)
            return _admission(row)

    def mark_unknown(self, *, epoch, admission_id, generation, transfers=None):
        from persistence import FenceStale, StaleFenceKind
        with self.store._write() as connection:
            self._epoch(connection,epoch)
            row=connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",(admission_id,)).fetchone()
            if row is None: raise KeyError(admission_id)
            if row["owner_epoch"]!=epoch or row["generation"]!=generation:
                raise FenceStale(StaleFenceKind.STALE_GENERATION,"admission",admission_id)
            if row["status"] in ("terminal","unknown"): return row["status"]
            if row["status"]!="started": raise FenceStale(StaleFenceKind.STALE_GENERATION,"admission",admission_id)
            connection.execute("UPDATE session_admissions SET status='unknown' WHERE admission_id=%s",(admission_id,))
            for transfer_id, delivered in (transfers or {}).items():
                if delivered:
                    connection.execute("UPDATE session_admissions SET outcome='interrupted' WHERE admission_id=%s AND status='terminal' AND outcome='steering' AND owner_epoch=%s AND generation=%s",(transfer_id,epoch,generation))
                else:
                    connection.execute("UPDATE session_admissions SET status='queued',outcome=NULL,generation=NULL,owner_epoch=queued_owner_epoch WHERE admission_id=%s AND status='terminal' AND outcome='steering' AND owner_epoch=%s AND generation=%s",(transfer_id,epoch,generation))
            connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s",(row["target_session_id"],))
            return "unknown"

    def rehome_queued(self, *, epoch, old_session_id, new_session_id, principal_prefix):
        from persistence import AuthorityRefusal
        with self.store._write() as connection:
            self._epoch(connection,epoch)
            if connection.execute("SELECT 1 FROM sessions WHERE id=%s AND NOT retired",(new_session_id,)).fetchone() is None: raise AuthorityRefusal("not_found")
            rows=connection.execute("SELECT * FROM session_admissions WHERE target_session_id=%s ORDER BY seq FOR UPDATE",(old_session_id,)).fetchall()
            if any(r["status"]=="unknown" for r in rows): return []
            moved=[r for r in rows if r["status"]=="queued" and r["principal_id"].startswith(principal_prefix)]
            for row in moved:
                payload=json.loads(row["payload_json"]) if isinstance(row["payload_json"],str) else row["payload_json"]
                digest=admission_fingerprint(canonical_target=new_session_id,payload={"input":payload,"intent":row["intent"]})
                connection.execute("UPDATE session_admissions SET target_session_id=%s,lineage_json=%s,payload_digest=%s WHERE admission_id=%s",(new_session_id,json.dumps([new_session_id]),digest,row["admission_id"]))
            if moved: connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=ANY(%s)",([old_session_id,new_session_id],))
            return [r["admission_id"] for r in moved]

    def retarget_local_automation(self, *, epoch, session_id, principal_id, old_targets, new_target):
        from persistence import AuthorityRefusal
        old_targets=set(old_targets)
        if any(not isinstance(v,str) or not v for v in (session_id,principal_id,new_target,*old_targets)): raise AuthorityRefusal("invalid_params")
        with self.store._write() as connection:
            self._epoch(connection,epoch)
            if connection.execute("SELECT 1 FROM sessions WHERE id=%s AND NOT retired",(new_target,)).fetchone() is None: raise AuthorityRefusal("not_found")
            rows=connection.execute("SELECT * FROM session_admissions WHERE target_session_id=%s AND principal_id=%s ORDER BY seq FOR UPDATE",(session_id,principal_id)).fetchall()
            if any(r["status"]=="unknown" for r in rows): return []
            moved=[]
            for r in rows:
                if r["status"]!="queued": continue
                payload=json.loads(r["payload_json"]) if isinstance(r["payload_json"],str) else r["payload_json"]
                descriptor=payload.get("local_automation_v1") if isinstance(payload,dict) else None
                if not isinstance(descriptor,dict) or descriptor.get("target") not in old_targets: continue
                descriptor["target"]=new_target
                digest=admission_fingerprint(canonical_target=session_id,payload={"input":payload,"intent":r["intent"]})
                connection.execute("UPDATE session_admissions SET payload_json=%s,payload_digest=%s WHERE admission_id=%s",(json.dumps(payload,separators=(",",":"),ensure_ascii=False),digest,r["admission_id"]))
                moved.append(r["admission_id"])
            if moved: connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s",(session_id,))
            return moved

    def resolve_unknown(self, *, epoch, admission_id, generation, notice=None, captured=None):
        from persistence import FenceStale, StaleFenceKind, AuthorityRefusal
        with self.store._write() as connection:
            self._epoch(connection,epoch)
            row=connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",(admission_id,)).fetchone()
            if row is None: raise KeyError(admission_id)
            if row["status"]=="terminal" and row["generation"]==generation and (row["outcome"]=="interrupted" or row["result_json"] is not None): return _admission(row)
            if type(generation) is not int or row["status"]!="unknown" or row["generation"]!=generation:
                raise FenceStale(StaleFenceKind.STALE_GENERATION,"admission",admission_id)
            outcome="interrupted"
            result=None
            if captured is not None and row["owner_epoch"]==epoch:
                outcome=captured.outcome
                if outcome not in ("completed","interrupted","failed"): raise AuthorityRefusal("invalid_params")
                result=dict(captured.result)
            updated=connection.execute("UPDATE session_admissions SET status='terminal',outcome=%s,result_json=%s::jsonb WHERE admission_id=%s RETURNING *",(outcome,None if result is None else json.dumps(result),admission_id)).fetchone()
            self.store.messages._failed_turn(connection,row["target_session_id"],None if result is not None else notice)
            connection.execute("UPDATE worker_executions SET status='terminal' WHERE session_id=%s AND generation=%s AND owner_epoch=%s AND status!='terminal'",(row["target_session_id"],generation,row["owner_epoch"]))
            connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s",(row["target_session_id"],))
            return _admission(updated)

    def claim(self, *, epoch, session_id, gate=None, head=ANY_HEAD):
        with self.store._write() as connection:
            self._epoch(connection, epoch)
            raise_gate(gate)
            from persistence import AuthorityRefusal, UnknownExecution

            if connection.execute("SELECT 1 FROM sessions WHERE id=%s", (session_id,)).fetchone() is None:
                raise AuthorityRefusal("not_found")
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
            has_messages=connection.execute("SELECT to_regclass('messages') IS NOT NULL AS present").fetchone()["present"]
            mark=connection.execute("SELECT COALESCE(MAX(id),0) AS mark FROM messages").fetchone()["mark"] if has_messages else 0
            generation = connection.execute(
                "UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id=%s RETURNING runtime_generation",
                (session_id,),
            ).fetchone()["runtime_generation"]
            row = connection.execute(
                "UPDATE session_admissions SET status='started',owner_epoch=%s,generation=%s,queued_owner_epoch=owner_epoch,transcript_mark=%s "
                "WHERE admission_id=%s RETURNING *", (epoch, generation, mark, row["admission_id"]),
            ).fetchone()
        return _admission(row, claimed=True)

    def return_claim(self, *, epoch, admission_id, generation, queued_owner_epoch):
        from persistence import FenceStale, StaleFenceKind, AuthorityRefusal
        with self.store._write() as connection:
            self._epoch(connection,epoch)
            row=connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",(admission_id,)).fetchone()
            if row is None: raise AuthorityRefusal("not_found")
            if row["status"]=="queued" and row["generation"] is None:return _admission(row)
            busy=connection.execute("SELECT 1 FROM worker_executions WHERE session_id=%s AND owner_epoch=%s AND generation=%s AND status!='terminal' UNION ALL SELECT 1 FROM session_admissions WHERE target_session_id=%s AND owner_epoch=%s AND generation=%s AND outcome='steering' LIMIT 1",(row["target_session_id"],epoch,generation,row["target_session_id"],epoch,generation)).fetchone()
            session=connection.execute("SELECT runtime_generation FROM sessions WHERE id=%s FOR UPDATE",(row["target_session_id"],)).fetchone()
            if row["status"]!="started" or row["owner_epoch"]!=epoch or row["generation"]!=generation or session["runtime_generation"]!=generation or busy:
                raise FenceStale(StaleFenceKind.STALE_GENERATION,"admission",admission_id)
            updated=connection.execute("UPDATE session_admissions SET status='queued',owner_epoch=%s,generation=NULL WHERE admission_id=%s RETURNING *",(queued_owner_epoch,admission_id)).fetchone()
            connection.execute("UPDATE sessions SET runtime_generation=runtime_generation-1 WHERE id=%s",(row["target_session_id"],))
            return _admission(updated)

    def steer(self, *, epoch, admission_id, generation):
        from persistence import AuthorityRefusal
        with self.store._write() as connection:
            self._epoch(connection,epoch)
            row=connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",(admission_id,)).fetchone()
            if row is None: raise KeyError(admission_id)
            if row["status"]=="terminal" and row["outcome"]=="steering": return _admission(row),False
            if row["status"]!="queued": raise AuthorityRefusal("admission_started")
            active=connection.execute("SELECT 1 FROM session_admissions WHERE target_session_id=%s AND status='started' AND owner_epoch=%s AND generation=%s",(row["target_session_id"],epoch,generation)).fetchone()
            if not active: raise AuthorityRefusal("session_idle")
            updated=connection.execute("UPDATE session_admissions SET status='terminal',outcome='steering',owner_epoch=%s,generation=%s WHERE admission_id=%s RETURNING *",(epoch,generation,admission_id)).fetchone()
            return _admission(updated),True

    def revert_steer(self, *, epoch, admission_id, generation):
        with self.store._write() as connection:
            self._epoch(connection,epoch)
            cur=connection.execute("UPDATE session_admissions SET status='queued',outcome=NULL,generation=NULL,owner_epoch=queued_owner_epoch WHERE admission_id=%s AND status='terminal' AND outcome='steering' AND owner_epoch=%s AND generation=%s",(admission_id,epoch,generation))
            return cur.rowcount>0

    def cancel(self, *, epoch, admission_id):
        from persistence import AuthorityRefusal, FenceStale, StaleFenceKind, UnknownExecution

        with self.store._write() as connection:
            self._epoch(connection, epoch)
            row = connection.execute(
                "SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",
                (admission_id,),
            ).fetchone()
            if row is None:
                raise AuthorityRefusal("not_found")
            if row["status"] == "unknown":
                raise UnknownExecution("admission",admission_id)
            if row["status"] == "started":
                raise FenceStale(StaleFenceKind.STALE_GENERATION,"admission",admission_id)
            if row["outcome"] == "steering":
                raise FenceStale(StaleFenceKind.STALE_GENERATION,"admission",admission_id)
            if row["status"] == "queued":
                row = connection.execute(
                    "UPDATE session_admissions SET status='terminal',outcome='cancelled' "
                    "WHERE admission_id=%s RETURNING *",
                    (admission_id,),
                ).fetchone()
        return _admission(row)

    def settle(self, *, epoch, admission_id, generation, outcome, result=None, transfers=None, boundary=None):
        from persistence import AuthorityRefusal, FenceStale, StaleFenceKind

        if outcome not in ("completed", "interrupted", "rejected", "failed"):
            raise AuthorityRefusal("invalid_params")
        with self.store._write() as connection:
            self._epoch(connection, epoch)
            admission = connection.execute(
                "SELECT * FROM session_admissions WHERE admission_id=%s", (admission_id,),
            ).fetchone()
            if admission is None:
                raise AuthorityRefusal("not_found")
            session_id = admission["target_session_id"]
            session = connection.execute(
                "SELECT runtime_generation FROM sessions WHERE id=%s", (session_id,),
            ).fetchone()
            if session is None:
                raise AuthorityRefusal("not_found")
            if type(generation) is not int or (admission["status"] != "started" or admission["owner_epoch"] != epoch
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
                (outcome, None if result is None else json.dumps(result), admission_id),
            ).fetchone()
            if boundary is not None:
                self.store.messages._failed_turn(connection,session_id,boundary.notice,boundary.replace_after,boundary.display_metadata)
            connection.execute(
                "UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s", (row["target_session_id"],),
            )
            for transfer_id, delivered in (transfers or {}).items():
                transfer=connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",(transfer_id,)).fetchone()
                if transfer is None or transfer["status"]!="terminal" or transfer["outcome"]!="steering" or transfer["owner_epoch"]!=epoch or transfer["generation"]!=generation: continue
                if delivered:
                    connection.execute("UPDATE session_admissions SET outcome=%s WHERE admission_id=%s",("steered" if outcome=="completed" else "interrupted",transfer_id))
                else:
                    connection.execute("UPDATE session_admissions SET status='queued',outcome=NULL,generation=NULL,owner_epoch=queued_owner_epoch WHERE admission_id=%s",(transfer_id,))
        return _admission(row)

    def find(self, *, principal_id, session_id, request_id):
        with self.store._read() as connection:
            row = connection.execute(
                "SELECT a.* FROM session_admissions a JOIN sessions s ON s.id=a.target_session_id WHERE a.principal_id=%s AND a.target_session_id=%s AND a.request_id=%s AND NOT s.retired",
                (principal_id, session_id, request_id),
            ).fetchone()
        return _admission(row) if row else None

    def match(self, *, request_id=None, admission_id=None, principal_id=None, session_id=None, include_retired=False):
        where=[]; params=[]
        if not include_retired: where.append("NOT s.retired")
        for col,value in (("request_id",request_id),("admission_id",admission_id),("principal_id",principal_id),("target_session_id",session_id)):
            if value is not None: where.append("a."+col+"=%s");params.append(value)
        query="SELECT a.* FROM session_admissions a JOIN sessions s ON s.id=a.target_session_id"+(" WHERE "+" AND ".join(where) if where else "")+" ORDER BY a.seq"
        with self.store._read() as connection: rows=connection.execute(query,params).fetchall()
        return [_admission(r) for r in rows]

    def get(self, *, admission_id):
        with self.store._read() as connection:
            row = connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s", (admission_id,)).fetchone()
        return _admission(row) if row else None

    def list(self, *, session_id, pending_only=True):
        suffix = " AND a.status IN ('queued','started','unknown')" if pending_only else ""
        with self.store._read() as connection:
            rows = connection.execute(
                "SELECT a.* FROM session_admissions a JOIN sessions s ON s.id=a.target_session_id WHERE a.target_session_id=%s AND NOT s.retired" + suffix + " ORDER BY a.seq", (session_id,),
            ).fetchall()
        return [_admission(row) for row in rows]

    def list_unknown(self):
        with self.store._read() as connection: rows=connection.execute("SELECT * FROM session_admissions WHERE status='unknown' ORDER BY seq").fetchall()
        return [_admission(r) for r in rows]

    def settled_result(self, *, admission_id, epoch=None, generation=None):
        from persistence import AuthorityRefusal, FenceStale, StaleFenceKind
        if (epoch is None)!=(generation is None): raise ValueError("settled_result takes epoch and generation together or not at all")
        if epoch is not None:
            with self.store._read() as connection:self._epoch(connection,epoch)
        with self.store._read() as connection:
            row = connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s", (admission_id,)).fetchone()
        if row is None: raise AuthorityRefusal("not_found")
        if epoch is not None and (type(generation) is not int or row["owner_epoch"]!=epoch or row["generation"]!=generation): raise FenceStale(StaleFenceKind.STALE_GENERATION,"admission",admission_id)
        if row["status"]!="terminal": return AdmissionResult(record=_admission(row),result=None) if epoch is not None else None
        if row["result_json"] is None:
            if epoch is not None: raise AuthorityRefusal("storage_unavailable")
            return None
        return AdmissionResult(record=_admission(row), result=row["result_json"])

    def latest_admission(self, *, session_id, payload_marker):
        with self.store._read() as connection:
            rows = connection.execute("SELECT * FROM session_admissions WHERE target_session_id=%s ORDER BY seq DESC", (session_id,)).fetchall()
        for row in rows:
            payload = json.loads(row["payload_json"]) if isinstance(row["payload_json"], str) else row["payload_json"]
            if isinstance(payload, dict) and payload_marker in payload:
                return _admission(row)
        return None

    def pending_targets(self, *, statuses, principal_id=None):
        params = [list(statuses)]
        where = "status=ANY(%s)"
        if principal_id is not None:
            where += " AND principal_id=%s"; params.append(principal_id)
        with self.store._read() as connection:
            rows = connection.execute("SELECT DISTINCT target_session_id FROM session_admissions WHERE " + where, params).fetchall()
        return frozenset(r["target_session_id"] for r in rows)

    def has_pending(self, *, session_ids=(), statuses=None):
        where, params = [], []
        if session_ids: where.append("target_session_id=ANY(%s)"); params.append(list(session_ids))
        if statuses is not None: where.append("status=ANY(%s)"); params.append(list(statuses))
        with self.store._read() as connection:
            return connection.execute("SELECT 1 FROM session_admissions WHERE " + (" AND ".join(where) if where else "TRUE") + " LIMIT 1", params).fetchone() is not None

    def ledger_busy(self, session_id, target):
        with self.store._read() as connection:
            return connection.execute(
                "SELECT 1 FROM session_admissions WHERE target_session_id=%s AND status IN ('queued','started','unknown') "
                "UNION ALL SELECT 1 FROM worker_executions WHERE session_id=ANY(%s) AND status IN ('registered','running','unknown') LIMIT 1",
                (session_id, [session_id, target]),
            ).fetchone() is not None

    def terminal_ids(self, admission_ids):
        if not admission_ids: return frozenset()
        with self.store._read() as connection:
            rows = connection.execute("SELECT admission_id FROM session_admissions WHERE admission_id=ANY(%s) AND status='terminal'", (list(admission_ids),)).fetchall()
        return frozenset(r["admission_id"] for r in rows)

    def webhook_ingress_payloads(self, *, chat_id):
        with self.store._read() as connection:
            rows = connection.execute("SELECT payload_json FROM session_admissions ORDER BY seq").fetchall()
        result = []
        for row in rows:
            p = json.loads(row["payload_json"]) if isinstance(row["payload_json"], str) else row["payload_json"]
            native = p.get("native_text_v1") if isinstance(p, dict) else None
            source = native.get("source") if isinstance(native, dict) else None
            if isinstance(source, dict) and source.get("platform") == "webhook" and native.get("automation") is None and source.get("chat_id") == chat_id: result.append(p)
        return result

    def unfinalized_webhook_admissions(self):
        with self.store._read() as connection:
            rows = connection.execute("SELECT a.admission_id,a.payload_json FROM session_admissions a JOIN sessions s ON s.id=a.target_session_id WHERE s.source='webhook' AND s.ended_at IS NULL AND a.status='terminal' AND a.generation IS NOT NULL ORDER BY a.seq").fetchall()
        result=[]
        for r in rows:
            p=json.loads(r["payload_json"]) if isinstance(r["payload_json"],str) else r["payload_json"]
            n=p.get("native_text_v1") if isinstance(p,dict) else None; source=n.get("source") if isinstance(n,dict) else None
            if isinstance(source,dict) and source.get("platform")=="webhook" and n.get("automation") is None: result.append(r["admission_id"])
        return result

    def api_compaction_candidates(self):
        from persistence.core.canonical import canonical_json
        with self.store._read() as connection: rows=connection.execute("SELECT * FROM session_admissions ORDER BY seq").fetchall()
        out=[]
        for r in rows:
            p=json.loads(r["payload_json"]) if isinstance(r["payload_json"],str) else r["payload_json"]; d=p.get("api_turn_v1") if isinstance(p,dict) else None
            if r["status"]=="terminal" and r["principal_id"]=="api" and isinstance(d,dict) and (("media" in d and "data:image/" in canonical_json(p).lower()) or (isinstance(d.get("history"),list) and not r["request_id"].lower().startswith("responses:"))): out.append(r["admission_id"])
        return out

    @staticmethod
    def _media(payload,holder):
        value=payload.get(holder) if isinstance(payload,dict) else None
        media=value.get("media") if isinstance(value,dict) else None
        return list(media) if isinstance(media,list) else []

    def history_mentions(self,references):
        import json as _json
        from pathlib import Path
        needles={}
        for ref in references:
            raw=ref["path"]
            for sep in ("/","\\"):
                tail=ref["sha256"]+sep+Path(raw).name
                needles[tail]=raw;needles[_json.dumps(tail,ensure_ascii=False)[1:-1]]=raw
        with self.store._read() as connection: rows=connection.execute("SELECT id,content_json FROM messages ORDER BY id").fetchall()
        watermark=0;mentioned=set()
        for row in rows:
            watermark=max(watermark,row["id"])
            content=_json.loads(row["content_json"])
            text=content if isinstance(content,str) else _json.dumps(content,ensure_ascii=False)
            mentioned.update(raw for needle,raw in needles.items() if needle in text)
        return watermark,frozenset(mentioned)

    def unheld_media(self,references,*,after_id,retain_history,media_root):
        from pathlib import Path
        from session_rules.media import hosted_document_references
        from persistence import PermanentStoreError
        import json as _json
        needles={}
        for ref in references:
            raw=ref["path"]
            for sep in ("/","\\"):
                tail=ref["sha256"]+sep+Path(raw).name
                needles[tail]=raw;needles[_json.dumps(tail,ensure_ascii=False)[1:-1]]=raw
        held=set()
        with self.store._read() as connection:
            rows=connection.execute("SELECT request_id,payload_json,status FROM session_admissions ORDER BY seq").fetchall()
            for row in rows:
                payload=json.loads(row["payload_json"]) if isinstance(row["payload_json"],str) else row["payload_json"]
                refs=self._media(payload,"api_turn_v1")
                if row["status"]!="terminal":
                    refs+=self._media(payload,"attachments_v1")+self._media(payload,"native_text_v1")
                    refs+=hosted_document_references(row["request_id"],payload,media_root)
                for ref in refs:
                    if not isinstance(ref,dict) or "path" not in ref: raise PermanentStoreError("admission media reference is corrupt")
                    held.add(ref["path"])
            if retain_history and needles:
                for message in connection.execute("SELECT id,content_json FROM messages ORDER BY id").fetchall():
                    if message["id"]<=after_id:continue
                    content=_json.loads(message["content_json"])
                    text=content if isinstance(content,str) else _json.dumps(content,ensure_ascii=False)
                    held.update(raw for needle,raw in needles.items() if needle in text)
        from persistence.authority.admissions import UnheldMedia
        return UnheldMedia(candidates=tuple(dict(r) for r in references if r["path"] not in held),held=frozenset(held))

    def record_retired_media(self,references):
        with self.store._write() as connection:
            _record_retired_media(connection,references)

    def drop_retired_candidates(self,keys):
        if not keys:return
        with self.store._write() as connection:connection.execute("DELETE FROM retired_media_candidates WHERE candidate_key=ANY(%s)",(list(keys),))

    def settled_media(self):
        with self.store._read() as connection:rows=connection.execute("SELECT payload_json FROM session_admissions WHERE status='terminal' ORDER BY seq").fetchall()
        result=[]
        for row in rows:
            p=json.loads(row["payload_json"]) if isinstance(row["payload_json"],str) else row["payload_json"]
            if any(isinstance(p.get(holder),dict) and "media" in p[holder] for holder in ("attachments_v1","native_text_v1")):
                result.append(self._media(p,"attachments_v1")+self._media(p,"native_text_v1"))
        return result

    def retired_candidates(self,kind):
        if kind not in ("media","spillover"):raise ValueError("unsupported retired candidate kind")
        with self.store._read() as connection:rows=connection.execute("SELECT candidate_key,value_json FROM retired_media_candidates WHERE kind=%s ORDER BY candidate_key",(kind,)).fetchall()
        return [(r["candidate_key"],json.loads(r["value_json"])) for r in rows]

    def compact_api_payloads(self, *, admission_ids):
        from persistence.core.canonical import canonical_json
        from session_rules.api_payloads import compacted_api_payload
        changed=0
        with self.store._write() as connection:
            for aid in admission_ids:
                r=connection.execute("SELECT * FROM session_admissions WHERE admission_id=%s FOR UPDATE",(aid,)).fetchone()
                if not r or r["status"]!="terminal" or r["principal_id"]!="api": continue
                p=json.loads(r["payload_json"]) if isinstance(r["payload_json"],str) else r["payload_json"]; d=p.get("api_turn_v1") if isinstance(p,dict) else None
                if not isinstance(d,dict) or not (("media" in d and "data:image/" in canonical_json(p).lower()) or (isinstance(d.get("history"),list) and not r["request_id"].lower().startswith("responses:"))): continue
                compacted=compacted_api_payload(p,r["request_id"])
                if compacted is not None:
                    connection.execute("UPDATE session_admissions SET payload_json=%s WHERE admission_id=%s",(json.dumps(compacted,separators=(",",":"),ensure_ascii=False),aid)); changed+=1
        return changed

    def recover(self, *, epoch):
        with self.store._write() as connection:
            self._epoch(connection, epoch)
            steers=connection.execute("UPDATE session_admissions SET outcome='interrupted' WHERE status='terminal' AND outcome='steering' AND owner_epoch<>%s",(epoch,))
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
            remote=True, reopen_durability=True, authority_fences=True, durable_admissions=True,
            receipted_writes=False, physical_admin=False, scope_pinning=False,
        )
        self.aio = AwaitableStore(self)
        self.sessions = _Sessions(self)
        self.messages = _Messages(self)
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
            if binding is None or tuple(binding.values()) != (*self.governed_scope.identity, 2):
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

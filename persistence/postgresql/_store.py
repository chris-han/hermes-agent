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
    NewSession, SessionLineageKind, SessionRecord, SessionListEntry, SessionOrder, SessionQuery, SessionWindow, TitleSource,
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
        elif name == "tool_pin":
            raw=values.get("tool_names")
            if isinstance(raw,str):
                try: raw=json.loads(raw)
                except (TypeError,ValueError): raw=None
            data[name]=raw
        elif name == "profile_name": data[name] = values.get("profile_name")
        elif name == "started_at": data[name] = float(values["started_at"])
        elif name == "lineage_kind": data[name] = SessionLineageKind(values.get(name) or "none")
        elif name == "lineage_origin_id":
            raw=values.get("model_config") or {}; raw=json.loads(raw) if isinstance(raw,str) else raw
            data[name]=next((raw.get(key) for key in ("_branched_from","_delegate_from","_reset_from") if isinstance(raw,dict) and raw.get(key)),None)
        elif name in {"reset_from","branched_from"}:
            raw=values.get("model_config") or {}; raw=json.loads(raw) if isinstance(raw,str) else raw
            marker="_reset_from" if name=="reset_from" else "_branched_from"
            value=raw.get(marker) if isinstance(raw,dict) else None
            data[name]=__import__("persistence.core.identity",fromlist=["SessionId"]).SessionId(value) if value else None
        elif name == "title_source": data[name] = TitleSource(values[name]) if values.get(name) else None
        elif name in bools: data[name] = bool(values.get(name))
        elif name in ints: data[name] = int(values.get(name) or 0)
        elif name in mappings:
            raw = values.get("origin_json") if name == "origin" else values.get(name)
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
            config=dict(spec.model_config or {})
            if spec.lineage_kind.value == "delegate" and spec.parent_session_id is not None:
                config.setdefault("_delegate_from",str(spec.parent_session_id))
            connection.execute(
                "INSERT INTO sessions(id,source,user_id,profile_name,started_at,parent_session_id,lineage_kind,model_config,session_key,chat_id,chat_type,origin_json,thread_id,git_repo_root,display_name,cwd,model,system_prompt) "
                "VALUES(%s,%s,%s,%s,extract(epoch from now()),%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(id) DO NOTHING",
                (str(spec.session_id), spec.source, spec.user_id, spec.profile_name or self.store.scope.name,
                 None if spec.parent_session_id is None else str(spec.parent_session_id), spec.lineage_kind.value,
                 json.dumps(config, separators=(",", ":")), spec.session_key, spec.chat_id, spec.chat_type,
                 json.dumps(spec.origin) if spec.origin is not None else None, spec.thread_id, spec.git_repo_root, spec.display_name,
                 spec.cwd, spec.model, spec.system_prompt),
            )
        return spec.session_id

    def update_tool_pin(self, session_id, pin):
        with self.store._write() as connection:
            connection.execute("UPDATE sessions SET tool_names=%s::jsonb WHERE id=%s AND NOT retired",
                               (json.dumps(pin,separators=(",",":"),ensure_ascii=False),str(session_id)))

    def update_system_prompt(self, session_id, value):
        with self.store._write() as connection:
            connection.execute("UPDATE sessions SET system_prompt=%s WHERE id=%s",(value,str(session_id)))

    def patch_model_config(self, session_id, patch):
        with self.store._write() as connection:
            row=connection.execute("SELECT model_config FROM sessions WHERE id=%s FOR UPDATE",(str(session_id),)).fetchone()
            if row is None: return
            config=row["model_config"] or {}; config=json.loads(config) if isinstance(config,str) else dict(config)
            config.update(patch)
            connection.execute("UPDATE sessions SET model_config=%s::jsonb WHERE id=%s",(json.dumps(config,separators=(",",":"),ensure_ascii=False),str(session_id)))

    def get_model_config_value(self, session_id, key):
        with self.store._read() as connection:
            row=connection.execute("SELECT model_config->%s AS value FROM sessions WHERE id=%s",(key,str(session_id))).fetchone()
        if row is None or row["value"] is None: return None
        return row["value"]

    def update_cwd(self, session_id, cwd, git_branch=None, git_repo_root=None, *, replace_git_meta=False):
        with self.store._write() as connection:
            updated = connection.execute(
                "UPDATE sessions SET cwd=%s WHERE id=%s RETURNING runtime_revision",
                (cwd, str(session_id)),
            ).fetchone()
            if updated is not None:
                connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s", (str(session_id),))
                return updated["runtime_revision"] + 1
        return None

    def distinct_session_cwds(self, *, include_archived=False):
        with self.store._read() as connection:
            rows = connection.execute(
                "SELECT cwd,COUNT(*) AS sessions,MAX(COALESCE(ended_at,started_at,0)) AS last_active "
                "FROM sessions WHERE cwd IS NOT NULL AND btrim(cwd)<>'' "
                + ("" if include_archived else "AND NOT archived ")
                + "GROUP BY cwd ORDER BY cwd",
            ).fetchall()
        from persistence.conversation.sessions import SessionCwdUsage
        return tuple(SessionCwdUsage(cwd=row["cwd"], sessions=row["sessions"], last_active=float(row["last_active"] or 0)) for row in rows)

    def get(self, session_id):
        with self.store._read() as connection:
            row = connection.execute("SELECT * FROM sessions WHERE id=%s AND NOT retired", (str(session_id),)).fetchone()
        return _session(row) if row else None

    def list_sessions(self, query: SessionQuery, window: SessionWindow = SessionWindow(limit=20), *, compact_rows=False):
        """Read session listing rows for provider contracts and administrative callers."""
        clauses = ["NOT s.retired"]
        params = []
        if query.sources:
            clauses.append("s.source = ANY(%s)"); params.append(list(query.sources))
        if query.exclude_sources:
            clauses.append("NOT (s.source = ANY(%s))"); params.append(list(query.exclude_sources))
        if not query.include_archived and not query.archived_only:
            clauses.append("NOT s.archived")
        if query.archived_only:
            clauses.append("s.archived")
        if not query.include_hidden and not query.archived_only:
            clauses.append("NOT s.hidden")
        if not query.include_children:
            clauses.append("(s.parent_session_id IS NULL OR s.lineage_kind IN ('branch','reset'))")
        if not query.include_subagents:
            clauses.append("COALESCE(s.lineage_kind,'none') <> 'delegate'")
        if query.min_message_count:
            clauses.append("s.message_count >= %s"); params.append(query.min_message_count)
        if query.cwd_prefix:
            clauses.append("s.cwd LIKE %s"); params.append(query.cwd_prefix.rstrip("%") + "%")
        if query.session_key:
            clauses.append("s.session_key = %s"); params.append(query.session_key)
        if query.id_query:
            clauses.append("s.id ILIKE %s"); params.append("%" + query.id_query + "%")
        order = "GREATEST(COALESCE(s.last_activity_at,0),COALESCE(s.ended_at,0),s.started_at) DESC, s.started_at DESC, s.id DESC" if query.order is SessionOrder.LAST_ACTIVE else "s.started_at DESC, s.id DESC"
        limit_sql = "ALL" if window.limit is None else "%s"
        if window.limit is not None: params.append(window.limit)
        params.append(window.offset)
        sql = f"""SELECT s.*, (SELECT m.content_json FROM messages m WHERE m.session_id=s.id AND m.role='user' ORDER BY m.id LIMIT 1) AS _preview,
                   GREATEST(COALESCE(s.last_activity_at,0),COALESCE(s.ended_at,0),s.started_at) AS _last_active
                   FROM sessions s WHERE {' AND '.join(clauses)} ORDER BY {order} LIMIT {limit_sql} OFFSET %s"""
        with self.store._read() as connection:
            rows = connection.execute(sql, params).fetchall()
        return tuple(SessionListEntry(session=_session(row), preview=(row.get("_preview") or ""), unread=False,
                    last_active=float(row["_last_active"]) if row["_last_active"] is not None else None)
                     for row in rows)

    def descendants(self, session_id):
        from persistence import SessionId
        with self.store._read() as connection:
            rows=connection.execute("WITH RECURSIVE d(id) AS (SELECT id FROM sessions WHERE id=%s UNION ALL SELECT s.id FROM sessions s JOIN d ON s.parent_session_id=d.id JOIN sessions p ON p.id=d.id WHERE p.end_reason IS DISTINCT FROM 'compression') SELECT id FROM d",(str(session_id),)).fetchall()
        return tuple(type("Descendant",(),{"session_id":SessionId(row["id"])})() for row in rows)

    def end(self, session_id, reason):
        with self.store._write() as connection:
            row=connection.execute(
                "UPDATE sessions SET ended_at=extract(epoch from now()),end_reason=%s "
                "WHERE id=%s AND ended_at IS NULL AND NOT retired RETURNING source,session_key",
                (reason, str(session_id)),
            ).fetchone()
            if row and reason in ("session_reset","session_switch","idle","daily","suspended","resume_pending_expired") and row["session_key"]:
                connection.execute("INSERT INTO conversation_generations(source,session_key,generation) VALUES(%s,%s,1) "
                    "ON CONFLICT(source,session_key) DO UPDATE SET generation=conversation_generations.generation+1",
                    (row["source"],row["session_key"]))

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

    def count_all(self):
        with self.store._read() as connection:
            row = connection.execute("SELECT COUNT(*) AS n FROM messages").fetchone()
        return int(row["n"])

    def append(self, session_id, message, *, turn_lease_holder=None, turn_lease_ttl_seconds=300.0,
               reject_active_turn_lease=False, **kwargs):
        from persistence import TurnLeaseLost
        with self.store._write() as connection:
            if turn_lease_holder or reject_active_turn_lease:
                key = self.store.coordination._turn_key(connection, session_id)
                lease = connection.execute(
                    "SELECT holder,expires_at FROM session_turn_leases WHERE session_id=%s FOR UPDATE", (key,),
                ).fetchone()
                import time
                now = time.time()
                if turn_lease_holder:
                    if lease is None or lease["holder"] != turn_lease_holder:
                        raise TurnLeaseLost(f"Session turn lease lost; refusing transcript write for {session_id!r}")
                    if float(lease["expires_at"]) <= now:
                        connection.execute(
                            "UPDATE session_turn_leases SET expires_at=%s WHERE session_id=%s AND holder=%s",
                            (now + max(0.1, float(turn_lease_ttl_seconds)), key, turn_lease_holder),
                        )
                elif lease is not None and float(lease["expires_at"]) >= now:
                    raise TurnLeaseLost(f"Session has an active turn lease; refusing transcript mutation for {session_id!r}")
            row=self._append(connection,session_id,message)
        return int(row["id"])

    def append_batch(self, session_id, messages):
        with self.store._write() as connection:
            rows=tuple(self._append(connection,session_id,message) for message in messages)
        return tuple(int(row["id"]) for row in rows)

    def replace_transcript(self, session_id, messages, mode, *, reject_active_turn_lease=False):
        from persistence.conversation.messages import ReplaceMode, ReplaceResult, RowStamp
        stamps = []
        with self.store._write() as connection:
            if mode is ReplaceMode.DESTRUCTIVE:
                connection.execute("DELETE FROM messages WHERE session_id=%s", (str(session_id),))
            elif mode is ReplaceMode.PRESERVE_EXISTING_ARCHIVE:
                connection.execute("DELETE FROM messages WHERE session_id=%s AND active", (str(session_id),))
            elif mode is ReplaceMode.ARCHIVE_DROPPED:
                connection.execute("UPDATE messages SET active=false,compacted=false WHERE session_id=%s AND active", (str(session_id),))
            else:
                raise ValueError(f"unsupported transcript replacement mode: {mode!r}")
            for message in messages:
                row = self._append(connection, session_id, message)
                stamps.append(RowStamp(id=row["id"], timestamp=float(message.timestamp or 0),
                    db_row_snapshot=None, message_uid=row["message_uid"]))
            connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s", (str(session_id),))
        return ReplaceResult(rows=tuple(stamps))

    def rewrite_pruned_rows(self, session_id, changes, *, model_config_patch=None, turn_lease_holder=None,
                            turn_lease_ttl_seconds=300.0):
        from persistence.conversation.messages import PruneRewriteResult
        rewritten = 0
        with self.store._write() as connection:
            for change in changes:
                original, replacement = change.original, change.replacement
                if original.row_id is None:
                    continue
                result = connection.execute(
                    "UPDATE messages SET content_json=%s,tool_name=%s,tool_call_id=%s,tool_calls_json=%s,"
                    "display_metadata_json=%s,api_content=%s WHERE session_id=%s AND id=%s AND role=%s "
                    "AND content_json=%s AND tool_call_id IS NOT DISTINCT FROM %s RETURNING id",
                    (json.dumps(replacement.content, separators=(",",":"), ensure_ascii=False), replacement.tool_name,
                     replacement.tool_call_id, json.dumps(replacement.tool_calls, separators=(",",":"), ensure_ascii=False) if replacement.tool_calls else None,
                     json.dumps(replacement.display_metadata, separators=(",",":"), ensure_ascii=False) if replacement.display_metadata else None,
                     replacement.api_content, str(session_id), int(original.row_id), original.role,
                     json.dumps(original.content, separators=(",",":"), ensure_ascii=False), original.tool_call_id)).fetchone()
                rewritten += int(result is not None)
            if model_config_patch is not None:
                row = connection.execute("SELECT model_config FROM sessions WHERE id=%s FOR UPDATE", (str(session_id),)).fetchone()
                if row is not None:
                    config=row["model_config"] or {}; config=json.loads(config) if isinstance(config,str) else dict(config)
                    config.update(model_config_patch)
                    connection.execute("UPDATE sessions SET model_config=%s::jsonb,runtime_revision=runtime_revision+1 WHERE id=%s",
                        (json.dumps(config,separators=(",",":"),ensure_ascii=False),str(session_id)))
        return PruneRewriteResult(rewritten=rewritten, snapshots=tuple(None for _ in changes))

    def latest_conversation_boundary(self, peer):
        with self.store._read() as connection:
            row=connection.execute("SELECT generation FROM conversation_generations WHERE source=%s AND session_key=%s",
                                   (peer.source,peer.session_key)).fetchone()
        return int(row["generation"]) if row and row["generation"] else None

    def read_compression_cooldown_snapshot(self, session_id):
        from persistence.conversation.messages import CooldownSnapshot
        with self.store._read() as connection:
            row=connection.execute("SELECT compression_failure_cooldown_until,compression_failure_error FROM sessions WHERE id=%s AND NOT retired",(str(session_id),)).fetchone()
        return CooldownSnapshot(present=False) if row is None else CooldownSnapshot(present=True,until=row["compression_failure_cooldown_until"],error=row["compression_failure_error"])

    def record_compression_cooldown(self,session_id,until,error):
        with self.store._write() as connection:
            connection.execute("UPDATE sessions SET compression_failure_cooldown_until=GREATEST(COALESCE(compression_failure_cooldown_until,%s),%s),compression_failure_error=%s WHERE id=%s",(until,until,error,str(session_id)))

    def clear_compression_cooldown(self,session_id):
        with self.store._write() as connection:
            connection.execute("UPDATE sessions SET compression_failure_cooldown_until=NULL,compression_failure_error=NULL WHERE id=%s",(str(session_id),))

    def active_watermark(self, session_id):
        from persistence.conversation.messages import Watermark
        with self.store._read() as connection:
            row=connection.execute("SELECT MAX(id) AS last FROM messages WHERE session_id=%s AND active",(str(session_id),)).fetchone()
        return Watermark(row["last"] if row and row["last"] is not None else None)

    def compact(self, session_id, replacement, *, watermark=None, carried_tail_count=0, lock_holder=None,
                model_config_patch=None, carried=(), coverage=None, held_for_cas=None, _connection=None):
        """Archive one transcript snapshot and install its replacement rows atomically.

        This provider slice supports the base compaction transaction and a numeric append watermark;
        held-row coverage and lock-qualified compaction are refused until their native PostgreSQL
        repository paths are present.
        """
        from persistence import AuthorityRefusal
        from persistence.conversation.messages import CompactionResult, RowStamp, Watermark
        from persistence.core.errors import CompressionInProgress
        if carried or coverage is not None or held_for_cas:
            raise CompressionInProgress(str(session_id))
        mark=getattr(watermark,"last_active",watermark)
        if mark is not None and (type(mark) is not int or mark<0): raise AuthorityRefusal("invalid_params")
        if type(carried_tail_count) is not int or carried_tail_count<0: raise AuthorityRefusal("invalid_params")
        stamps=[]
        from contextlib import nullcontext
        with (self.store._write() if _connection is None else nullcontext(_connection)) as connection:
            session=connection.execute("SELECT id,model_config FROM sessions WHERE id=%s AND NOT retired FOR UPDATE",(str(session_id),)).fetchone()
            if session is None: raise AuthorityRefusal("not_found")
            if lock_holder is not None:
                lock=connection.execute("SELECT holder,expires_at FROM compression_locks WHERE session_id=%s FOR UPDATE",(str(session_id),)).fetchone()
                import time
                if lock is None or lock["holder"]!=lock_holder or lock["expires_at"]<=time.time(): raise CompressionInProgress(str(session_id))
            tail=[] if mark is None else connection.execute("SELECT * FROM messages WHERE session_id=%s AND active AND id>%s ORDER BY id",(str(session_id),mark)).fetchall()
            if mark is None:
                connection.execute("UPDATE messages SET active=false,compacted=(id NOT IN (SELECT id FROM messages WHERE session_id=%s AND active ORDER BY id DESC LIMIT %s)) WHERE session_id=%s AND active",(str(session_id),carried_tail_count,str(session_id)))
            else:
                connection.execute("UPDATE messages SET active=false,compacted=(id<=%s AND id NOT IN (SELECT id FROM messages WHERE session_id=%s AND active AND id<=%s ORDER BY id DESC LIMIT %s)) WHERE session_id=%s AND active",(mark,str(session_id),mark,carried_tail_count,str(session_id)))
            for message in replacement:
                from persistence.conversation.messages import NewMessage
                if isinstance(message,dict):
                    fields={k:v for k,v in message.items() if k in NewMessage.__dataclass_fields__}
                    message=NewMessage(**fields)
                row=self._append(connection,str(session_id),message)
                stored=connection.execute("SELECT id,timestamp,message_uid,db_row_snapshot FROM messages WHERE id=%s",(row["id"],)).fetchone()
                snapshot=hashlib.blake2b((message.role+"\0"+json.dumps(message.content,separators=(",",":"),ensure_ascii=False)).encode("utf-8",errors="surrogatepass"),digest_size=16).hexdigest()
                connection.execute("UPDATE messages SET db_row_snapshot=%s WHERE id=%s",(snapshot,stored["id"]))
                stamps.append(RowStamp(id=stored["id"],timestamp=stored["timestamp"],db_row_snapshot=snapshot,message_uid=stored["message_uid"]))
            for old in tail:
                connection.execute("INSERT INTO messages(session_id,role,content_json,timestamp,tool_calls_json,tool_name,tool_call_id,display_kind,display_metadata_json,api_content,message_uid,absorbed_message_uids,db_row_snapshot,compressed_summary,active,compacted,finish_reason) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,true,false,%s)",tuple(old[key] for key in ("session_id","role","content_json","timestamp","tool_calls_json","tool_name","tool_call_id","display_kind","display_metadata_json","api_content","message_uid","absorbed_message_uids","db_row_snapshot","compressed_summary","finish_reason")))
            if model_config_patch is not None:
                config=session["model_config"] or {}; config=json.loads(config) if isinstance(config,str) else dict(config)
                for key,value in model_config_patch.items():
                    if value is None: config.pop(key,None)
                    else: config[key]=value
                connection.execute("UPDATE sessions SET model_config=%s::jsonb WHERE id=%s",(json.dumps(config,separators=(",",":"),ensure_ascii=False),str(session_id)))
            connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s",(str(session_id),))
            count=connection.execute("SELECT COUNT(*) AS n FROM messages WHERE session_id=%s AND active",(str(session_id),)).fetchone()["n"]
        return CompactionResult(active_count=count,rows=tuple(stamps))

    @staticmethod
    def _append(connection,session_id,message):
        from persistence.sqlite.conversation._store.messages_sql import _scrub_surrogates
        uid=message.message_uid or __import__("uuid").uuid4().hex
        timestamp = message.timestamp
        if timestamp is None:
            timestamp = __import__("time").time()
        elif hasattr(timestamp, "timestamp"):
            timestamp = timestamp.timestamp()
        return connection.execute("INSERT INTO messages(session_id,role,content_json,timestamp,tool_calls_json,tool_name,tool_call_id,display_kind,display_metadata_json,compressed_summary,finish_reason,api_content,message_uid) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id,message_uid",
            (str(session_id),message.role,json.dumps(_scrub_surrogates(message.content),separators=(",",":"),ensure_ascii=False),timestamp,json.dumps(_scrub_surrogates(message.tool_calls),separators=(",",":"),ensure_ascii=False) if message.tool_calls else None,message.tool_name,message.tool_call_id,message.display_kind,json.dumps(_scrub_surrogates(message.display_metadata),separators=(",",":"),ensure_ascii=False) if message.display_metadata else None,message.compressed_summary,message.finish_reason,_scrub_surrogates(message.api_content),uid)).fetchone()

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
        return tuple(TranscriptRow(id=r["id"],session_id=r["session_id"],role=r["role"],content=json.loads(r["content_json"]),timestamp=r["timestamp"],visibility=RowVisibility.ACTIVE if r["active"] else RowVisibility.COMPACTION_ARCHIVED if r["compacted"] else RowVisibility.REWOUND,tool_calls=json.loads(r["tool_calls_json"]) if r["tool_calls_json"] else None,tool_name=r["tool_name"],tool_call_id=r["tool_call_id"],display_kind=r["display_kind"],display_metadata=json.loads(r["display_metadata_json"]) if r["display_metadata_json"] else None,compressed_summary=r["compressed_summary"],finish_reason=r["finish_reason"],api_content=r["api_content"],message_uid=r["message_uid"]) for r in selected)

    def read_conversation(self,session_id,request):
        from persistence.conversation.messages import ConversationMessage,TranscriptView
        ids=[str(session_id)]
        if request.include_lineage:
            with self.store._read() as c: rows=c.execute("SELECT id,parent_session_id,end_reason FROM sessions WHERE NOT retired").fetchall()
            by={r["id"]:r for r in rows}; cur=str(session_id); ids=[]
            while cur in by:
                ids.insert(0,cur); parent=by[cur]["parent_session_id"]
                if not parent: break
                cur=parent
            tip=str(session_id)
            while by.get(tip,{}).get("end_reason")=="compression":
                child=next((r["id"] for r in rows if r["parent_session_id"]==tip),None)
                if child is None: break
                ids.append(child); tip=child
        clause="active" if request.view is TranscriptView.ACTIVE else "TRUE" if request.view is TranscriptView.ALL else "(active OR compacted)"
        with self.store._read() as c: rows=c.execute("SELECT * FROM messages WHERE session_id=ANY(%s) AND "+clause+" ORDER BY id",(ids,)).fetchall()
        return tuple(ConversationMessage(role=r["role"],content=json.loads(r["content_json"]),row_id=r["id"] if request.include_row_ids else None,
            message_uid=r["message_uid"],timestamp=r["timestamp"],tool_name=r["tool_name"],tool_call_id=r["tool_call_id"],
            tool_calls=tuple(json.loads(r["tool_calls_json"])) if r["tool_calls_json"] else None,display_kind=r["display_kind"],
            display_metadata=json.loads(r["display_metadata_json"]) if r["display_metadata_json"] else None,
            compressed_summary=r["compressed_summary"],finish_reason=r["finish_reason"],api_content=r["api_content"]) for r in rows)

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

    def pending_ledger_status(self, session_key):
        with self.store._read() as connection:
            row = connection.execute(
                "SELECT status FROM session_admissions WHERE target_session_id=%s AND status!='terminal' "
                "UNION ALL SELECT status FROM worker_executions WHERE session_id=%s AND status!='terminal' LIMIT 1",
                (str(session_key), str(session_key)),
            ).fetchone()
        return None if row is None else row["status"]

    def delete_footprint(self, session_id, owner=None):
        from persistence.authority.runtime import DeleteFootprint
        with self.store._read() as connection:
            targets = self._delete_targets(connection, str(session_id), owner)
            children = connection.execute(
                "SELECT id FROM sessions WHERE parent_session_id=ANY(%s)", (targets,),
            ).fetchall()
        return DeleteFootprint(tuple(targets), tuple(row["id"] for row in children))

    def _delete_targets(self, connection, session_id, owner=None):
        from persistence import AuthorityRefusal
        from persistence.authority.bindings import local_session_id
        rows = connection.execute("SELECT id,parent_session_id,end_reason,model_config FROM sessions").fetchall()
        by_id = {row["id"]: row for row in rows}
        if session_id not in by_id:
            return [session_id]
        targets = {session_id}
        receipts = connection.execute(
            "SELECT value FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%'"
        ).fetchall()
        for item in receipts:
            receipt = item["value"]
            if isinstance(receipt, str): receipt = json.loads(receipt)
            lineage = receipt.get("lineage", [receipt.get("session_id")])
            if session_id not in lineage and receipt.get("session_id") != session_id:
                continue
            try:
                root = receipt["session_id"]
                if "legacy_session_id" not in receipt and root != str(local_session_id(receipt["profile_id"], receipt["principal_id"], receipt["request_id"])):
                    raise ValueError("receipt identity mismatch")
                if (not isinstance(lineage, list) or not lineage or lineage[0] != root or
                        lineage[-1] != receipt["entry"]["session_id"] or len(set(lineage)) != len(lineage)):
                    raise ValueError("receipt lineage mismatch")
                for parent_id, child_id in zip(lineage, lineage[1:]):
                    parent, child = by_id.get(parent_id), by_id.get(child_id)
                    child_config = (child or {}).get("model_config") or {}
                    if isinstance(child_config, str): child_config = json.loads(child_config)
                    valid = (parent is not None and child is not None and child["parent_session_id"] == parent_id and
                             ((parent["end_reason"] == "session_reset" and child_config.get("_reset_from") == parent_id) or
                              parent["end_reason"] == "compression"))
                    if not valid: raise ValueError("receipt edge mismatch")
                targets.update(lineage)
            except (KeyError, TypeError, ValueError):
                raise AuthorityRefusal("storage_unavailable")
        changed = True
        while changed:
            changed = False
            for sid, row in by_id.items():
                parent = row["parent_session_id"]
                config = row["model_config"] or {}
                if isinstance(config, str): config = json.loads(config)
                marker = config.get("_branched_from") or config.get("_delegate_from")
                continuation = marker != parent
                if continuation and parent in by_id and by_id[parent]["end_reason"] == "compression":
                    if sid in targets and parent not in targets:
                        targets.add(parent); changed = True
                    if parent in targets and sid not in targets:
                        targets.add(sid); changed = True
                delegate = config.get("_delegate_from")
                if delegate in targets and sid not in targets:
                    targets.add(sid); changed = True
        return [session_id, *sorted(targets - {session_id})]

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
        from persistence import AuthorityRefusal, FenceStale, ProofRejected, StaleFenceKind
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
        from persistence import AuthorityRefusal, FenceStale, ProofRejected, StaleFenceKind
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
        from persistence import AuthorityRefusal, FenceStale, ProofRejected, StaleFenceKind
        from persistence.authority.runtime import (
            _GENERATION_REQUIRED, Archive, Branch, Compress, Delete, Import, MutationOutcome, PreparedMutation, Rename, Reset, Rewind,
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
        from persistence.authority.runtime import ClaimHistory, ImportControl
        if (history is not None and not isinstance(history, (ClaimHistory, ImportControl))) or (prepared is not None and not isinstance(prepared, PreparedMutation)) or (media_root is not None and not isinstance(command, Delete)):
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
            if session is None and not isinstance(parsed, Import):
                raise AuthorityRefusal("not_found")
            if session is None:
                retired = connection.execute("SELECT retired FROM sessions WHERE id=%s", (session_id,)).fetchone()
                if retired is not None and retired["retired"]:
                    raise AuthorityRefusal("admission_conflict", field="sessions")
                if expected_revision != 0:
                    raise FenceStale(StaleFenceKind.REVISION_CONFLICT, "session", session_id)
            elif session["runtime_revision"] != expected_revision:
                raise FenceStale(StaleFenceKind.REVISION_CONFLICT, "session", session_id)
            if session is not None and expected_generation is not None and session["runtime_generation"] != expected_generation:
                raise FenceStale(StaleFenceKind.STALE_GENERATION, "session", session_id)
            delete_targets = self._delete_targets(connection, session_id, owner) if isinstance(parsed, Delete) else None
            if live_guard is not None and delete_targets is None:
                raise live_guard.refusal()
            if history is not None:
                if isinstance(history, ClaimHistory):
                    actor = history.actor
                    if session.get("session_key") or session.get("chat_id") or session.get("origin_json"):
                        raise ProofRejected("history", session_id)
                    from session_rules.legacy_local import legacy_account_label, legacy_history_row, same_owner
                    owner_id = None if legacy_account_label(dict(session)) else session.get("user_id")
                    if not (session.get("source") == "import" or legacy_history_row(dict(session), owner)):
                        raise ProofRejected("history", session_id)
                    if owner_id and not same_owner(owner_id, actor.subject, owner):
                        raise ProofRejected("history", session_id)
                    if not actor.may_create:
                        raise AuthorityRefusal("permission_denied")
                    history_ids = [session_id]
                    stamp = json.dumps([actor.profile_id, actor.subject], separators=(",", ":"), ensure_ascii=True)
                else:
                    actor = history.actor
                    history_ids = list(history.session_ids)
                    stamp = json.dumps([actor.profile_id, actor.subject], separators=(",", ":"), ensure_ascii=True)
                for history_id in history_ids:
                    key_history = "gateway.history_control.v1." + str(history_id)
                    old_history = connection.execute("SELECT value FROM state_meta WHERE key=%s", (key_history,)).fetchone()
                    if old_history is not None and old_history["value"] != stamp:
                        raise AuthorityRefusal("permission_denied")
                    connection.execute("INSERT INTO state_meta(key,value) VALUES(%s,%s) ON CONFLICT(key) DO NOTHING", (key_history, stamp))

            prepared_operations = ("model", "reasoning", "workspace", "editor_mcp", "edit_policy")
            if prepared is None and parsed.operation in prepared_operations:
                raise AuthorityRefusal("runtime_coordination_required")
            if prepared is not None:
                from persistence.authority.runtime import LocalSnapshot, ModelPick, ReasoningPick
                if parsed.operation not in prepared_operations or not isinstance(prepared.snapshot, LocalSnapshot):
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
                updated_generation = session["runtime_generation"] + 1
                affected = {session_id, target}
                projection = {}
                if parsed.operation == "model":
                    config = json.loads(policy.get("config_json") or "{}")
                    provider = ((config.get("model") or {}).get("provider") if isinstance(config, Mapping) else None) or payload.get("provider")
                    target_row = connection.execute("SELECT model_config FROM sessions WHERE id=%s FOR UPDATE", (target,)).fetchone()
                    model_config = target_row["model_config"] or {}
                    model_config = json.loads(model_config) if isinstance(model_config, str) else dict(model_config)
                    if provider is not None:
                        model_config["provider"] = provider
                    connection.execute("UPDATE sessions SET model=%s,model_config=%s::jsonb WHERE id=%s",
                        (payload["model"], json.dumps(model_config,separators=(",",":"),ensure_ascii=False), target))
                    connection.execute("DELETE FROM state_meta WHERE key=%s", (_DEFERRED_PICK_PREFIX + session_id,))
                    projection = {"model": payload["model"], "provider": provider}
                elif parsed.operation == "reasoning":
                    projection = {"effort": payload["effort"]}
                elif parsed.operation == "workspace":
                    git = prepared.values.get("git") or {}
                    connection.execute("UPDATE sessions SET cwd=%s WHERE id=%s", (policy.get("cwd"), target))
                    projection = {"cwd": policy.get("cwd"), "branch": git.get("branch") or None,
                                  "git_repo_root": git.get("root") or None}
                elif parsed.operation == "editor_mcp":
                    projection = {"tools_changed": prepared.values.get("tools_changed", False),
                                  "mcp_servers": prepared.values.get("mcp_servers", [])}
                elif parsed.operation == "edit_policy":
                    projection = {"edit_approval_policy": payload["policy"]}
                connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=ANY(%s)", (sorted(affected),))
                updated_revision = connection.execute("SELECT runtime_revision FROM sessions WHERE id=%s", (session_id,)).fetchone()["runtime_revision"]
                result = {
                    "session_id": session_id, "revision": updated_revision,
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
            elif isinstance(parsed, Rewind):
                states = connection.execute(
                    "SELECT status FROM session_admissions WHERE target_session_id=%s AND status IN ('queued','started','unknown') "
                    "UNION ALL SELECT status FROM worker_executions WHERE session_id=%s AND status IN ('registered','running','unknown')",
                    (session_id, session_id)).fetchall()
                if any(row["status"] == "unknown" for row in states):
                    raise AuthorityRefusal("unknown_execution")
                if states:
                    raise AuthorityRefusal("session_busy")
                target_id = int(payload["target_message_id"])
                target = connection.execute(
                    "SELECT id,role,content_json,display_metadata_json FROM messages WHERE id=%s AND session_id=%s AND active",
                    (target_id, session_id)).fetchone()
                if target is None or target["role"] != "user":
                    raise AuthorityRefusal("invalid_params", field="target_message_id", detail="target user message is no longer in session history")
                tail = connection.execute(
                    "SELECT id FROM messages WHERE session_id=%s AND active AND id>=%s ORDER BY id", (session_id, target_id)).fetchall()
                connection.execute("UPDATE messages SET active=false,compacted=false WHERE session_id=%s AND id>=%s AND active",
                    (session_id, target_id))
                metadata = target["display_metadata_json"]
                metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
                target_content = json.loads(target["content_json"]) if isinstance(target["content_json"], str) else target["content_json"]
                if isinstance(metadata, Mapping) and metadata.get("withheld_prompt") is not None:
                    target_content = metadata["withheld_prompt"]
                connection.execute("UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id=%s", (session_id,))
                affected.add(session_id)
                projection.update({"rewound_count": len(tail), "target_message": {"id": target_id, "role": "user",
                    "content": target_content, "display_metadata": metadata},
                    "new_head_id": (connection.execute("SELECT MAX(id) AS id FROM messages WHERE session_id=%s AND active", (session_id,)).fetchone()["id"]),
                    "replacement_message_id": None})
            elif isinstance(parsed, Import):
                rows = list(payload["sessions"])
                if not rows or rows[0].get("id") != session_id:
                    raise AuthorityRefusal("invalid_params")
                imported_ids, skipped_ids, errors = [], [], []
                if len(rows) > 500:
                    raise AuthorityRefusal("invalid_params")
                for item in rows:
                    imported_id = item.get("id")
                    if not isinstance(imported_id, str) or not imported_id:
                        errors.append("invalid session id")
                        continue
                    exists = connection.execute("SELECT retired FROM sessions WHERE id=%s", (imported_id,)).fetchone()
                    if exists is not None:
                        if exists["retired"]:
                            raise AuthorityRefusal("admission_conflict", field="sessions")
                        skipped_ids.append(imported_id)
                        continue
                    connection.execute("INSERT INTO sessions(id,source,started_at,model,cwd) VALUES(%s,%s,%s,%s,%s)",
                        (imported_id, item.get("source") or "import", float(item.get("started_at") or __import__("time").time()), item.get("model"), item.get("cwd")))
                    for message in item.get("messages") or ():
                        self.store.messages._append(connection, imported_id, type("ImportMessage", (), {
                            "role": message.get("role", "user"), "content": message.get("content", ""), "timestamp": message.get("timestamp"),
                            "tool_calls": tuple(message.get("tool_calls") or ()), "tool_name": message.get("tool_name"),
                            "tool_call_id": message.get("tool_call_id"), "display_kind": message.get("display_kind"),
                            "display_metadata": message.get("display_metadata"), "compressed_summary": bool(message.get("compressed_summary", False)),
                            "finish_reason": message.get("finish_reason"), "api_content": message.get("api_content"), "message_uid": message.get("message_uid")})())
                    imported_ids.append(imported_id)
                    affected.add(imported_id)
                projection.update({"ok": True, "imported": len(imported_ids), "skipped": len(skipped_ids),
                    "imported_ids": imported_ids, "skipped_ids": skipped_ids, "detached": 0, "errors": errors})
            elif isinstance(parsed, (Branch, Compress, Reset)):
                receipt_value, target, _ = self._local_snapshot(connection, session_id)
                if isinstance(parsed, Branch):
                    states = connection.execute(
                        "SELECT status FROM session_admissions WHERE target_session_id=ANY(%s) AND status IN ('queued','started','unknown') "
                        "UNION ALL SELECT status FROM worker_executions WHERE session_id=ANY(%s) AND status IN ('registered','running','unknown')",
                        ([session_id, target], [session_id, target])).fetchall()
                    if any(row["status"] == "unknown" for row in states):
                        raise AuthorityRefusal("unknown_execution")
                    if states:
                        raise AuthorityRefusal("session_busy")
                    if receipt_value.get("policy", {}).get("editor_mcp_json"):
                        raise AuthorityRefusal("runtime_coordination_required")
                    raise AuthorityRefusal("runtime_coordination_required")
                if isinstance(parsed, Compress):
                    raise AuthorityRefusal("runtime_coordination_required")
                child_id = uuid.uuid4().hex
                parent_row = connection.execute("SELECT source,profile_name,cwd FROM sessions WHERE id=%s FOR UPDATE", (target,)).fetchone()
                connection.execute("UPDATE sessions SET ended_at=extract(epoch from now()),end_reason='session_reset' WHERE id=%s", (target,))
                connection.execute("INSERT INTO sessions(id,source,started_at,parent_session_id,lineage_kind,model_config,profile_name,cwd) "
                    "VALUES(%s,%s,extract(epoch from now()),%s,'reset',%s::jsonb,%s,%s)",
                    (child_id, parent_row["source"], target, json.dumps({"_reset_from": target},separators=(",",":")), parent_row["profile_name"], parent_row["cwd"]))
                entry = receipt_value.get("entry") or {}
                entry["session_id"] = child_id
                receipt_value["entry"] = entry
                receipt_value["lineage"] = list(dict.fromkeys([*receipt_value.get("lineage", ()), child_id]))
                connection.execute("UPDATE state_meta SET value=%s WHERE key=%s", (self._meta_json(receipt_value), _POLICY_PREFIX + session_id))
                connection.execute("UPDATE sessions SET runtime_generation=runtime_generation+1,runtime_revision=runtime_revision+1 WHERE id=%s", (session_id,))
                affected.add(session_id)
                projection.update({"target_session_id": child_id, "previous_target_session_id": target})
            elif isinstance(parsed, Delete):
                if live_guard is not None:
                    raise live_guard.refusal()
                busy = connection.execute(
                    "SELECT 1 FROM session_admissions WHERE target_session_id=ANY(%s) AND status!='terminal' "
                    "UNION ALL SELECT 1 FROM worker_executions WHERE session_id=ANY(%s) AND status!='terminal' LIMIT 1",
                    (delete_targets, delete_targets),
                ).fetchone()
                if busy is not None:
                    raise AuthorityRefusal("session_busy")
                if media_root is not None:
                    from session_rules.media import hosted_document_references
                    rows=connection.execute("SELECT request_id,payload_json FROM session_admissions WHERE target_session_id=ANY(%s)", (delete_targets,)).fetchall()
                    refs=[]
                    for row in rows:
                        saved=json.loads(row["payload_json"]) if isinstance(row["payload_json"],str) else row["payload_json"]
                        refs.extend(hosted_document_references(row["request_id"],saved,media_root))
                    _record_retired_media(connection,refs)
                connection.execute("UPDATE sessions SET retired=true WHERE id=ANY(%s)", (delete_targets,))
                connection.execute(
                    "UPDATE sessions SET parent_session_id=NULL WHERE parent_session_id=ANY(%s) AND NOT (id=ANY(%s))",
                    (delete_targets, delete_targets),
                )
                for target_id in delete_targets:
                    connection.execute("INSERT INTO session_retirements(session_id,expires) VALUES(%s,false) ON CONFLICT(session_id) DO NOTHING", (target_id,))
                connection.execute("UPDATE session_admissions SET payload_json='{}' WHERE target_session_id=ANY(%s) AND status='terminal'", (delete_targets,))
                projection["deleted_ids"] = delete_targets
                gone = SessionGone(tuple(delete_targets), "delete")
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
                "execution_generation": (updated["runtime_generation"] if updated is not None else
                    (expected_generation if expected_generation is not None else (session["runtime_generation"] if session is not None else 0))),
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


class _Bindings:
    def __init__(self, store): self.store = store

    @staticmethod
    def _record(receipt):
        from persistence.authority.bindings import SessionBinding
        from persistence import SessionId
        return SessionBinding(
            profile_id=receipt["profile_id"], principal_id=receipt["principal_id"],
            request_id=receipt["request_id"], session_id=SessionId(receipt["session_id"]),
            route=receipt["route"], entry=receipt["entry"], policy=receipt["policy"],
            lineage=tuple(SessionId(sid) for sid in receipt.get("lineage", [receipt["session_id"]])),
            legacy_session_id=receipt.get("legacy_session_id"),
        )

    def reserve(self, *, epoch, binding, client_request=None, owner=None):
        from persistence import AuthorityRefusal
        from persistence.authority.bindings import ReservedBinding
        from persistence.core.canonical import canonical_json
        if client_request is None and binding.policy.get("client_env_json") is not None:
            raise AuthorityRefusal("invalid_params")
        receipt = {
            "profile_id": binding.profile_id, "principal_id": binding.principal_id,
            "request_id": binding.request_id, "session_id": str(binding.session_id),
            "route": binding.route, "entry": dict(binding.entry), "policy": dict(binding.policy),
        }
        if binding.legacy_session_id is not None: receipt["legacy_session_id"] = binding.legacy_session_id
        if binding.lineage and tuple(map(str, binding.lineage)) != (str(binding.session_id),):
            receipt["lineage"] = list(map(str, binding.lineage))
        saved_json = canonical_json(receipt)
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            key = "gateway.local_policy.v1:" + str(binding.session_id)
            old = connection.execute("SELECT value FROM state_meta WHERE key=%s", (key,)).fetchone()
            if old is not None:
                old_receipt = json.loads(old["value"])
                same = all(old_receipt.get(k) == receipt.get(k) for k in ("profile_id", "principal_id", "request_id", "session_id", "route"))
                from session_rules.local_create import same_create_retry
                if not same or not same_create_retry(old_receipt["policy"], binding.policy["request_json"], client_request or {}):
                    raise AuthorityRefusal("invalid_params")
                return ReservedBinding(self._record(old_receipt), False)
            retired = connection.execute("SELECT 1 FROM session_retirements WHERE session_id=%s", (str(binding.session_id),)).fetchone()
            if retired is not None: raise AuthorityRefusal("not_found")
            existing = connection.execute("SELECT * FROM sessions WHERE id=%s FOR UPDATE", (str(binding.session_id),)).fetchone()
            if binding.legacy_session_id is not None:
                if binding.legacy_session_id != str(binding.session_id): raise AuthorityRefusal("storage_unavailable")
                if existing is None or existing["source"] == "api_server" or (existing["user_id"] and existing["user_id"] != binding.principal_id) or existing["session_key"] or existing["chat_id"] or existing["origin_json"]:
                    raise AuthorityRefusal("not_found")
                import time
                from persistence import TurnLeaseLost
                lease = connection.execute("SELECT 1 FROM session_turn_leases WHERE session_id=%s AND expires_at>%s", (str(binding.session_id), time.time())).fetchone()
                if lease is not None: raise TurnLeaseLost(binding.session_id)
            elif existing is not None:
                raise AuthorityRefusal("storage_unavailable")
            if connection.execute("SELECT 1 FROM gateway_routing WHERE scope='' AND session_key=%s", (binding.route,)).fetchone():
                raise AuthorityRefusal("admission_conflict")
            policy, entry = binding.policy, binding.entry
            from datetime import datetime
            started = datetime.fromisoformat(entry["created_at"].replace("Z", "+00:00")).timestamp()
            origin = entry["origin"]
            try: row_cwd = json.loads(policy["request_json"]).get("row_cwd", policy["cwd"])
            except (TypeError, ValueError): row_cwd = policy["cwd"]
            if not row_cwd: row_cwd = None
            if existing is not None:
                connection.execute(
                    "UPDATE sessions SET user_id=%s,session_key=%s,chat_id=%s,chat_type=%s,model=%s,cwd=%s,origin_json=%s WHERE id=%s",
                    (binding.principal_id, binding.route, origin["chat_id"], origin.get("chat_type"), policy["model"], row_cwd,
                     canonical_json(origin), str(binding.session_id)),
                )
                connection.execute("INSERT INTO state_meta(key,value) VALUES(%s,%s)",
                                   ("gateway.local_binding.v1:" + str(binding.session_id), canonical_json({"profile_id": binding.profile_id,"session_id": str(binding.session_id),"route": binding.route,"entry": dict(entry)})))
            else:
                connection.execute(
                "INSERT INTO sessions(id,source,created_source,user_id,session_key,chat_id,chat_type,model,cwd,profile_name,origin_json,started_at) "
                "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (str(binding.session_id), policy["source"], binding.created_source or None, binding.principal_id,
                 binding.route, origin["chat_id"], origin.get("chat_type"), policy["model"], row_cwd,
                 self.store.scope.name, canonical_json(origin), started),
                )
            connection.execute("INSERT INTO gateway_routing(scope,session_key,entry_json,updated_at) VALUES('',%s,%s,%s)",
                               (binding.route, canonical_json(entry), started))
            connection.execute("INSERT INTO state_meta(key,value) VALUES(%s,%s)", (key, saved_json))
        return ReservedBinding(self._record(receipt), True)

    def bind_api(self, *, epoch, binding, gate=None, walked_from=None):
        import json
        from persistence import AuthorityRefusal, ProofRejected
        from persistence.authority.admissions import raise_gate
        from persistence.authority.bindings import api_generation_id
        from persistence.core.canonical import canonical_json
        binding_key = "gateway.api.binding.v1." + str(binding.session_id)
        declared_prefix = "gateway.api.conversation.v1."
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            raise_gate(gate)
            if connection.execute("SELECT 1 FROM session_retirements WHERE session_id=%s", (str(binding.session_id),)).fetchone():
                raise AuthorityRefusal("not_found")
            if walked_from is not None:
                target = str(binding.session_id)
                found = False
                for generation in range(0, 128):
                    generation_id = str(api_generation_id(str(walked_from), generation))
                    if generation_id == target:
                        found = True
                        break
                    if connection.execute(
                        "SELECT 1 FROM session_retirements WHERE session_id=%s", (generation_id,),
                    ).fetchone() is None:
                        break
                if not found:
                    raise AuthorityRefusal("chain_moved")
            saved = connection.execute("SELECT value FROM state_meta WHERE key=%s", (binding_key,)).fetchone()
            if saved is not None:
                receipt = json.loads(saved["value"])
                if receipt.get("storage_source", "api_server") != binding.storage_source:
                    raise ProofRejected("api_binding", str(binding.session_id))
                if binding.declared_key and receipt.get("declared_key") != binding.declared_key:
                    raise AuthorityRefusal("admission_conflict")
                return
            if binding.declared_key:
                key = declared_prefix + binding.declared_key
                held = connection.execute("SELECT value FROM state_meta WHERE key=%s", (key,)).fetchone()
                if held is not None and held["value"] != str(binding.session_id):
                    raise AuthorityRefusal("admission_conflict")
                connection.execute(
                    "INSERT INTO state_meta(key,value) VALUES(%s,%s) ON CONFLICT(key) DO NOTHING",
                    (key, str(binding.session_id)),
                )
            sid = str(binding.session_id)
            row = connection.execute("SELECT source,session_key,title FROM sessions WHERE id=%s", (sid,)).fetchone()
            if row is not None and row["source"] != binding.storage_source:
                raise ProofRejected("api_binding", sid)
            if binding.storage_source == "bot_room":
                if row is not None and row["title"] != binding.title:
                    raise AuthorityRefusal("admission_conflict")
                if connection.execute(
                    "SELECT 1 FROM sessions WHERE title=%s AND id<>%s", (binding.title, sid),
                ).fetchone():
                    raise AuthorityRefusal("admission_conflict")
            receipt = dict(binding.receipt)
            legacy_key = binding.declared_key or binding.caller_key
            if row is not None and row["session_key"] not in (None, "", binding.route):
                if not legacy_key or row["session_key"] != legacy_key:
                    raise AuthorityRefusal("admission_conflict")
                key = declared_prefix + legacy_key
                held = connection.execute("SELECT value FROM state_meta WHERE key=%s", (key,)).fetchone()
                if held is not None and held["value"] != sid:
                    raise AuthorityRefusal("admission_conflict")
                connection.execute(
                    "INSERT INTO state_meta(key,value) VALUES(%s,%s) ON CONFLICT(key) DO NOTHING", (key, sid),
                )
                receipt["declared_key"] = legacy_key
            routed = connection.execute(
                "SELECT entry_json FROM gateway_routing WHERE scope='' AND session_key=%s", (binding.route,),
            ).fetchone()
            if routed is not None:
                held_session = json.loads(routed["entry_json"]).get("session_id")
                if held_session != sid and connection.execute(
                    "SELECT 1 FROM state_meta WHERE key=%s", ("gateway.api.binding.v1." + str(held_session),),
                ).fetchone():
                    raise AuthorityRefusal("admission_conflict")
            connection.execute(
                "INSERT INTO sessions(id,source,title,hidden,started_at) VALUES(%s,%s,%s,%s,%s) "
                "ON CONFLICT(id) DO NOTHING",
                (sid, binding.storage_source, binding.title, binding.storage_source == "bot_room", binding.started_at),
            )
            connection.execute(
                "UPDATE sessions SET session_key=%s,chat_id=%s,user_id=%s,chat_type='dm',origin_json=%s WHERE id=%s",
                (binding.route, sid, binding.origin["user_id"], canonical_json(dict(binding.origin)), sid),
            )
            connection.execute(
                "INSERT INTO gateway_routing(scope,session_key,entry_json,updated_at) VALUES('',%s,%s,%s) "
                "ON CONFLICT(scope,session_key) DO UPDATE SET entry_json=EXCLUDED.entry_json",
                (binding.route, canonical_json(dict(binding.entry)), binding.started_at),
            )
            connection.execute("INSERT INTO state_meta(key,value) VALUES(%s,%s)", (binding_key, canonical_json(receipt)))

    def api_binding(self, session_id):
        key = "gateway.api.binding.v1." + str(session_id)
        with self.store._read() as connection:
            row = connection.execute("SELECT value FROM state_meta WHERE key=%s", (key,)).fetchone()
        if row is None:
            return None
        from persistence.authority.bindings import ApiBinding
        from persistence.core.identity import SessionId
        receipt = row["value"]
        receipt = json.loads(receipt) if isinstance(receipt, str) else receipt
        identity = receipt.get("room_identity")
        return ApiBinding(
            profile_id=receipt["profile_id"], session_id=SessionId(receipt["session_id"]),
            route=receipt["route"], entry=receipt["entry"], declared_key=receipt.get("declared_key"),
            storage_source=receipt.get("storage_source", "api_server"),
            room_identity=tuple(identity) if identity is not None else None,
            room_generation=int(receipt.get("room_generation", 0)),
        )

    def declared_session(self, declared_key):
        with self.store._read() as connection:
            row = connection.execute(
                "SELECT value FROM state_meta WHERE key=%s", ("gateway.api.conversation.v1." + declared_key,),
            ).fetchone()
        if row is None:
            return None
        from persistence.core.identity import SessionId
        return SessionId(row["value"])

    def target_has_history(self, session_id):
        sid = str(session_id)
        with self.store._read() as connection:
            return connection.execute(
                "SELECT 1 FROM messages WHERE session_id=%s UNION ALL "
                "SELECT 1 FROM session_admissions WHERE target_session_id=%s UNION ALL "
                "SELECT 1 FROM worker_executions WHERE session_id=%s UNION ALL "
                "SELECT 1 FROM sessions WHERE parent_session_id=%s LIMIT 1",
                (sid, sid, sid, sid),
            ).fetchone() is not None

    def lineage_owner(self, session_id):
        from persistence.core.identity import SessionId
        sid = str(session_id)
        with self.store._read() as connection:
            row = connection.execute("SELECT chat_id FROM sessions WHERE id=%s", (sid,)).fetchone()
            candidate = row["chat_id"] if row else None
            saved = connection.execute("SELECT value FROM state_meta WHERE key=%s", ("gateway.local_policy.v1:" + str(candidate),)).fetchone() if candidate and candidate != sid else None
        try:
            receipt = json.loads(saved["value"]) if saved else {}
            return SessionId(candidate if sid in receipt.get("lineage", []) else sid)
        except (TypeError, ValueError):
            return SessionId(sid)

    def conversation_ids(self, session_id):
        sid = str(session_id)
        owner = str(self.lineage_owner(sid))
        with self.store._read() as connection:
            row = connection.execute("SELECT value FROM state_meta WHERE key=%s", ("gateway.local_policy.v1:" + owner,)).fetchone()
        try:
            lineage = json.loads(row["value"]).get("lineage") if row else None
        except (TypeError, ValueError):
            lineage = None
        from persistence.core.identity import SessionId
        return [SessionId(item) for item in dict.fromkeys([owner, *(lineage if isinstance(lineage, list) else [])]) if isinstance(item, str)]

    def compression_adoptable(self, receipt):
        receipt = {"session_id": str(receipt.session_id), "route": receipt.route, "entry": dict(receipt.entry),
                   "principal_id": receipt.principal_id, "lineage": list(map(str, receipt.lineage))}
        with self.store._read() as connection:
            return self._adoptable_compression(connection, receipt) is not None

    @staticmethod
    def _adoptable_compression(connection, receipt):
        import json
        tip = str(receipt["entry"]["session_id"])
        lineage = list(map(str, receipt.get("lineage", [receipt["session_id"]])))
        seen, children = {*lineage, tip}, []
        current = tip
        while True:
            row = connection.execute(
                "SELECT child.id,child.session_key,child.chat_id,child.user_id FROM sessions parent "
                "JOIN sessions child ON child.parent_session_id=parent.id WHERE parent.id=%s "
                "AND parent.end_reason='compression' AND child.model_config->>'_branched_from' IS NULL "
                "AND child.model_config->>'_delegate_from' IS NULL AND child.lineage_kind NOT IN ('reset','branch','delegate') "
                "AND COALESCE(child.source,'')<>'tool' ORDER BY child.started_at DESC,child.id DESC LIMIT 1", (current,),
            ).fetchone()
            if row is None:
                break
            child = row["id"]
            if child in seen:
                return None
            seen.add(child); children.append(child); current = child
        if not children:
            return None
        identity = (receipt["route"], receipt["session_id"], receipt["principal_id"])
        for child in children:
            row = connection.execute("SELECT session_key,chat_id,user_id FROM sessions WHERE id=%s", (child,)).fetchone()
            if row is None or tuple(row.values()) != identity:
                return None
        routed = connection.execute("SELECT entry_json FROM gateway_routing WHERE scope='' AND session_key=%s", (receipt["route"],)).fetchone()
        if routed is None:
            return None
        raw = routed["entry_json"]
        raw = json.loads(raw) if isinstance(raw, str) else raw
        if raw.get("session_id") != tip:
            return None
        return children, raw

    def restorable(self, receipt):
        updated = dict(receipt.__dict__) if hasattr(receipt, "__dict__") else {
            "profile_id": receipt.profile_id, "principal_id": receipt.principal_id, "request_id": receipt.request_id,
            "session_id": str(receipt.session_id), "route": receipt.route, "entry": dict(receipt.entry),
            "policy": dict(receipt.policy), "lineage": list(map(str, receipt.lineage)),
        }
        with self.store._read() as connection:
            found = self._adoptable_compression(connection, updated)
            if found:
                children, _ = found
                updated["entry"] = dict(updated["entry"], session_id=children[-1])
                updated["lineage"] = [*updated.get("lineage", [updated["session_id"]]), *children]
            self.validate_lineage(self._record(updated))
        return self._record(updated)

    def adopt_untracked_compression(self, *, epoch, session_id, expected):
        from persistence.core.canonical import canonical_json
        owner = str(session_id); key = "gateway.local_policy.v1:" + owner
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            row = connection.execute("SELECT value FROM state_meta WHERE key=%s FOR UPDATE", (key,)).fetchone()
            if row is None:
                return
            receipt = json.loads(row["value"])
            if self._record(receipt) != expected:
                return
            found = self._adoptable_compression(connection, receipt)
            if found is None:
                return
            children, routed = found
            receipt["entry"] = dict(receipt["entry"], session_id=children[-1])
            receipt["lineage"] = [*receipt.get("lineage", [owner]), *children]
            self.validate_lineage(self._record(receipt))
            connection.execute("UPDATE state_meta SET value=%s WHERE key=%s", (canonical_json(receipt), key))
            routed["session_id"] = children[-1]
            connection.execute("UPDATE gateway_routing SET entry_json=%s WHERE scope='' AND session_key=%s",
                               (canonical_json(routed), receipt["route"]))

    def end_idle(self, *, epoch, session_id, target_id, reason):
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            sid, target = str(session_id), str(target_id)
            if connection.execute("SELECT 1 FROM session_admissions WHERE target_session_id=%s AND status IN ('queued','started','unknown')", (sid,)).fetchone():
                return 0
            if connection.execute("SELECT 1 FROM worker_executions WHERE session_id=ANY(%s) AND status IN ('registered','running','unknown')", ([sid,target],)).fetchone():
                return 0
            row = connection.execute("UPDATE sessions SET ended_at=extract(epoch from now()),end_reason=%s WHERE id=%s AND ended_at IS NULL RETURNING id", (reason,target)).fetchone()
            return int(row is not None)

    def reset_target(self, *, epoch, parent_session_id, entry):
        from persistence import AuthorityRefusal
        from persistence.core.canonical import canonical_json
        parent_session_id = str(parent_session_id)
        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            row = connection.execute("SELECT * FROM sessions WHERE id=%s AND NOT retired FOR UPDATE", (parent_session_id,)).fetchone()
            if row is None or row["end_reason"] == "compression": raise AuthorityRefusal("admission_conflict")
            owner = row["chat_id"] or parent_session_id
            key = "gateway.local_policy.v1:" + owner
            saved = connection.execute("SELECT value FROM state_meta WHERE key=%s FOR UPDATE", (key,)).fetchone()
            if saved is None: raise AuthorityRefusal("storage_unavailable")
            receipt = json.loads(saved["value"])
            lineage = receipt.get("lineage", [owner])
            if lineage[-1] != parent_session_id: raise AuthorityRefusal("admission_conflict")
            target = str(entry["session_id"])
            from datetime import datetime
            started = datetime.fromisoformat(entry["created_at"].replace("Z", "+00:00")).timestamp()
            policy = receipt["policy"]
            connection.execute(
                "INSERT INTO sessions(id,source,profile_name,started_at,parent_session_id,lineage_kind,model_config,model,cwd,user_id,session_key,chat_id,origin_json) "
                "VALUES(%s,%s,%s,%s,%s,'reset',%s::jsonb,%s,%s,%s,%s,%s,%s) ON CONFLICT(id) DO NOTHING",
                (target, policy["source"], row["profile_name"], started, parent_session_id,
                 json.dumps({"_reset_from": parent_session_id}), policy["model"], policy["cwd"], row["user_id"],
                 row["session_key"], row["chat_id"], row["origin_json"]),
            )
            connection.execute("UPDATE sessions SET ended_at=extract(epoch from now()),end_reason='session_reset',runtime_generation=runtime_generation+1 WHERE id=%s", (parent_session_id,))
            receipt["entry"] = dict(entry); receipt["lineage"] = [*lineage, target]
            connection.execute("UPDATE state_meta SET value=%s WHERE key=%s", (canonical_json(receipt), key))
            connection.execute("UPDATE gateway_routing SET entry_json=%s WHERE scope='' AND session_key=%s", (canonical_json(entry), receipt["route"]))

    def release_handed_off_receipts(
        self, *, epoch: int, lanes: frozenset[str],
    ) -> dict[str, tuple[str, str]]:
        """Retire moved local receipts and transfer their lineage to the target's messaging identity."""
        from persistence.core.canonical import canonical_json

        with self.store._write() as connection:
            self.store.admissions._epoch(connection, epoch)
            rows = connection.execute(
                "SELECT key,value FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%' ORDER BY key",
            ).fetchall()
            handed = {}
            for saved in rows:
                try:
                    receipt = json.loads(saved["value"])
                    owner = receipt["session_id"]
                    route = receipt["route"]
                    target = receipt["entry"]["session_id"]
                    lineage = receipt.get("lineage", [owner])
                    if (not isinstance(owner, str) or not isinstance(route, str) or not isinstance(target, str)
                            or not isinstance(lineage, list) or not all(isinstance(item, str) for item in lineage)):
                        continue
                except (TypeError, ValueError, KeyError):
                    continue
                target_row = connection.execute(
                    "SELECT id,source,session_key,user_id,chat_id,chat_type,thread_id,display_name,origin_json "
                    "FROM sessions WHERE id=%s FOR UPDATE", (target,),
                ).fetchone()
                if (target_row is None or target_row["session_key"] is None or target_row["session_key"] == route
                        or target_row["source"] not in lanes):
                    continue

                segments = list(dict.fromkeys([owner, *lineage]))
                connection.execute(
                    "UPDATE sessions SET session_key=%s,source=%s,user_id=%s,chat_id=%s,chat_type=%s,thread_id=%s,"
                    "display_name=%s,origin_json=%s WHERE id=ANY(%s) AND id<>%s",
                    (target_row["session_key"], target_row["source"], target_row["user_id"], target_row["chat_id"],
                     target_row["chat_type"], target_row["thread_id"], target_row["display_name"],
                     target_row["origin_json"], segments, target),
                )

                lineage_rows = connection.execute(
                    "SELECT id,end_reason FROM sessions WHERE id=ANY(%s)", (segments,),
                ).fetchall()
                end_reasons = {row["id"]: row["end_reason"] for row in lineage_rows}
                title_head = target
                if target in segments:
                    index = segments.index(target)
                    while index > 0 and end_reasons.get(segments[index - 1]) == "compression":
                        index -= 1
                    title_head = segments[index]
                owner_title = connection.execute(
                    "SELECT title,title_source FROM sessions WHERE id=%s", (owner,),
                ).fetchone()
                target_title = connection.execute(
                    "SELECT title,title_source FROM sessions WHERE id=%s", (title_head,),
                ).fetchone()
                if owner_title and owner_title["title"]:
                    ranks = {"derived": 0, "llm": 1, "user": 2}
                    owner_rank = ranks.get(owner_title["title_source"], 2)
                    target_rank = ranks.get(target_title["title_source"], 2) if target_title and target_title["title"] else -1
                    if target_title is not None and target_rank < owner_rank:
                        connection.execute("UPDATE sessions SET title=NULL,title_source=NULL WHERE id=%s", (owner,))
                        connection.execute(
                            "UPDATE sessions SET title=%s,title_source=%s WHERE id=%s",
                            (owner_title["title"], owner_title["title_source"], title_head),
                        )

                connection.execute("DELETE FROM state_meta WHERE key=%s", (saved["key"],))
                connection.execute(
                    "DELETE FROM state_meta WHERE key=%s", ("gateway.local_binding.v1:" + owner,),
                )
                handed[owner] = (target, target_row["source"])
            return handed

    def receipt(self, session_id):
        from persistence import AuthorityRefusal
        with self.store._read() as connection:
            row = connection.execute("SELECT value FROM state_meta WHERE key=%s", ("gateway.local_policy.v1:" + str(session_id),)).fetchone()
        if row is None: raise AuthorityRefusal("storage_unavailable")
        try: return self._record(json.loads(row["value"]))
        except (TypeError, ValueError, KeyError) as exc: raise AuthorityRefusal("storage_unavailable") from exc

    def binding_marks(self, session_id, *, lineage_of=None):
        from persistence.authority.bindings import BindingMarks
        sid = str(session_id)
        with self.store._read() as connection:
            policy = connection.execute("SELECT 1 FROM state_meta WHERE key=%s", ("gateway.local_policy.v1:" + sid,)).fetchone()
            legacy = connection.execute("SELECT 1 FROM state_meta WHERE key=%s", ("gateway.local_binding.v1:" + sid,)).fetchone()
            owner = None
            if lineage_of is not None and (policy is not None or legacy is not None):
                target = str(lineage_of)
                rows = connection.execute("SELECT key,value FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%'").fetchall()
                for row in rows:
                    try:
                        saved = json.loads(row["value"])
                        if target in saved.get("lineage", [saved.get("session_id")]): owner = saved.get("session_id"); break
                    except (TypeError, ValueError): pass
        from persistence import SessionId
        return BindingMarks(policy=policy is not None, legacy=legacy is not None,
                            lineage_owner=None if owner is None else SessionId(owner))

    def local_session_ids(self):
        from persistence import SessionId
        with self.store._read() as connection:
            rows = connection.execute("SELECT key FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%'").fetchall()
        return [SessionId(row["key"].split(":", 1)[1]) for row in rows]

    def list_lineages(self):
        from persistence.authority.bindings import LocalLineage
        from persistence import SessionId
        result = []
        with self.store._read() as connection:
            rows = connection.execute("SELECT value FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%'").fetchall()
        for row in rows:
            try:
                value = json.loads(row["value"])
                owner, lineage = value.get("session_id"), value.get("lineage")
                if isinstance(owner, str) and isinstance(lineage, list):
                    result.append(LocalLineage(owner=SessionId(owner), lineage=tuple(SessionId(item) for item in lineage if isinstance(item, str))))
            except (TypeError, ValueError):
                continue
        return result

    def validate_lineage(self, receipt):
        from persistence import AuthorityRefusal, SessionId
        receipt_data = {"profile_id": receipt.profile_id, "principal_id": receipt.principal_id,
                        "request_id": receipt.request_id, "session_id": str(receipt.session_id),
                        "route": receipt.route, "entry": dict(receipt.entry), "policy": dict(receipt.policy),
                        "lineage": list(map(str, receipt.lineage))}
        try:
            targets = self.store.runtime._delete_targets
            with self.store._read() as connection:
                result = targets(connection, str(receipt.session_id))
                lineage = list(map(str, receipt.lineage))
                if (not lineage or lineage[0] != str(receipt.session_id)
                        or lineage[-1] != str(receipt.entry.get("session_id"))
                        or not set(lineage).issubset(result)):
                    raise AuthorityRefusal("storage_unavailable")
                for parent_id, child_id in zip(lineage, lineage[1:]):
                    parent = connection.execute("SELECT end_reason FROM sessions WHERE id=%s", (parent_id,)).fetchone()
                    child = connection.execute("SELECT parent_session_id,model_config FROM sessions WHERE id=%s", (child_id,)).fetchone()
                    if parent is None or child is None or child["parent_session_id"] != parent_id:
                        raise AuthorityRefusal("storage_unavailable")
                    config = child["model_config"] or {}
                    reset = (parent["end_reason"] == "session_reset" and config.get("_reset_from") == parent_id)
                    compressed = parent["end_reason"] == "compression"
                    if not (reset or compressed):
                        raise AuthorityRefusal("storage_unavailable")
                if connection.execute(
                    "SELECT 1 FROM sessions child JOIN sessions parent ON parent.id=child.parent_session_id "
                    "WHERE parent.id=%s AND (parent.end_reason='compression' OR "
                    "(parent.end_reason='session_reset' AND child.model_config->>'_reset_from'=parent.id)) LIMIT 1",
                    (lineage[-1],),
                ).fetchone():
                    raise AuthorityRefusal("storage_unavailable")
            return SessionId(str(receipt.lineage[-1]))
        except AuthorityRefusal: raise

    def authorize_history(self, *, session_id, profile_id, subject, may_create, native_transport=None, owner):
        import json
        from persistence import AuthorityRefusal
        from persistence.authority.runtime import HistoryActor
        from session_rules.legacy_local import binding_names, legacy_account_label, legacy_history_row, same_owner
        from session_rules.legacy_local import login_label

        actor = HistoryActor(profile_id, subject, login_label(subject), may_create)
        sid = str(session_id)
        binding_key = "gateway.history_control.v1:" + sid
        with self.store._read() as connection:
            row = connection.execute("SELECT * FROM sessions WHERE id=%s", (sid,)).fetchone()
            if row is None:
                return False
            if row["session_key"] or row["chat_id"] or row["origin_json"]:
                return False
            saved = connection.execute("SELECT value FROM state_meta WHERE key=%s", (binding_key,)).fetchone()
            own_profile = row["profile_name"] in (None, "", self.store.scope.name)
            owner_user = None if legacy_account_label(dict(row)) else row["user_id"]
            if native_transport is not None and saved is None and not (
                own_profile and owner_user and same_owner(row["user_id"], actor.subject, owner)
            ) and not native_transport:
                raise AuthorityRefusal("permission_denied")
            if saved is not None:
                if not binding_names(saved["value"], actor.subject, owner):
                    raise AuthorityRefusal("permission_denied")
                return True
            if not (row["source"] == "import" or legacy_history_row(dict(row), owner)):
                return False
            if owner_user and not same_owner(row["user_id"], actor.subject, owner):
                raise AuthorityRefusal("permission_denied")
            if not actor.may_create:
                raise AuthorityRefusal("permission_denied")
            return True

    def history_binding(self, session_id):
        with self.store._read() as connection:
            row = connection.execute("SELECT value FROM state_meta WHERE key=%s", ("gateway.history_control.v1." + str(session_id),)).fetchone()
        return None if row is None else row["value"]

    def handoff_head(self, session_id):
        from persistence import SessionId
        sid = str(session_id); owner = None; target = sid
        with self.store._read() as connection:
            rows = connection.execute("SELECT value FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%'").fetchall()
            for item in rows:
                try:
                    receipt = json.loads(item["value"])
                    lineage = receipt.get("lineage", [receipt["session_id"]])
                    if sid in lineage or sid == receipt["session_id"]:
                        owner = receipt["session_id"]; target = receipt["entry"]["session_id"]; break
                except (TypeError, ValueError, KeyError):
                    continue
            while True:
                row = connection.execute("SELECT id FROM sessions WHERE parent_session_id=%s AND (model_config->>'_branched_from' IS NULL OR model_config->>'_branched_from'<>%s) AND (model_config->>'_delegate_from' IS NULL OR model_config->>'_delegate_from'<>%s)", (target,target,target)).fetchone()
                parent = connection.execute("SELECT end_reason FROM sessions WHERE id=%s", (target,)).fetchone()
                if row is None or parent is None or parent["end_reason"] != "compression": break
                target = row["id"]
        return (None if owner is None else SessionId(owner), SessionId(target))

    def boot_session_ids(self):
        from persistence import SessionId
        result=[]
        with self.store._read() as connection:
            rows = connection.execute("SELECT key,value FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%'").fetchall()
            for row in rows:
                sid = row["key"].split(":",1)[1]
                try:
                    receipt=json.loads(row["value"]); target=receipt["entry"]["session_id"]
                except (TypeError,ValueError,KeyError): result.append(SessionId(sid)); continue
                session=connection.execute("SELECT ended_at,end_reason FROM sessions WHERE id=%s",(target,)).fetchone()
                pending=connection.execute("SELECT 1 FROM session_admissions WHERE target_session_id=%s AND status IN ('queued','started','unknown') UNION ALL SELECT 1 FROM worker_executions WHERE session_id=ANY(%s) AND status IN ('registered','running','unknown') LIMIT 1",(sid,[sid,target])).fetchone()
                close=connection.execute("SELECT 1 FROM state_meta WHERE key=%s",("gateway.viewer_close.v1:"+sid,)).fetchone()
                if session is None or session["ended_at"] is None or session["end_reason"]=="compression" or pending is not None or close is not None:
                    result.append(SessionId(sid))
        return result

    def legacy_adoption_scan(self, owner):
        from persistence.authority.bindings import LegacyAdoptionScan
        from session_rules.legacy_local import LEGACY_LOCAL_SOURCES
        with self.store._read() as connection:
            rows = connection.execute("SELECT id FROM sessions WHERE source=ANY(%s) ORDER BY started_at,id", (list(LEGACY_LOCAL_SOURCES),)).fetchall()
            marked_rows = connection.execute("SELECT key FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%' OR key LIKE 'gateway.local_binding.v1:%'").fetchall()
        marked=set()
        for row in marked_rows:
            key=row["key"]
            for prefix in ("gateway.local_policy.v1:","gateway.local_binding.v1:"):
                if key.startswith(prefix): marked.add(key[len(prefix):])
        return LegacyAdoptionScan(tuple(row["id"] for row in rows), frozenset(marked))


class _Coordination:
    def __init__(self, store): self.store = store

    @staticmethod
    def _turn_key(connection, session_id):
        sid = str(session_id)
        current = connection.execute(
            "SELECT id,parent_session_id,source,model_config,end_reason FROM sessions WHERE id=%s", (sid,),
        ).fetchone()
        seen = {sid}
        while current:
            parent_id = current["parent_session_id"]
            if not parent_id or parent_id in seen or current["source"] == "tool":
                break
            config = current["model_config"]
            if isinstance(config, str):
                try:
                    config = json.loads(config)
                except json.JSONDecodeError:
                    config = None
            if isinstance(config, dict) and parent_id in (
                config.get("_branched_from"), config.get("_delegate_from"), config.get("_reset_from"),
            ):
                break
            parent = connection.execute(
                "SELECT id,parent_session_id,source,model_config,end_reason FROM sessions WHERE id=%s",
                (parent_id,),
            ).fetchone()
            if not parent or parent["end_reason"] != "compression":
                break
            seen.add(parent_id)
            current = parent
        return current["id"] if current else sid

    def try_acquire_turn_lease(self, *, session_id, holder, ttl_seconds=300.0, patience_s=None):
        import math, time
        from process_identity import holder_process_is_dead

        sid = str(session_id)
        if not sid or not isinstance(holder, str) or not holder:
            return False
        if type(ttl_seconds) not in (int, float) or not math.isfinite(ttl_seconds):
            from persistence import AuthorityRefusal
            raise AuthorityRefusal("invalid_params")
        now = time.time()
        expires_at = now + max(0.1, float(ttl_seconds))
        from persistence import StoreContention
        try:
            with self.store._write(patience_s=patience_s) as connection:
                connection.execute(
                    "DELETE FROM session_turn_leases WHERE expires_at<%s",
                    (now - 86400.0,),
                )
                sid = self._turn_key(connection, sid)
                existing = connection.execute(
                    "SELECT holder,expires_at FROM session_turn_leases WHERE session_id=%s FOR UPDATE", (sid,),
                ).fetchone()
                if existing is not None:
                    if existing["holder"] == holder:
                        return True
                    if existing["expires_at"] > now and not holder_process_is_dead(existing["holder"]):
                        return False
                    connection.execute(
                        "DELETE FROM session_turn_leases WHERE session_id=%s AND holder=%s",
                        (sid, existing["holder"]),
                    )
                row = connection.execute(
                    "INSERT INTO session_turn_leases(session_id,holder,expires_at) VALUES(%s,%s,%s) "
                    "ON CONFLICT(session_id) DO NOTHING RETURNING session_id",
                    (sid, holder, expires_at),
                ).fetchone()
        except Exception as exc:
            import psycopg
            if isinstance(exc, psycopg.errors.LockNotAvailable):
                raise StoreContention("PostgreSQL writer lock exceeded turn-lease patience") from exc
            raise
        return row is not None

    def release_turn_lease(self, *, session_id, holder):
        sid = str(session_id)
        if not sid or not isinstance(holder, str) or not holder:
            return
        with self.store._write() as connection:
            sid=self._turn_key(connection,sid)
            row = connection.execute("DELETE FROM session_turn_leases WHERE session_id=%s AND holder=%s RETURNING session_id", (sid, holder)).fetchone()
        return row is not None

    def turn_lease_expires_at(self, *, session_id, holder):
        sid = str(session_id)
        if not sid or not holder:
            return None
        with self.store._read() as connection:
            sid = self._turn_key(connection, sid)
            row = connection.execute(
                "SELECT expires_at FROM session_turn_leases WHERE session_id=%s AND holder=%s", (sid, holder),
            ).fetchone()
        return None if row is None else float(row["expires_at"])

    def refresh_turn_lease(self, *, session_id, holder, ttl_seconds=300.0, patience_s=None):
        import math,time
        if not isinstance(holder,str) or not holder or not str(session_id):
            return False
        if type(ttl_seconds) not in (int,float) or not math.isfinite(ttl_seconds):
            from persistence import AuthorityRefusal
            raise AuthorityRefusal("invalid_params")
        with self.store._write(patience_s=patience_s) as connection:
            key=self._turn_key(connection,session_id)
            row=connection.execute("UPDATE session_turn_leases SET expires_at=%s WHERE session_id=%s AND holder=%s RETURNING session_id",(time.time()+max(0.1,float(ttl_seconds)),key,holder)).fetchone()
        return row is not None

    def try_acquire_compression_lock(self, *, session_id, holder, ttl_seconds=300.0):
        import psycopg
        import time
        import math
        from process_identity import holder_process_is_dead
        from persistence import PersistenceError

        now=time.time(); sid=str(session_id)
        if not sid or not isinstance(holder, str):
            return False
        if type(ttl_seconds) not in (int, float) or not math.isfinite(ttl_seconds):
            from persistence import AuthorityRefusal
            raise AuthorityRefusal("invalid_params")
        try:
            with self.store._write() as connection:
                current = connection.execute(
                    "SELECT holder,expires_at FROM compression_locks WHERE session_id=%s FOR UPDATE", (sid,),
                ).fetchone()
                if current is not None:
                    if current["holder"] == holder:
                        return True
                    if current["expires_at"] >= now and not holder_process_is_dead(current["holder"]):
                        return False
                    connection.execute(
                        "DELETE FROM compression_locks WHERE session_id=%s AND holder=%s",
                        (sid, current["holder"]),
                    )
                row=connection.execute("INSERT INTO compression_locks(session_id,holder,expires_at) VALUES(%s,%s,%s) ON CONFLICT(session_id) DO NOTHING RETURNING session_id",(sid,holder,now+float(ttl_seconds))).fetchone()
        except (PersistenceError, RuntimeError, psycopg.Error):
            return False
        return row is not None

    def refresh_compression_lock(self, *, session_id, holder, ttl_seconds=300.0):
        import psycopg
        import time
        from persistence import PersistenceError
        if not str(session_id) or not isinstance(holder, str) or not holder:
            return False
        try:
            with self.store._write() as connection:
                row=connection.execute("UPDATE compression_locks SET expires_at=%s WHERE session_id=%s AND holder=%s RETURNING session_id",(time.time()+ttl_seconds,str(session_id),holder)).fetchone()
        except (PersistenceError, RuntimeError, psycopg.Error):
            return False
        return row is not None

    def release_compression_lock(self, *, session_id, holder):
        import logging
        import psycopg
        from persistence import PersistenceError
        if not str(session_id):
            return
        try:
            with self.store._write() as connection:
                connection.execute("DELETE FROM compression_locks WHERE session_id=%s AND holder=%s",(str(session_id),holder))
        except (PersistenceError, RuntimeError, psycopg.Error):
            logging.getLogger("hermes_state").warning("compression lock release failed", exc_info=True)

    def get_compression_lock_holder(self, *, session_id):
        import time
        if not str(session_id):
            return None
        with self.store._read() as connection:
            row=connection.execute("SELECT holder FROM compression_locks WHERE session_id=%s AND expires_at>=%s",(str(session_id),time.time())).fetchone()
        return row["holder"] if row else None

    def increment_hygiene_failure_streak(self, *, session_key):
        key = str(session_key)
        if not key:
            return 1
        with self.store._write() as connection:
            row = connection.execute(
                "INSERT INTO gateway_hygiene_state(session_key,failure_streak) VALUES(%s,1) "
                "ON CONFLICT(session_key) DO UPDATE SET failure_streak=gateway_hygiene_state.failure_streak+1 "
                "RETURNING failure_streak", (key,),
            ).fetchone()
        return int(row["failure_streak"])

    def reset_hygiene_failure_streak(self, *, session_key):
        key = str(session_key)
        if not key:
            return
        with self.store._write() as connection:
            connection.execute("DELETE FROM gateway_hygiene_state WHERE session_key=%s", (key,))

    def _require_handoff_settled(self, connection, session_id):
        import time
        from persistence import AuthorityRefusal
        from persistence.core.errors import HandoffUnsettled

        sid = str(session_id)
        if connection.execute("SELECT 1 FROM sessions WHERE id=%s", (sid,)).fetchone() is None:
            return
        lineage = self.store.sessions._lineage_ids(connection, sid)
        try:
            self.store.runtime._require_idle(connection, lineage)
        except AuthorityRefusal as exc:
            if exc.reason in ("unknown_execution", "session_busy"):
                raise HandoffUnsettled(exc.reason) from None
            raise
        args = (lineage, time.time())
        if connection.execute(
            "SELECT 1 FROM session_turn_leases WHERE session_id=ANY(%s) AND expires_at>%s LIMIT 1", args,
        ).fetchone() is not None:
            raise HandoffUnsettled("session_busy")
        if connection.execute(
            "SELECT 1 FROM compression_locks WHERE session_id=ANY(%s) AND expires_at>%s LIMIT 1", args,
        ).fetchone() is not None:
            raise HandoffUnsettled("session_busy")

    def request_handoff(self, *, session_id, platform, require_settled=False):
        sid = str(session_id)
        with self.store._write() as connection:
            if require_settled:
                self._require_handoff_settled(connection, sid)
            row = connection.execute(
                "UPDATE sessions SET handoff_state='pending',handoff_platform=%s,handoff_error=NULL "
                "WHERE id=%s AND (handoff_state IS NULL OR handoff_state IN ('completed','failed')) "
                "RETURNING id", (platform, sid),
            ).fetchone()
        return row is not None

    def check_handoff_settled(self, *, session_id):
        with self.store._write() as connection:
            self._require_handoff_settled(connection, session_id)

    def claim_handoff(self, *, session_id):
        with self.store._write() as connection:
            row = connection.execute(
                "UPDATE sessions SET handoff_state='running' WHERE id=%s AND handoff_state='pending' "
                "RETURNING id", (str(session_id),),
            ).fetchone()
        return row is not None

    def complete_handoff(self, *, session_id):
        with self.store._write() as connection:
            connection.execute(
                "UPDATE sessions SET handoff_state='completed',handoff_error=NULL WHERE id=%s",
                (str(session_id),),
            )

    def fail_handoff(self, *, session_id, error, only_states=None):
        states = tuple(str(state) for state in only_states) if only_states else ()
        query = "UPDATE sessions SET handoff_state='failed',handoff_error=%s WHERE id=%s"
        params = [str(error)[:500], str(session_id)]
        if states:
            query += " AND handoff_state=ANY(%s)"
            params.append(list(states))
        with self.store._write() as connection:
            row = connection.execute(query + " RETURNING id", params).fetchone()
        return row is not None

    def reclaim_stale_running_handoffs(self, *, error):
        import logging
        from persistence import SessionId

        try:
            with self.store._write() as connection:
                rows = connection.execute(
                    "UPDATE sessions SET handoff_state='failed',handoff_error=%s "
                    "WHERE handoff_state='running' RETURNING id", (str(error)[:500],),
                ).fetchall()
        except Exception:
            logging.getLogger("hermes_state").warning(
                "reclaim_stale_running_handoffs failed; stranded 'running' handoff rows were left in place",
                exc_info=True,
            )
            return ()
        return tuple(SessionId(row["id"]) for row in rows)

    def get_handoff(self, *, session_id):
        from persistence.authority.coordination import HandoffState, HandoffStatus

        try:
            with self.store._read() as connection:
                row = connection.execute(
                    "SELECT handoff_state,handoff_platform,handoff_error FROM sessions WHERE id=%s",
                    (str(session_id),),
                ).fetchone()
        except Exception:
            return None
        if row is None or row["handoff_state"] is None:
            return None
        return HandoffState(
            state=HandoffStatus(row["handoff_state"]), platform=row["handoff_platform"], error=row["handoff_error"],
        )

    def list_pending_handoffs(self):
        from persistence import SessionId
        from persistence.authority.coordination import PendingHandoff

        try:
            with self.store._read() as connection:
                rows = connection.execute(
                    "SELECT id,handoff_platform,title,started_at FROM sessions "
                    "WHERE handoff_state='pending' ORDER BY started_at ASC",
                ).fetchall()
        except Exception:
            return ()
        return tuple(
            PendingHandoff(session_id=SessionId(row["id"]), platform=row["handoff_platform"],
                           title=row["title"], started_at=float(row["started_at"]))
            for row in rows
        )

    def has_pending_handoffs(self):
        with self.store._read() as connection:
            return connection.execute(
                "SELECT 1 FROM sessions WHERE handoff_state='pending' LIMIT 1",
            ).fetchone() is not None

    def record_delegation_dispatch(self, *, delegation_id, origin_session, origin_ui_session_id,
                                   parent_session_id, dispatched_at, owner, task, origin_session_id=""):
        import time
        with self.store._write() as connection:
            connection.execute(
                "INSERT INTO async_delegations(delegation_id,origin_session,origin_ui_session_id,parent_session_id,state,dispatched_at,updated_at,delivery_state,delivery_attempts,owner_pid,owner_started_at,task_json,origin_session_id) "
                "VALUES(%s,%s,%s,%s,'running',%s,%s,'pending',0,%s,%s,%s,%s) ON CONFLICT(delegation_id) DO UPDATE SET "
                "origin_session=EXCLUDED.origin_session,origin_ui_session_id=EXCLUDED.origin_ui_session_id,parent_session_id=EXCLUDED.parent_session_id,state='running',dispatched_at=EXCLUDED.dispatched_at,updated_at=EXCLUDED.updated_at,completed_at=NULL,delivery_state='pending',delivery_attempts=0,owner_pid=EXCLUDED.owner_pid,owner_started_at=EXCLUDED.owner_started_at,task_json=EXCLUDED.task_json,origin_session_id=EXCLUDED.origin_session_id,event_json=NULL,result_json=NULL,delivered_at=NULL,delivery_claim=NULL,delivery_claimed_at=NULL",
                (str(delegation_id), origin_session, origin_ui_session_id, None if parent_session_id is None else str(parent_session_id),
                 dispatched_at, time.time(), owner.pid, owner.started_at, json.dumps(task), origin_session_id),
            )

    def record_delegation_completion(self, *, delegation_id, state, completed_at, event, result, delivery="pending"):
        from persistence.authority.coordination import COMPLETION_DELIVERIES
        from persistence import AuthorityRefusal
        if delivery not in COMPLETION_DELIVERIES:
            raise AuthorityRefusal("invalid_params")
        import time
        with self.store._write() as connection:
            connection.execute("UPDATE async_delegations SET state=%s,completed_at=%s,updated_at=%s,event_json=%s,result_json=%s,delivery_state=%s WHERE delegation_id=%s",
                               (state, completed_at, time.time(), json.dumps(event), json.dumps(result), delivery, str(delegation_id)))

    def record_unit_child(self, *, delegation_id, entry):
        import time
        with self.store._write() as connection:
            row=connection.execute("SELECT result_json FROM async_delegations WHERE delegation_id=%s AND state='running' FOR UPDATE",(str(delegation_id),)).fetchone()
            if row is None: return
            partial=json.loads(row["result_json"]) if row["result_json"] else {}
            results=[item for item in partial.get("results",[]) if item.get("task_index")!=entry.get("task_index")]
            results.append(dict(entry))
            connection.execute("UPDATE async_delegations SET result_json=%s,updated_at=%s WHERE delegation_id=%s AND state='running'",(json.dumps({"results":results,"partial":True}),time.time(),str(delegation_id)))

    def recover_abandoned_delegations(self, *, recoveries, subagent_recoveries=(), limits=None):
        import time
        now=time.time(); recovered=0
        with self.store._write() as connection:
            for recovery in subagent_recoveries:
                current=connection.execute("SELECT state,owner_pid,owner_started_at FROM resumable_subagents WHERE subagent_id=%s FOR UPDATE",(recovery.subagent_id,)).fetchone()
                if current is None or current['state'] not in ('running','claimed') or (current['owner_pid'],current['owner_started_at'])!=(recovery.owner_pid,recovery.owner_started_at):continue
                from persistence.core.canonical import canonical_json
                doc={k:v for k,v in recovery.write.document.items() if k not in {'state','stop_cause','auto_claim','auto_cancel'}}
                connection.execute("UPDATE resumable_subagents SET state=%s,pinned=%s,stop_cause=%s,owner_pid=%s,owner_started_at=%s,record_json=%s,updated_at=%s,expires_at=%s WHERE subagent_id=%s",(str(recovery.write.state),recovery.write.pinned,recovery.write.stop_cause,recovery.write.owner_pid,recovery.write.owner_started_at,canonical_json(doc),now,recovery.write.expires_at,recovery.subagent_id))
                if limits is not None:self._apply_subagent_limits(connection,limits,now)
            for recovery in recoveries:
                row=connection.execute("UPDATE async_delegations SET state='unknown',completed_at=%s,updated_at=%s,event_json=%s,result_json=%s,delivery_state=%s WHERE delegation_id=%s AND state=%s AND updated_at=%s RETURNING delegation_id",
                    (recovery.completed_at,now,json.dumps(recovery.event),json.dumps(recovery.result),recovery.delivery,str(recovery.delegation_id),recovery.expected_state,recovery.expected_updated_at)).fetchone()
                recovered+=int(row is not None)
        return recovered

    def prune_delegation_ledger(self):
        import time
        from persistence.authority.coordination import DELEGATION_RETENTION_SECONDS, DELEGATION_MAX_RETAINED_TERMINAL, DELEGATION_MAX_DURABLE_PENDING
        cutoff=time.time()-DELEGATION_RETENTION_SECONDS
        with self.store._write() as connection:
            connection.execute("DELETE FROM async_delegations WHERE delivery_state='delivered' AND updated_at<%s",(cutoff,))
            terminal=connection.execute("SELECT count(*) AS n FROM async_delegations WHERE state<>'running'").fetchone()["n"]
            if terminal>DELEGATION_MAX_RETAINED_TERMINAL:
                connection.execute("DELETE FROM async_delegations WHERE delegation_id IN (SELECT delegation_id FROM async_delegations WHERE state<>'running' ORDER BY CASE delivery_state WHEN 'delivered' THEN 0 ELSE 1 END,updated_at ASC LIMIT %s)",(terminal-DELEGATION_MAX_RETAINED_TERMINAL,))
            pending=connection.execute("SELECT count(*) AS n FROM async_delegations WHERE state<>'running' AND delivery_state='pending'").fetchone()["n"]
            if pending>DELEGATION_MAX_DURABLE_PENDING:
                connection.execute("DELETE FROM async_delegations WHERE delegation_id IN (SELECT delegation_id FROM async_delegations WHERE state<>'running' AND delivery_state='pending' ORDER BY updated_at ASC LIMIT %s)",(pending-DELEGATION_MAX_DURABLE_PENDING,))

    def has_replayable_completions(self):
        with self.store._read() as connection:
            return connection.execute("SELECT 1 FROM async_delegations WHERE state<>'running' AND delivery_state='pending' AND event_json IS NOT NULL LIMIT 1").fetchone() is not None

    @staticmethod
    def _pending(row):
        from persistence import DelegationId
        from persistence.authority.coordination import PendingCompletion
        event = row["event_json"]
        event = json.loads(event) if isinstance(event, str) else event
        return PendingCompletion(delegation_id=DelegationId(row["delegation_id"]), event=event,
                                 completed_at=row["completed_at"], dispatched_at=row["dispatched_at"])

    def take_replayable_completions(self):
        import time
        from persistence.authority.coordination import DELEGATION_REPLAY_MAX_AGE_SECONDS
        now = time.time()
        with self.store._write() as connection:
            rows = connection.execute("SELECT delegation_id,event_json,completed_at,dispatched_at FROM async_delegations "
                                      "WHERE state<>'running' AND delivery_state='pending' AND event_json IS NOT NULL "
                                      "ORDER BY completed_at,delegation_id").fetchall()
            result = []
            for row in rows:
                basis = row["completed_at"] or row["dispatched_at"]
                if basis and now - basis > DELEGATION_REPLAY_MAX_AGE_SECONDS:
                    connection.execute("UPDATE async_delegations SET delivery_state='dropped',delivery_claim=NULL,delivery_claimed_at=NULL,updated_at=%s WHERE delegation_id=%s AND delivery_state='pending'", (now,row["delegation_id"]))
                else:
                    result.append(self._pending(row))
        return tuple(result)

    def list_orphan_completions(self, *, now):
        from persistence import DelegationId
        from persistence.authority.coordination import DELEGATION_ORPHAN_STALE_SECONDS, DELEGATION_CLAIM_STALE_SECONDS, OrphanCompletion, RecordedOwner
        with self.store._read() as connection:
            rows = connection.execute("SELECT delegation_id,owner_pid,owner_started_at,updated_at FROM async_delegations "
                                      "WHERE state<>'running' AND delivery_state='pending' AND event_json IS NOT NULL "
                                      "AND updated_at<%s AND (delivery_claim IS NULL OR delivery_claimed_at<%s) "
                                      "ORDER BY completed_at,delegation_id", (now-DELEGATION_ORPHAN_STALE_SECONDS,now-DELEGATION_CLAIM_STALE_SECONDS)).fetchall()
        return tuple(OrphanCompletion(delegation_id=DelegationId(r["delegation_id"]), owner=RecordedOwner(pid=r["owner_pid"],started_at=r["owner_started_at"]),updated_at=r["updated_at"]) for r in rows)

    def list_orphan_completion_owners(self, *, now):
        from persistence.authority.coordination import DELEGATION_ORPHAN_STALE_SECONDS, DELEGATION_CLAIM_STALE_SECONDS, RecordedOwner
        with self.store._read() as connection:
            rows=connection.execute("SELECT DISTINCT owner_pid,owner_started_at FROM async_delegations WHERE state<>'running' AND delivery_state='pending' AND event_json IS NOT NULL AND updated_at<%s AND (delivery_claim IS NULL OR delivery_claimed_at<%s)",(now-DELEGATION_ORPHAN_STALE_SECONDS,now-DELEGATION_CLAIM_STALE_SECONDS)).fetchall()
        return frozenset(RecordedOwner(pid=r["owner_pid"],started_at=r["owner_started_at"]) for r in rows)

    def list_orphan_completion_offers(self, *, now, exclude_ids=frozenset(), dead_owners, lost_ids=frozenset()):
        from persistence.authority.coordination import DELEGATION_ORPHAN_STALE_SECONDS, DELEGATION_CLAIM_STALE_SECONDS, DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_REPLAY_MAX_AGE_SECONDS, RecordedOwner
        with self.store._read() as connection:
            rows=connection.execute("SELECT delegation_id,event_json,completed_at,dispatched_at,owner_pid,owner_started_at,delivery_attempts FROM async_delegations WHERE state<>'running' AND delivery_state='pending' AND event_json IS NOT NULL AND updated_at<%s AND (delivery_claim IS NULL OR delivery_claimed_at<%s) ORDER BY completed_at,delegation_id",(now-DELEGATION_ORPHAN_STALE_SECONDS,now-DELEGATION_CLAIM_STALE_SECONDS)).fetchall()
        result=[]
        for row in rows:
            did=row["delegation_id"]
            basis=row["completed_at"] or row["dispatched_at"]
            owner=RecordedOwner(pid=row["owner_pid"],started_at=row["owner_started_at"])
            if not (did in lost_ids or (did not in exclude_ids and owner in dead_owners)) or row["delivery_attempts"]>=DELEGATION_MAX_DELIVERY_ATTEMPTS:
                continue
            if basis and now-basis>DELEGATION_REPLAY_MAX_AGE_SECONDS: continue
            result.append(self._pending(row))
        return tuple(result)

    def sweep_orphaned_completions(self, *, now, exclude_ids=frozenset(), dead_owners, lost_ids=frozenset()):
        from persistence.authority.coordination import DELEGATION_ORPHAN_STALE_SECONDS, DELEGATION_CLAIM_STALE_SECONDS, DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_REPLAY_MAX_AGE_SECONDS, RecordedOwner
        with self.store._write() as connection:
            rows=connection.execute("SELECT delegation_id,event_json,completed_at,dispatched_at,owner_pid,owner_started_at,delivery_attempts FROM async_delegations WHERE state<>'running' AND delivery_state='pending' AND event_json IS NOT NULL AND updated_at<%s AND (delivery_claim IS NULL OR delivery_claimed_at<%s) ORDER BY completed_at,delegation_id FOR UPDATE",(now-DELEGATION_ORPHAN_STALE_SECONDS,now-DELEGATION_CLAIM_STALE_SECONDS)).fetchall()
            offered=[]
            for row in rows:
                did=row["delegation_id"]; owner=RecordedOwner(pid=row["owner_pid"],started_at=row["owner_started_at"])
                if did not in lost_ids and (did in exclude_ids or owner not in dead_owners): continue
                if row["delivery_attempts"]>=DELEGATION_MAX_DELIVERY_ATTEMPTS:
                    connection.execute("UPDATE async_delegations SET delivery_state='dropped',delivery_claim=NULL,delivery_claimed_at=NULL,updated_at=%s WHERE delegation_id=%s",(now,did)); continue
                basis=row["completed_at"] or row["dispatched_at"]
                if basis and now-basis>DELEGATION_REPLAY_MAX_AGE_SECONDS:
                    connection.execute("UPDATE async_delegations SET delivery_state='dropped',delivery_claim=NULL,delivery_claimed_at=NULL,updated_at=%s WHERE delegation_id=%s",(now,did)); continue
                offered.append(self._pending(row))
        return tuple(offered)

    def get_admitted_completion(self, *, delegation_id):
        import time
        from persistence.authority.coordination import DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_REPLAY_MAX_AGE_SECONDS
        with self.store._read() as connection:
            row = connection.execute("SELECT delegation_id,event_json,completed_at,dispatched_at,delivery_attempts FROM async_delegations WHERE delegation_id=%s AND delivery_state='delivered' AND event_json IS NOT NULL", (str(delegation_id),)).fetchone()
        if row is None or row["delivery_attempts"] >= DELEGATION_MAX_DELIVERY_ATTEMPTS:
            return None
        basis = row["completed_at"] or row["dispatched_at"]
        if basis and time.time()-basis > DELEGATION_REPLAY_MAX_AGE_SECONDS:
            return None
        return self._pending(row)

    def reopen_admitted_completion(self, *, delegation_id):
        import time
        from persistence.authority.coordination import DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_REPLAY_MAX_AGE_SECONDS
        now=time.time()
        with self.store._write() as connection:
            connection.execute("UPDATE async_delegations SET delivery_state='dropped',updated_at=%s WHERE delegation_id=%s AND delivery_state='delivered' AND delivery_attempts>=%s",(now,str(delegation_id),DELEGATION_MAX_DELIVERY_ATTEMPTS))
            connection.execute("UPDATE async_delegations SET delivery_state='dropped',updated_at=%s WHERE delegation_id=%s AND delivery_state='delivered' AND COALESCE(completed_at,dispatched_at)>0 AND %s-COALESCE(completed_at,dispatched_at)>%s",(now,str(delegation_id),now,DELEGATION_REPLAY_MAX_AGE_SECONDS))
        pending = self.get_admitted_completion(delegation_id=delegation_id)
        if pending is None:
            return None
        with self.store._write() as connection:
            row = connection.execute("UPDATE async_delegations SET delivery_state='pending',delivered_at=NULL,updated_at=%s WHERE delegation_id=%s AND delivery_state='delivered' AND event_json IS NOT NULL AND delivery_attempts<%s RETURNING delegation_id",(now,str(delegation_id),DELEGATION_MAX_DELIVERY_ATTEMPTS)).fetchone()
        return pending if row is not None else None

    def delete_unscheduled_delegation(self, *, delegation_id):
        with self.store._write() as connection:
            connection.execute("DELETE FROM async_delegations WHERE delegation_id=%s", (str(delegation_id),))

    def get_delegation(self, *, delegation_id):
        from persistence.authority.coordination import DelegationRecord, DeliveryState
        with self.store._read() as connection:
            row=connection.execute("SELECT origin_session,state,dispatched_at,completed_at,result_json,delivery_state,delivery_attempts,origin_session_id FROM async_delegations WHERE delegation_id=%s",(str(delegation_id),)).fetchone()
        if row is None: return None
        return DelegationRecord(delegation_id=delegation_id,origin_session=row["origin_session"],state=row["state"],dispatched_at=row["dispatched_at"],completed_at=row["completed_at"],result=json.loads(row["result_json"]) if row["result_json"] else None,delivery_state=DeliveryState(row["delivery_state"]),delivery_attempts=row["delivery_attempts"],origin_session_id=row["origin_session_id"])

    def list_inflight_delegations(self):
        from persistence import SessionId, DelegationId
        from persistence.authority.coordination import InflightDelegation
        with self.store._read() as connection:
            rows=connection.execute("SELECT delegation_id,origin_session,origin_ui_session_id,parent_session_id,dispatched_at,owner_pid,owner_started_at,task_json,origin_session_id,result_json,state,updated_at FROM async_delegations WHERE state='running' ORDER BY dispatched_at,delegation_id").fetchall()
        return tuple(InflightDelegation(delegation_id=DelegationId(row["delegation_id"]),origin_session=row["origin_session"],origin_ui_session_id=row["origin_ui_session_id"],parent_session_id=None if row["parent_session_id"] is None else SessionId(row["parent_session_id"]),dispatched_at=row["dispatched_at"],owner_pid=row["owner_pid"],owner_started_at=row["owner_started_at"],task=json.loads(row["task_json"]),origin_session_id=row["origin_session_id"],result=json.loads(row["result_json"]) if row["result_json"] else None,state=row["state"],updated_at=row["updated_at"]) for row in rows)

    def list_finished_delegations(self, *, origin_ui_session_id="", parent_session_id="", limit=20, now=None):
        from persistence.authority.coordination import DELEGATION_FAILURE_WINDOW_SECONDS, FinishedDelegationRow
        from persistence import DelegationId
        selectors = [(name, value) for name, value in (("origin_ui_session_id", origin_ui_session_id), ("parent_session_id", parent_session_id)) if value]
        if not selectors:
            return ()
        import time
        cutoff = (time.time() if now is None else now) - DELEGATION_FAILURE_WINDOW_SECONDS
        where = " OR ".join(f"{name}=%s" for name, _ in selectors)
        with self.store._read() as connection:
            rows = connection.execute(
                f"SELECT delegation_id,state,dispatched_at,completed_at,task_json,result_json FROM async_delegations "
                f"WHERE ({where}) AND state<>'running' AND completed_at >= %s ORDER BY completed_at DESC LIMIT %s",
                (*[value for _, value in selectors], cutoff, limit),
            ).fetchall()
        def obj(raw):
            if isinstance(raw, str):
                try: raw = json.loads(raw)
                except (TypeError, ValueError): return {}
            return raw if isinstance(raw, dict) else {}
        return tuple(FinishedDelegationRow(delegation_id=DelegationId(row["delegation_id"]), state=row["state"],
                                           dispatched_at=row["dispatched_at"], completed_at=row["completed_at"],
                                           task=obj(row["task_json"]), result=obj(row["result_json"])) for row in rows)

    def mark_delegation_delivered(self, *, delegation_id):
        import time
        now=time.time()
        with self.store._write() as connection:
            row=connection.execute("UPDATE async_delegations SET delivery_state='delivered',delivered_at=%s,updated_at=%s WHERE delegation_id=%s AND delivery_state!='delivered' RETURNING delegation_id",(now,now,str(delegation_id))).fetchone()
        return row is not None

    def claim_delivery(self, *, delegation_id, claim_id):
        import time
        from persistence.authority.coordination import DELEGATION_CLAIM_STALE_SECONDS
        import time
        now=time.time()
        with self.store._write() as connection:
            exists=connection.execute("SELECT delivery_state FROM async_delegations WHERE delegation_id=%s",(str(delegation_id),)).fetchone()
            if exists is None: return True
            row=connection.execute("UPDATE async_delegations SET delivery_claim=%s,delivery_claimed_at=%s,delivery_attempts=delivery_attempts+1,updated_at=%s WHERE delegation_id=%s AND delivery_state='pending' AND (delivery_claim IS NULL OR delivery_claimed_at<%s) RETURNING delegation_id",(claim_id,now,now,str(delegation_id),now-DELEGATION_CLAIM_STALE_SECONDS)).fetchone()
        return row is not None

    def release_delivery(self, *, delegation_id, claim_id):
        import time
        from persistence.authority.coordination import DELEGATION_MAX_DELIVERY_ATTEMPTS
        now=time.time()
        with self.store._write() as connection:
            row=connection.execute("UPDATE async_delegations SET delivery_state=CASE WHEN delivery_attempts>=%s THEN 'dropped' ELSE delivery_state END,delivery_claim=NULL,delivery_claimed_at=NULL,updated_at=%s WHERE delegation_id=%s AND delivery_state='pending' AND delivery_claim=%s RETURNING delegation_id",(DELEGATION_MAX_DELIVERY_ATTEMPTS,now,str(delegation_id),claim_id)).fetchone()
        return row is not None

    def defer_delivery(self, *, delegation_id, claim_id):
        import time
        with self.store._write() as connection:
            row=connection.execute("UPDATE async_delegations SET delivery_claim=NULL,delivery_claimed_at=NULL,delivery_attempts=GREATEST(0,delivery_attempts-1),updated_at=%s WHERE delegation_id=%s AND delivery_state='pending' AND delivery_claim=%s RETURNING delegation_id",(time.time(),str(delegation_id),claim_id)).fetchone()
        return row is not None

    def drop_delivery(self, *, delegation_id, claim_id):
        import time
        with self.store._write() as connection:
            row=connection.execute("UPDATE async_delegations SET delivery_state='dropped',delivery_claim=NULL,delivery_claimed_at=NULL,updated_at=%s WHERE delegation_id=%s AND delivery_state='pending' AND delivery_claim=%s RETURNING delegation_id",(time.time(),str(delegation_id),claim_id)).fetchone()
        return row is not None

    def complete_delivery(self, *, delegation_id, claim_id):
        import time
        now=time.time()
        with self.store._write() as connection:
            row=connection.execute("UPDATE async_delegations SET delivery_state='delivered',delivered_at=%s,updated_at=%s,delivery_claim=NULL,delivery_claimed_at=NULL WHERE delegation_id=%s AND delivery_state='pending' AND delivery_claim=%s RETURNING delegation_id",(now,now,str(delegation_id),claim_id)).fetchone()
        return row is not None

    @staticmethod
    def _subagent_record(row):
        from persistence.authority.subagents import SubagentRecord, SubagentState
        raw=row['record_json']
        raw=json.loads(raw) if isinstance(raw,str) else raw
        return SubagentRecord(subagent_id=row['subagent_id'],state=SubagentState(row['state']),pinned=bool(row['pinned']),
                              stop_cause=row['stop_cause'],owner_pid=row['owner_pid'],owner_started_at=row['owner_started_at'],
                              document=raw or {},created_at=float(row['created_at']),updated_at=float(row['updated_at']),expires_at=row['expires_at'])

    def get_subagent(self, *, subagent_id):
        with self.store._read() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s",(subagent_id,)).fetchone()
        return None if row is None else self._subagent_record(row)

    def list_inflight_subagents(self):
        with self.store._read() as connection:
            rows=connection.execute("SELECT * FROM resumable_subagents WHERE state IN ('running','claimed')").fetchall()
        return tuple(self._subagent_record(row) for row in rows)

    def list_continuable_subagents(self, *, unit_id):
        with self.store._read() as connection:
            rows=connection.execute("SELECT subagent_id FROM resumable_subagents WHERE state='resumable' AND COALESCE(record_json::jsonb->>'unit_id',record_json::jsonb->>'delegation_id')=%s ORDER BY created_at",(unit_id,)).fetchall()
        return tuple(row['subagent_id'] for row in rows)

    def list_pinned_subagents(self, *, max_resumable, now=None):
        import time
        now=time.time() if now is None else now
        try:
            with self.store._read() as connection:
                rows=connection.execute("SELECT * FROM resumable_subagents WHERE pinned AND state IN ('resumable','superseded','running','claimed') AND (expires_at IS NULL OR expires_at>%s) ORDER BY updated_at DESC LIMIT %s",(now,max(max_resumable,0))).fetchall()
        except Exception:
            return ()
        return tuple(self._subagent_record(row) for row in rows)

    def list_auto_resume_candidates(self, *, owed_only=False):
        condition="(state='resumable' OR (state='expired' AND COALESCE(record_json::jsonb->>'auto_promised','false')='true' AND record_json::jsonb->>'auto_gave_up' IS NULL))"
        if owed_only: condition += " AND COALESCE(record_json::jsonb->>'auto_promised','false')='true' AND record_json::jsonb->>'auto_gave_up' IS NULL"
        with self.store._read() as connection:
            rows=connection.execute("SELECT * FROM resumable_subagents WHERE "+condition+" ORDER BY updated_at").fetchall()
        return tuple(self._subagent_record(row) for row in rows)

    def has_owed_subagents(self):
        with self.store._read() as connection:
            return connection.execute("SELECT 1 FROM resumable_subagents WHERE state IN ('resumable','expired') AND COALESCE(record_json::jsonb->>'auto_promised','false')='true' AND record_json::jsonb->>'auto_gave_up' IS NULL LIMIT 1").fetchone() is not None

    def list_waiting_subagents(self, *, now=None):
        import time
        now=time.time() if now is None else now
        with self.store._read() as connection:
            rows=connection.execute("SELECT * FROM resumable_subagents WHERE state='resumable' AND COALESCE(record_json::jsonb->>'auto_promised','false')='true' AND record_json::jsonb->>'auto_gave_up' IS NULL AND (expires_at IS NULL OR expires_at>%s)",(now,)).fetchall()
        return tuple(self._subagent_record(row) for row in rows)

    def subagent_parent_superseded(self, *, parent_session_id):
        with self.store._read() as connection:
            return self._subagent_superseded(connection, parent_session_id)

    @staticmethod
    def _subagent_superseded(connection, parent_session_id):
        from persistence.authority.subagents import parent_superseded_note
        sid=str(parent_session_id)
        tip=None; current=sid; seen=set()
        for _ in range(128):
            if current in seen: break
            seen.add(current)
            tip=connection.execute("SELECT ended_at,end_reason FROM sessions WHERE id=%s",(current,)).fetchone()
            if tip is None or tip['end_reason']!='compression': break
            child=connection.execute("SELECT id FROM sessions WHERE parent_session_id=%s AND model_config->>'_branched_from' IS NULL AND model_config->>'_delegate_from' IS NULL AND lineage_kind NOT IN ('reset','branch','delegate') AND COALESCE(source,'')<>'tool' ORDER BY started_at DESC,id DESC LIMIT 1",(current,)).fetchone()
            if child is None: break
            current=child['id']
        if tip is None:return parent_superseded_note(None,tip_exists=False)
        return parent_superseded_note(tip['end_reason'] if tip['ended_at'] is not None else None,tip_exists=True)

    def get_delegation_route(self, *, delegation_id):
        from persistence.authority.subagents import DelegationRoute
        with self.store._read() as connection:
            row=connection.execute("SELECT origin_session,origin_ui_session_id,parent_session_id,origin_session_id,task_json,result_json,dispatched_at,updated_at FROM async_delegations WHERE delegation_id=%s",(str(delegation_id),)).fetchone()
        if row is None:return None
        from persistence import DelegationId
        return DelegationRoute(delegation_id=DelegationId(str(delegation_id)),origin_session=row['origin_session'],origin_ui_session_id=row['origin_ui_session_id'],parent_session_id=row['parent_session_id'],origin_session_id=row['origin_session_id'] or '',task=json.loads(row['task_json']) if row['task_json'] else None,result=json.loads(row['result_json']) if row['result_json'] else None,dispatched_at=row['dispatched_at'],updated_at=row['updated_at'])

    def checkpoint_subagent(self, *, subagent_id,cwd,repo_baselines,now=None):
        import time
        from persistence.core.canonical import canonical_json
        now=time.time() if now is None else now
        with self.store._write() as connection:
            row=connection.execute("SELECT record_json FROM resumable_subagents WHERE subagent_id=%s AND state='running' FOR UPDATE",(subagent_id,)).fetchone()
            if row is None:return False
            document=json.loads(row['record_json'] or '{}'); document.update(cwd=cwd,repo_baselines=dict(repo_baselines))
            connection.execute("UPDATE resumable_subagents SET record_json=%s,updated_at=%s WHERE subagent_id=%s AND state='running'",(canonical_json(document),now,subagent_id))
        return True

    def mark_subagents_gateway_shutdown(self, *, owner_pid):
        from persistence.authority.subagents import GATEWAY_SHUTDOWN
        with self.store._write() as connection:
            row=connection.execute("UPDATE resumable_subagents SET stop_cause=%s WHERE state='running' AND owner_pid=%s RETURNING subagent_id",(GATEWAY_SHUTDOWN,owner_pid)).fetchall()
        return len(row)

    def apply_subagent_limits(self, *, limits, subagent_id=None, now=None):
        import time
        now=time.time() if now is None else now
        with self.store._write() as connection:
            self._apply_subagent_limits(connection,limits,now)
            row=None if subagent_id is None else connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s",(subagent_id,)).fetchone()
        return None if row is None else self._subagent_record(row)

    @staticmethod
    def _subagent_update(connection, sid, *, document=None, state=None, pinned=None, stop_cause=None,
                         owner_pid=None, owner_started_at=None, updated_at=None):
        from persistence.core.canonical import canonical_json
        row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s FOR UPDATE",(sid,)).fetchone()
        if row is None:return None
        doc=json.loads(row['record_json'] or '{}') if document is None else document
        connection.execute("UPDATE resumable_subagents SET record_json=%s,state=%s,pinned=%s,stop_cause=%s,owner_pid=%s,owner_started_at=%s,updated_at=%s WHERE subagent_id=%s",(canonical_json(doc),state or row['state'],row['pinned'] if pinned is None else pinned,row['stop_cause'] if stop_cause is None else stop_cause,row['owner_pid'] if owner_pid is None else owner_pid,row['owner_started_at'] if owner_started_at is None else owner_started_at,row['updated_at'] if updated_at is None else updated_at,sid))
        return row,doc

    def claim_subagent(self, *, subagent_id, expected_state, owner_pid, owner_started_at, now=None):
        import time
        from persistence.authority.subagents import SubagentState
        at=time.time() if now is None else now
        with self.store._write() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s AND state=%s FOR UPDATE",(subagent_id,SubagentState(expected_state).value)).fetchone()
            if row is None:return False
            doc=json.loads(row['record_json'] or '{}'); doc['auto_promised']=False
            from persistence.core.canonical import canonical_json
            connection.execute("UPDATE resumable_subagents SET state='claimed',owner_pid=%s,owner_started_at=%s,updated_at=%s,record_json=%s WHERE subagent_id=%s",(owner_pid,owner_started_at,at,canonical_json(doc),subagent_id))
        return True

    def hand_back_subagent(self, *, subagent_id,state,promised=None,owner_pid=None):
        import time
        from persistence.authority.subagents import SubagentState
        target=SubagentState(state).value
        with self.store._write() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s AND state='claimed'"+(" AND owner_pid=%s" if owner_pid is not None else "")+" FOR UPDATE",(subagent_id,owner_pid) if owner_pid is not None else (subagent_id,)).fetchone()
            if row is None:return
            doc=json.loads(row['record_json'] or '{}'); cancel=doc.get('auto_cancel') or {}
            pinned=bool(row['pinned'])
            if cancel.get('state'):
                promised=False
                if target=='resumable':
                    target=cancel['state']; doc['auto_note']=cancel.get('note')
                    if target=='stopped':pinned=False
            if promised is not None:doc['auto_promised']=bool(promised)
            doc.pop('auto_claim',None);doc.pop('auto_cancel',None)
            self._subagent_update(connection,subagent_id,document=doc,state=target,pinned=pinned)

    def note_subagent(self, *, subagent_id,note,state=None,from_states=("resumable",),unpin=False,unstarted_claim=False,now=None):
        import time
        from persistence.authority.subagents import SubagentState
        at=time.time() if now is None else now; allowed={SubagentState(s).value for s in from_states}
        with self.store._write() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s FOR UPDATE",(subagent_id,)).fetchone()
            if row is None:return False
            doc=json.loads(row['record_json'] or '{}')
            eligible=row['state'] in allowed or (unstarted_claim and row['state']=='claimed' and 'auto_claim' in doc)
            if not eligible:return False
            doc['auto_note']=note
            target=SubagentState(state).value if state is not None else row['state']
            if state is not None and target in ('stopped','superseded'):doc['auto_promised']=False
            doc.pop('auto_claim',None)
            self._subagent_update(connection,subagent_id,document=doc,state=target,pinned=False if unpin else None,updated_at=at)
        return True

    def cancel_expired_subagent(self, *, subagent_id,note,now=None):
        import time
        at=time.time() if now is None else now
        with self.store._write() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s AND state='expired' FOR UPDATE",(subagent_id,)).fetchone()
            if row is None:return False
            doc=json.loads(row['record_json'] or '{}')
            if not doc.get('auto_promised') or doc.get('auto_gave_up') is not None:return False
            doc.update(auto_note=note,auto_promised=False)
            self._subagent_update(connection,subagent_id,document=doc,updated_at=at)
        return True

    def cancel_manual_subagent_claim(self, *, subagent_id,state,note,now=None):
        import time
        from persistence.authority.subagents import SubagentState
        at=time.time() if now is None else now
        with self.store._write() as connection:
            row=connection.execute("SELECT record_json FROM resumable_subagents WHERE subagent_id=%s AND state='claimed' FOR UPDATE",(subagent_id,)).fetchone()
            if row is None:return False
            doc=json.loads(row['record_json'] or '{}')
            if 'auto_claim' in doc:return False
            doc['auto_cancel']={'state':SubagentState(state).value,'note':note}
            self._subagent_update(connection,subagent_id,document=doc,updated_at=at)
        return True

    def settle_auto_refusal(self, *, subagent_id,kind,attempts,note,owner_pid):
        from persistence.authority.subagents import AutoRefusal
        with self.store._write() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s FOR UPDATE",(subagent_id,)).fetchone()
            if row is None:return
            doc=json.loads(row['record_json'] or '{}')
            if kind==AutoRefusal.CANCELLED:doc['auto_attempts']=attempts
            elif kind==AutoRefusal.TRANSIENT:doc.update(auto_attempts=attempts,auto_note=note)
            else:doc.update(auto_off=note,auto_note=note)
            doc.pop('auto_claim',None)
            target='resumable' if row['state']=='claimed' and row['owner_pid']==owner_pid else row['state']
            self._subagent_update(connection,subagent_id,document=doc,state=target)

    def claim_auto_resume(self, *, subagent_id,expected_attempts,parent_session_id,owner_pid,owner_started_at,now=None):
        import time
        from persistence.authority.subagents import AUTO_RESUME_MAX_ATTEMPTS,AutoResumeClaim,SubagentState
        from persistence.core.canonical import canonical_json
        at=time.time() if now is None else now; parent=str(parent_session_id)
        with self.store._write() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s FOR UPDATE",(subagent_id,)).fetchone()
            if row is None:return AutoResumeClaim(record=None,superseded=None)
            current=self._subagent_record(row); doc=dict(current.document); attempts=int(doc.get('auto_attempts') or 0)
            if current.state!=SubagentState.RESUMABLE or doc.get('auto_off') or not doc.get('auto_promised') or attempts!=expected_attempts or expected_attempts>=AUTO_RESUME_MAX_ATTEMPTS:
                return AutoResumeClaim(record=None,superseded=None)
            reason=self._subagent_superseded(connection,parent_session_id)
            if reason:
                doc.update(auto_note=reason,auto_promised=False); self._subagent_update(connection,subagent_id,document=doc,state='superseded',updated_at=at)
                return AutoResumeClaim(record=None,superseded=reason)
            doc.update(auto_attempts=expected_attempts+1,auto_last_at=at,auto_claim=parent)
            self._subagent_update(connection,subagent_id,document=doc,state='claimed',owner_pid=owner_pid,owner_started_at=owner_started_at,updated_at=at)
            latest=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s",(subagent_id,)).fetchone()
        return AutoResumeClaim(record=self._subagent_record(latest),superseded=None)

    def confirm_auto_start(self, *, subagent_id):
        from persistence.authority.subagents import AUTO_RESUME_CANCELLED
        from persistence.authority.subagents import SubagentState
        with self.store._write() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s FOR UPDATE",(subagent_id,)).fetchone()
            if row is None:return AUTO_RESUME_CANCELLED
            record=self._subagent_record(row)
            if record.state!=SubagentState.CLAIMED or not record.document.get('auto_claim'):return AUTO_RESUME_CANCELLED
            reason=self._subagent_superseded(connection,record.document['auto_claim'])
            if reason:
                doc=dict(record.document);doc.update(auto_note=reason,auto_promised=False);doc.pop('auto_claim',None)
                doc['auto_attempts']=max(int(doc.get('auto_attempts') or 1)-1,0)
                self._subagent_update(connection,subagent_id,document=doc,state='superseded',updated_at=__import__('time').time())
                return f"{AUTO_RESUME_CANCELLED}: {reason}"
        return None

    def start_auto_resumed_run(self, *, subagent_id,write,expected,owner_pid,now=None):
        import time
        from persistence.authority.subagents import AUTO_RESUME_CANCELLED,AutoStart,SubagentState
        from persistence.core.canonical import canonical_json
        at=time.time() if now is None else now
        with self.store._write() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s FOR UPDATE",(subagent_id,)).fetchone()
            current=None if row is None else self._subagent_record(row)
            if current is not None and current.state==SubagentState.CLAIMED and current.document.get('auto_claim') and current.owner_pid==owner_pid:
                reason=self._subagent_superseded(connection,current.document['auto_claim'])
                if not reason:
                    if current!=expected:return AutoStart(written=False,cancelled=None)
                    doc={k:v for k,v in write.document.items() if k not in {'state','stop_cause','auto_claim','auto_cancel'}}
                    connection.execute("UPDATE resumable_subagents SET state=%s,pinned=%s,stop_cause=%s,owner_pid=%s,owner_started_at=%s,record_json=%s,updated_at=%s,expires_at=%s WHERE subagent_id=%s",(SubagentState(write.state).value,write.pinned,write.stop_cause,write.owner_pid,write.owner_started_at,canonical_json(doc),at,write.expires_at,subagent_id))
                    return AutoStart(written=True,cancelled=None)
                doc=dict(current.document);doc.update(auto_note=reason,auto_promised=False);doc.pop('auto_claim',None);doc['auto_attempts']=max(int(doc.get('auto_attempts') or 1)-1,0)
                self._subagent_update(connection,subagent_id,document=doc,state='superseded',updated_at=at)
                return AutoStart(written=False,cancelled=f"{AUTO_RESUME_CANCELLED}: {reason}")
            if current is None or current.state not in (SubagentState.STOPPED,SubagentState.SUPERSEDED):
                state=current.state.value if current else 'gone'
                return AutoStart(written=False,cancelled=f"{AUTO_RESUME_CANCELLED}: the record moved ({state})")
            doc=dict(current.document);doc['auto_attempts']=max(int(doc.get('auto_attempts') or 1)-1,0)
            self._subagent_update(connection,subagent_id,document=doc,updated_at=at)
            reason=current.document.get('auto_note') or 'its parent stopped it'
            return AutoStart(written=False,cancelled=f"{AUTO_RESUME_CANCELLED}: {reason}")

    def give_up_auto_resume(self, *, subagent_id,reason,completion,now=None):
        import time
        from persistence.authority.subagents import GiveUpOutcome
        from persistence.core.canonical import canonical_json
        at=time.time() if now is None else now
        with self.store._write() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s FOR UPDATE",(subagent_id,)).fetchone()
            if row is None or row['state'] not in ('resumable','expired'):return GiveUpOutcome.NOT_OWED
            doc=json.loads(row['record_json'] or '{}')
            if not doc.get('auto_promised') or doc.get('auto_gave_up') is not None:return GiveUpOutcome.NOT_OWED
            if completion is not None:
                unit=connection.execute("SELECT updated_at FROM async_delegations WHERE delegation_id=%s FOR UPDATE",(str(completion.unit_id),)).fetchone()
                if unit is None:
                    outcome=GiveUpOutcome.NO_ROUTE
                elif unit['updated_at']!=completion.unit_updated_at:
                    return GiveUpOutcome.ROUTE_MOVED
                else: outcome=GiveUpOutcome.RECORDED
            else: outcome=GiveUpOutcome.NO_ROUTE
            doc.update(auto_gave_up=reason,auto_off=reason,auto_note=reason,auto_promised=False)
            self._subagent_update(connection,subagent_id,document=doc,updated_at=at)
            if outcome==GiveUpOutcome.RECORDED:
                evt=dict(completion.event); task={k:evt.get(k) for k in ('goal','goals','context','toolsets','role','model','is_batch')}
                connection.execute("INSERT INTO async_delegations(delegation_id,origin_session,origin_ui_session_id,parent_session_id,state,dispatched_at,completed_at,updated_at,event_json,result_json,delivery_state,delivery_attempts,owner_pid,owner_started_at,task_json,origin_session_id) VALUES(%s,%s,%s,%s,'failed',%s,%s,%s,%s,%s,'pending',0,%s,%s,%s,%s) ON CONFLICT(delegation_id) DO NOTHING",(evt['delegation_id'],evt.get('session_key') or '',evt.get('origin_ui_session_id') or '',evt.get('parent_session_id'),evt.get('dispatched_at') or at,evt.get('completed_at') or at,at,canonical_json(evt),canonical_json(dict(completion.result)),completion.owner_pid,completion.owner_started_at,canonical_json(task),evt.get('origin_session_id') or ''))
            return outcome

    def supersede_subagents_for_session(self, *, note, session_key='',origin_ui_session_id='',parent_session_id='',promised_only=False):
        import time
        from persistence.authority.subagents import SubagentState
        selectors=[(k,v) for k,v in (('origin_session',session_key),('origin_ui_session_id',origin_ui_session_id),('parent_session_id',parent_session_id)) if v]
        if not selectors:return 0
        where=' OR '.join(f"{key}=%s" for key,_ in selectors); now=time.time(); count=0
        with self.store._write() as connection:
            units={r['delegation_id'] for r in connection.execute(f"SELECT delegation_id FROM async_delegations WHERE {where}",tuple(v for _,v in selectors)).fetchall()}
            for row in connection.execute("SELECT * FROM resumable_subagents WHERE state IN ('claimed','resumable','expired') FOR UPDATE").fetchall():
                doc=json.loads(row['record_json'] or '{}'); unit=doc.get('unit_id')
                if unit not in units:continue
                state=row['state']; owed=bool(doc.get('auto_promised')) and doc.get('auto_gave_up') is None
                if state=='claimed' and 'auto_claim' not in doc:
                    doc['auto_cancel']={'state':'superseded','note':note}
                    self._subagent_update(connection,row['subagent_id'],document=doc,updated_at=now); count+=1; continue
                if state=='expired':
                    if not owed:continue
                    doc.update(auto_note=note,auto_promised=False)
                    self._subagent_update(connection,row['subagent_id'],document=doc,updated_at=now);count+=1;continue
                if state=='resumable' and promised_only and not owed:continue
                doc.update(auto_note=note,auto_promised=False);doc.pop('auto_claim',None)
                self._subagent_update(connection,row['subagent_id'],document=doc,state='superseded',updated_at=now); count+=1
        return count

    def dismiss_subagent(self, *, expected,note,now=None):
        import time
        from persistence.authority.subagents import SubagentState
        at=time.time() if now is None else now
        with self.store._write() as connection:
            row=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s FOR UPDATE",(expected.subagent_id,)).fetchone()
            if row is None:return None
            current=self._subagent_record(row)
            if current!=expected:return None
            doc=dict(current.document)
            if current.state==SubagentState.CLAIMED and not doc.get('auto_claim'):
                doc['auto_cancel']={'state':'stopped','note':note};self._subagent_update(connection,expected.subagent_id,document=doc,updated_at=at);return 'recorded'
            if current.state not in (SubagentState.RESUMABLE,SubagentState.SUPERSEDED,SubagentState.EXPIRED):return None
            if current.state==SubagentState.EXPIRED and not current.owed:return None
            doc.update(auto_note=note,auto_promised=False);doc.pop('auto_claim',None)
            self._subagent_update(connection,expected.subagent_id,document=doc,state='stopped',pinned=False,updated_at=at)
        return 'dismissed'

    def put_subagent(self, *, subagent_id, write, expected, limits=None, now=None):
        import time
        from persistence.authority.subagents import SubagentState, SubagentLimits, SUBAGENT_EXPIRED_RETENTION_SECONDS
        from persistence.core.canonical import canonical_json
        now=time.time() if now is None else now
        omit={'state','stop_cause','auto_claim','auto_cancel'}
        document={key:value for key,value in write.document.items() if key not in omit}
        with self.store._write() as connection:
            oldrow=connection.execute("SELECT * FROM resumable_subagents WHERE subagent_id=%s FOR UPDATE",(subagent_id,)).fetchone()
            old=None if oldrow is None else self._subagent_record(oldrow)
            if old!=expected: return False
            connection.execute("INSERT INTO resumable_subagents(subagent_id,state,pinned,stop_cause,owner_pid,owner_started_at,record_json,created_at,updated_at,expires_at) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(subagent_id) DO UPDATE SET state=EXCLUDED.state,pinned=EXCLUDED.pinned,stop_cause=EXCLUDED.stop_cause,owner_pid=EXCLUDED.owner_pid,owner_started_at=EXCLUDED.owner_started_at,record_json=EXCLUDED.record_json,updated_at=EXCLUDED.updated_at,expires_at=EXCLUDED.expires_at",(subagent_id,SubagentState(write.state).value,write.pinned,write.stop_cause,write.owner_pid,write.owner_started_at,canonical_json(document),now,now,write.expires_at))
            if limits is not None:
                self._apply_subagent_limits(connection,limits,now)
        return True

    @staticmethod
    def _apply_subagent_limits(connection, limits, now):
        from persistence.authority.subagents import SUBAGENT_EXPIRED_RETENTION_SECONDS
        connection.execute("UPDATE resumable_subagents SET pinned=false,state='expired' WHERE expires_at IS NOT NULL AND expires_at<=%s AND state IN ('resumable','completed','stopped','superseded')",(now,))
        connection.execute("DELETE FROM resumable_subagents WHERE state='expired' AND updated_at<%s AND NOT (COALESCE(record_json::jsonb->>'auto_promised','false')='true' AND record_json::jsonb->>'auto_gave_up' IS NULL)",(now-SUBAGENT_EXPIRED_RETENTION_SECONDS-limits.ttl_hours*3600,))
        connection.execute("UPDATE resumable_subagents SET pinned=false WHERE pinned AND subagent_id NOT IN (SELECT subagent_id FROM resumable_subagents WHERE pinned ORDER BY updated_at DESC LIMIT %s)",(max(limits.max_resumable,0),))

    def _obligation_prune(self, connection, now):
        from persistence.authority.coordination import OBLIGATION_MAX_ROWS, OBLIGATION_RETENTION_SECONDS
        connection.execute("DELETE FROM delivery_obligations WHERE state IN ('delivered','abandoned') AND updated_at<%s",(now-OBLIGATION_RETENTION_SECONDS,))
        total=connection.execute("SELECT count(*) AS n FROM delivery_obligations").fetchone()["n"]
        if total>OBLIGATION_MAX_ROWS:
            connection.execute("DELETE FROM delivery_obligations WHERE obligation_id IN (SELECT obligation_id FROM delivery_obligations ORDER BY CASE state WHEN 'delivered' THEN 0 WHEN 'abandoned' THEN 1 ELSE 2 END,updated_at ASC LIMIT %s)",(total-OBLIGATION_MAX_ROWS,))

    def record_delivery_obligation(self, *, obligation_id, session_key, platform, chat_id, thread_id, content, adapter_profile=None, owner):
        import time
        now=time.time()
        with self.store._write() as connection:
            connection.execute("INSERT INTO delivery_obligations(obligation_id,session_key,platform,chat_id,thread_id,content,state,attempts,created_at,updated_at,owner_pid,owner_started_at,adapter_profile) VALUES(%s,%s,%s,%s,%s,%s,'pending',0,%s,%s,%s,%s,%s) ON CONFLICT(obligation_id) DO UPDATE SET session_key=EXCLUDED.session_key,platform=EXCLUDED.platform,chat_id=EXCLUDED.chat_id,thread_id=EXCLUDED.thread_id,content=EXCLUDED.content,state='pending',attempts=0,created_at=EXCLUDED.created_at,updated_at=EXCLUDED.updated_at,owner_pid=EXCLUDED.owner_pid,owner_started_at=EXCLUDED.owner_started_at,last_error=NULL,adapter_profile=EXCLUDED.adapter_profile",(obligation_id,session_key,platform,str(chat_id),str(thread_id) if thread_id else None,content,now,now,owner.pid,owner.started_at,str(adapter_profile).strip() if adapter_profile else 'default'))
            self._obligation_prune(connection,now)

    def record_crash_left_reply(self, *, obligation_id, session_key, platform, chat_id, thread_id, content, since, adapter_profile=None):
        import time
        now=time.time()
        with self.store._write() as connection:
            connection.execute("INSERT INTO delivery_obligations(obligation_id,session_key,platform,chat_id,thread_id,content,state,attempts,created_at,updated_at,adapter_profile) SELECT %s,%s,%s,%s,%s,%s,'attempting',0,%s,%s,%s WHERE NOT EXISTS(SELECT 1 FROM delivery_obligations WHERE session_key=%s AND content=%s AND created_at>=%s) ON CONFLICT(obligation_id) DO NOTHING",(obligation_id,session_key,platform,str(chat_id),str(thread_id) if thread_id else None,content,now,now,str(adapter_profile).strip() if adapter_profile else 'default',session_key,content,since))

    def _set_obligation(self, obligation_id, state, error=None):
        import time
        with self.store._write() as connection:
            connection.execute("UPDATE delivery_obligations SET state=%s,updated_at=%s,last_error=%s WHERE obligation_id=%s",(state,time.time(),error[:500] if error else None,str(obligation_id)))

    def mark_obligation_attempting(self, *, obligation_id): self._set_obligation(obligation_id,'attempting')
    def mark_obligation_delivered(self, *, obligation_id): self._set_obligation(obligation_id,'delivered')
    def mark_obligation_failed(self, *, obligation_id,error=''): self._set_obligation(obligation_id,'failed',error)

    def release_runtime_obligation_claim(self, *, obligation_id,error='',owner):
        import time
        if owner.started_at is None: return False
        with self.store._write() as connection:
            row=connection.execute("UPDATE delivery_obligations SET state='failed',attempts=GREATEST(0,attempts-1),updated_at=%s,last_error=%s WHERE obligation_id=%s AND state='attempting' AND owner_pid IS NOT DISTINCT FROM %s AND owner_started_at IS NOT DISTINCT FROM %s RETURNING obligation_id",(time.time(),error[:500] if error else None,str(obligation_id),owner.pid,owner.started_at)).fetchone()
        return row is not None

    def list_obligation_owners(self):
        from persistence.authority.coordination import RecordedOwner
        with self.store._read() as connection:
            rows=connection.execute("SELECT DISTINCT owner_pid,owner_started_at FROM delivery_obligations WHERE state IN ('pending','attempting','failed')").fetchall()
        return frozenset(RecordedOwner(pid=r['owner_pid'],started_at=r['owner_started_at']) for r in rows)

    def list_owned_failed_obligations(self, *, owner):
        from persistence.authority.coordination import FailedObligationRow
        if owner.started_at is None: return ()
        with self.store._read() as connection:
            rows=connection.execute("SELECT platform,adapter_profile,updated_at,last_error,attempts,created_at FROM delivery_obligations WHERE state='failed' AND owner_pid IS NOT DISTINCT FROM %s AND owner_started_at IS NOT DISTINCT FROM %s",(owner.pid,owner.started_at)).fetchall()
        return tuple(FailedObligationRow(platform=r['platform'],adapter_profile=r['adapter_profile'],updated_at=r['updated_at'],last_error=r['last_error'],attempts=r['attempts'],created_at=r['created_at']) for r in rows)

    def list_runtime_retry_candidates(self, platform, *, profile=None, owner):
        from persistence.authority.coordination import RetryCandidate
        if owner.started_at is None:return ()
        expected='default' if not profile or profile=='default' else str(profile)
        with self.store._read() as connection:
            rows=connection.execute("SELECT obligation_id,updated_at,last_error,attempts FROM delivery_obligations WHERE state='failed' AND platform=%s AND adapter_profile=%s AND owner_pid=%s AND owner_started_at=%s",(platform,expected,owner.pid,owner.started_at)).fetchall()
        return tuple(RetryCandidate(obligation_id=r['obligation_id'],updated_at=r['updated_at'],last_error=r['last_error'],attempts=r['attempts']) for r in rows)

    def sweep_recoverable_obligations(self, *, now=None, deliverable_platforms=None, deliverable_targets=None, owner, dead_owners):
        import time
        from persistence.authority.coordination import OBLIGATION_MAX_ATTEMPTS, OBLIGATION_STALE_AFTER_SECONDS, ClaimedObligation, RecordedOwner, flood_not_before, is_flood_error, OBLIGATION_FLOOD_MARKER, OBLIGATION_RECONNECTED_MARKER
        now=time.time() if now is None else now; claimed=[]
        with self.store._write() as connection:
            rows=connection.execute("SELECT * FROM delivery_obligations WHERE state IN ('pending','attempting','failed') FOR UPDATE").fetchall()
            for r in rows:
                oid=r['obligation_id']
                if RecordedOwner(pid=r['owner_pid'],started_at=r['owner_started_at']) not in dead_owners: continue
                if r['attempts']>=OBLIGATION_MAX_ATTEMPTS or now-r['created_at']>OBLIGATION_STALE_AFTER_SECONDS:
                    connection.execute("UPDATE delivery_obligations SET state='abandoned',updated_at=%s WHERE obligation_id=%s",(now,oid)); continue
                if deliverable_platforms is not None and r['platform'] not in deliverable_platforms: continue
                profile=r['adapter_profile'] or 'default'
                if deliverable_targets is not None and (r['platform'],profile) not in deliverable_targets: continue
                flood=r['state']=='failed' and is_flood_error(r['last_error'])
                if flood and now<flood_not_before(r['updated_at'],r['last_error']):
                    updated=connection.execute("UPDATE delivery_obligations SET owner_pid=%s,owner_started_at=%s,adapter_profile=COALESCE(adapter_profile,'default') WHERE obligation_id=%s AND owner_pid IS NOT DISTINCT FROM %s AND owner_started_at IS NOT DISTINCT FROM %s RETURNING obligation_id",(owner.pid,owner.started_at,oid,r['owner_pid'],r['owner_started_at'])).fetchone()
                    if updated: claimed.append(ClaimedObligation(obligation_id=oid,session_key=r['session_key'],platform=r['platform'],chat_id=r['chat_id'],thread_id=r['thread_id'],content=r['content'],profile=profile,attempts=r['attempts'],adopted=True,not_before=flood_not_before(r['updated_at'],r['last_error'])))
                    continue
                updated=connection.execute("UPDATE delivery_obligations SET owner_pid=%s,owner_started_at=%s,attempts=attempts+1,updated_at=%s,adapter_profile=COALESCE(adapter_profile,'default'),state='attempting',last_error=CASE WHEN %s THEN NULL ELSE last_error END WHERE obligation_id=%s AND owner_pid IS NOT DISTINCT FROM %s AND owner_started_at IS NOT DISTINCT FROM %s RETURNING attempts",(owner.pid,owner.started_at,now,flood,oid,r['owner_pid'],r['owner_started_at'])).fetchone()
                if updated:
                    needs=r['state']!='pending' or r['attempts']>0
                    claimed.append(ClaimedObligation(obligation_id=oid,session_key=r['session_key'],platform=r['platform'],chat_id=r['chat_id'],thread_id=r['thread_id'],content=r['content'],needs_marker=needs,marker=OBLIGATION_FLOOD_MARKER if needs and flood else None,profile=profile,attempts=updated['attempts'],last_error=r['last_error'] or None))
        return tuple(claimed)

    def sweep_failed_obligations_for_runtime(self, platform, *, now=None, profile=None, owner, due):
        import time
        from persistence.authority.coordination import OBLIGATION_MAX_ATTEMPTS, OBLIGATION_STALE_AFTER_SECONDS, ClaimedObligation, RetryDue, is_flood_error, OBLIGATION_FLOOD_MARKER, OBLIGATION_RECONNECTED_MARKER
        now=time.time() if now is None else now
        if owner.started_at is None:return ()
        expected='default' if not profile or profile=='default' else str(profile); claimed=[]
        with self.store._write() as connection:
            for item in due:
                r=connection.execute("SELECT * FROM delivery_obligations WHERE obligation_id=%s AND state='failed' AND platform=%s FOR UPDATE",(item.obligation_id,platform)).fetchone()
                if r is None or r['adapter_profile']!=expected or r['owner_pid']!=owner.pid or r['owner_started_at']!=owner.started_at:continue
                if (r['updated_at'],r['last_error'],r['attempts'])!=(item.updated_at,item.last_error,item.attempts):continue
                if r['attempts']>=OBLIGATION_MAX_ATTEMPTS or now-r['created_at']>OBLIGATION_STALE_AFTER_SECONDS:
                    connection.execute("UPDATE delivery_obligations SET state='abandoned',updated_at=%s WHERE obligation_id=%s AND state='failed'",(now,item.obligation_id)); continue
                if now<item.not_before:continue
                updated=connection.execute("UPDATE delivery_obligations SET state='attempting',attempts=attempts+1,updated_at=%s,last_error=NULL WHERE obligation_id=%s AND state='failed' AND owner_pid=%s AND owner_started_at=%s RETURNING attempts",(now,item.obligation_id,owner.pid,owner.started_at)).fetchone()
                if updated:
                    flood=is_flood_error(r['last_error'])
                    claimed.append(ClaimedObligation(obligation_id=item.obligation_id,session_key=r['session_key'],platform=r['platform'],chat_id=r['chat_id'],thread_id=r['thread_id'],content=r['content'],needs_marker=True,marker=OBLIGATION_FLOOD_MARKER if flood else OBLIGATION_RECONNECTED_MARKER,profile=expected,runtime_recovery=True,last_error=r['last_error'] or None,attempts=updated['attempts']))
        return tuple(claimed)


class _Maintenance:
    def __init__(self, store): self.store = store

    def import_sessions(self, sessions):
        from persistence import SessionId
        from persistence.housekeeping.maintenance import ImportResult
        if not isinstance(sessions, (list, tuple)): raise ValueError("sessions must be a list")
        ids=[]; skipped=[]; imported=[]
        with self.store._write() as connection:
            for item in sessions:
                sid = str(item.get("id") or "").strip()
                if not sid: return ImportResult(False,0,0,0,errors=("session id is required",))
                if connection.execute("SELECT 1 FROM sessions WHERE id=%s",(sid,)).fetchone():
                    skipped.append(SessionId(sid)); continue
                connection.execute(
                    "INSERT INTO sessions(id,source,started_at,ended_at,end_reason,title,archived,auto_archived,pinned,hidden,user_id,session_key,chat_id,project_id,profile_name) "
                    "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (sid,item.get("source") or "import",item.get("started_at") or 0,item.get("ended_at"),item.get("end_reason"),
                     item.get("title"),bool(item.get("archived")),bool(item.get("auto_archived")) and bool(item.get("archived")),
                     bool(item.get("pinned")),bool(item.get("hidden")),item.get("user_id"),item.get("session_key"),
                     item.get("chat_id"),item.get("project_id"),self.store.scope.name),
                )
                ids.append(SessionId(sid)); imported.append((sid,item.get("parent_session_id")))
            detached=0
            for sid,parent in imported:
                if parent and connection.execute("SELECT 1 FROM sessions WHERE id=%s",(str(parent),)).fetchone():
                    connection.execute("UPDATE sessions SET parent_session_id=%s WHERE id=%s",(str(parent),sid))
                elif parent: detached+=1
        return ImportResult(True,len(ids),len(skipped),detached,tuple(ids),tuple(skipped))


class _Routing:
    def __init__(self, store): self.store = store

    def load_routing_entries(self, *, routing_scope=""):
        with self.store._read() as connection:
            rows = connection.execute("SELECT session_key,entry_json FROM gateway_routing WHERE scope=%s", (routing_scope,)).fetchall()
        result = {}
        for row in rows:
            value = row["entry_json"]
            if not isinstance(value, str): value = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
            result[row["session_key"]] = value
        return result

    def latest_session_for_peer(self, *, source, user_id=None, session_key=None, chat_id=None,
                                chat_type=None, thread_id=None):
        if not session_key:
            return None
        with self.store._read() as connection:
            row = connection.execute(
                "SELECT s.*, EXISTS (SELECT 1 FROM messages m WHERE m.session_id=s.id) AS _has_messages "
                "FROM sessions s WHERE s.session_key=%s AND s.source=%s AND NOT s.retired "
                "AND s.ended_at IS NULL ORDER BY _has_messages DESC, "
                "COALESCE(s.last_activity_at,s.started_at) DESC LIMIT 1",
                (session_key, source),
            ).fetchone()
        if row is None:
            return None
        from persistence.gateway.routing import RecoveredPeerSession
        return RecoveredPeerSession(session=_session(row), has_messages=bool(row["_has_messages"]))

    def record_session_peer(self, session_id, *, source, user_id=None, session_key=None, chat_id=None,
                            chat_type=None, thread_id=None, display_name=None, origin_json=None,
                            include_compression_ancestors=False, messaging_lane=False, transport_profile=None):
        if not session_id or not session_key:
            return
        identity = (session_key, source, user_id, chat_id, chat_type, thread_id, display_name, origin_json, transport_profile)
        with self.store._write() as connection:
            if include_compression_ancestors:
                ids = connection.execute(
                    "WITH RECURSIVE lineage(id,parent_id,end_reason) AS ("
                    "SELECT id,parent_session_id,end_reason FROM sessions WHERE id=%s UNION ALL "
                    "SELECT p.id,p.parent_session_id,p.end_reason FROM sessions p JOIN lineage c ON c.parent_id=p.id "
                    "WHERE c.end_reason='compression') SELECT id FROM lineage", (str(session_id),),
                ).fetchall()
                session_ids = [row["id"] for row in ids]
            else:
                session_ids = [str(session_id)]
            if not session_ids:
                return
            connection.execute(
                "UPDATE sessions SET session_key=%s,source=%s,user_id=%s,chat_id=%s,chat_type=%s,thread_id=%s,"
                "display_name=COALESCE(%s,display_name),origin_json=COALESCE(%s,origin_json) WHERE id=ANY(%s)",
                (*identity[:8], session_ids),
            )
            if include_compression_ancestors and messaging_lane:
                rows = connection.execute("SELECT key,value FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%'").fetchall()
                for saved in rows:
                    try:
                        receipt = json.loads(saved["value"])
                        if receipt.get("entry", {}).get("session_id") != str(session_id):
                            continue
                        owner = receipt["session_id"]
                        lineage = list(dict.fromkeys([owner, *receipt.get("lineage", [])]))
                        connection.execute(
                            "UPDATE sessions SET session_key=%s,source=%s,user_id=%s,chat_id=%s,chat_type=%s,thread_id=%s,"
                            "display_name=COALESCE(%s,display_name),origin_json=COALESCE(%s,origin_json) WHERE id=ANY(%s)",
                            (*identity[:8], lineage),
                        )
                        title = connection.execute("SELECT title,title_source FROM sessions WHERE id=%s", (owner,)).fetchone()
                        head = connection.execute("SELECT title,title_source FROM sessions WHERE id=%s", (str(session_id),)).fetchone()
                        if title and title["title"] and (head is None or not head["title"]):
                            connection.execute("UPDATE sessions SET title=NULL WHERE id=%s", (owner,))
                            connection.execute("UPDATE sessions SET title=%s,title_source=%s WHERE id=%s",
                                               (title["title"], title["title_source"], str(session_id)))
                        connection.execute("DELETE FROM state_meta WHERE key=%s", (saved["key"],))
                    except (TypeError, ValueError, KeyError):
                        continue

    def upsert_routing_entry(self, key, value, *, routing_scope=""):
        import time
        with self.store._write() as connection:
            connection.execute("INSERT INTO gateway_routing(scope,session_key,entry_json,updated_at) VALUES(%s,%s,%s,%s) ON CONFLICT(scope,session_key) DO UPDATE SET entry_json=EXCLUDED.entry_json,updated_at=EXCLUDED.updated_at",(routing_scope,key,value,time.time()))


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
            connection.execute(
                "UPDATE worker_executions SET status='terminal' WHERE owner_epoch=%s AND generation=%s "
                "AND status!='terminal' AND session_id IN (SELECT jsonb_array_elements_text(lineage_json::jsonb) "
                "FROM session_admissions WHERE admission_id=%s)", (epoch,generation,admission_id),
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
            connection.execute(
                "UPDATE worker_executions SET status='unknown' "
                "WHERE status IN ('registered','running') AND owner_epoch<>%s",
                (epoch,),
            )
        return len(rows)


class _Usage:
    """Native PostgreSQL usage reads shared by ordinary and worker accounting."""

    def __init__(self, store):
        self.store = store

    def set_billing_route(self,session_id,*,provider,base_url,billing_mode=None):
        with self.store._write() as connection:
            connection.execute("UPDATE sessions SET billing_provider=%s,billing_base_url=%s,billing_mode=%s WHERE id=%s",(provider,base_url,billing_mode,str(session_id)))

    def record_auxiliary_usage(self, session_id, task, *, model=None, billing_provider=None,
                               billing_base_url=None, tokens=None, estimated_cost_usd=None, api_call_count=1):
        from persistence.conversation.usage import TokenCounts
        tokens = TokenCounts() if tokens is None else tokens
        if not session_id or not task:
            return
        with self.store._write() as connection:
            connection.execute(
                "INSERT INTO sessions(id,source,started_at) VALUES(%s,'unknown',extract(epoch from now())) "
                "ON CONFLICT(id) DO NOTHING", (str(session_id),))
            connection.execute(
                "INSERT INTO session_model_usage(session_id,model,billing_provider,billing_base_url,billing_mode,task,api_call_count,"
                "input_tokens,output_tokens,cache_read_tokens,cache_write_tokens,reasoning_tokens,estimated_cost_usd,first_seen,last_seen) "
                "VALUES(%s,%s,%s,%s,'',%s,%s,%s,%s,%s,%s,%s,%s,extract(epoch from now()),extract(epoch from now())) "
                "ON CONFLICT(session_id,model,billing_provider,billing_base_url,billing_mode,task) DO UPDATE SET "
                "api_call_count=session_model_usage.api_call_count+EXCLUDED.api_call_count,"
                "input_tokens=session_model_usage.input_tokens+EXCLUDED.input_tokens,"
                "output_tokens=session_model_usage.output_tokens+EXCLUDED.output_tokens,"
                "cache_read_tokens=session_model_usage.cache_read_tokens+EXCLUDED.cache_read_tokens,"
                "cache_write_tokens=session_model_usage.cache_write_tokens+EXCLUDED.cache_write_tokens,"
                "reasoning_tokens=session_model_usage.reasoning_tokens+EXCLUDED.reasoning_tokens,"
                "estimated_cost_usd=session_model_usage.estimated_cost_usd+EXCLUDED.estimated_cost_usd,last_seen=EXCLUDED.last_seen",
                (str(session_id), model or "unknown", billing_provider or "", billing_base_url or "", task,
                 1 if api_call_count is None else int(api_call_count), tokens.input_tokens, tokens.output_tokens,
                 tokens.cache_read_tokens, tokens.cache_write_tokens, tokens.reasoning_tokens,
                 float(estimated_cost_usd or 0.0)))

    def prompt_cache_generation(self, session_id):
        with self.store._read() as connection:
            row=connection.execute("SELECT COUNT(*) AS n FROM messages WHERE session_id=%s AND NOT active AND compacted",(str(session_id),)).fetchone()
        return int(row["n"]) if row else 0

    def prompt_cache_clock(self, session_id):
        from persistence.conversation.usage import PromptCacheClockRecord
        with self.store._read() as connection:
            row=connection.execute("SELECT prompt_cache_clock,CASE WHEN cache_read_tokens+cache_write_tokens>0 THEN (SELECT MAX(timestamp) FROM messages WHERE session_id=s.id AND role='assistant' AND active) END AS last_assistant_at FROM sessions s WHERE id=%s",(str(session_id),)).fetchone()
        if row is None: return None
        return PromptCacheClockRecord(clock=row["prompt_cache_clock"],last_assistant_at=row["last_assistant_at"],generation=self.prompt_cache_generation(session_id))

    def recent_route(self, session_id):
        from persistence.conversation.usage import BillingRoute, RouteUsage

        with self.store._read() as connection:
            row = connection.execute(
                "SELECT model,billing_provider,billing_base_url,billing_mode,api_call_count "
                "FROM session_model_usage WHERE session_id=%s AND task='' AND model<>'unknown' "
                "AND billing_provider<>'' ORDER BY last_seen DESC,first_seen DESC LIMIT 1",
                (str(session_id),),
            ).fetchone()
        if row is None:
            return None
        return RouteUsage(
            BillingRoute(row["model"], row["billing_provider"], row["billing_base_url"], row["billing_mode"]),
            row["api_call_count"],
        )

    def auxiliary_usage_by_task(self, session_id):
        from persistence.conversation.usage import AuxiliaryTaskUsage, TokenCounts
        with self.store._read() as connection:
            rows = connection.execute(
                "SELECT task,SUM(api_call_count) AS api_calls,SUM(input_tokens) AS input_tokens,"
                "SUM(output_tokens) AS output_tokens,SUM(cache_read_tokens) AS cache_read_tokens,"
                "SUM(cache_write_tokens) AS cache_write_tokens,SUM(reasoning_tokens) AS reasoning_tokens,"
                "SUM(estimated_cost_usd) AS estimated_cost_usd FROM session_model_usage "
                "WHERE session_id=%s AND task<>'' GROUP BY task", (str(session_id),),
            ).fetchall()
        return {row["task"]: AuxiliaryTaskUsage(task=row["task"], api_call_count=int(row["api_calls"] or 0),
            tokens=TokenCounts(input_tokens=int(row["input_tokens"] or 0), output_tokens=int(row["output_tokens"] or 0),
                cache_read_tokens=int(row["cache_read_tokens"] or 0), cache_write_tokens=int(row["cache_write_tokens"] or 0),
                reasoning_tokens=int(row["reasoning_tokens"] or 0)), estimated_cost_usd=float(row["estimated_cost_usd"] or 0))
                for row in rows}

    def queue_usage(self, session_id, delta):
        """Apply one queued delta synchronously in the store's native write transaction."""
        import time

        route = delta.route
        tokens = delta.tokens
        values = {
            "input_tokens": tokens.input_tokens, "output_tokens": tokens.output_tokens,
            "cache_read_tokens": tokens.cache_read_tokens, "cache_write_tokens": tokens.cache_write_tokens,
            "reasoning_tokens": tokens.reasoning_tokens, "api_call_count": delta.api_call_count,
        }
        has_usage = any(values.values()) or bool(delta.estimated_cost_usd)
        has_accounted = has_usage or bool(delta.actual_cost_usd)
        sid = str(session_id)
        with self.store._write() as connection:
            row = connection.execute(
                "SELECT model,billing_provider,billing_base_url,billing_mode,api_call_count FROM sessions WHERE id=%s FOR UPDATE",
                (sid,),
            ).fetchone()
            if row is None:
                raise ValueError(f"unknown session: {sid}")
            if (not delta.task and row["api_call_count"] == 0 and has_accounted and route
                    and route.model and route.billing_provider
                    and (row["model"] != route.model or row["billing_provider"] != route.billing_provider)):
                connection.execute(
                    "UPDATE sessions SET model=%s,billing_provider=%s,billing_base_url=%s,billing_mode=%s WHERE id=%s",
                    (route.model, route.billing_provider, route.billing_base_url, route.billing_mode, sid),
                )
            assignments = [f"{key}=COALESCE({key},0)+%s" for key in values]
            args = list(values.values())
            assignments.append("estimated_cost_usd=COALESCE(estimated_cost_usd,0)+%s")
            args.append(delta.estimated_cost_usd or 0)
            if delta.actual_cost_usd is not None:
                assignments.append("actual_cost_usd=COALESCE(actual_cost_usd,0)+%s")
                args.append(delta.actual_cost_usd)
            for key in ("cost_status", "cost_source", "pricing_version"):
                value = getattr(delta, key)
                if value is not None:
                    assignments.append(f"{key}=%s")
                    args.append(value)
            if has_accounted and route is not None:
                for key in ("model", "billing_provider", "billing_base_url", "billing_mode"):
                    value = getattr(route, key)
                    if value is not None:
                        assignments.append(f"{key}=COALESCE({key},%s)")
                        args.append(value)
            if delta.prompt_cache_clock is not None:
                assignments.append("prompt_cache_clock=%s")
                args.append(delta.prompt_cache_clock)
            connection.execute("UPDATE sessions SET " + ",".join(assignments) + " WHERE id=%s", (*args, sid))
            if has_usage:
                connection.execute(
                    "INSERT INTO session_model_usage(session_id,model,billing_provider,billing_base_url,billing_mode,task,api_call_count,input_tokens,output_tokens,cache_read_tokens,cache_write_tokens,reasoning_tokens,estimated_cost_usd,actual_cost_usd,cost_status,cost_source,first_seen,last_seen) "
                    "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                    "ON CONFLICT(session_id,model,billing_provider,billing_base_url,billing_mode,task) DO UPDATE SET "
                    "api_call_count=session_model_usage.api_call_count+EXCLUDED.api_call_count,input_tokens=session_model_usage.input_tokens+EXCLUDED.input_tokens,output_tokens=session_model_usage.output_tokens+EXCLUDED.output_tokens,cache_read_tokens=session_model_usage.cache_read_tokens+EXCLUDED.cache_read_tokens,cache_write_tokens=session_model_usage.cache_write_tokens+EXCLUDED.cache_write_tokens,reasoning_tokens=session_model_usage.reasoning_tokens+EXCLUDED.reasoning_tokens,estimated_cost_usd=session_model_usage.estimated_cost_usd+EXCLUDED.estimated_cost_usd,actual_cost_usd=session_model_usage.actual_cost_usd+EXCLUDED.actual_cost_usd,cost_status=COALESCE(EXCLUDED.cost_status,session_model_usage.cost_status),cost_source=COALESCE(EXCLUDED.cost_source,session_model_usage.cost_source),last_seen=EXCLUDED.last_seen",
                    (sid, (route.model if route else None) or row["model"] or "unknown",
                     (route.billing_provider if route else None) or row["billing_provider"] or "",
                     (route.billing_base_url if route else None) or row["billing_base_url"] or "",
                     (route.billing_mode if route else None) or row["billing_mode"] or "", delta.task or "",
                     delta.api_call_count, *(values[k] for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")),
                     delta.estimated_cost_usd or 0, delta.actual_cost_usd or 0, delta.cost_status, delta.cost_source, time.time(), time.time()),
                )

    def flush_usage(self, timeout=5.0):
        return True


class _Lineage:
    def __init__(self, store): self.store=store

    def publish_compression_child(self, parent_session_id, child, handoff, *, compression_lock_holder=None,
                                  require_compression_lease=True, require_lease_refresh=False,
                                  lease_ttl_seconds=300.0, watermark=None, watermark_ceiling=None):
        from persistence import Conflict
        from persistence.conversation.messages import RowStamp
        import time
        rows = []
        with self.store._write() as connection:
            parent = str(parent_session_id)
            if require_compression_lease:
                lease = connection.execute("SELECT holder,expires_at FROM compression_locks WHERE session_id=%s FOR UPDATE", (parent,)).fetchone()
                now = time.time()
                if lease is None or lease["holder"] != compression_lock_holder or float(lease["expires_at"]) <= now:
                    from persistence import CompressionPublishRefused
                    raise CompressionPublishRefused(parent_session_id, "compression lease is not held")
                if require_lease_refresh:
                    connection.execute("UPDATE compression_locks SET expires_at=%s WHERE session_id=%s AND holder=%s",
                        (now + max(0.1, float(lease_ttl_seconds)), parent, compression_lock_holder))
            session = connection.execute("SELECT id FROM sessions WHERE id=%s AND NOT retired FOR UPDATE", (parent,)).fetchone()
            if session is None:
                from persistence import CompressionPublishRefused
                raise CompressionPublishRefused(parent_session_id, "parent session not found")
            child_id = str(child.session_id)
            created = connection.execute(
                "INSERT INTO sessions(id,source,started_at,parent_session_id,lineage_kind,model_config,profile_name,"
                "system_prompt,cwd,model) VALUES(%s,%s,extract(epoch from now()),%s,'none',%s::jsonb,%s,%s,%s,%s) "
                "ON CONFLICT(id) DO NOTHING RETURNING id",
                (child_id, child.source, parent, json.dumps(dict(child.model_config or {}),separators=(",",":"),ensure_ascii=False),
                 child.profile_name or self.store.scope.name, child.system_prompt, child.cwd, child.model)).fetchone()
            if created is None:
                raise Conflict("session", child_id)
            connection.execute("UPDATE sessions SET ended_at=extract(epoch from now()),end_reason='compression',runtime_revision=runtime_revision+1 WHERE id=%s", (parent,))
            for message in handoff:
                row = self.store.messages._append(connection, child_id, message)
                rows.append(RowStamp(id=row["id"], timestamp=float(message.timestamp or time.time()), db_row_snapshot=None, message_uid=row["message_uid"]))
        return tuple(rows)

    def _value(self, session_id, column, clamp=False):
        with self.store._read() as connection:
            row=connection.execute(f"SELECT {column} AS value FROM sessions WHERE id=%s AND NOT retired",(str(session_id),)).fetchone()
        value=row["value"] if row else None
        return max(0.0,float(value or 0)) if clamp else (value or 0)
    def compression_fallback_streak(self, session_id): return self._value(session_id,"compression_fallback_streak")
    def compression_ineffective_count(self, session_id): return self._value(session_id,"compression_ineffective_count")
    def compression_recovery_deadline(self, session_id): return self._value(session_id,"compression_recovery_deadline",clamp=True)
    def _set(self,session_id,column,value):
        with self.store._write() as connection: connection.execute(f"UPDATE sessions SET {column}=%s WHERE id=%s",(value,str(session_id)))
    def set_compression_fallback_streak(self,session_id,value): self._set(session_id,"compression_fallback_streak",value)
    def set_compression_ineffective_count(self,session_id,value): self._set(session_id,"compression_ineffective_count",value)
    def set_compression_recovery_deadline(self,session_id,value): self._set(session_id,"compression_recovery_deadline",value)
    def lineage(self, session_id):
        from persistence import SessionId
        sid=str(session_id)
        with self.store._read() as connection:
            rows=connection.execute("SELECT id,parent_session_id,end_reason,started_at FROM sessions WHERE NOT retired").fetchall()
        by={r["id"]:r for r in rows}; ids={sid}; frontier=[sid]
        while frontier:
            current=frontier.pop(); row=by.get(current)
            if row and row["parent_session_id"] in by and by[row["parent_session_id"]]["end_reason"]=="compression":
                parent=row["parent_session_id"]
                if parent not in ids: ids.add(parent); frontier.append(parent)
            if row and row["end_reason"]=="compression":
                for child in rows:
                    if child["parent_session_id"]==current and child["id"] not in ids: ids.add(child["id"]); frontier.append(child["id"])
        return tuple(SessionId(r["id"]) for r in sorted((by[x] for x in ids if x in by),key=lambda r:r["started_at"]))
    def tip(self, session_id):
        sid=str(session_id)
        with self.store._read() as c: rows=c.execute("SELECT id,parent_session_id,end_reason,lineage_kind,model_config FROM sessions WHERE NOT retired").fetchall()
        by={r["id"]:r for r in rows}; cur=sid
        while by.get(cur) and by[cur]["end_reason"]=="compression":
            child=None
            for r in rows:
                cfg=r["model_config"] or {}; cfg=json.loads(cfg) if isinstance(cfg,str) else cfg
                if r["parent_session_id"]==cur and r["lineage_kind"] not in ("branch","reset","delegate") and not any(k in cfg for k in ("_branched_from","_reset_from","_delegate_from")):
                    child=r["id"]; break
            if child is None: break
            cur=child
        return __import__("persistence.core.identity",fromlist=["SessionId"]).SessionId(cur)
    def is_fork_child(self, session_id):
        with self.store._read() as connection:
            row=connection.execute("SELECT p.end_reason,s.lineage_kind FROM sessions s LEFT JOIN sessions p ON p.id=s.parent_session_id WHERE s.id=%s",(str(session_id),)).fetchone()
        return bool(row and row["end_reason"]!="compression" and row["lineage_kind"] in ("branch","reset","delegate"))
    def chain(self,session_id): return self.lineage(session_id)
    def conversation_root(self,session_id):
        from persistence import SessionId
        sid=str(session_id)
        with self.store._read() as c:
            rows=c.execute("SELECT id,parent_session_id,lineage_kind,model_config FROM sessions WHERE NOT retired").fetchall()
        by={r["id"]:r for r in rows}; cur=sid
        while cur in by:
            row=by[cur]
            parent=row["parent_session_id"]
            if not parent: break
            cur=parent
        return SessionId(cur)
    def resolve_resume_target(self,session_id):
        return self.tip(session_id)
    def tool_rotation_root(self,session_id):
        with self.store._read() as c:
            row=c.execute("SELECT source FROM sessions WHERE id=%s",(str(session_id),)).fetchone()
        return self.lineage(session_id)[0] if row and row["source"]=="tool" else session_id


class _StateMeta:
    def __init__(self,store): self.store=store
    def get(self,key):
        with self.store._read() as connection:
            row=connection.execute("SELECT value FROM state_meta WHERE key=%s",(key,)).fetchone()
        return row["value"] if row else None
    def set(self,key,value):
        with self.store._write() as connection:
            connection.execute("INSERT INTO state_meta(key,value) VALUES(%s,%s) ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value",(key,value))


class _Health:
    def __init__(self, store): self.store=store

    def storage_state(self):
        from persistence.core.health import StorageState
        return StorageState.OK

    def probe(self):
        from persistence.core.health import StorageProbe
        try:
            with self.store._read() as connection:
                row=connection.execute("SELECT to_regclass('runtime_epoch') AS authority,to_regclass('sessions') AS sessions").fetchone()
                if row is None or row['authority'] is None or row['sessions'] is None:
                    return StorageProbe(status='ok',detail='not initialized')
                if connection.execute("SELECT 1 FROM sessions LIMIT 1").fetchone() is None:
                    return StorageProbe(status='ok',detail='not initialized')
            return StorageProbe(status='ok',detail=None)
        except Exception as exc:
            return StorageProbe(status='degraded',detail=type(exc).__name__)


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
        self._closed = False
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hermes-postgresql")
        self.capabilities = PersistenceCapabilities(
            full_text_search=False, substring_search=False, transactional_claims=True, cross_process=True,
            remote=True, reopen_durability=True, authority_fences=True, durable_admissions=True,
            receipted_writes=True, physical_admin=False, scope_pinning=False,
        )
        self.aio = AwaitableStore(self)
        self.sessions = _Sessions(self)
        self.messages = _Messages(self)
        self.lineage = _Lineage(self)
        self.state_meta = _StateMeta(self)
        self.runtime = _Runtime(self)
        self.bindings = _Bindings(self)
        self.routing = _Routing(self)
        self.coordination = _Coordination(self)
        self.maintenance = _Maintenance(self)
        self.admissions = _Admissions(self)
        self.usage = _Usage(self)
        from ._workers import WorkerExecutions

        self.worker_executions = WorkerExecutions(self)
        self.health = _Health(self)

    @contextmanager
    def _connection(self, *, write: bool, patience_s: Optional[float] = None):
        if self._closed:
            raise RuntimeError("PostgreSQL persistence store is closed")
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
                if patience_s is not None:
                    timeout_ms = max(1, int(max(0.0, float(patience_s)) * 1000))
                    connection.execute("SELECT set_config('lock_timeout', %s, true)", (f"{timeout_ms}ms",))
                connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
                                   (self.governed_scope.schema + "\x1fcanonical-native-writer",))
            binding = connection.execute(
                sql.SQL("SELECT tenant_id,workspace_id,source_store_id,native_schema_version FROM {}")
                .format(sql.Identifier(self.governed_scope.schema, "scope_binding"))
            ).fetchone()
            if binding is None or tuple(binding.values()) != (*self.governed_scope.identity, 3):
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
    def _write(self, *, patience_s: Optional[float] = None): return self._connection(write=True, patience_s=patience_s)

    def ready(self):
        with self._read():
            return True

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.executor.shutdown(wait=True)

    def serves_same_store(self, other) -> bool:
        return (
            isinstance(other, PostgreSQLStore)
            and self.dsn == other.dsn
            and self.scope == other.scope
            and self.governed_scope == other.governed_scope
        )

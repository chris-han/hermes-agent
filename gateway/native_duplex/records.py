"""Authenticated display-only native voice history; independent of physical Chat rows."""
from __future__ import annotations

import asyncio
import json
import math
import re
from types import SimpleNamespace

from gateway.config import Platform
from hermes_state_runtime import RuntimeStoreError
from tui_gateway.contracts.canonical import NativeVoiceSessionRecord
from .history import DialogueHistory, _sql


def _position(value):
    if (not isinstance(value, dict) or set(value) != {"ended_at", "epoch"}
            or type(value["ended_at"]) not in (int, float)
            or not math.isfinite(value["ended_at"]) or value["ended_at"] <= 0
            or not isinstance(value["epoch"], str)
            or not re.fullmatch(r"[0-9a-f]{32}", value["epoch"])):
        raise RuntimeStoreError("invalid_params")
    return value["ended_at"], value["epoch"]


async def read_records(connection, ref, params):
    owner, actor = connection.authority, connection.actor
    limit, before = params.get("limit", 20), params.get("before")
    if type(limit) is not int or not 1 <= limit <= 50:
        raise RuntimeStoreError("invalid_params")
    position = _position(before) if before is not None else None

    def verify():
        owner.authorize(actor, ref, "session:read")
        live = owner.sessions.get(ref.session_id)
        subscription = connection.subscriptions.get(ref.session_id)
        if (live is None or live.source is None or live.source.platform != Platform.LOCAL
                or live.source.user_id != actor.subject or not subscription
                or live.subscribers.get(subscription) != actor
                or connection.actor != actor or connection.authority is not owner):
            raise RuntimeStoreError("permission_denied")

    verify()
    prefix = DialogueHistory(SimpleNamespace(ref=ref, actor=actor)).post_prefix

    def read():
        verify()
        pattern = prefix.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
        # Restrict JSON parsing to this actor's immutable native receipts. The
        # materialized CTE prevents unrelated state_meta values being cast.
        s_time = "CAST(json_extract(value, '$.ended_at') AS REAL)"
        p_time = "CAST(value::jsonb->>'ended_at' AS double precision)"
        sql = ("WITH own AS MATERIALIZED (SELECT key,value FROM state_meta WHERE key LIKE {ph} ESCAPE '!') "
               "SELECT key,value FROM own {where} ORDER BY {ts} DESC,key DESC LIMIT {ph}")
        def query(ph, ts):
            where = (f"WHERE ({ts} < {ph} OR ({ts} = {ph} AND key < {ph}))"
                     if position is not None else "")
            return sql.format(ph=ph, where=where, ts=ts)
        args = (pattern, position[0], position[0], prefix + position[1], limit + 1) if position else (pattern, limit + 1)
        with owner.db._read_ctx() as conn:
            rows = _sql(conn, query("?", s_time), query("%s", p_time), args).fetchall()
        values = []
        for key, raw in rows:
            try:
                obj = json.loads(raw)
                if _position({"epoch": obj["epoch"], "ended_at": obj["ended_at"]}) and key != prefix + obj["epoch"]:
                    raise ValueError("receipt identity")
                record = NativeVoiceSessionRecord.model_validate(obj, strict=True).model_dump(exclude_none=True)
                values.append(record)
            except (ValueError, TypeError, KeyError, RuntimeStoreError) as exc:
                raise RuntimeStoreError("storage_unavailable") from exc
        verify()
        return values

    values = await asyncio.to_thread(read)
    verify()
    # Queue ownership belongs to the event loop. A worker can read progress
    # just before a terminal commit removes the job. Only classify an orphan
    # after a fresh snapshot taken *after* observing its absence.
    queue = getattr(getattr(owner.runner, "_native_voice", None), "transcriptions", None)
    missing = {r["epoch"] for r in values if r["status"] in ("queued", "transcribing")
               and (queue is None or not queue.active(prefix + r["epoch"]))}
    if missing:
        values = await asyncio.to_thread(read)
        verify()
        for r in values:
            if r["epoch"] in missing and r["status"] in ("queued", "transcribing"):
                r.update(status="cancelled", partial=True)
    records = [{"record_id": "native_voice_session:" + r["epoch"], "role": "system",
                "display_kind": "native_voice_session", "timestamp": r["ended_at"], "content": "",
                "display_metadata": {"native_voice_session": r}} for r in values[:limit]]
    cursor = {"ended_at": values[limit - 1]["ended_at"], "epoch": values[limit - 1]["epoch"]} if len(values) > limit else None
    return {"session_id": ref.session_id, "records": records, "next_cursor": cursor}

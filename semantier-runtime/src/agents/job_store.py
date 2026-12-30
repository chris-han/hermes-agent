from __future__ import annotations

from contextlib import contextmanager
import json
import os
import re
import sqlite3
from storage import hosted_postgres as hosted
from datetime import datetime, timedelta, timezone
from pathlib import Path
import uuid
from typing import Any


class JobNotFoundError(KeyError):
    pass


_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


_protected_execution_path: Path | None = None


def pin_protected_execution_store() -> None:
    """Retain the combined Runtime's authorized task store across Hermes profile scopes."""
    from agents.wingman_reminder_projection import _require_protected_runtime

    _require_protected_runtime()
    root = os.environ.get("SEMANTIER_LOCAL_STATE_DIR")
    if not root or not Path(root).is_absolute():
        raise RuntimeError("Protected work requires an explicit execution store")
    path = Path(root).resolve() / "state.db"
    hosted.mapped_store("execution", path)

    global _protected_execution_path
    if _protected_execution_path not in (None, path):
        raise RuntimeError("Protected execution store changed")
    _protected_execution_path = path


def protected_execution_path() -> Path | None:
    return _protected_execution_path


def _db_path() -> Path:
    from agents.corework_execution import selected_execution_path

    selected = selected_execution_path()
    if selected is not None:
        return selected
    if _protected_execution_path is not None:
        return _protected_execution_path
    # Use the launcher's shared root only after explicit Work bindings.
    # PostgreSQL needs the mapping key without creating local storage.
    from runtime_paths import _DEFAULT_RUNTIME_ROOT, platform_runtime_root

    if not hosted.enabled():
        return platform_runtime_root() / "state.db"
    root = os.environ.get("SEMANTIER_LOCAL_STATE_DIR") or _DEFAULT_RUNTIME_ROOT
    return Path(root).expanduser().resolve() / "state.db"


def _connect() -> sqlite3.Connection:
    if hosted.enabled():
        conn = hosted.connect_authority('execution', _db_path())
        _ensure_schema(conn)
        return conn
    conn = sqlite3.connect(str(_db_path()))
    conn.row_factory = sqlite3.Row
    _ensure_schema(conn)
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    if hosted.is_postgres(conn):
        hosted.require_tables(conn, 'semantier_jobs')
        return
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS semantier_jobs (
            job_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            workspace_id TEXT NOT NULL,
            organization_id TEXT,
            state TEXT NOT NULL,
            enabled INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            PRIMARY KEY(user_id, workspace_id, job_id)
        )
        """
    )
    pk_columns = [
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(semantier_jobs)").fetchall()
        if int(row["pk"] or 0) > 0
    ]
    if pk_columns == ["job_id"]:
        conn.execute("ALTER TABLE semantier_jobs RENAME TO semantier_jobs_legacy")
        conn.execute(
            """
            CREATE TABLE semantier_jobs (
                job_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                workspace_id TEXT NOT NULL,
                organization_id TEXT,
                state TEXT NOT NULL,
                enabled INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY(user_id, workspace_id, job_id)
            )
            """
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO semantier_jobs(
                job_id, user_id, workspace_id, organization_id,
                state, enabled, created_at, updated_at, payload_json
            )
            SELECT
                job_id, user_id, workspace_id, organization_id,
                state, enabled, created_at, updated_at, payload_json
            FROM semantier_jobs_legacy
            """
        )
        conn.execute("DROP TABLE semantier_jobs_legacy")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_semantier_jobs_owner
        ON semantier_jobs(user_id, workspace_id, updated_at)
        """
    )
    conn.commit()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _coerce_utc_iso(value: Any, fallback: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return fallback
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return fallback
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _coerce_enabled(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _normalize_job_timestamps(job: dict[str, Any], *, fallback: str) -> None:
    for key in (
        "created_at",
        "updated_at",
        "next_run_at",
        "last_run_at",
        "paused_at",
        "triggered_at",
    ):
        if job.get(key) is not None:
            job[key] = _coerce_utc_iso(job.get(key), fallback)
    schedule = job.get("schedule")
    if isinstance(schedule, dict) and schedule.get("run_at") is not None:
        schedule["run_at"] = _coerce_utc_iso(schedule.get("run_at"), fallback)


def normalize_job_schedule(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        expr = str(
            value.get("expr") or value.get("display") or "* * * * *"
        ).strip()
        return {
            "kind": str(value.get("kind") or "cron").strip() or "cron",
            "expr": expr or "* * * * *",
            "display": str(value.get("display") or expr or "* * * * *").strip(),
        }
    expr = str(value or "").strip() or "* * * * *"
    return {"kind": "cron", "expr": expr, "display": expr}


def _job_payload_from_row(row: sqlite3.Row) -> dict[str, Any]:
    payload = json.loads(str(row["payload_json"] or "{}"))
    if not isinstance(payload, dict):
        payload = {}
    payload["id"] = str(row["job_id"])
    payload["enabled"] = bool(row["enabled"])
    payload["state"] = str(row["state"])
    payload["created_at"] = str(row["created_at"])
    payload["updated_at"] = str(row["updated_at"])
    payload.setdefault("last_run_success", None)
    return payload


def list_jobs(
    *,
    user_id: str,
    workspace_id: str,
    include_disabled: bool = True,
) -> list[dict[str, Any]]:
    conn = _connect()
    try:
        sql = hosted.sql_query("""
            SELECT * FROM semantier_jobs
            WHERE user_id = ? AND workspace_id = ?
        """, """
            SELECT * FROM semantier_jobs
            WHERE user_id = %s AND workspace_id = %s
        """)
        params: list[Any] = [user_id, workspace_id]
        if not include_disabled:
            sql += " AND enabled = 1"
        sql += " ORDER BY updated_at DESC, created_at DESC"
        rows = conn.execute(sql, params).fetchall()
        return [_job_payload_from_row(row) for row in rows]
    finally:
        conn.close()


def get_job(*, user_id: str, workspace_id: str, job_id: str) -> dict[str, Any] | None:
    conn = _connect()
    try:
        row = conn.execute(
            hosted.sql_query("""
            SELECT * FROM semantier_jobs
            WHERE job_id = ? AND user_id = ? AND workspace_id = ?
            """, """
            SELECT * FROM semantier_jobs
            WHERE job_id = %s AND user_id = %s AND workspace_id = %s
            """),
            (job_id, user_id, workspace_id),
        ).fetchone()
        return _job_payload_from_row(row) if row is not None else None
    finally:
        conn.close()


def create_job(
    *,
    user_id: str,
    workspace_id: str,
    organization_id: str | None = None,
    payload: dict[str, Any],
) -> dict[str, Any]:
    if payload.get('kind') == 'managed_work.v1':
        raise ValueError('managed work must be created by its owner')
    now = utc_now_iso()
    requested_job_id = str(payload.get("id") or "").strip()
    job_id = (
        requested_job_id if _JOB_ID_RE.match(requested_job_id) else uuid.uuid4().hex[:12]
    )
    existing = get_job(user_id=user_id, workspace_id=workspace_id, job_id=job_id)
    if existing and existing.get('kind') == 'managed_work.v1':
        raise ValueError('managed work cannot be overwritten by legacy jobs')
    schedule = normalize_job_schedule(payload.get("schedule"))
    name = str(payload.get("name") or "scheduled-job").strip() or "scheduled-job"
    prompt = str(payload.get("prompt") or "").strip()
    enabled = _coerce_enabled(payload.get("enabled", True))
    state = str(payload.get("state") or ("active" if enabled else "paused")).strip()
    if not state:
        state = "active" if enabled else "paused"
    created_at = _coerce_utc_iso(
        payload.get("created_at"),
        str(existing.get("created_at")) if existing else now,
    )
    updated_at = _coerce_utc_iso(payload.get("updated_at"), now)
    job: dict[str, Any] = {
        "id": job_id,
        "name": name,
        "prompt": prompt,
        "schedule": schedule,
        "schedule_display": schedule["display"],
        "enabled": enabled,
        "state": state,
        "next_run_at": None,
        "last_run_at": None,
        "last_run_success": None,
        "created_at": created_at,
        "updated_at": updated_at,
        "skills": (
            payload.get("skills") if isinstance(payload.get("skills"), list) else []
        ),
        "deliver": payload.get("deliver") or [],
    }
    for key, value in payload.items():
        if key in {"id", "user_id", "workspace_id", "organization_id"}:
            continue
        if key not in job or job[key] in (None, "", []):
            job[key] = value
    repeat = payload.get("repeat")
    if isinstance(repeat, int):
        job["repeat"] = {"times": repeat, "completed": 0}
    _normalize_job_timestamps(job, fallback=now)
    conn = _connect()
    try:
        cur = conn.execute(
            hosted.sql_query("""
            INSERT INTO semantier_jobs(
                job_id, user_id, workspace_id, organization_id,
                state, enabled, created_at, updated_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, workspace_id, job_id) DO UPDATE SET
                organization_id = excluded.organization_id,
                state = excluded.state,
                enabled = excluded.enabled,
                updated_at = excluded.updated_at,
                payload_json = excluded.payload_json
            WHERE COALESCE(json_extract(semantier_jobs.payload_json, '$.kind'),'') != 'managed_work.v1'
            """, """
            INSERT INTO semantier_jobs(
                job_id, user_id, workspace_id, organization_id,
                state, enabled, created_at, updated_at, payload_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT ON CONSTRAINT semantier_jobs_pkey DO UPDATE SET
                organization_id = excluded.organization_id,
                state = excluded.state,
                enabled = excluded.enabled,
                updated_at = excluded.updated_at,
                payload_json = excluded.payload_json
            WHERE COALESCE(semantier_jobs.payload_json::jsonb->>'kind','') != 'managed_work.v1'
            """),
            (
                job_id,
                user_id,
                workspace_id,
                organization_id,
                job["state"],
                1 if job["enabled"] else 0,
                job["created_at"],
                job["updated_at"],
                json.dumps(job, ensure_ascii=False, sort_keys=True),
            ),
        )
        if cur.rowcount != 1:
            raise ValueError('managed work cannot be overwritten by legacy jobs')
        conn.commit()
    finally:
        conn.close()
    return job


def update_job(
    *,
    user_id: str,
    workspace_id: str,
    job_id: str,
    updates: dict[str, Any],
) -> dict[str, Any]:
    current = get_job(user_id=user_id, workspace_id=workspace_id, job_id=job_id)
    if current is None:
        raise JobNotFoundError(job_id)
    if current.get('kind') == 'managed_work.v1' or updates.get('kind') == 'managed_work.v1':
        raise ValueError('managed work cannot be updated by legacy jobs')
    job = dict(current)
    job.update(updates)
    if "schedule" in updates:
        schedule = normalize_job_schedule(updates.get("schedule"))
        job["schedule"] = schedule
        job["schedule_display"] = schedule["display"]
    enabled = _coerce_enabled(job.get("enabled", True))
    state = str(job.get("state") or ("active" if enabled else "paused"))
    now = utc_now_iso()
    job["id"] = job_id
    job["enabled"] = enabled
    job["state"] = state
    job["updated_at"] = now
    _normalize_job_timestamps(job, fallback=now)
    conn = _connect()
    try:
        cur = conn.execute(
            hosted.sql_query("""
            UPDATE semantier_jobs
            SET state = ?, enabled = ?, updated_at = ?, payload_json = ?
            WHERE job_id = ? AND user_id = ? AND workspace_id = ?
              AND COALESCE(json_extract(payload_json, '$.kind'),'') != 'managed_work.v1'
            """, """
            UPDATE semantier_jobs
            SET state = %s, enabled = %s, updated_at = %s, payload_json = %s
            WHERE job_id = %s AND user_id = %s AND workspace_id = %s
              AND COALESCE(payload_json::jsonb->>'kind','') != 'managed_work.v1'
            """),
            (
                state,
                1 if enabled else 0,
                now,
                json.dumps(job, ensure_ascii=False, sort_keys=True),
                job_id,
                user_id,
                workspace_id,
            ),
        )
        if cur.rowcount != 1:
            raise ValueError('managed work cannot be updated by legacy jobs')
        if hosted.enabled():
            from agents.operations_task_events import capture_task
            capture_task(conn,user_id=user_id,job=job)
        conn.commit()
    finally:
        conn.close()
    return job


def delete_job(*, user_id: str, workspace_id: str, job_id: str) -> None:
    conn = _connect()
    try:
        cur = conn.execute(
            hosted.sql_query("""
            DELETE FROM semantier_jobs
            WHERE job_id = ? AND user_id = ? AND workspace_id = ?
              AND COALESCE(json_extract(payload_json, '$.kind'),'') != 'managed_work.v1'
            """, """
            DELETE FROM semantier_jobs
            WHERE job_id = %s AND user_id = %s AND workspace_id = %s
              AND COALESCE(payload_json::jsonb->>'kind','') != 'managed_work.v1'
            """),
            (job_id, user_id, workspace_id),
        )
        conn.commit()
        if cur.rowcount < 1:
            raise JobNotFoundError(job_id)
    finally:
        conn.close()


def claim_independent_task(*, context, task_id, request_hash, payload):
    """Atomic, durable at-most-once dispatch identity in the existing job owner.

    Replays return the retained task, including uncertain/interrupted outcomes.
    They never schedule a second process. Task jobs are disabled for cron.
    """
    if not hosted.enabled():
        raise RuntimeError('independent tasks require PostgreSQL')
    if not _JOB_ID_RE.fullmatch(task_id):
        raise ValueError('invalid task request identity')
    now = utc_now_iso()
    job = {**payload, 'kind': 'independent_task', 'request_hash': request_hash,
           'id': task_id, 'state': 'queued', 'enabled': False,
           'created_at': now, 'updated_at': now, 'events': []}
    with _connect() as conn:
        row = conn.execute('''INSERT INTO semantier_jobs
            (job_id,user_id,workspace_id,organization_id,state,enabled,created_at,updated_at,payload_json)
            VALUES(%s,%s,%s,%s,'queued',0,%s,%s,%s)
            ON CONFLICT ON CONSTRAINT semantier_jobs_pkey DO NOTHING RETURNING job_id''',
            (task_id, context.user_id, context.workspace_id, context.organization_id, now, now,
             json.dumps(job, sort_keys=True))).fetchone()
        current = conn.execute('SELECT * FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s AND job_id=%s',
            (context.user_id, context.workspace_id, task_id)).fetchone()
        retained = _job_payload_from_row(current)
        if retained.get('kind') != 'independent_task' or retained.get('request_hash') != request_hash:
            raise ValueError('request identity already belongs to different input')
        if row is not None:
            from agents.operations_task_events import capture_task
            capture_task(conn,user_id=context.user_id,job=retained)
    return retained, row is not None


def interrupt_independent_tasks():
    """Cold-start refusal: a lost process is uncertain, never automatically rerun."""
    with _connect() as c:
        rows = c.execute("SELECT user_id,workspace_id,job_id,payload_json FROM semantier_jobs WHERE state IN ('queued','running') AND enabled=0").fetchall()
        for row in rows:
            payload = json.loads(row['payload_json'])
            if payload.get('kind') != 'independent_task':
                continue
            payload.update(state='interrupted', error='executor_lost_outcome_uncertain', updated_at=utc_now_iso())
            c.execute("UPDATE semantier_jobs SET state='interrupted',updated_at=%s,payload_json=%s WHERE user_id=%s AND workspace_id=%s AND job_id=%s", (payload['updated_at'], json.dumps(payload, sort_keys=True), row['user_id'], row['workspace_id'], row['job_id']))


def claim_managed_work(*, context, work_id, request_hash, title, work_input, schedule=None, kind="managed_work.v1"):
    """Insert an immutable owner-scoped management identity without upsert."""
    if not hosted.enabled():
        raise RuntimeError('managed work requires PostgreSQL')
    if not _JOB_ID_RE.fullmatch(work_id):
        raise ValueError('invalid work identity')
    now = utc_now_iso()
    if kind not in {'managed_work.v1', 'managed_schedule.v1'}: raise ValueError('unsupported managed job kind')
    payload = {'id':work_id, 'kind':kind, 'request_hash':request_hash,
               'title':title, 'input':work_input, 'responsibility_id':None,
               'created_at':now, 'updated_at':now, 'enabled':False, 'state':'setup',
               'accountable_owner':{'user_id':context.user_id},
               'responsible_executor':{'kind':'current_owner','user_id':context.user_id}}
    if schedule is not None:
        payload['schedule'] = schedule
    with _connect() as c:
        row = c.execute('''INSERT INTO semantier_jobs(job_id,user_id,workspace_id,organization_id,state,enabled,created_at,updated_at,payload_json)
            VALUES(%s,%s,%s,%s,'setup',0,%s,%s,%s)
            ON CONFLICT ON CONSTRAINT semantier_jobs_pkey DO NOTHING RETURNING job_id''',
            (work_id, context.user_id, context.workspace_id, context.organization_id, now, now, json.dumps(payload,sort_keys=True))).fetchone()
        current = c.execute('SELECT * FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s AND job_id=%s',
            (context.user_id,context.workspace_id,work_id)).fetchone()
        if current['organization_id'] != context.organization_id:
            raise PermissionError('work organization mismatch')
        retained = _job_payload_from_row(current)
        if retained.get('kind') != kind or retained.get('request_hash') != request_hash:
            raise ValueError('work request identity conflict')
    return retained, row is not None


def append_managed_comment(*, context, work_id, request_id, content, expected_version):
    """Append a scoped, idempotent comment without mutating lifecycle."""
    with _connect() as conn:
        row = conn.execute("SELECT * FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND job_id=%s FOR UPDATE",
            (context.user_id, context.workspace_id, context.organization_id, work_id)).fetchone()
        if row is None:
            raise KeyError(work_id)
        data = _job_payload_from_row(row)
        if data.get('kind') != 'managed_work.v1':
            raise KeyError(work_id)
        comments = data.setdefault('comments', [])
        prior = next((item for item in comments if item['request_id'] == request_id), None)
        if prior is not None:
            if prior['content'] != content or prior['version'] != expected_version + 1:
                raise ValueError('comment identity conflict')
            return prior
        if expected_version != len(comments):
            raise ValueError('comment version conflict')
        if len(comments) >= 256:
            raise ValueError('comment limit reached')
        item = {'request_id':request_id, 'content':content, 'author_id':context.user_id,
                'created_at':utc_now_iso(), 'version':len(comments)+1}
        comments.append(item)
        conn.execute("UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND job_id=%s",
            (json.dumps(data,sort_keys=True,ensure_ascii=False),utc_now_iso(),context.user_id,context.workspace_id,context.organization_id,work_id))
        return item


def append_managed_reference(*, context, work_id, request_id, ref, expected_version):
    """Retain one exact already-authorized work reference, not a capability."""
    with _connect() as conn:
        row = conn.execute("SELECT * FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND job_id=%s FOR UPDATE",
            (context.user_id, context.workspace_id, context.organization_id, work_id)).fetchone()
        if row is None:
            raise KeyError(work_id)
        data = _job_payload_from_row(row)
        if data.get('kind') != 'managed_work.v1':
            raise KeyError(work_id)
        refs = data.setdefault('references', [])
        prior = next((item for item in refs if item['request_id'] == request_id), None)
        if prior is not None:
            if prior['ref'] != ref or prior['version'] != expected_version + 1:
                raise ValueError('reference identity conflict')
            return prior
        if expected_version != len(refs):
            raise ValueError('reference version conflict')
        if len(refs) >= 256:
            raise ValueError('reference limit reached')
        target = conn.execute("SELECT payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND job_id=%s",
            (context.user_id, context.workspace_id, context.organization_id, ref)).fetchone()
        if target is None or json.loads(target['payload_json']).get('kind') != 'managed_work.v1':
            raise KeyError(ref)
        item = {'request_id':request_id, 'kind':'work', 'ref':ref, 'author_id':context.user_id,
                'created_at':utc_now_iso(), 'version':len(refs)+1}
        refs.append(item)
        conn.execute("UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND job_id=%s",
            (json.dumps(data,sort_keys=True,ensure_ascii=False),utc_now_iso(),context.user_id,context.workspace_id,context.organization_id,work_id))
        return item


def list_managed_work(*, context, limit, cursor, origin_chat=None, profile_work=False):
    """Bounded keyset query, optionally limited to results for one source Chat."""
    if not hosted.enabled():
        raise RuntimeError('managed work requires PostgreSQL')
    args = [context.user_id, context.workspace_id, context.organization_id, cursor]
    query = """SELECT * FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s
        AND organization_id=%s AND payload_json::jsonb->>'kind'='managed_work.v1' AND job_id>%s"""
    if origin_chat is not None:
        from contracts.operations_schedule import OPERATIONS_CHAT
        query += """ AND payload_json::jsonb ? 'result_hash'
            AND payload_json::jsonb #>> '{input,kind}'=%s
            AND payload_json::jsonb #>> '{input,origin_session_ref}'=%s"""
        args.extend((OPERATIONS_CHAT, origin_chat))
    if profile_work:
        query += " AND jsonb_typeof(payload_json::jsonb #> '{schedule,winman_reminder}')='object'"
    query += " ORDER BY job_id LIMIT %s"
    args.append(limit + 1)
    with _connect() as c:
        rows = c.execute(query, args).fetchall()
    return [_job_payload_from_row(row) for row in rows]


def store_managed_result(conn, *, context, work_id, result, result_hash, attempt_hash):
    """Commit result with the durable owner's current-claim transaction."""
    row=conn.execute('''SELECT payload_json,organization_id FROM semantier_jobs
        WHERE user_id=%s AND workspace_id=%s AND job_id=%s FOR UPDATE''',
        (context.user_id,context.workspace_id,work_id)).fetchone()
    if not row or row['organization_id']!=context.organization_id:
        raise KeyError(work_id)
    data=json.loads(row['payload_json'])
    if data.get('kind')!='managed_work.v1' or 'result_hash' in data:
        raise ValueError('work result conflict')
    data.update(result=result,result_hash=result_hash,result_attempt_hash=attempt_hash)
    conn.execute('''UPDATE semantier_jobs SET payload_json=%s,updated_at=%s
        WHERE user_id=%s AND workspace_id=%s AND job_id=%s''',
        (json.dumps(data,sort_keys=True),utc_now_iso(),context.user_id,context.workspace_id,work_id))


def bind_managed_work(*, context, work_id, responsibility_id):
    """Bind only the exact managed identity, preserving its immutable request."""
    with _connect() as c:
        row=c.execute("SELECT * FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND job_id=%s FOR UPDATE",(context.user_id,context.workspace_id,context.organization_id,work_id)).fetchone()
        if row is None: raise KeyError(work_id)
        data=_job_payload_from_row(row)
        if data.get('kind')!='managed_work.v1' or data.get('responsibility_id') not in (None,responsibility_id):
            raise ValueError('managed binding conflict')
        data['responsibility_id']=responsibility_id
        c.execute("UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE user_id=%s AND workspace_id=%s AND job_id=%s",(json.dumps(data,sort_keys=True),utc_now_iso(),context.user_id,context.workspace_id,work_id))
    return get_job(user_id=context.user_id,workspace_id=context.workspace_id,job_id=work_id)


def reserve_managed_execution(*, context, work_id, run_id, claim, skill=None, model_binding=None):
    """Record one launch reservation on the scoped managed-work owner."""
    with _connect() as conn:
        row = conn.execute('''SELECT payload_json, organization_id FROM semantier_jobs
            WHERE user_id=%s AND workspace_id=%s AND job_id=%s FOR UPDATE''',
            (context.user_id, context.workspace_id, work_id)).fetchone()
        if not row or row['organization_id'] != context.organization_id:
            raise KeyError(work_id)
        data = json.loads(row['payload_json'])
        if data.get('kind') != 'managed_work.v1' or data.get('responsibility_id') != claim.responsibility_id:
            raise ValueError('managed execution binding conflict')
        if 'execution_reservation' in data:
            return False
        data['execution_reservation'] = {
            'run_id': run_id, 'responsibility_id': claim.responsibility_id,
            'lease_epoch': claim.lease_epoch, 'checkpoint_version': claim.checkpoint_version,
            'state': 'reserved', 'reserved_at': utc_now_iso(),
        }
        if skill is not None:
            data['execution_reservation']['skill'] = skill
        if model_binding is not None:
            data['execution_reservation']['model_binding'] = model_binding
        conn.execute('''UPDATE semantier_jobs SET payload_json=%s,updated_at=%s
            WHERE user_id=%s AND workspace_id=%s AND job_id=%s''',
            (json.dumps(data, sort_keys=True), utc_now_iso(), context.user_id, context.workspace_id, work_id))
        return True


def retain_platform_occurrence_reservation(conn, *, context, work_id, expected_input,
                                           prior, claim, run_id, attempt):
    """Existing Work/checkpoint transaction; only a replay-safe typed occurrence."""
    from contracts.platform_data_pipeline import validate_work

    validate_work(expected_input)
    scope = (context.user_id, context.workspace_id, context.organization_id, work_id)
    row = conn.execute("""SELECT payload_json FROM semantier_jobs
        WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND job_id=%s FOR UPDATE""", scope).fetchone()
    if row is None:
        raise KeyError(work_id)
    data = json.loads(row["payload_json"])
    if (data.get("kind") != "managed_work.v1" or data.get("input") != expected_input
            or data.get("execution_reservation") != prior or data.get("result_hash")
            or data.get("responsibility_id") != claim.responsibility_id
            or (prior and prior.get("lease_epoch", 0) >= claim.lease_epoch)):
        raise PermissionError("platform occurrence reservation changed")
    history = list((prior or {}).get("platform_prior_attempts") or [])
    if prior:
        history.append({key: prior[key] for key in ("run_id", "lease_epoch", "state", "reserved_at")})
    data["execution_reservation"] = {
        "run_id": run_id, "responsibility_id": claim.responsibility_id,
        "lease_epoch": claim.lease_epoch, "checkpoint_version": claim.checkpoint_version,
        "state": "reserved", "reserved_at": utc_now_iso(),
        "platform_attempt": attempt, "platform_prior_attempts": history[-10:],
    }
    conn.execute("""UPDATE semantier_jobs SET payload_json=%s,updated_at=%s
        WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND job_id=%s""",
        (json.dumps(data, sort_keys=True), utc_now_iso(), *scope))


@contextmanager
def _managed_native_receipt_row(*, context, work_id, expected_input, run_id, claim, live_required, claim_error="native work claim unavailable or expired",
                                identity_error="native work execution identity mismatch"):
    from agents.durable_responsibility import StaleResponsibilityClaim

    scope = (context.user_id, context.workspace_id, context.organization_id, work_id)
    with _connect() as conn:
        if live_required:
            fence = conn.execute("""SELECT responsibility_id FROM semantier_responsibilities
                WHERE responsibility_id=%s AND lifecycle_state='RUNNING' AND lease_owner=%s
                  AND lease_epoch=%s AND checkpoint_version=%s
                  AND CAST(lease_expires_at AS timestamptz)>clock_timestamp() FOR UPDATE""",
                (claim.responsibility_id, claim.owner_id, claim.lease_epoch, claim.checkpoint_version)).fetchone()
            if fence is None:
                raise StaleResponsibilityClaim(claim_error)
        row = conn.execute("""SELECT payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s
            AND organization_id=%s AND job_id=%s FOR UPDATE""", scope).fetchone()
        if row is None:
            raise KeyError(work_id)
        data = json.loads(row["payload_json"])
        reservation = data.get("execution_reservation") or {}
        if (data.get("kind") != "managed_work.v1" or data.get("input") != expected_input
                or reservation.get("run_id") != run_id
                or reservation.get("responsibility_id") != claim.responsibility_id
                or reservation.get("lease_epoch") != claim.lease_epoch
                or reservation.get("checkpoint_version") != claim.checkpoint_version
                or reservation.get("state") not in {"reserved", "completed"}):
            raise StaleResponsibilityClaim(identity_error)
        yield conn, data, reservation, scope


def _retain_native_receipt_state(conn, data, reservation, scope, *, key, prior, state, error_label="native work"):
    from agents.durable_responsibility import StaleResponsibilityClaim

    if prior != state:
        if reservation.get("state") != "reserved":
            raise StaleResponsibilityClaim(error_label + " already terminal")
        reservation[key] = state
        conn.execute("""UPDATE semantier_jobs SET payload_json=%s,updated_at=%s
            WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND job_id=%s""",
            (json.dumps(data, sort_keys=True), utc_now_iso(), *scope))


def retain_managed_social_draft_effect(*, context, work_id, expected_input, run_id, claim,
                                       action, target, witness=None, draft_ref=None):
    """Preserve the incumbent native Word owner, using the same generic row fence."""
    from contracts.social_draft_receipt import transition

    with _managed_native_receipt_row(
        context=context, work_id=work_id, expected_input=expected_input, run_id=run_id, claim=claim,
        live_required=action in {"reserve_import", "reserve_save", "attest_prefilled"},
        claim_error="social draft work claim unavailable or expired",
        identity_error="social draft execution identity mismatch",
    ) as (conn, data, reservation, scope):
        prior = reservation.get("social_draft")
        state, result = transition(prior, action, target, witness, draft_ref)
        _retain_native_receipt_state(conn, data, reservation, scope, key="social_draft", prior=prior, state=state, error_label="social draft work")
        return {**result, "work_ref": work_id, "receipt": state}


def _checked_native_transition(contract, old, *, starts, receipt_only, action, target, witness, reference):
    """Check the signed handler's proposed state before allocating any dispatch permit."""
    from copy import deepcopy
    from agents.durable_responsibility import StaleResponsibilityClaim

    prior = old["state"] if old is not None else None
    state, result = contract.transition(deepcopy(prior), action, target, witness, reference)
    if (type(state) is not dict or type(result) is not dict
            or set(result) != {"status", "dispatch", "reconcile_only"}
            or type(result["dispatch"]) is not bool or type(result["reconcile_only"]) is not bool
            or type(result["status"]) is not str or state.get("status") != result["status"]
            or (result["dispatch"] and (not starts or state == prior or result["reconcile_only"]))):
        raise ValueError("NATIVE_EFFECT_INVALID_TRANSITION")
    terminal = contract.terminal(action, result)
    if type(terminal) is not bool or terminal and result["dispatch"]:
        raise ValueError("NATIVE_EFFECT_INVALID_TERMINAL")
    if receipt_only and terminal and (old is None or old.get("terminal") is not True):
        raise PermissionError("NATIVE_WORK_PHYSICAL_RECEIPT_REQUIRED")
    if old is not None and old.get("terminal") is True:
        if state != prior or result["dispatch"]:
            raise StaleResponsibilityClaim("terminal native receipt cannot dispatch")
        terminal = True
    return state, result, terminal


def retain_managed_protected_native_receipt(*, context, active, work_id, title, expected_input, run_id,
                                            claim, action, target, witness=None, reference=None):
    """The admitted verified-release handler's pure transition, in the existing Work row."""
    from hashlib import sha256
    from agents.durable_responsibility import StaleResponsibilityClaim
    from agents.native_protected_operation import (
        current_native_receipt_contract, hosted_work_binding, native_work_receipt_only, require_protected_native_work, retain_native_work_reservation,
    )

    def current():
        return require_protected_native_work(context, work_id, title, expected_input, active=active)

    current()
    if run_id != "native-" + work_id:
        raise PermissionError("NATIVE_EFFECT_OWNER_REQUIRED")
    contract = current_native_receipt_contract(active)
    if expected_input.get("receipt_namespace") != contract.namespace:
        raise PermissionError("NATIVE_EFFECT_OWNER_REQUIRED")
    starts = contract.starts(action)
    if type(starts) is not bool:
        raise ValueError("NATIVE_EFFECT_INVALID")
    receipt_only = native_work_receipt_only(active)
    binding = hosted_work_binding(active) if receipt_only else None
    if receipt_only and not starts:
        raise PermissionError("NATIVE_WORK_PHYSICAL_RECEIPT_REQUIRED")
    with _managed_native_receipt_row(
        context=context, work_id=work_id, expected_input=expected_input, run_id=run_id, claim=claim,
        live_required=True,
    ) as (conn, data, reservation, scope):
        if data.get("title") != title:
            raise StaleResponsibilityClaim("native work title changed")
        old = reservation.get("protected_native_receipt")
        if old is not None and (type(old) is not dict or old.get("namespace") != contract.namespace
                                or type(old.get("state")) is not dict):
            raise StaleResponsibilityClaim("native receipt contract changed")
        handoff = old.get("hosted_handoff") if old is not None else None
        if handoff is not None:
            if (not receipt_only or type(handoff) is not dict
                    or (handoff.get("selection"), handoff.get("turn")) != binding
                    or handoff.get("state") not in ("reserved", "consumed")):
                raise PermissionError("NATIVE_WORK_HOSTED_HANDOFF_REQUIRED")
        state, result, terminal = _checked_native_transition(
            contract, old, starts=starts, receipt_only=receipt_only, action=action,
            target=target, witness=witness, reference=reference,
        )
        envelope = {"namespace": contract.namespace, "state": state, "terminal": terminal}
        raw = json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode()
        if len(raw) > 32768:
            raise ValueError("NATIVE_EFFECT_RECEIPT_TOO_LARGE")
        permit = None
        if result["dispatch"]:
            if handoff is not None:
                raise PermissionError("NATIVE_WORK_HOSTED_HANDOFF_REPLAY")
            permit = sha256(raw).hexdigest()
            retain_native_work_reservation(active, permit)
            if receipt_only:
                handoff = {"state": "reserved", "permit_digest": permit,
                           "selection": binding[0], "turn": binding[1]}
        if handoff is not None:
            envelope["hosted_handoff"] = handoff
        _retain_native_receipt_state(conn, data, reservation, scope,
                                     key="protected_native_receipt", prior=old, state=envelope)
    current()
    value = {**result, "work_ref": work_id, "receipt": state, "receipt_terminal": terminal}
    if permit is not None:
        value["permit_digest"] = permit
    if receipt_only:
        # Hosted source/Work authority reserves durable state only. A later
        # real original-window native session must independently consume the
        # exact same permit and attest the provider result; no remote grant.
        value["native_dispatch_allowed"] = False
        value["dispatch"] = False
        value["awaiting_native_proof"] = permit is not None
        if permit is not None:
            value["hosted_handoff"] = handoff
        value["reconcile_only"] = True
    return value



def consume_hosted_native_work_handoff(*, context, active, work_id, title, expected_input,
                                      run_id, claim, permit_digest):
    """Consume one existing remote Work handoff. This does not permit an effect.

    The original native process still must revalidate its window and one-use
    gesture. A lost acknowledgment here cannot be used to send or retry.
    """
    from agents.native_protected_operation import (
        current_native_receipt_contract, hosted_work_binding, native_work_receipt_only,
        require_protected_native_work,
    )

    def current():
        selected = require_protected_native_work(context, work_id, title, expected_input, active=active)
        if not native_work_receipt_only(active):
            raise PermissionError("NATIVE_WORK_HOSTED_HANDOFF_REQUIRED")
        return selected

    current()
    if run_id != "native-" + work_id:
        raise PermissionError("NATIVE_WORK_HOSTED_HANDOFF_REQUIRED")
    contract = current_native_receipt_contract(active)
    binding = hosted_work_binding(active)
    if not isinstance(permit_digest, str) or not re.fullmatch(r"[a-f0-9]{64}", permit_digest):
        raise PermissionError("NATIVE_WORK_HOSTED_HANDOFF_REQUIRED")
    expected = {"state": "reserved", "permit_digest": permit_digest, "selection": binding[0], "turn": binding[1]}
    with _managed_native_receipt_row(
        context=context, work_id=work_id, expected_input=expected_input,
        run_id=run_id, claim=claim, live_required=True,
    ) as (conn, data, reservation, scope):
        from hashlib import sha256
        envelope = reservation.get("protected_native_receipt")
        if (data.get("title") != title or type(envelope) is not dict
                or envelope.get("namespace") != contract.namespace
                or envelope.get("terminal") is not False or envelope.get("hosted_handoff") != expected):
            raise PermissionError("NATIVE_WORK_HOSTED_HANDOFF_REQUIRED")
        base = {key: envelope[key] for key in ("namespace", "state", "terminal")}
        raw = json.dumps(base, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
        if sha256(raw).hexdigest() != permit_digest:
            raise PermissionError("NATIVE_WORK_HOSTED_HANDOFF_REQUIRED")
        value = {**expected, "state": "consumed"}
        updated = {**envelope, "hosted_handoff": value}
        _retain_native_receipt_state(conn, data, reservation, scope, key="protected_native_receipt",
                                     prior=envelope, state=updated)
    current()
    return {"status": "HANDOFF_CONSUMED", "dispatch": False, "hosted_handoff": value}


def retain_managed_model_start(*, context, work_id, claim, run_id):
    """Commit the first model acceptance only while the exact worker claim is live."""
    from agents.durable_responsibility import StaleResponsibilityClaim

    scope = (context.user_id, context.workspace_id, context.organization_id, work_id)
    with _connect() as conn:
        fence = conn.execute('''SELECT responsibility_id FROM semantier_responsibilities
            WHERE responsibility_id=%s AND lifecycle_state='RUNNING' AND lease_owner=%s
              AND lease_epoch=%s AND checkpoint_version=%s
              AND CAST(lease_expires_at AS timestamptz)>clock_timestamp()
            FOR UPDATE''', (claim.responsibility_id, claim.owner_id, claim.lease_epoch,
                            claim.checkpoint_version)).fetchone()
        if fence is None:
            raise StaleResponsibilityClaim('execution start claim is stale')
        row = conn.execute('''SELECT payload_json FROM semantier_jobs WHERE user_id=%s
            AND workspace_id=%s AND organization_id=%s AND job_id=%s FOR UPDATE''',
            scope).fetchone()
        if row is None:
            raise KeyError(work_id)
        data = json.loads(row['payload_json'])
        reservation = data.get('execution_reservation') or {}
        if (data.get('kind') != 'managed_work.v1' or data.get('responsibility_id') != claim.responsibility_id
                or reservation.get('state') != 'reserved' or reservation.get('run_id') != run_id
                or reservation.get('responsibility_id') != claim.responsibility_id
                or reservation.get('lease_epoch') != claim.lease_epoch
                or reservation.get('checkpoint_version') != claim.checkpoint_version):
            raise StaleResponsibilityClaim('execution start reservation is stale')
        start = reservation.get('start')
        if start is None:
            observed_at = utc_now_iso()
            start = {'observed_at': observed_at, 'source': 'managed-model-accepted'}
            reservation['start'] = start
            conn.execute('''UPDATE semantier_jobs SET payload_json=%s,updated_at=%s
                WHERE user_id=%s AND workspace_id=%s AND organization_id=%s AND job_id=%s''',
                (json.dumps(data, sort_keys=True), observed_at, *scope))
        return start


def store_managed_execution_result(conn, *, context, work_id, claim, run_id, result, result_hash):
    """Bind retained execution outcome to its reservation in the checkpoint transaction."""
    row = conn.execute('''SELECT payload_json,organization_id FROM semantier_jobs
        WHERE user_id=%s AND workspace_id=%s AND job_id=%s FOR UPDATE''',
        (context.user_id, context.workspace_id, work_id)).fetchone()
    if not row or row['organization_id'] != context.organization_id:
        raise KeyError(work_id)
    data = json.loads(row['payload_json'])
    reservation = data.get('execution_reservation') or {}
    if (data.get('kind') != 'managed_work.v1' or 'result_hash' in data or
        reservation.get('state') != 'reserved' or reservation.get('run_id') != run_id or
        reservation.get('responsibility_id') != claim.responsibility_id or
        reservation.get('lease_epoch') != claim.lease_epoch or
        reservation.get('checkpoint_version') != claim.checkpoint_version):
        from agents.durable_responsibility import StaleResponsibilityClaim
        raise StaleResponsibilityClaim('execution reservation is stale')
    reservation['state'] = 'completed'
    data.update(result=result, result_hash=result_hash, result_attempt_hash=claim.owner_id)
    conn.execute('''UPDATE semantier_jobs SET payload_json=%s,updated_at=%s
        WHERE user_id=%s AND workspace_id=%s AND job_id=%s''',
        (json.dumps(data, sort_keys=True), utc_now_iso(), context.user_id, context.workspace_id, work_id))


def retain_weixin_text_draft(*, context, work_id, claim, run_id, draft, kind="text"):
    """Retain one exact proposal per kind and round under the active claim."""
    if kind not in {"text", "file"}:
        raise ValueError("Unsupported Weixin draft kind")
    scope = (context.user_id, context.workspace_id, context.organization_id, work_id)
    with _connect() as connection:
        row = connection.execute(
            "SELECT payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s "
            "AND organization_id=%s AND job_id=%s FOR UPDATE", scope,
        ).fetchone()
        if row is None:
            raise KeyError(work_id)
        data = json.loads(row["payload_json"])
        reservation = data.get("execution_reservation") or {}
        if (data.get("kind") != "managed_work.v1" or reservation.get("state") != "reserved"
                or reservation.get("run_id") != run_id
                or reservation.get("responsibility_id") != claim.responsibility_id
                or reservation.get("lease_epoch") != claim.lease_epoch
                or reservation.get("checkpoint_version") != claim.checkpoint_version):
            raise PermissionError("The Weixin execution reservation changed")
        drafts = reservation.setdefault(f"weixin_{kind}_drafts", {})
        tag = str(draft["round"])
        if tag in drafts:
            if drafts[tag] != draft:
                raise ValueError("Weixin draft already retained for this round")
            return
        drafts[tag] = draft
        connection.execute(
            "UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE user_id=%s "
            "AND workspace_id=%s AND organization_id=%s AND job_id=%s",
            (json.dumps(data, sort_keys=True), utc_now_iso(), *scope),
        )


def retain_weixin_text_approval(connection, *, context, work_id, run_id, cursor, approval_round, kind="text"):
    """Retain an approved round and, for text, its first reply boundary."""
    if kind not in {"text", "file"} or (kind == "file" and cursor is not None):
        raise ValueError("Unsupported Weixin approval kind")
    scope = (context.user_id, context.workspace_id, context.organization_id, work_id)
    row = connection.execute(
        "SELECT payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s "
        "AND organization_id=%s AND job_id=%s FOR UPDATE", scope,
    ).fetchone()
    if row is None:
        raise KeyError(work_id)
    data = json.loads(row["payload_json"])
    reservation = data.get("execution_reservation") or {}
    if (data.get("kind") != "managed_work.v1" or reservation.get("state") not in {"reserved", "waiting"}
            or reservation.get("run_id") != run_id):
        raise PermissionError("The Weixin execution reservation changed")
    if cursor is not None:
        reservation.setdefault("weixin_reply_start", cursor)
    rounds = reservation.setdefault(f"weixin_approved_{kind}_rounds", [])
    if approval_round in rounds:
        return
    rounds.append(approval_round)
    connection.execute(
        "UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE user_id=%s "
        "AND workspace_id=%s AND organization_id=%s AND job_id=%s",
        (json.dumps(data, sort_keys=True), utc_now_iso(), *scope),
    )


def retain_weixin_task_reply(connection, *, context, work_id, claim=None, run_id, reply, wait_id=None):
    """Retain the reply in the same transaction as its durable inbox cursor."""
    scope = (context.user_id, context.workspace_id, context.organization_id, work_id)
    row = connection.execute(
        "SELECT payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s "
        "AND organization_id=%s AND job_id=%s FOR UPDATE", scope,
    ).fetchone()
    if row is None:
        raise KeyError(work_id)
    data = json.loads(row["payload_json"])
    reservation = data.get("execution_reservation") or {}
    active = claim is not None and wait_id is None and (
        reservation.get("state") == "reserved"
        and reservation.get("responsibility_id") == claim.responsibility_id
        and reservation.get("lease_epoch") == claim.lease_epoch
        and reservation.get("checkpoint_version") == claim.checkpoint_version
    )
    parked = claim is None and wait_id is not None and (
        reservation.get("state") == "waiting_peer" and reservation.get("weixin_peer_wait") == wait_id
    )
    if (data.get("kind") != "managed_work.v1" or reservation.get("run_id") != run_id
            or not (active or parked) or "weixin_reply_start" not in reservation):
        raise PermissionError("The Weixin execution reservation changed")
    replies = reservation.setdefault("weixin_replies", [])
    if any(item["message_id"] == reply["message_id"] for item in replies):
        return
    if len(reply["text"].encode("utf-8")) > 4096:
        # The durable inbox still checkpoints this event so later replies can arrive.
        return
    replies.append(reply)
    # Preserve the reply that can wake each proposal and the most recent chat context.
    retained_ids = {item["message_id"] for item in replies[-2:]}
    seen_effects = set()
    for item in replies:
        effect_ref = item.get("delivery_effect_ref")
        if effect_ref and effect_ref not in seen_effects:
            retained_ids.add(item["message_id"])
            seen_effects.add(effect_ref)
    replies[:] = [item for item in replies if item["message_id"] in retained_ids]
    connection.execute(
        "UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE user_id=%s "
        "AND workspace_id=%s AND organization_id=%s AND job_id=%s",
        (json.dumps(data, sort_keys=True), utc_now_iso(), *scope),
    )


def retain_managed_weixin_login(*, context, work_id, claim, run_id, operation_id, online=False):
    """Fence login reference persistence to the exact active reservation."""
    from agents.durable_responsibility import StaleResponsibilityClaim

    scope = (context.user_id, context.workspace_id, context.organization_id, work_id)
    with _connect() as conn:
        row = conn.execute(
            "SELECT payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s "
            "AND organization_id=%s AND job_id=%s FOR UPDATE", scope,
        ).fetchone()
        if row is None:
            raise KeyError(work_id)
        data = json.loads(row["payload_json"])
        reservation = data.get("execution_reservation") or {}
        if (data.get("kind") != "managed_work.v1" or reservation.get("state") != "reserved"
                or reservation.get("run_id") != run_id
                or reservation.get("responsibility_id") != claim.responsibility_id
                or reservation.get("lease_epoch") != claim.lease_epoch
                or reservation.get("checkpoint_version") != claim.checkpoint_version):
            raise StaleResponsibilityClaim("execution reservation is stale")
        prior = reservation.get("weixin_login_operation")
        if (prior is not None or online) and prior != operation_id:
            raise ValueError("Weixin login operation changed for this reservation")
        if prior == operation_id and (not online or reservation.get("weixin_login_online")):
            return
        reservation["weixin_login_operation"] = operation_id
        if online:
            reservation["weixin_login_online"] = True
        conn.execute(
            "UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE user_id=%s "
            "AND workspace_id=%s AND organization_id=%s AND job_id=%s",
            (json.dumps(data, sort_keys=True), utc_now_iso(), *scope),
        )


def matching_weixin_peer_reply(reservation):
    effects = reservation.get("weixin_sent_effects", [])
    if effects:
        return next((reply for reply in reservation.get("weixin_replies", [])
                     if reply.get("delivery_effect_ref") == effects[-1]), None)
    return None


def retain_weixin_meeting_reply(connection, *, context, work_id, claim, run_id,
                                effect_ref, message_id, interpretation, accepted_proposal,
                                confirmation_draft=None):
    """Attach model interpretation to the verified peer evidence on the active run."""
    scope = (context.user_id, context.workspace_id, context.organization_id, work_id)
    row = connection.execute(
        "SELECT payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s "
        "AND organization_id=%s AND job_id=%s FOR UPDATE", scope,
    ).fetchone()
    if row is None:
        raise KeyError(work_id)
    data = json.loads(row["payload_json"])
    reservation = data.get("execution_reservation") or {}
    if (data.get("kind") != "managed_work.v1" or reservation.get("state") != "reserved"
            or reservation.get("run_id") != run_id
            or reservation.get("responsibility_id") != claim.responsibility_id
            or reservation.get("lease_epoch") != claim.lease_epoch
            or reservation.get("checkpoint_version") != claim.checkpoint_version):
        raise PermissionError("The Weixin execution reservation changed")
    reply = matching_weixin_peer_reply(reservation)
    if not reply or (reply["delivery_effect_ref"], reply["message_id"]) != (effect_ref, message_id):
        raise PermissionError("The Weixin meeting reply is outside the active proposal")
    evidence = {"message_id": message_id, "round": reply["delivery_round"], **interpretation}
    if confirmation_draft is not None:
        if confirmation_draft["round"] != evidence["round"] + 1:
            raise PermissionError("The Weixin confirmation must use the next round")
        confirmation_draft = {
            **confirmation_draft, "counterproposal_effect_ref": effect_ref, "counterproposal_review": {
                **confirmation_draft["counterproposal_review"], "peer_text": reply["text"],
            },
        }
        drafts = reservation.setdefault("weixin_text_drafts", {})
        tag = str(confirmation_draft["round"])
        if tag in drafts and drafts[tag] != confirmation_draft:
            raise ValueError("Weixin confirmation round already has a different draft")
        drafts[tag] = confirmation_draft
    retained = reservation.setdefault("weixin_meeting_replies", {})
    if evidence["intent"] == "accept":
        draft = reservation.get("weixin_text_drafts", {}).get(str(evidence["round"]), {})
        prior_ref = draft.get("counterproposal_effect_ref")
        if prior_ref is not None:
            prior = retained.get(prior_ref)
            if (not prior or prior["intent"] != "counterproposal" or prior["round"] + 1 != evidence["round"]
                    or evidence["round"] not in reservation.get("weixin_approved_text_rounds", [])
                    or draft.get("text") != accepted_proposal):
                raise PermissionError("The approved Weixin confirmation does not match the counterproposal")
            evidence["agreement"] = {
                "slot": prior["slot"], "location": prior["location"],
                "counterproposal_effect_ref": prior_ref, "counterproposal_message_id": prior["message_id"],
                "confirmation_effect_ref": effect_ref, "confirmation_message_id": message_id,
                "owner_user_id": context.user_id,
            }
        elif draft.get("meeting_offer"):
            if (evidence["round"] not in reservation.get("weixin_approved_text_rounds", [])
                    or draft.get("text") != accepted_proposal):
                raise PermissionError("The approved Weixin meeting offer changed")
            evidence["agreement"] = {
                **draft["meeting_offer"], "owner_user_id": context.user_id,
                "confirmation_effect_ref": effect_ref, "confirmation_message_id": message_id,
            }
    if effect_ref in retained:
        if retained[effect_ref] != evidence:
            raise ValueError("The Weixin meeting reply interpretation changed")
        return evidence
    retained[effect_ref] = evidence
    connection.execute(
        "UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE user_id=%s "
        "AND workspace_id=%s AND organization_id=%s AND job_id=%s",
        (json.dumps(data, sort_keys=True), utc_now_iso(), *scope),
    )
    return evidence


def pending_weixin_approval_rounds(reservation):
    return {
        "text": reservation.get("weixin_pending_rounds", []),
        "file": reservation.get("weixin_pending_file_rounds", []),
    }


def weixin_wait_is_approved(reservation):
    pending = pending_weixin_approval_rounds(reservation)
    return any(pending.values()) and all(
        set(rounds) <= set(reservation.get(f"weixin_approved_{kind}_rounds", []))
        for kind, rounds in pending.items()
    )


def reserve_weixin_approval_resume(connection, *, context, work_id, prior_run_id, run_id, claim, after_peer=False, recovering=False):
    """Fence the parked reservation to the new claim in the claim transaction."""
    scope = (context.user_id, context.workspace_id, context.organization_id, work_id)
    row = connection.execute(
        "SELECT payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s "
        "AND organization_id=%s AND job_id=%s FOR UPDATE", scope,
    ).fetchone()
    if row is None:
        raise KeyError(work_id)
    data = json.loads(row["payload_json"])
    reservation = data.get("execution_reservation") or {}
    if after_peer:
        state = reservation.get("state")
        reply = matching_weixin_peer_reply(reservation)
        agreement = bool(reply and reservation.get("weixin_meeting_replies", {}).get(
            reply["delivery_effect_ref"], {},
        ).get("agreement"))
        if recovering and state == "stopped" and agreement:
            eligible = (reservation.get("process_status") == "timeout"
                        and not reservation.get("weixin_file_drafts")
                        and not reservation.get("weixin_pack_recovered"))
        elif recovering and state == "stopped":
            eligible = (reservation.get("process_status") == "timeout"
                        and reservation.get("weixin_reply_recovered")
                        and not reservation.get("weixin_reply_format_recovered"))
        elif recovering:
            eligible = state == "uncertain" and not reservation.get("weixin_reply_recovered")
        else:
            eligible = state == "waiting_peer"
        eligible = eligible and matching_weixin_peer_reply(reservation)
    else:
        eligible = reservation.get("state") == "waiting" and weixin_wait_is_approved(reservation)
    if (data.get("kind") != "managed_work.v1" or not eligible
            or reservation.get("run_id") != prior_run_id
            or reservation.get("responsibility_id") != claim.responsibility_id):
        raise PermissionError("The Weixin continuation reservation changed")
    reservation.update(
        state="reserved", run_id=run_id, lease_epoch=claim.lease_epoch,
        checkpoint_version=claim.checkpoint_version, resumed_from_run_id=prior_run_id,
    )
    if recovering:
        if agreement:
            reservation["weixin_pack_recovered"] = True
        else:
            key = "weixin_reply_format_recovered" if state == "stopped" else "weixin_reply_recovered"
            reservation[key] = True
    connection.execute(
        "UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE user_id=%s "
        "AND workspace_id=%s AND organization_id=%s AND job_id=%s",
        (json.dumps(data, sort_keys=True), utc_now_iso(), *scope),
    )


def retain_weixin_wait(connection, *, context, work_id, claim, run_id, wait_id, proposal_rounds=(), file_rounds=(), effects=()):
    """Attach the durable wait before the new responsibility checkpoint commits."""
    scope = (context.user_id, context.workspace_id, context.organization_id, work_id)
    row = connection.execute(
        "SELECT payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s "
        "AND organization_id=%s AND job_id=%s FOR UPDATE", scope,
    ).fetchone()
    if row is None:
        raise KeyError(work_id)
    data = json.loads(row["payload_json"])
    reservation = data.get("execution_reservation") or {}
    if (data.get("kind") != "managed_work.v1" or reservation.get("state") != "reserved"
            or reservation.get("run_id") != run_id
            or reservation.get("responsibility_id") != claim.responsibility_id
            or reservation.get("lease_epoch") != claim.lease_epoch
            or reservation.get("checkpoint_version") != claim.checkpoint_version):
        raise PermissionError("The Weixin execution reservation changed")
    if effects:
        from contracts.meeting_delivery import instant

        approved = reservation.get("weixin_approved_text_rounds", [])
        draft = reservation.get("weixin_text_drafts", {}).get(str(max(approved, default=0)), {})
        reply = reservation.get("weixin_meeting_replies", {}).get(draft.get("counterproposal_effect_ref"))
        timed_proposal = draft.get("meeting_offer") or reply
        deadline = datetime.now(timezone.utc) + timedelta(hours=24)
        if timed_proposal and timed_proposal.get("slot"):
            deadline = min(deadline, instant(timed_proposal["slot"]["start_time"]))
        reservation.update(state="waiting_peer", weixin_peer_wait=wait_id, weixin_sent_effects=list(effects),
                           weixin_observe_until=deadline.isoformat().replace("+00:00", "Z"))
    else:
        reservation.update(
            state="waiting", weixin_approval_wait=wait_id,
            weixin_pending_rounds=list(proposal_rounds), weixin_pending_file_rounds=list(file_rounds),
        )
    connection.execute(
        "UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE user_id=%s "
        "AND workspace_id=%s AND organization_id=%s AND job_id=%s",
        (json.dumps(data, sort_keys=True), utc_now_iso(), *scope),
    )


def list_recoverable_weixin_waits(context, *, after):
    """Read one bounded page in the selected worker's exact owner scope."""
    with _connect() as connection:
        rows = connection.execute(
            """SELECT job_id FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s AND organization_id=%s
               AND payload_json::jsonb->>'kind'='managed_work.v1'
               AND payload_json::jsonb->'input'->>'connector'='weixin_pc'
               AND payload_json::jsonb->'input'->'native_origin' IS NOT NULL
               AND payload_json::jsonb->'execution_reservation'->>'state'='waiting_peer'
               AND payload_json::jsonb->'execution_reservation'->>'weixin_observe_until'>%s
               AND job_id>%s ORDER BY job_id LIMIT 8""",
            (context.user_id, context.workspace_id, context.organization_id, utc_now_iso(), after),
        ).fetchall()
    return [row["job_id"] for row in rows]


def mark_managed_execution_stopped(*, context, work_id, run_id, epoch, process_status, reaped):
    """Record process reaping without turning uncertain effects into a result."""
    with _connect() as conn:
        row = conn.execute('''SELECT payload_json,organization_id FROM semantier_jobs
            WHERE user_id=%s AND workspace_id=%s AND job_id=%s FOR UPDATE''',
            (context.user_id, context.workspace_id, work_id)).fetchone()
        if not row or row['organization_id'] != context.organization_id:
            raise KeyError(work_id)
        data = json.loads(row['payload_json'])
        reservation = data.get('execution_reservation') or {}
        if reservation.get('run_id') != run_id or reservation.get('lease_epoch') != epoch:
            return False
        if reservation.get('state') == 'completed':
            return True
        reservation.update(state='stopped' if reaped else 'uncertain', process_status=process_status,
                           effects='uncertain', stopped_at=utc_now_iso())
        conn.execute('''UPDATE semantier_jobs SET payload_json=%s,updated_at=%s
            WHERE user_id=%s AND workspace_id=%s AND job_id=%s''',
            (json.dumps(data, sort_keys=True), utc_now_iso(), context.user_id, context.workspace_id, work_id))
        return True


def record_managed_execution_monitoring(*, context, work_id, run_id, epoch, monitoring):
    """Attach optional post-commit monitoring without changing the terminal result."""
    with _connect() as conn:
        row = conn.execute('''SELECT payload_json,organization_id FROM semantier_jobs
            WHERE user_id=%s AND workspace_id=%s AND job_id=%s FOR UPDATE''',
            (context.user_id, context.workspace_id, work_id)).fetchone()
        if not row or row['organization_id'] != context.organization_id:
            raise KeyError(work_id)
        data = json.loads(row['payload_json'])
        reservation = data.get('execution_reservation') or {}
        if reservation.get('state') != 'completed' or reservation.get('run_id') != run_id or reservation.get('lease_epoch') != epoch:
            return False
        reservation['monitoring'] = monitoring
        conn.execute('''UPDATE semantier_jobs SET payload_json=%s,updated_at=%s
            WHERE user_id=%s AND workspace_id=%s AND job_id=%s''',
            (json.dumps(data, sort_keys=True), utc_now_iso(), context.user_id, context.workspace_id, work_id))
        return True


def update_managed_schedule(*, context, work_id, schedule):
    update_managed_schedules(context=context, schedules={work_id: schedule})


def update_managed_schedules(*, context, schedules):
    """The schedule owner holds all scoped Work locks; publish related edits atomically."""
    with _connect() as conn:
        for work_id, schedule in sorted(schedules.items()):
            scope = (context.organization_id, context.workspace_id, context.user_id, work_id)
            row = conn.execute(
                'SELECT payload_json FROM semantier_jobs WHERE organization_id=%s AND workspace_id=%s '
                'AND user_id=%s AND job_id=%s FOR UPDATE', scope,
            ).fetchone()
            if row is None:
                raise KeyError(work_id)
            data = json.loads(row['payload_json'])
            if data.get('kind') not in {'managed_work.v1', 'managed_schedule.v1'}:
                raise KeyError(work_id)
            data['schedule'] = schedule
            conn.execute(
                'UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE organization_id=%s '
                'AND workspace_id=%s AND user_id=%s AND job_id=%s',
                (json.dumps(data, sort_keys=True), utc_now_iso(), *scope),
            )


def managed_finish_to_start_successors(*, context, predecessor, limit=65):
    """Read the incoming-edge owners in the current scope without scanning other tenants."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT job_id FROM semantier_jobs WHERE organization_id=%s AND workspace_id=%s AND user_id=%s "
            "AND payload_json::jsonb #> '{schedule,finish_to_start}' @> %s::jsonb ORDER BY job_id LIMIT %s",
            (context.organization_id, context.workspace_id, context.user_id, json.dumps([predecessor]), limit),
        ).fetchall()
    return [row['job_id'] for row in rows]


def attach_managed_schedule(conn, *, context, work_id, responsibility_id, schedule):
    """Install a first intent in the exact Ready responsibility's transaction."""
    scope = (context.organization_id, context.workspace_id, context.user_id, work_id)
    row = conn.execute(
        'SELECT payload_json FROM semantier_jobs WHERE organization_id=%s AND workspace_id=%s '
        'AND user_id=%s AND job_id=%s FOR UPDATE', scope,
    ).fetchone()
    if row is None:
        raise KeyError(work_id)
    data = json.loads(row['payload_json'])
    if data.get('kind') != 'managed_work.v1' or data.get('responsibility_id') != responsibility_id:
        raise KeyError(work_id)
    if any(data.get(field) is not None for field in ('schedule', 'execution_reservation', 'result_hash')):
        from agents.durable_responsibility import DurableResponsibilityError
        raise DurableResponsibilityError('Work already has a schedule, execution or result')
    data['schedule'] = schedule
    conn.execute(
        'UPDATE semantier_jobs SET payload_json=%s,updated_at=%s WHERE organization_id=%s '
        'AND workspace_id=%s AND user_id=%s AND job_id=%s',
        (json.dumps(data, sort_keys=True), utc_now_iso(), *scope),
    )


def scheduled_work_rows(*, context=None, phases=None, pending_actions=False, unarmed=False, dispatchable=False,
                        limit=32, kind="managed_work.v1", operations_dev=False, operations_result_checks=False):
    from agents.corework_execution import scheduler_owner
    from contracts.operations_schedule import OPERATIONS_DEV_ATTACH, OPERATIONS_DEV_RESULT_CHECK

    if type(limit) is not int or not 1 <= limit <= 100: raise ValueError('bounded schedule query required')
    if kind not in {"managed_work.v1", "managed_schedule.v1"}: raise ValueError("unsupported schedule kind")
    query="SELECT * FROM semantier_jobs WHERE payload_json::jsonb->>'kind'=%s AND payload_json::jsonb ? 'schedule'"
    args=[kind]
    query += " AND COALESCE(payload_json::jsonb->'input'->>'kind','')<>'platform_public_data_refresh.v1'"
    owner = scheduler_owner()
    if operations_result_checks:
        if not owner or kind != "managed_work.v1":
            return []
        query += """ AND organization_id=%s AND workspace_id=%s AND user_id=%s
            AND payload_json::jsonb #> '{schedule,requests}' @> %s::jsonb
            AND NOT (payload_json::jsonb ? 'result_hash')"""
        args.extend((owner["organization_id"], owner["workspace_id"], owner["user_id"],
                     json.dumps([{'action': OPERATIONS_DEV_RESULT_CHECK}])))
    elif owner:
        if kind != "managed_work.v1":
            return []
        query += """ AND organization_id=%s AND workspace_id=%s AND user_id=%s
            AND (jsonb_typeof(payload_json::jsonb #> '{schedule,winman_reminder}')='object'"""
        args.extend((owner["organization_id"], owner["workspace_id"], owner["user_id"]))
        if operations_dev and not dispatchable:
            query += (" OR payload_json::jsonb #> '{schedule,requests}' @> %s::jsonb"
                      " OR payload_json::jsonb #> '{schedule,requests}' @> %s::jsonb")
            args.extend(json.dumps([{'action': value}])
                        for value in (OPERATIONS_DEV_ATTACH, OPERATIONS_DEV_RESULT_CHECK))
        query += ")"
    if context:
        query+=' AND organization_id=%s AND workspace_id=%s AND user_id=%s'
        args += [context.organization_id,context.workspace_id,context.user_id]
    if phases:
        query+=" AND (payload_json::jsonb->'schedule'->>'phase'=ANY(%s)";args.append(list(phases))
        if pending_actions:query+=" OR payload_json::jsonb->'schedule' ? 'pending_action'"
        query+=")"
        if not pending_actions:query+=" AND NOT (payload_json::jsonb ? 'execution_reservation')"
    if kind == 'managed_schedule.v1' and context is None:
        # Stopped/unknown occurrences must not monopolize the bounded recovery batch.
        query+=""" AND (payload_json::jsonb->'schedule' ? 'pending_action'
            OR NOT EXISTS (SELECT 1 FROM semantier_jobs child
                WHERE child.user_id=semantier_jobs.user_id AND child.workspace_id=semantier_jobs.workspace_id
                AND child.job_id=semantier_jobs.payload_json::jsonb->'schedule'->>'current_work_id')
            OR ((payload_json::jsonb->'schedule'->>'paused'='false'
                 OR (payload_json::jsonb->'schedule'->'repeat'->>'completed')::integer
                    < jsonb_array_length(payload_json::jsonb->'schedule'->'occurrences'))
                AND EXISTS (SELECT 1 FROM semantier_jobs child
                    WHERE child.user_id=semantier_jobs.user_id AND child.workspace_id=semantier_jobs.workspace_id
                    AND child.job_id=semantier_jobs.payload_json::jsonb->'schedule'->>'current_work_id'
                    AND child.payload_json::jsonb ? 'result_hash')))"""
    if dispatchable:
        query += """ AND payload_json::jsonb->'schedule'->>'paused'='false'
            AND NOT (payload_json::jsonb->'schedule' ? 'winman_receipt')
            AND NOT (payload_json::jsonb->'schedule' ? 'winman_continuation_receipt')
            AND NOT (payload_json::jsonb->'schedule' ? 'pending_action')
            AND NOT COALESCE(payload_json::jsonb #> '{schedule,requests}' @> %s::jsonb, false)
            AND NOT COALESCE(payload_json::jsonb #> '{schedule,requests}' @> %s::jsonb, false)"""
        args.extend(json.dumps([{'action': value}])
                    for value in (OPERATIONS_DEV_ATTACH, OPERATIONS_DEV_RESULT_CHECK))
    if unarmed:
        query+=" AND payload_json::jsonb->'schedule'->>'paused'='false' AND EXISTS (SELECT 1 FROM semantier_timer_occurrences t WHERE t.timer_id=payload_json::jsonb->'schedule'->>'timer_id' AND t.provider_ref IS NULL AND t.state='SCHEDULED')"
    query+=' ORDER BY updated_at,job_id LIMIT %s';args.append(limit)
    with _connect() as c: return [dict(row) for row in c.execute(query,args).fetchall()]


def platform_series_history(*, context, series_id, after_ordinal=0, limit=50):
    """Page original single-series occurrence rows, including pruned root refs."""
    if type(limit) is not int or not 1 <= limit <= 100 or type(after_ordinal) is not int or after_ordinal < 0:
        raise ValueError("bounded platform history page required")
    with _connect() as conn:
        return [dict(row) for row in conn.execute("""SELECT * FROM semantier_jobs
            WHERE user_id=%s AND workspace_id=%s AND organization_id=%s
              AND payload_json::jsonb#>>'{input,kind}'='platform_public_data_refresh.v1'
              AND payload_json::jsonb#>>'{schedule,series_id}'=%s
              AND (payload_json::jsonb#>>'{schedule,platform_occurrence_ordinal}')::bigint>%s
            ORDER BY (payload_json::jsonb#>>'{schedule,platform_occurrence_ordinal}')::bigint
            LIMIT %s""", (context.user_id, context.workspace_id, context.organization_id,
                          series_id, after_ordinal, limit)).fetchall()]


def create_conversation_record(*, context, conversation_id, title):
    """Insert a fresh core conversation into the existing scoped job owner."""
    now=utc_now_iso()
    payload={'id':conversation_id,'kind':'core_conversation.v1','title':title,'messages':[],'turns':[],
             'created_at':now,'updated_at':now,'enabled':False,'state':'open'}
    with _connect() as conn:
        added=conn.execute('''INSERT INTO semantier_jobs(job_id,user_id,workspace_id,organization_id,state,enabled,created_at,updated_at,payload_json)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT ON CONSTRAINT semantier_jobs_pkey DO NOTHING''',
            (conversation_id,context.user_id,context.workspace_id,context.organization_id,'open',0,now,now,json.dumps(payload,sort_keys=True)))
        if added.rowcount!=1:
            raise ValueError('conversation identity already belongs to an existing record')
    return payload


def claim_core_channel_record(*, context, payload):
    """Strict insertion of a scoped channel association, never a legacy job upsert."""
    if payload.get('kind')!='core_feishu_channel.v1' or not _JOB_ID_RE.fullmatch(payload['id']):
        raise ValueError('unsupported channel record')
    now=utc_now_iso();payload={**payload,'created_at':now,'updated_at':now,'enabled':False,'state':'open'}
    with _connect() as conn:
        conn.execute('''INSERT INTO semantier_jobs(job_id,user_id,workspace_id,organization_id,state,enabled,created_at,updated_at,payload_json)
            VALUES(%s,%s,%s,%s,'open',0,%s,%s,%s) ON CONFLICT ON CONSTRAINT semantier_jobs_pkey DO NOTHING''',
            (payload['id'],context.user_id,context.workspace_id,context.organization_id,now,now,json.dumps(payload,sort_keys=True)))
        row=conn.execute('SELECT organization_id,payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s AND job_id=%s',(context.user_id,context.workspace_id,payload['id'])).fetchone()
        retained=json.loads(row['payload_json'])
        if row['organization_id']!=context.organization_id or retained.get('kind')!=payload['kind'] or retained['association']!=payload['association']:
            raise ValueError('channel identity conflict')
        return retained

"""PostgreSQL worker admission and execution transactions."""

import hashlib
import hmac

from persistence import AuthorityRefusal
from persistence.authority.vocabulary import admission_fingerprint
from persistence.workers.executions import (
    AdmissionWorkerScope, WorkerExecutionId, WorkerExecutionRecord, WorkerKind, WorkerStatus,
)
from persistence.core.fences import AuthorityEpoch, ExecutionGeneration
from persistence.core.identity import SessionId
from persistence.workers.sessions import RowAnnotation, WorkerAppendResult
from persistence.workers.vocabulary import RECEIPT_PAYLOAD_MAX_BYTES, TRANSCRIPT_BATCH_MAX, WORKER_MESSAGE_FIELDS, row_annotations
from session_rules.legacy_local import same_owner


class WorkerExecutions:
    def __init__(self, store):
        self._store = store

    @staticmethod
    def _secret_digest(secret):
        if not isinstance(secret, str) or not secret or len(secret) > 1024:
            raise AuthorityRefusal("invalid_params")
        return hashlib.sha256(secret.encode("utf-8")).hexdigest()

    @staticmethod
    def _record(row):
        return WorkerExecutionRecord(
            execution_id=WorkerExecutionId(row["execution_id"]),
            session_id=SessionId(row["session_id"]), kind=WorkerKind(row["kind"]),
            owner_epoch=AuthorityEpoch(row["owner_epoch"]),
            generation=ExecutionGeneration(row["generation"]),
            status=WorkerStatus(row["status"]), last_sequence=row["last_sequence"],
        )

    def _assignment(self, connection, execution_id, session_id, generation):
        row = connection.execute(
            "SELECT * FROM worker_executions WHERE execution_id=%s", (str(execution_id),),
        ).fetchone()
        if row is None:
            raise AuthorityRefusal("not_found")
        if row["session_id"] != str(session_id):
            raise AuthorityRefusal("permission_denied")
        session = connection.execute(
            "SELECT runtime_generation FROM sessions WHERE id=%s AND NOT retired", (str(session_id),),
        ).fetchone()
        if session is None:
            raise AuthorityRefusal("not_found")
        if (type(generation) is not int or row["generation"] != generation
                or session["runtime_generation"] != generation):
            raise AuthorityRefusal("stale_generation")
        return row

    def _runtime_lineage(self, connection, session_id):
        return self._store.sessions._lineage_ids(connection, str(session_id))

    def register(self, *, epoch, execution_id, session_id, generation, kind, adoption_secret, require_idle=False):
        for value in (execution_id, session_id):
            if not isinstance(value, str) or not value or len(value) > 1024:
                raise AuthorityRefusal("invalid_params")
        kind_value = getattr(kind, "value", kind)
        if kind_value not in {item.value for item in WorkerKind} or type(require_idle) is not bool:
            raise AuthorityRefusal("invalid_params")
        digest = self._secret_digest(adoption_secret)
        with self._store._write() as connection:
            self._store.admissions._epoch(connection, epoch)
            session = connection.execute(
                "SELECT runtime_generation FROM sessions WHERE id=%s AND NOT retired", (str(session_id),),
            ).fetchone()
            if session is None:
                raise AuthorityRefusal("not_found")
            if type(generation) is not int or session["runtime_generation"] != generation:
                raise AuthorityRefusal("stale_generation")
            old = connection.execute(
                "SELECT * FROM worker_executions WHERE execution_id=%s", (str(execution_id),),
            ).fetchone()
            if old is not None:
                if (old["session_id"], old["generation"], old["kind"], old["owner_epoch"], old["adoption_digest"]) != (
                    str(session_id), generation, kind_value, epoch, digest,
                ):
                    raise AuthorityRefusal("admission_conflict")
                return self._record(old)

            lineage = self._runtime_lineage(connection, session_id)
            if require_idle:
                pending = connection.execute(
                    "SELECT 1 FROM session_admissions WHERE target_session_id=ANY(%s) "
                    "AND status IN ('queued','started','unknown') LIMIT 1", (lineage,),
                ).fetchone()
                if pending:
                    raise AuthorityRefusal("stale_generation")
            live_worker = connection.execute(
                "SELECT 1 FROM worker_executions WHERE session_id=ANY(%s) "
                "AND status IN ('registered','running','unknown') LIMIT 1", (lineage,),
            ).fetchone()
            if live_worker:
                raise AuthorityRefusal("stale_generation")
            unknown = connection.execute(
                "SELECT 1 FROM session_admissions WHERE target_session_id=ANY(%s) "
                "AND status='unknown' LIMIT 1", (lineage,),
            ).fetchone()
            if unknown:
                raise AuthorityRefusal("unknown_execution")
            row = connection.execute(
                "INSERT INTO worker_executions(execution_id,session_id,kind,owner_epoch,generation,status,adoption_digest) "
                "VALUES(%s,%s,%s,%s,%s,'registered',%s) RETURNING *",
                (str(execution_id), str(session_id), kind_value, epoch, generation, digest),
            ).fetchone()
            return self._record(row)

    def adopt(self, *, epoch, execution_id, session_id, generation, adoption_secret):
        if not isinstance(adoption_secret, str) or len(adoption_secret) > 1024:
            raise AuthorityRefusal("invalid_params")
        digest = self._secret_digest(adoption_secret)
        with self._store._write() as connection:
            self._store.admissions._epoch(connection, epoch)
            row = self._assignment(connection, execution_id, session_id, generation)
            if row["status"] == "terminal":
                raise AuthorityRefusal("stale_generation")
            if not hmac.compare_digest(row["adoption_digest"], digest):
                raise AuthorityRefusal("permission_denied")
            if str(execution_id).startswith("admission-worker:") and row["owner_epoch"] != epoch:
                raise AuthorityRefusal("stale_epoch")
            linked = connection.execute(
                "SELECT * FROM session_admissions WHERE generation=%s AND owner_epoch=%s "
                "AND status IN ('started','unknown') AND (target_session_id=%s OR EXISTS ("
                "SELECT 1 FROM jsonb_array_elements_text(lineage_json::jsonb) AS j(value) WHERE j.value=%s)) "
                "ORDER BY seq LIMIT 2 FOR UPDATE",
                (generation, row["owner_epoch"], str(session_id), str(session_id)),
            ).fetchall()
            if len(linked) > 1:
                raise AuthorityRefusal("admission_conflict")
            if linked:
                changed = connection.execute(
                    "UPDATE session_admissions SET owner_epoch=%s,status='started' WHERE admission_id=%s "
                    "AND generation=%s AND owner_epoch=%s AND status IN ('started','unknown')",
                    (epoch, linked[0]["admission_id"], generation, row["owner_epoch"]),
                )
                if changed.rowcount != 1:
                    raise AuthorityRefusal("stale_generation")
            updated = connection.execute(
                "UPDATE worker_executions SET owner_epoch=%s,status='running' WHERE execution_id=%s RETURNING *",
                (epoch, str(execution_id)),
            ).fetchone()
            return self._record(updated)

    def verify_claim(self, *, execution_id, session_id, generation, adoption_secret):
        digest = self._secret_digest(adoption_secret)
        with self._store._read() as connection:
            row = connection.execute(
                "SELECT * FROM worker_executions WHERE execution_id=%s", (str(execution_id),),
            ).fetchone()
        if row is None:
            raise AuthorityRefusal("not_found")
        if row["session_id"] != str(session_id):
            raise AuthorityRefusal("permission_denied")
        if type(generation) is not int or row["generation"] != generation:
            raise AuthorityRefusal("stale_generation")
        if not hmac.compare_digest(row["adoption_digest"], digest):
            raise AuthorityRefusal("permission_denied")
        return self._record(row)

    def execution_session(self, *, execution_id):
        with self._store._read() as connection:
            row = connection.execute(
                "SELECT session_id FROM worker_executions WHERE execution_id=%s", (str(execution_id),),
            ).fetchone()
        return SessionId(row["session_id"]) if row else None

    def has_live_worker(self):
        with self._store._read() as connection:
            return connection.execute(
                "SELECT 1 FROM worker_executions WHERE status!='terminal' LIMIT 1",
            ).fetchone() is not None

    def append_transcript(self, *, epoch, execution_id, session_id, generation, sequence, messages, **options):
        import json
        from persistence.conversation.messages import NewMessage
        from persistence.authority.vocabulary import admission_fingerprint

        if type(sequence) is not int or sequence < 1 or set(options) - {"turn_lease_holder"}:
            raise AuthorityRefusal("invalid_params")
        payload_messages = [dict(message) if isinstance(message, dict) else message for message in messages]
        payload = {"messages": payload_messages, **options}
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(encoded.encode("utf-8", errors="surrogatepass")) > RECEIPT_PAYLOAD_MAX_BYTES:
            raise AuthorityRefusal("invalid_params")
        digest = admission_fingerprint(canonical_target=str(session_id), payload={
            "operation": "transcript.append", "payload": json.loads(encoded),
        })
        if not isinstance(payload_messages, list) or len(payload_messages) > TRANSCRIPT_BATCH_MAX:
            raise AuthorityRefusal("invalid_params")
        for message in payload_messages:
            if (not isinstance(message, dict) or set(message) - WORKER_MESSAGE_FIELDS
                    or message.get("role") not in {"user", "assistant", "system", "tool"}):
                raise AuthorityRefusal("invalid_params")
        holder = options.get("turn_lease_holder")
        if holder is not None and (not isinstance(holder, str) or not holder or len(holder) > 1024):
            raise AuthorityRefusal("invalid_params")

        with self._store._write() as connection:
            self._store.admissions._epoch(connection, epoch)
            worker = self._assignment(connection, execution_id, session_id, generation)
            if worker["owner_epoch"] != epoch:
                raise AuthorityRefusal("stale_epoch")
            receipt = connection.execute(
                "SELECT payload_digest,result_json FROM worker_receipts WHERE execution_id=%s AND sequence=%s",
                (str(execution_id), sequence),
            ).fetchone()
            if receipt is not None:
                if receipt["payload_digest"] != digest:
                    raise AuthorityRefusal("admission_conflict")
                if worker["status"] == "terminal":
                    raise AuthorityRefusal("stale_generation")
                result = json.loads(receipt["result_json"])
                return WorkerAppendResult(
                    count=result["count"],
                    annotations=tuple(RowAnnotation.from_wire(item) for item in result["annotations"]),
                )
            if worker["status"] not in ("registered", "running"):
                raise AuthorityRefusal("stale_generation")
            if sequence != worker["last_sequence"] + 1:
                raise AuthorityRefusal("invalid_params")
            from persistence.conversation.messages import NewMessage
            annotations = row_annotations(payload_messages)
            for index, message in enumerate(payload_messages):
                exists = message.get("_row_id")
                if exists is not None:
                    present = connection.execute(
                        "SELECT 1 FROM messages WHERE id=%s AND session_id=%s",
                        (exists, str(session_id)),
                    ).fetchone()
                    if present is None:
                        raise AuthorityRefusal("permission_denied")
                values = {key: value for key, value in message.items() if key in NewMessage.__dataclass_fields__}
                if "tool_calls" in values and isinstance(values["tool_calls"], list):
                    values["tool_calls"] = tuple(values["tool_calls"])
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))", ("hermes.transcript." + str(session_id),),
                )
                inserted = self._store.messages._append(connection, str(session_id), NewMessage(**values))
                stamp = connection.execute("SELECT timestamp FROM messages WHERE id=%s", (inserted["id"],)).fetchone()["timestamp"]
                annotations[index]["_row_id"] = inserted["id"]
                annotations[index]["timestamp"] = stamp
            result = {"count": len(payload_messages), "annotations": annotations}
            connection.execute(
                "INSERT INTO worker_receipts(execution_id,sequence,payload_digest,result_json) VALUES(%s,%s,%s,%s)",
                (str(execution_id), sequence, digest, json.dumps(result, ensure_ascii=False, allow_nan=False)),
            )
            connection.execute(
                "UPDATE worker_executions SET last_sequence=%s,status='running' WHERE execution_id=%s",
                (sequence, str(execution_id)),
            )
            if payload_messages:
                connection.execute(
                    "UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s", (str(session_id),),
                )
            return WorkerAppendResult(
                count=result["count"],
                annotations=tuple(RowAnnotation.from_wire(item) for item in result["annotations"]),
            )

    def reserve_for_admission(
        self, *, epoch, admission_id, principal_id, profile_id, pid, birth,
        secret, owner, worker_subject=None,
    ) -> AdmissionWorkerScope:
        # Adapted from the maintained gateway/session_worker_reservation.py.
        # The incumbent binds bootstrap identity through the adoption digest.
        with self._store._write() as conn:
            self._store.admissions._epoch(conn, epoch)
            admission = conn.execute(
                "SELECT * FROM session_admissions WHERE admission_id=%s", (admission_id,),
            ).fetchone()
            if admission is None:
                raise AuthorityRefusal("not_found")
            if admission["status"] != "started" or admission["owner_epoch"] != epoch:
                raise AuthorityRefusal("producer_not_started")
            if not same_owner(admission["principal_id"], principal_id, owner):
                raise AuthorityRefusal("permission_denied")
            session_id = admission["target_session_id"]
            generation = admission["generation"]
            session = conn.execute(
                "SELECT runtime_generation FROM sessions WHERE id=%s", (session_id,),
            ).fetchone()
            if session is None:
                raise AuthorityRefusal("not_found")
            if session["runtime_generation"] != generation:
                raise AuthorityRefusal("stale_generation")
            execution_id = "admission-worker:" + admission_id
            if conn.execute(
                "SELECT 1 FROM worker_executions WHERE execution_id=%s", (execution_id,),
            ).fetchone():
                raise AuthorityRefusal("admission_conflict")
            if conn.execute(
                "SELECT 1 FROM worker_executions WHERE session_id=%s AND status!='terminal'",
                (session_id,),
            ).fetchone():
                raise AuthorityRefusal("stale_generation")
            scope = dict(
                profile_id=profile_id, session_id=session_id, execution_id=execution_id,
                generation=generation, pid=pid, birth=birth, secret=secret,
            )
            claim = admission_fingerprint(
                canonical_target=session_id,
                payload=scope | {"principal": worker_subject or principal_id},
            )
            conn.execute(
                "INSERT INTO worker_executions "
                "(execution_id,session_id,kind,owner_epoch,generation,status,adoption_digest) "
                "VALUES (%s,%s,'compute',%s,%s,'registered',%s)",
                (execution_id, session_id, epoch, generation, hashlib.sha256(claim.encode()).hexdigest()),
            )
            return AdmissionWorkerScope(**scope, epoch=epoch)

    def finish(self, *, epoch, execution_id, session_id, generation, sequence) -> None:
        # Adapt the incumbent apply_worker_receipt transition for execution.finish.
        # This slice only creates compute executions and has no child or read receipts.
        if type(sequence) is not int or not 1 <= sequence <= 2**63 - 1:
            raise AuthorityRefusal("invalid_params")
        digest = admission_fingerprint(
            canonical_target=session_id,
            payload={"operation": "execution.finish", "payload": {}},
        )
        with self._store._write() as conn:
            self._store.admissions._epoch(conn, epoch)
            row = conn.execute(
                "SELECT w.*, s.runtime_generation FROM worker_executions w "
                "JOIN sessions s ON s.id=w.session_id WHERE w.execution_id=%s",
                (execution_id,),
            ).fetchone()
            if row is None:
                raise AuthorityRefusal("not_found")
            if row["session_id"] != session_id:
                raise AuthorityRefusal("permission_denied")
            if row["generation"] != generation or row["runtime_generation"] != generation:
                raise AuthorityRefusal("stale_generation")
            if row["owner_epoch"] != epoch:
                raise AuthorityRefusal("stale_epoch")
            receipt = conn.execute(
                "SELECT payload_digest FROM worker_receipts WHERE execution_id=%s AND sequence=%s",
                (execution_id, sequence),
            ).fetchone()
            if receipt is not None:
                if receipt["payload_digest"] != digest:
                    raise AuthorityRefusal("admission_conflict")
                return
            if row["kind"] != "compute" or row["status"] not in ("registered", "running"):
                raise AuthorityRefusal("stale_generation")
            if sequence != row["last_sequence"] + 1:
                raise AuthorityRefusal("invalid_params")
            conn.execute(
                "INSERT INTO worker_receipts (execution_id,sequence,payload_digest,result_json) "
                "VALUES (%s,%s,%s,%s)",
                (execution_id, sequence, digest, '{"status":"terminal"}'),
            )
            conn.execute(
                "UPDATE worker_executions SET last_sequence=%s,status='terminal' WHERE execution_id=%s",
                (sequence, execution_id),
            )
            conn.execute(
                "UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s",
                (session_id,),
            )

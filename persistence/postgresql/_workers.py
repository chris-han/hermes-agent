"""Reservation for the unbranched sessions supported by this provider slice."""

import hashlib

from persistence import AuthorityRefusal
from persistence.authority.vocabulary import admission_fingerprint
from persistence.workers.executions import AdmissionWorkerScope
from session_rules.legacy_local import same_owner


class WorkerExecutions:
    def __init__(self, store):
        self._store = store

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

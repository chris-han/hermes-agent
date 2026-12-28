"""Isolated PostgreSQL binding for the pinned Hermes worker repository contract.

Loaded only by the DEV composition with the native contracts on its import path.
This is a subset for Cloud workers, not a PersistenceBackend or Gateway reservation.
"""
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Mapping

from persistence import (
    AuthorityEpoch, AuthorityRefusal, ExecutionGeneration, FenceStale, JsonValue,
    ProfileScope, ProofRejected, SessionId, StaleFenceKind, UnknownExecution,
)
from persistence.workers.executions import (
    WorkerExecutionId, WorkerExecutionRecord, WorkerKind, WorkerStatus,
)

from agents.sessiondb_dev_selector import WorkerRequestError
from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB
from hermes_state_runtime import (
    RuntimeStoreError, apply_worker_receipt, cloud_completion_on_connection,
    prepare_cloud_worker, worker_operation_handlers, worker_registration,
)


@contextmanager
def _repository_errors():
    """Keep the upstream refusal types at the repository boundary."""
    try:
        yield
    except RuntimeStoreError as exc:
        if exc.reason in {"stale_epoch", "stale_generation", "revision_conflict"}:
            raise FenceStale(StaleFenceKind(exc.reason), "authority", "") from exc
        if exc.reason == "permission_denied":
            raise ProofRejected("authority", "") from exc
        if exc.reason == "unknown_execution":
            raise UnknownExecution("authority", "") from exc
        raise AuthorityRefusal(exc.reason) from exc


@dataclass(frozen=True)
class PostgreSQLWorkerExecutions:
    """Bind producer proof outside the wire payload. It never enters the receipt digest."""
    db: VerifiedPostgreSQLSessionDB
    claim: str = field(repr=False)
    registration_connection: object | None = None
    authorize_new: Callable | None = None

    def register(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId,
                 session_id: SessionId, generation: ExecutionGeneration, kind: WorkerKind,
                 adoption_secret: str, require_idle: bool = False) -> WorkerExecutionRecord:
        if self.registration_connection is None or self.authorize_new is None:
            raise AuthorityRefusal("runtime_coordination_required")
        with _repository_errors():
            write = worker_registration(
                epoch=epoch, execution_id=execution_id, session_id=session_id, generation=generation,
                kind=kind, adoption_secret=adoption_secret, require_idle=require_idle,
                authorize_new=self.authorize_new,
            )
            row = write(self.registration_connection)
        return WorkerExecutionRecord(
            execution_id=WorkerExecutionId(row["execution_id"]), session_id=SessionId(row["session_id"]),
            generation=ExecutionGeneration(row["generation"]), owner_epoch=AuthorityEpoch(row["owner_epoch"]),
            kind=WorkerKind(row["kind"]), status=WorkerStatus(row["status"]), last_sequence=row["last_sequence"],
        )

    def persist_operation(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId,
                          session_id: SessionId, generation: ExecutionGeneration, sequence: int,
                          operation: str, payload: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        if not self.claim or self.registration_connection is not None:
            raise ProofRejected("worker", execution_id)
        with _repository_errors():
            return apply_worker_receipt(
                self.db, epoch=epoch, execution_id=execution_id, session_id=session_id,
                generation=generation, sequence=sequence, operation=operation, payload=payload,
                adoption_secret=self.claim, handlers=worker_operation_handlers(execution_id),
            )


@dataclass(frozen=True)
class RepositoryWorkspaceWorkers:
    """Retain signed scope, Cloud policy and terminal proof on their PostgreSQL owners."""
    db: VerifiedPostgreSQLSessionDB
    user_id: str

    def __post_init__(self):
        profile = ProfileScope(profile_dir=self.db.home, name=self.db.scope.workspace_id)
        if not self.db.scope.pooled or profile.profile_dir != self.db.home:
            raise PermissionError("verified pooled profile required")

    def admit(self, *, session_id: str, execution_id: str, claim: str,
              project_launch: Callable[[dict], dict] | None) -> dict:
        def write(conn):
            epoch, generation, launch, authorize_new = prepare_cloud_worker(
                self.db, conn, session_id=session_id, user_id=self.user_id, project_launch=project_launch,
            )
            workers = PostgreSQLWorkerExecutions(self.db, claim, conn, authorize_new)
            record = workers.register(
                epoch=AuthorityEpoch(epoch), execution_id=WorkerExecutionId(execution_id),
                session_id=SessionId(session_id), generation=ExecutionGeneration(generation),
                kind=WorkerKind.COMPUTE, adoption_secret=claim, require_idle=True,
            )
            # Physical store identity belongs to the existing pooled Cloud response.
            assignment = {**asdict(record), "source_store_id": self.db.scope.source_store_id}
            if launch is not None:
                assignment["launch"] = launch
            return assignment

        try:
            return self.db._execute_write(write)
        except AuthorityRefusal as exc:
            raise WorkerRequestError(exc.reason) from exc

    def persist(self, *, session_id: str, claim: str, command: dict) -> dict:
        workers = PostgreSQLWorkerExecutions(self.db, claim)
        try:
            return dict(workers.persist_operation(session_id=SessionId(session_id), **command))
        except AuthorityRefusal as exc:
            raise WorkerRequestError(exc.reason) from exc

    def persist_social_draft(self, *, session_id, claim, command, retain, replay):
        # Same verified database, private worker claim and native sequence
        # fence as persist(); only the exact Social operation has this handler.
        return apply_worker_receipt(self.db, session_id=session_id, adoption_secret=claim,
                                    handlers={"social.draft.receipt": retain}, replay_result=replay, **command)

    def completion(self, *, session_id: str, execution_id: str) -> dict | None:
        with self.db._read_ctx() as conn:
            return cloud_completion_on_connection(
                conn, execution_id=execution_id, session_id=session_id, user_id=self.user_id,
            )

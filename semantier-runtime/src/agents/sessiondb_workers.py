"""Managed worker operations on an already verified Workspace store."""

from collections.abc import Callable
from dataclasses import dataclass

from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB
from hermes_state_runtime import (
    admit_cloud_worker_execution,
    mutate_worker_execution,
    read_cloud_worker_completion,
)


@dataclass(frozen=True)
class ManagedWorkspaceWorkers:
    db: VerifiedPostgreSQLSessionDB
    user_id: str

    def admit(self, *, session_id: str, execution_id: str, claim: str,
              project_launch: Callable[[dict], dict] | None) -> dict:
        return admit_cloud_worker_execution(
            self.db, session_id=session_id, execution_id=execution_id, adoption_secret=claim,
            user_id=self.user_id, project_launch=project_launch,
        )

    def persist(self, *, session_id: str, claim: str, command: dict) -> dict:
        return mutate_worker_execution(self.db, session_id=session_id, adoption_secret=claim, **command)

    def persist_social_draft(self, *, session_id, claim, command, retain, replay):
        return mutate_worker_execution(self.db, session_id=session_id, adoption_secret=claim,
                                       social_draft_handler=retain, social_replay_result=replay, **command)

    def completion(self, *, session_id: str, execution_id: str) -> dict | None:
        return read_cloud_worker_completion(
            self.db, session_id=session_id, execution_id=execution_id, user_id=self.user_id,
        )

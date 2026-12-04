import json
import os
import uuid

import pytest


pytestmark = pytest.mark.skipif(
    not os.environ.get("HERMES_TEST_POSTGRES_DSN"), reason="real PostgreSQL DSN required"
)


def test_session_admission_receipt_survives_backend_restart(monkeypatch, tmp_path):
    from persistence import ProfileScope
    from persistence.conversation.sessions import NewSession
    from persistence.postgresql import PostgreSQLBackend
    from persistence.postgresql.migration import PostgreSQLScope, provision_scope

    dsn = os.environ["HERMES_TEST_POSTGRES_DSN"]
    identity = f"thin-fork-{uuid.uuid4().hex}"
    governed = PostgreSQLScope("tenant-dev", "workspace-dev", identity)
    provision_scope(dsn, governed)
    profile = tmp_path / "profiles" / "named-worker"
    profile.mkdir(parents=True)
    scope = ProfileScope(profile_dir=profile, name="named-worker")
    monkeypatch.setenv("HERMES_DATABASE_URL", dsn)
    monkeypatch.setenv("HERMES_STATE_SCOPE_MAP", json.dumps({str(profile.resolve()): {
        "tenant_id": governed.tenant_id,
        "workspace_id": governed.workspace_id,
        "source_store_id": governed.source_store_id,
    }}))

    backend = PostgreSQLBackend({scope.hermes_home_key: profile / "state.db"})
    store = backend.open(scope)
    store.ready()
    epoch = store.runtime.begin_epoch(instance_id="gateway-one")
    store.sessions.create(NewSession(session_id="session-one", source="kanban", profile_name="named-worker"))
    queued, created = store.admissions.admit(
        epoch=epoch, principal_id="profile:named-worker", session_id="session-one",
        request_id="task-one:run-one", payload={"text": "deterministic fixture"},
    )
    assert created and queued.status == "queued"
    claimed = store.admissions.claim(epoch=epoch, session_id="session-one")
    assert claimed and claimed.generation == 1 and claimed.status == "started"
    terminal = store.admissions.settle(
        epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation,
        outcome="completed", result={"final_response": "fixture-ok", "physical_sends": 1},
    )
    assert terminal.status == "terminal"
    backend.close()

    reopened_backend = PostgreSQLBackend({scope.hermes_home_key: profile / "state.db"})
    reopened = reopened_backend.open(scope)
    saved = reopened.admissions.settled_result(admission_id=claimed.admission_id)
    assert reopened.sessions.get("session-one").profile_name == "named-worker"
    assert saved.record.generation == 1
    assert saved.result == {"final_response": "fixture-ok", "physical_sends": 1}
    replay, replay_created = reopened.admissions.admit(
        epoch=epoch, principal_id="profile:named-worker", session_id="session-one",
        request_id="task-one:run-one", payload={"text": "deterministic fixture"},
    )
    assert not replay_created and replay.admission_id == claimed.admission_id
    reopened_backend.close()


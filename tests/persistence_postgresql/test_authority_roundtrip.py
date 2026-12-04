import json
import uuid

import pytest


def test_session_admission_receipt_survives_backend_restart(monkeypatch, tmp_path, pg_roles):
    import psycopg
    from psycopg import sql

    from persistence import ProfileScope
    from persistence.conversation.sessions import NewSession
    from persistence.postgresql.migration import PostgreSQLScope, provision_scope
    import persistence_assembly as assembly

    migration_dsn, dsn, app_role = pg_roles
    identity = f"thin-fork-{uuid.uuid4().hex}"
    governed = PostgreSQLScope("tenant-dev", "workspace-dev", identity)
    provision_scope(migration_dsn, governed, app_role=app_role)
    profile = tmp_path / "profiles" / "named-worker"
    profile.mkdir(parents=True)
    scope = ProfileScope(profile_dir=profile, name="named-worker")
    monkeypatch.setenv("HERMES_DATABASE_URL", dsn)
    monkeypatch.setenv("HERMES_STATE_SCOPE_MAP", json.dumps({str(profile.resolve()): {
        "tenant_id": governed.tenant_id,
        "workspace_id": governed.workspace_id,
        "source_store_id": governed.source_store_id,
    }}))

    backend = assembly._assemble("postgresql", {scope.hermes_home_key: profile / "state.db"})
    store = backend.open(scope)
    store.ready()
    epoch = store.runtime.begin_epoch(instance_id="gateway-one")
    store.sessions.create(NewSession(session_id="session-one", source="kanban", profile_name="named-worker"))
    queued, created = store.admissions.admit(
        epoch=epoch, principal_id="profile:named-worker", session_id="session-one",
        request_id="task-one:run-one", payload={"text": "deterministic fixture"},
    )
    assert created and queued.status == "queued"
    assert store.admissions.claim(epoch=epoch, session_id="session-one", head=None) is False
    claimed = store.admissions.claim(epoch=epoch, session_id="session-one", head=queued.admission_id)
    assert claimed and claimed.generation == 1 and claimed.status == "started"
    assignment = store.worker_executions.reserve_for_admission(
        epoch=epoch, admission_id=claimed.admission_id, principal_id="profile:named-worker",
        profile_id="named-worker", pid=1234, birth=1.0, secret="fixture-only", owner=None,
    )
    assert assignment.session_id == "session-one"
    assert assignment.generation == claimed.generation
    receipt = dict(epoch=epoch, execution_id=assignment.execution_id,
                   session_id=assignment.session_id, generation=assignment.generation, sequence=1)
    store.worker_executions.finish(**receipt)
    terminal = store.admissions.settle(
        epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation,
        outcome="completed", result={"final_response": "fixture-ok", "physical_sends": 1},
    )
    assert terminal.status == "terminal"
    backend.close()

    reopened_backend = assembly._assemble("postgresql", {scope.hermes_home_key: profile / "state.db"})
    reopened = reopened_backend.open(scope)
    reopened.worker_executions.finish(**receipt)
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(sql.SQL(
            "SELECT sequence, result_json FROM {} WHERE execution_id=%s",
        ).format(sql.Identifier(governed.schema, "worker_receipts")), (assignment.execution_id,)).fetchall()
    assert [(sequence, json.loads(result)) for sequence, result in rows] == [(1, {"status": "terminal"})]
    saved = reopened.admissions.settled_result(admission_id=claimed.admission_id)
    assert reopened.sessions.get("session-one").profile_name == "named-worker"
    assert saved.record.generation == 1
    assert saved.result == {"final_response": "fixture-ok", "physical_sends": 1}
    replay, replay_created = reopened.admissions.admit(
        epoch=epoch, principal_id="profile:named-worker", session_id="session-one",
        request_id="task-one:run-one", payload={"text": "deterministic fixture"},
    )
    assert not replay_created and replay.admission_id == claimed.admission_id
    from persistence import AuthorityRefusal, FenceStale

    second, _ = reopened.admissions.admit(
        epoch=epoch, principal_id="profile:named-worker", session_id="session-one",
        request_id="second", payload={"text": "interrupted fixture"},
    )
    second_claim = reopened.admissions.claim(epoch=epoch, session_id="session-one")
    worker = reopened.worker_executions.reserve_for_admission(
        epoch=epoch, admission_id=second.admission_id, principal_id="profile:named-worker",
        profile_id="named-worker", pid=1235, birth=2.0, secret="fixture-only", owner=None,
    )
    with pytest.raises(FenceStale):
        reopened.admissions.settle(
            epoch=epoch, admission_id=second.admission_id, generation=claimed.generation,
            outcome="interrupted",
        )
    reopened.admissions.settle(
        epoch=epoch, admission_id=second.admission_id, generation=second_claim.generation,
        outcome="interrupted",
    )
    with pytest.raises(AuthorityRefusal, match="stale_generation"):
        reopened.worker_executions.finish(
            epoch=epoch, execution_id=worker.execution_id, session_id=worker.session_id,
            generation=worker.generation, sequence=1,
        )
    reopened_backend.close()


def test_profile_scopes_are_isolated_and_stale_epoch_is_refused(monkeypatch, tmp_path, pg_roles):
    from persistence import FenceStale, ProfileScope, UnknownExecution
    from persistence.conversation.sessions import NewSession
    from persistence.postgresql.migration import PostgreSQLScope, provision_scope
    import persistence_assembly as assembly

    migration_dsn, dsn, app_role = pg_roles
    profiles = {}
    mapping = {}
    for name in ("worker-a", "worker-b"):
        home = tmp_path / "profiles" / name
        home.mkdir(parents=True)
        governed = PostgreSQLScope("tenant-dev", "workspace-dev", f"{name}-{uuid.uuid4().hex}")
        provision_scope(migration_dsn, governed, app_role=app_role)
        profiles[name] = ProfileScope(profile_dir=home, name=name)
        mapping[str(home.resolve())] = {
            "tenant_id": governed.tenant_id,
            "workspace_id": governed.workspace_id,
            "source_store_id": governed.source_store_id,
        }
    monkeypatch.setenv("HERMES_DATABASE_URL", dsn)
    monkeypatch.setenv("HERMES_STATE_SCOPE_MAP", json.dumps(mapping))

    backend = assembly._assemble("postgresql", {scope.hermes_home_key: scope.profile_dir / "state.db"
                                                for scope in profiles.values()})
    first = backend.open(profiles["worker-a"])
    second = backend.open(profiles["worker-b"])
    epoch = first.runtime.begin_epoch(instance_id="gateway-old")
    first.sessions.create(NewSession(session_id="private-session", source="kanban", profile_name="worker-a"))
    assert second.sessions.get("private-session") is None

    first.admissions.admit(
        epoch=epoch, principal_id="profile:worker-a", session_id="private-session",
        request_id="original", payload={"text": "fixture"},
    )
    assert first.admissions.claim(epoch=epoch, session_id="private-session")
    current = first.runtime.begin_epoch(instance_id="gateway-current")
    assert current == epoch + 1
    assert first.admissions.recover(epoch=current) == 1
    with pytest.raises(UnknownExecution):
        first.admissions.claim(epoch=current, session_id="private-session")
    with pytest.raises(FenceStale):
        first.admissions.admit(
            epoch=epoch, principal_id="profile:worker-a", session_id="private-session",
            request_id="stale", payload={"text": "must-not-commit"},
        )
    assert first.admissions.find(
        principal_id="profile:worker-a", session_id="private-session", request_id="stale"
    ) is None
    backend.close()


def test_turn_fence_is_checked_inside_real_postgresql_write(monkeypatch, tmp_path, pg_roles):
    from hermes_scope import Fence as ScopeFence, TurnMark, push_state
    from persistence import ProfileScope, TurnFenceSuperseded
    from persistence.conversation.sessions import NewSession
    from persistence.postgresql.migration import PostgreSQLScope, provision_scope
    import persistence_assembly as assembly

    migration_dsn, dsn, app_role = pg_roles
    profile = tmp_path / "profiles" / "fenced-worker"
    profile.mkdir(parents=True)
    governed = PostgreSQLScope("tenant-dev", "workspace-dev", f"fence-{uuid.uuid4().hex}")
    provision_scope(migration_dsn, governed, app_role=app_role)
    scope = ProfileScope(profile_dir=profile, name="fenced-worker")
    monkeypatch.setenv("HERMES_DATABASE_URL", dsn)
    monkeypatch.setenv("HERMES_STATE_SCOPE_MAP", json.dumps({str(profile.resolve()): {
        "tenant_id": governed.tenant_id,
        "workspace_id": governed.workspace_id,
        "source_store_id": governed.source_store_id,
    }}))
    backend = assembly._assemble("postgresql", {scope.hermes_home_key: profile / "state.db"})
    store = backend.open(scope)
    epoch = store.runtime.begin_epoch(instance_id="gateway-old")
    store.sessions.create(NewSession(session_id="fenced-session", source="kanban"))
    admission, _ = store.admissions.admit(
        epoch=epoch, principal_id="profile:fenced-worker", session_id="fenced-session",
        request_id="fence-run", payload={"text": "fixture"},
    )
    claimed = store.admissions.claim(epoch=epoch, session_id="fenced-session")
    assert claimed and claimed.generation == 1

    store.runtime.begin_epoch(instance_id="gateway-new")
    stale_turn = TurnMark(
        session="fenced-session", turn="old-turn",
        fence=ScopeFence(epoch=epoch, generation=claimed.generation), store=scope.store_key,
    )
    with push_state(turn=stale_turn):
        with pytest.raises(TurnFenceSuperseded):
            store.sessions.create(NewSession(session_id="late-write", source="kanban"))
    assert store.sessions.get("late-write") is None
    backend.close()



def test_pinned_store_handle_is_refused_under_another_tenant(tmp_path, pg_roles, second_pg_login):
    import psycopg
    from contextlib import contextmanager
    from psycopg import sql
    from hermes_scope import Principal, Scope, push_state
    from persistence import ProfileScope, ScopePinRefused, StorePin
    from persistence.conversation.sessions import NewSession
    from plugins.persistence import backend_factory
    from persistence.postgresql.migration import PostgreSQLScope, provision_scope

    migration_dsn, dsn, app_role = pg_roles
    actor = Principal("fixture-owner")
    first_pin, second_pin = (StorePin(tenant, "agent") for tenant in ("first", "second"))
    scopes = {}
    for pin, (login, role) in zip((first_pin, second_pin), ((dsn, app_role), second_pg_login), strict=True):
        scope = PostgreSQLScope(pin.tenant, "workspace", "fixture-store")
        provision_scope(migration_dsn, scope, app_role=role)
        scopes[pin] = (scope, login)
    @contextmanager
    def resolve(pin):
        selection = scopes.get(pin)
        if selection is None:
            raise ScopePinRefused("fixture StorePin is no longer authorized")
        with psycopg.connect(selection[1]) as authorization:
            expected_role = app_role if pin == first_pin else second_pg_login[1]

            def verify_principal(connection):
                identity = connection.execute("SELECT session_user AS role").fetchone()
                if identity["role"] != expected_role:
                    raise ScopePinRefused("unexpected fixture PostgreSQL role")

            yield (*selection, verify_principal)
            # A separate connection sees the write only after the store transaction commits.
            if pin == first_pin and verifying_commit:
                row = authorization.execute(sql.SQL("SELECT id FROM {} WHERE id='private'").format(
                    sql.Identifier(scopes[pin][0].schema, "sessions"),
                )).fetchone()
                assert row == ("private",)

    verifying_commit = False
    backend = backend_factory("postgresql")({}, pinned_resolver=resolve)
    first_profile = ProfileScope(tmp_path, "agent", pin=first_pin)
    second_profile = ProfileScope(tmp_path, "agent", pin=second_pin)
    with push_state(scope=Scope("first", "agent", actor, owner=actor, can_administer=True)):
        first = backend.open(first_profile)
        verifying_commit = True
        first.sessions.create(NewSession(session_id="private", source="kanban"))
        verifying_commit = False
        epoch = first.runtime.begin_epoch(instance_id="hosted-fixture")
        queued, _ = first.admissions.admit(
            epoch=epoch, principal_id=actor.id, session_id="private",
            request_id="hosted-request", payload={"text": "fixture"},
        )
        claim = first.admissions.claim(epoch=epoch, session_id="private", head=queued.admission_id)
        assert claim is not None and claim is not False
        worker = first.worker_executions.reserve_for_admission(
            epoch=epoch, admission_id=claim.admission_id, principal_id=actor.id,
            profile_id="agent", pid=1234, birth=1.0, secret="fixture-only", owner=None,
        )
        receipt = dict(epoch=epoch, execution_id=worker.execution_id, session_id=worker.session_id,
                       generation=worker.generation, sequence=1)
        first.worker_executions.finish(**receipt)
        first.admissions.settle(
            epoch=epoch, admission_id=claim.admission_id, generation=claim.generation,
            outcome="completed", result={"text": "hosted fixture complete"},
        )
        restored_backend = backend_factory("postgresql")({}, pinned_resolver=resolve)
        restored = restored_backend.open(first_profile)
        restored.worker_executions.finish(**receipt)
        assert restored.admissions.settled_result(admission_id=claim.admission_id).result == {
            "text": "hosted fixture complete",
        }
        restored_backend.close()
    with push_state(scope=Scope("second", "agent", actor, owner=actor, can_administer=True)):
        assert backend.open(second_profile).sessions.get("private") is None
        with pytest.raises(ScopePinRefused):
            backend.open(first_profile)
        with pytest.raises(ScopePinRefused):
            first.sessions.get("private")
        with pytest.raises(ScopePinRefused):
            first.sessions.create(NewSession(session_id="denied-write", source="kanban"))
        assert backend.open(second_profile).sessions.get("denied-write") is None
    with push_state(scope=Scope("first", "agent", actor, owner=actor, can_administer=True)):
        assert first.sessions.get("denied-write") is None
        previous = scopes[first_pin]
        scopes[first_pin] = (previous[0], second_pg_login[0])
        with pytest.raises(ScopePinRefused, match="credential changed"):
            first.sessions.get("private")
        del scopes[first_pin]
        with pytest.raises(ScopePinRefused, match="no longer authorized"):
            first.sessions.create(NewSession(session_id="revoked-write", source="kanban"))
        scopes[first_pin] = previous
        assert first.sessions.get("revoked-write") is None
        scopes[first_pin] = (previous[0], migration_dsn)
        wrong_role_store = backend.open(first_profile)
        with pytest.raises(ScopePinRefused, match="unexpected fixture PostgreSQL role"):
            wrong_role_store.sessions.create(NewSession(session_id="wrong-role", source="kanban"))
        scopes[first_pin] = previous
        assert first.sessions.get("wrong-role") is None
    with psycopg.connect(second_pg_login[0]) as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(sql.SQL("SELECT id FROM {}").format(
                sql.Identifier(scopes[first_pin][0].schema, "sessions"),
            ))
        conn.rollback()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(sql.SQL("UPDATE {} SET runtime_generation = 99 WHERE id = %s").format(
                sql.Identifier(scopes[first_pin][0].schema, "sessions"),
            ), ("private",))
        conn.rollback()


def test_incumbent_admission_digest_replays(tmp_path, pg_roles, monkeypatch):
    import ast
    import os
    import subprocess

    import psycopg
    from psycopg import sql
    from persistence import Conflict, ProfileScope
    from persistence.authority.vocabulary import admission_fingerprint
    from persistence.conversation.sessions import NewSession
    from persistence.postgresql import PostgreSQLBackend
    from persistence.postgresql.migration import PostgreSQLScope, provision_scope

    migration_dsn, dsn, app_role = pg_roles
    governed = PostgreSQLScope("tenant", "workspace", "incumbent-retry")
    donor_repo = os.environ.get("HERMES_PG_INCUMBENT_REPO")
    payload = {"text": "incumbent request"}
    digest = admission_fingerprint(canonical_target="session", payload={"input": payload, "intent": "queue"})

    def seed_admission(conn, epoch):
        conn.execute(sql.SQL(
            "INSERT INTO {} (admission_id,request_id,principal_id,target_session_id,lineage_json,"
            "payload_json,payload_digest,intent,status,owner_epoch) "
            "VALUES ('admission','request','owner','session',%s,%s,%s,'queue','queued',%s)"
        ).format(sql.Identifier(governed.schema, "session_admissions")),
            ('["session"]', json.dumps(payload), digest, epoch))

    if donor_repo:
        source = subprocess.check_output([
            "git", "-C", donor_repo, "show",
            "9dd0c5fcbc5e6847ea6f40a705cf45963ce8f48d:hermes_state_postgresql_schema.py",
        ], text=True)
        ddl, = (ast.literal_eval(node.value) for node in ast.parse(source).body
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "SCHEMA_SQL" for target in node.targets))
        with psycopg.connect(migration_dsn) as conn:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(governed.schema)))
            conn.execute(sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(sql.Identifier(governed.schema)))
            conn.execute(ddl)
            conn.execute("INSERT INTO runtime_epoch (singleton,epoch,instance_id) VALUES (1,7,'incumbent')")
            conn.execute("INSERT INTO sessions (id,source,started_at) VALUES ('session','kanban',1)")
            seed_admission(conn, 7)
    provision_scope(migration_dsn, governed, app_role=app_role)
    with monkeypatch.context() as env:
        env.setenv("HERMES_DATABASE_URL", dsn)
        backend = PostgreSQLBackend({}, scope_resolver=lambda _: governed)
        store = backend.open(ProfileScope(tmp_path, "profile"))
        epoch = store.runtime.begin_epoch(instance_id="fixture")
        if donor_repo:
            assert epoch == 8
        else:
            store.sessions.create(NewSession(session_id="session", source="kanban"))
            with psycopg.connect(migration_dsn) as conn:
                seed_admission(conn, epoch)
        args = dict(epoch=epoch, principal_id="owner", session_id="session", request_id="request")
        row, created = store.admissions.admit(**args, payload=payload)
        assert not created and row.admission_id == "admission" and row.payload == payload
        with pytest.raises(Conflict):
            store.admissions.admit(**args, payload={"text": "changed"})
        claim = store.admissions.claim(epoch=epoch, session_id="session", head=row.admission_id)
        assert claim and claim.generation == 1
        worker = store.worker_executions.reserve_for_admission(
            epoch=epoch, admission_id=row.admission_id, principal_id="owner",
            profile_id="profile", pid=1234, birth=1.0, secret="fixture-only", owner=None,
        )
        store.worker_executions.finish(
            epoch=epoch, execution_id=worker.execution_id, session_id=worker.session_id,
            generation=worker.generation, sequence=1,
        )
        store.admissions.settle(
            epoch=epoch, admission_id=row.admission_id, generation=claim.generation,
            outcome="completed", result={"ok": True},
        )
        assert store.admissions.settled_result(admission_id=row.admission_id).result == {"ok": True}
        backend.close()


def test_unprovisioned_postgresql_store_creates_no_schema(monkeypatch, tmp_path, pg_roles):
    import psycopg

    from persistence import ProfileScope
    from persistence.postgresql import PostgreSQLBackend
    from persistence.postgresql.migration import PostgreSQLScope

    migration_dsn, dsn, _ = pg_roles
    governed = PostgreSQLScope("tenant", "workspace", "unprovisioned")
    monkeypatch.setenv("HERMES_DATABASE_URL", dsn)
    backend = PostgreSQLBackend({}, scope_resolver=lambda _: governed)
    store = backend.open(ProfileScope(tmp_path, "profile"))
    with pytest.raises(psycopg.errors.UndefinedTable):
        store.sessions.get("missing")
    with psycopg.connect(migration_dsn) as conn:
        assert conn.execute("SELECT to_regnamespace(%s)", (governed.schema,)).fetchone() == (None,)
    assert not (tmp_path / "state.db").exists()
    backend.close()

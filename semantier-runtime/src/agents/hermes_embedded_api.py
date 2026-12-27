from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager, nullcontext
import importlib
import os
import secrets
import socket
import sys
from threading import RLock

from agents import task_process_boundary


class ScopedMeetingResultUnavailable(PermissionError):
    """The exact Meeting result has not been committed."""


_bootstrap_lock = RLock()


def bootstrap_embedded_hermes() -> None:
    """Keep native dependency activation local to the bootstrap import."""
    # A second caller must never snapshot the first import's temporary paths.
    with _bootstrap_lock:
        host_path = list(sys.path)
        keys = ("PATH", "PYTHONPATH", "VIRTUAL_ENV", "PLAYWRIGHT_NODEJS_PATH")
        host_env = {name: os.environ.get(name) for name in keys}
        try:
            importlib.import_module("hermes_bootstrap")
        finally:
            sys.path[:] = host_path
            for name, value in host_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _embedded_gateway_runtime():
    bootstrap_embedded_hermes()
    return importlib.import_module("gateway.run")


class EmbeddedHermesAPIService:
    """Own an in-process Hermes API server for the Semantier web surface."""

    def __init__(self) -> None:
        self._adapter = None
        self._base_url: str | None = None
        self._api_key: str | None = None
        self._lock = asyncio.Lock()
        self._loop = None
        self._continuation_tasks = set()
        self._scoped_meeting_loop = None
        self._scoped_meeting_jobs = {}
        self._scoped_meeting_recovery = None
        self._chat_pool = None

    @property
    def base_url(self) -> str:
        if self._base_url is None:
            raise RuntimeError("embedded Hermes API server is not started")
        return self._base_url

    @property
    def api_key(self) -> str:
        if self._api_key is None:
            raise RuntimeError("embedded Hermes API server is not started")
        return self._api_key

    def chat_execution_pool(self):
        if self._chat_pool is None:
            import os
            from agents.chat_execution_pool import ChatExecutionPool
            self._chat_pool = ChatExecutionPool(
                max_workers=int(os.environ.get('SEMANTIER_CHAT_MAX_WORKERS', '4')),
                queue_timeout=float(os.environ.get('SEMANTIER_CHAT_QUEUE_TIMEOUT', '60')),
                turn_timeout=float(os.environ.get('SEMANTIER_CHAT_TURN_TIMEOUT', '120')))
        return self._chat_pool

    async def ensure_started(self, *, reuse_provisioned_runtime: bool = False) -> None:
        from agents.sessiondb_dev_selector import development_postgres_sessiondb
        if development_postgres_sessiondb():
            raise RuntimeError("cloud_sessiondb_isolation_unqualified")
        if (
            self._adapter is not None
            and self._base_url is not None
            and self._api_key is not None
        ):
            return

        async with self._lock:
            if (
                self._adapter is not None
                and self._base_url is not None
                and self._api_key is not None
            ):
                return

            from agents.launcher import _ensure_repo_local_runtime
            from agents.semantier_agent import (
                _register_eos_mcp,
                ensure_semantier_runtime_home,
            )

            if reuse_provisioned_runtime:
                from runtime_paths import platform_runtime_root
                from agents.launcher import _ensure_repo_hermes_agent_on_path
                from agents.semantier_agent import _BOOTSTRAPPED_RUNTIME_HOME_PATHS
                from agents.cron_home_provider import register_semantier_cron_home_provider
                root = platform_runtime_root()
                if not (root / 'config.yaml').is_file():
                    raise RuntimeError('CHAT_SHARED_RUNTIME_NOT_READY')
                _ensure_repo_hermes_agent_on_path()
                register_semantier_cron_home_provider()
                _BOOTSTRAPPED_RUNTIME_HOME_PATHS.add(root)
            else:
                ensure_semantier_runtime_home()
                _ensure_repo_local_runtime()
            _register_eos_mcp()

            from agents.hermes_boundary_provider import (
                SemantierExecutionBoundaryProvider,
            )
            from gateway.config import PlatformConfig
            from gateway.execution_boundary import replace_execution_boundary_provider
            from gateway.platforms.api_server import APIServerAdapter
            gateway_runtime = _embedded_gateway_runtime()

            # config.yaml is the application-owned source of truth.  Do not
            # let a caller's shell environment silently change the model used
            # by an authenticated embedded session.
            gateway_config = gateway_runtime._load_gateway_config()
            configured_model = gateway_runtime._resolve_gateway_model(gateway_config).strip() or None

            from agents.wiki_task_runtime import register_wiki_tools

            register_wiki_tools()
            from agents.hermes_business_adapter import register_core_work_receipt_tool
            register_core_work_receipt_tool()
            replace_execution_boundary_provider(SemantierExecutionBoundaryProvider())
            port = _reserve_loopback_port()
            api_key = f"sk-semantier-{secrets.token_hex(16)}"
            adapter = APIServerAdapter(
                PlatformConfig(
                    enabled=True,
                    extra={
                        "host": "127.0.0.1",
                        "port": port,
                        "key": api_key,
                        # The embedded API receives chat payloads from the
                        # authenticated gateway without a per-request model.
                        # Bind its advertised/default model to config.yaml.
                        "model_name": configured_model,
                    },
                )
            )
            adapter._semantier_embedded_boundary_required = True
            from agents.meeting_api_origin import admitted_api_actor

            adapter._semantier_api_actor_scope = admitted_api_actor
            connected = await adapter.connect()
            if not connected:
                raise RuntimeError("failed to start embedded Hermes API server")

            self._loop = asyncio.get_running_loop()
            self._adapter = adapter
            self._base_url = f"http://127.0.0.1:{port}"
            self._api_key = api_key

    def start_development_meeting_dispatch(self):
        """Bind opt-in scoped dispatch to the supervising Runtime event loop."""
        from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured

        if (os.environ.get("SEMANTIER_SESSIONDB_DEV_MEETING_DISPATCH") != "1"
                or not scoped_development_sessiondb_configured()
                or not task_process_boundary.scoped_runtime_credentials_protected()):
            return
        loop = asyncio.get_running_loop()
        if self._scoped_meeting_loop is not None and self._scoped_meeting_loop is not loop:
            raise RuntimeError("scoped Meeting dispatcher already has an owner")
        if self._scoped_meeting_loop is None:
            self._scoped_meeting_loop = loop
            self._scoped_meeting_recovery = loop.create_task(self._recover_development_meeting_jobs())

    def schedule_development_meeting_continuation(self, state_db_path, *, continuation_id):
        """Queue one durable job on the owned loop, including thread-originated admissions."""
        from pathlib import Path

        loop = self._scoped_meeting_loop
        if (loop is None or loop.is_closed() or not loop.is_running()
                or not task_process_boundary.scoped_runtime_credentials_protected()):
            return False
        key = (Path(state_db_path).resolve(), continuation_id)
        try:
            loop.call_soon_threadsafe(self._start_development_meeting_job, loop, key)
        except RuntimeError:
            return False
        return True

    def _start_development_meeting_job(self, loop, key):
        if (self._scoped_meeting_loop is not loop
                or not task_process_boundary.scoped_runtime_credentials_protected()):
            return None
        if key in self._scoped_meeting_jobs:
            return self._scoped_meeting_jobs[key]
        job = loop.create_task(self._dispatch_development_meeting_continuation(*key))
        self._scoped_meeting_jobs[key] = job

        def finish(task):
            self._scoped_meeting_jobs.pop(key, None)
            if not task.cancelled() and (error := task.exception()) is not None:
                import logging

                logging.getLogger(__name__).warning("Scoped Meeting continuation deferred (%s)", type(error).__name__)

        job.add_done_callback(finish)
        return job

    async def _recover_development_meeting_jobs(self):
        """Scan the explicit mappings once at startup and reuse ordinary dispatch."""
        import logging

        from agents.sessiondb_dev_meeting_guard import development_meeting_recovery_paths

        loop = asyncio.get_running_loop()
        try:
            paths = development_meeting_recovery_paths()
        except (TypeError, ValueError):
            logging.getLogger(__name__).warning("Scoped Meeting recovery mapping unavailable")
            return
        for path in paths:
            after = ""
            while (self._scoped_meeting_loop is loop
                   and task_process_boundary.scoped_runtime_credentials_protected()):
                scan = asyncio.create_task(asyncio.to_thread(self._list_development_meeting_pending, path, after))
                try:
                    selected_path, ids = await asyncio.shield(scan)
                except asyncio.CancelledError:
                    await asyncio.gather(scan, return_exceptions=True)
                    raise
                except Exception as error:
                    logging.getLogger(__name__).warning("Scoped Meeting recovery deferred (%s)", type(error).__name__)
                    break
                if not ids:
                    break
                jobs = [job for admission_id in ids
                        if (job := self._start_development_meeting_job(loop, (selected_path, admission_id))) is not None]
                await asyncio.gather(*jobs, return_exceptions=True)
                after = ids[-1]

    @staticmethod
    def _list_development_meeting_pending(state_db_path, after):
        from agents.internal_continuation import ContinuationAdmissionStore
        from agents.sessiondb_dev_meeting_guard import scoped_development_meeting_reads
        from agents.sessiondb_dev_selector import select_development_meeting_preflight_scope

        scope, path, database = select_development_meeting_preflight_scope(state_db_path)
        with scoped_development_meeting_reads(scope, home=path.parent, expected_database=database):
            return path, ContinuationAdmissionStore(path).pending_scoped_meeting_ids(after=after)

    async def _dispatch_development_meeting_continuation(self, path, continuation_id):
        from agents.internal_continuation import ACCEPTED, ALREADY_ACCEPTED

        outcome = await self.execute_development_meeting_continuation(path, continuation_id=continuation_id)
        if outcome in (ACCEPTED, ALREADY_ACCEPTED):
            self._mark_development_meeting_dispatched(path, continuation_id)

    def _mark_development_meeting_dispatched(self, state_db_path, continuation_id):
        from agents.sessiondb_dev_meeting_guard import (
            open_development_meeting_result_transaction, scoped_development_meeting_reads,
        )
        from agents.sessiondb_dev_selector import select_development_meeting_preflight_scope

        scope, path, database = select_development_meeting_preflight_scope(state_db_path)
        with scoped_development_meeting_reads(scope, home=path.parent, expected_database=database):
            record, provider = self._load_scoped_meeting_continuation(scope, path, continuation_id)
            provider._check_scoped_result(record)
        with open_development_meeting_result_transaction(scope, home=path.parent, expected_database=database) as selected:
            conn, _, _ = selected
            provider.scoped_admissions.mark_dispatched(continuation_id=continuation_id, connection=conn, expected=record)

    async def preflight_development_meeting_continuation(self, state_db_path, *, continuation_id):
        """Resolve and verify one scoped durable admission without accepting it."""
        from agents.internal_continuation import UNAVAILABLE
        from agents.sessiondb_dev_meeting_guard import scoped_development_meeting_reads
        from agents.sessiondb_dev_selector import select_development_meeting_preflight_scope

        scope, path, database = await asyncio.to_thread(
            select_development_meeting_preflight_scope, state_db_path,
        )

        with scoped_development_meeting_reads(scope, home=path.parent, expected_database=database):
            record, provider = await asyncio.to_thread(self._load_scoped_meeting_continuation, scope, path, continuation_id)
            outcome = await provider.dispatch(record)
        if outcome != UNAVAILABLE:
            raise RuntimeError("scoped Meeting preflight cannot accept a continuation")
        return provider.detail

    def _load_scoped_meeting_continuation(self, scope, path, continuation_id):
        from agents.internal_continuation import ContinuationAdmissionStore
        from feishu_meeting_coordinator.store import MeetingCoordinatorStore

        admissions = ContinuationAdmissionStore(path)
        record = admissions.get(continuation_id)
        if record is None or record.workspace_id != scope.workspace_id:
            raise PermissionError("scoped Meeting continuation unavailable")
        return record, APIInternalContinuationProvider(
            self, MeetingCoordinatorStore(path), scoped_admissions=admissions, scoped_source=scope,
        )

    @contextmanager
    def open_development_meeting_turn(self, state_db_path, *, continuation_id):
        """Borrow the verified native writer for one persisted Meeting continuation."""
        from agents.meeting_api_origin import _open_scoped_meeting_writer
        from agents.sessiondb_dev_meeting_guard import scoped_development_meeting_reads
        from agents.sessiondb_dev_selector import select_development_meeting_preflight_scope

        scope, path, database = select_development_meeting_preflight_scope(state_db_path)
        with scoped_development_meeting_reads(scope, home=path.parent, expected_database=database):
            record, provider = self._load_scoped_meeting_continuation(scope, path, continuation_id)
            origin = provider._check_scoped_case(record)

        def verify_case():
            with scoped_development_meeting_reads(scope, home=path.parent, expected_database=database):
                return provider._check_scoped_case(record, check_native_session=False)

        with _open_scoped_meeting_writer(
            record, origin, expected_scope=scope, expected_database=database, verify_case=verify_case,
        ) as writer:
            yield writer, record, origin

    @staticmethod
    def project_development_collection_reminder(effect_id, *, owner=None, binding=None):
        """Project only one protected, server-loaded collection reminder."""
        from agents.wingman_reminder_projection import project_collection_reminder

        return project_collection_reminder(effect_id, owner=owner, binding=binding)

    def project_development_meeting_result(self, state_db_path, *, continuation_id, holder=None):
        """Finish transcript projection from the guarded durable Meeting result."""
        from agents.meeting_api_origin import _open_scoped_meeting_writer, _project_scoped_meeting_result
        from agents.sessiondb_dev_meeting_guard import scoped_development_meeting_reads
        from agents.sessiondb_dev_selector import select_development_meeting_preflight_scope

        scope, path, database = select_development_meeting_preflight_scope(state_db_path)
        with scoped_development_meeting_reads(scope, home=path.parent, expected_database=database):
            record, provider = self._load_scoped_meeting_continuation(scope, path, continuation_id)
            origin, result = provider._check_scoped_result(record)

        def verify_case():
            with scoped_development_meeting_reads(scope, home=path.parent, expected_database=database):
                current_origin, current_result = provider._check_scoped_result(record)
                if current_result != result:
                    raise PermissionError("scoped Meeting result changed")
                return current_origin

        with _open_scoped_meeting_writer(
            record, origin, expected_scope=scope, expected_database=database,
            verify_case=verify_case, committed=True,
        ) as writer:
            return _project_scoped_meeting_result(writer, record, origin, result, holder=holder)

    @asynccontextmanager
    async def _development_meeting_native_runner(self, writer, origin, context):
        """Prepare a finite API adapter with the admitted session's Cloud route."""
        from dataclasses import replace

        from agents.hermes_boundary_provider import SemantierExecutionBoundaryProvider
        from gateway.config import PlatformConfig
        from gateway.execution_boundary import ExecutionBoundaryRequest
        from gateway.platforms.api_server import APIServerAdapter
        from gateway.run import _profile_runtime_scope

        session_id, route_key = origin["session_id"], origin["session_key"]
        boundary = SemantierExecutionBoundaryProvider().resolve(ExecutionBoundaryRequest(
            source="api_server", session_id=session_id, user_id=context.user_id,
            workspace_id=context.workspace_id, metadata={"transport": "internal_continuation"},
        ))
        if (boundary is None or boundary.paths.hermes_home is None
                or boundary.paths.hermes_home.resolve() != writer.home.resolve()
                or boundary.user_id != context.user_id or boundary.workspace_id != context.workspace_id):
            raise PermissionError("scoped Meeting execution boundary mismatch")
        boundary = replace(boundary, policy=replace(
            boundary.policy, allowed_tool_names=(), provider_fallback_enabled=False,
        ))
        from hermes_cli.plugins_discovery import suppress_plugin_discovery

        with suppress_plugin_discovery(), _profile_runtime_scope(writer.home, hydrate_secrets=False):
            adapter = APIServerAdapter(PlatformConfig(enabled=True), session_db=writer)
            adapter._semantier_embedded_boundary_required = True
            try:
                session = writer.get_session(session_id)
                runtime = adapter._runtime_request_from_persisted_session_lock(session, {})
                route = (runtime or {}).get("route") or {}
                if (route.get("_semantier_cloud_bound") is not True or route.get("provider") != "custom"
                        or not all(route.get(key) for key in ("model", "api_key", "base_url"))):
                    raise PermissionError("scoped Meeting Cloud model unavailable")

                async def run_turn(_writer, record, _origin, _context, holder):
                    history = await asyncio.to_thread(writer.get_messages_as_conversation, session_id)
                    if os.environ.get("SEMANTIER_SESSIONDB_DEV_MEETING_ISOLATED_INFERENCE") == "1":
                        from agents.sessiondb_dev_inference import run_scoped_inference

                        if (not history or history[-1].get("role") != "user"
                                or history[-1].get("content") != record.payload_json):
                            raise PermissionError("scoped Meeting acceptance is missing from the transcript")
                        response, _ = await run_scoped_inference(
                            route, session_id, record.payload_json, history[:-1],
                        )
                        return response
                    task = asyncio.create_task(adapter._run_agent(
                        record.payload_json, history, session_id=session_id, gateway_session_key=route_key,
                        requested_model=route["model"], requested_provider=route["provider"],
                        model_options=runtime["model_options"], route=route, confirmed_runtime_lock=True,
                        execution_boundary=boundary, internal_continuation_id=record.continuation_id,
                        internal_turn_lease_holder=holder, resume_unanswered_turn=True,
                    ))
                    try:
                        output, _ = await asyncio.shield(task)
                    except asyncio.CancelledError:
                        # The adapter owns a physical worker. Keep the writer alive until it unwinds.
                        while not task.done():
                            try:
                                await asyncio.shield(task)
                            except asyncio.CancelledError:
                                continue
                            except Exception:
                                break
                        if not task.cancelled():
                            task.exception()
                        raise
                    if (output.get("session_id", session_id) != session_id
                            or output.get("interrupted") or output.get("error")):
                        return None
                    return output.get("final_response")

                yield run_turn
            finally:
                await adapter.disconnect()

    async def execute_development_meeting_continuation(self, state_db_path, *, continuation_id, run_turn=None):
        """Run and settle one scoped turn using a host-owned bounded model runner."""
        from uuid import uuid4

        from agents.auth_session import background_identity_context
        from agents.gateway_identity import get_user_record
        from agents.internal_continuation import ACCEPTED, ALREADY_ACCEPTED, UNAVAILABLE
        from agents.meeting_api_origin import claim_development_meeting_turn
        from agents.sessiondb_dev_meeting_guard import (
            commit_development_meeting_result, open_development_meeting_result_transaction,
            scoped_development_meeting_reads, verify_development_meeting_result_guard,
        )

        try:
            await asyncio.to_thread(
                self.project_development_meeting_result, state_db_path, continuation_id=continuation_id,
            )
        except ScopedMeetingResultUnavailable:
            pass
        else:
            return ALREADY_ACCEPTED

        holder = f"pid={os.getpid()}:meeting-continuation:{uuid4().hex}"
        committed = False
        with self.open_development_meeting_turn(state_db_path, continuation_id=continuation_id) as (writer, record, origin):
            scope, home, database = writer.scope, writer.home, writer._expected_database
            actor = get_user_record(origin["actor_user_id"])
            if not actor:
                raise PermissionError("scoped Meeting continuation actor unavailable")
            context = background_identity_context(
                user_id=origin["actor_user_id"], organization_id=origin["organization_id"],
                workspace_id=scope.workspace_id, workspace_slug=actor.get("workspace_slug"),
            )
            with open_development_meeting_result_transaction(scope, home=home, expected_database=database) as selected:
                conn, schema, role = selected
                verify_development_meeting_result_guard(
                    conn, scope, home=home, domain_schema=schema, domain_role=role,
                    expected_database=database,
                )
            async with (nullcontext(run_turn) if run_turn is not None
                        else self._development_meeting_native_runner(writer, origin, context)) as execute_turn:
                if not claim_development_meeting_turn(writer, record, origin, holder=holder):
                    return UNAVAILABLE
                try:
                    response = await execute_turn(writer, record, origin, context, holder)
                    if not isinstance(response, str) or not response.strip() or len(response.encode()) > 16384:
                        return UNAVAILABLE
                    with scoped_development_meeting_reads(scope, home=home, expected_database=database):
                        _, provider = self._load_scoped_meeting_continuation(scope, home / "state.db", continuation_id)
                    with open_development_meeting_result_transaction(scope, home=home, expected_database=database) as selected:
                        conn, schema, role = selected
                        result = commit_development_meeting_result(
                            conn, scope, store=provider.domain_store, record=record, response=response,
                            context=context, home=home, domain_schema=schema, domain_role=role,
                            expected_database=database, holder=holder,
                        )
                        if result is None:
                            raise PermissionError("scoped Meeting result commit not accepted")
                    committed = True
                finally:
                    if not committed:
                        try:
                            writer.release_session_turn_lease(origin["session_id"], holder)
                        except (PermissionError, KeyError, ValueError):
                            # A changed owner cannot release a lease; its bounded TTL still applies.
                            pass
        await asyncio.to_thread(
            self.project_development_meeting_result, state_db_path, continuation_id=continuation_id, holder=holder,
        )
        return ACCEPTED

    async def recover_meeting_continuations(self, state_db_path, *, session_key=None):
        """Bounded recovery over persisted admissions; no new scheduler or live calls."""
        from agents.sessiondb_dev_selector import development_postgres_sessiondb

        if development_postgres_sessiondb():
            raise PermissionError("cloud_sessiondb_isolation_unqualified")
        from agents.internal_continuation import (
            ContinuationAdmissionStore,
            ContinuationDispatchService,
        )
        from feishu_meeting_coordinator.store import MeetingCoordinatorStore

        store = ContinuationAdmissionStore(state_db_path)
        provider = APIInternalContinuationProvider(
            self, MeetingCoordinatorStore(state_db_path)
        )
        results = []
        for record in store.pending():
            import json

            if (
                session_key is None or record.session_key == session_key
            ) and "api_actor_origin_hash" in json.loads(record.payload_json):
                results.append(
                    await ContinuationDispatchService(store).dispatch(
                        continuation_id=record.continuation_id, provider=provider
                    )
                )
        return results

    async def stop_development_meeting_dispatch(self):
        self._scoped_meeting_loop = None
        recovery, self._scoped_meeting_recovery = self._scoped_meeting_recovery, None
        jobs = tuple(self._scoped_meeting_jobs.values())
        if recovery is not None:
            recovery.cancel()
        for job in jobs:
            job.cancel()
        if recovery is not None:
            await asyncio.gather(recovery, return_exceptions=True)
        if jobs:
            await asyncio.gather(*jobs, return_exceptions=True)

    async def shutdown(self) -> None:
        await self.stop_development_meeting_dispatch()
        if self._chat_pool is not None:
            await self._chat_pool.shutdown()
            self._chat_pool = None
        async with self._lock:
            adapter = self._adapter
            self._adapter = None
            self._base_url = None
            self._api_key = None
            if adapter is not None:
                await adapter.disconnect()


def _reserve_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


_SERVICE: EmbeddedHermesAPIService | None = None


def get_embedded_hermes_api_service() -> EmbeddedHermesAPIService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = EmbeddedHermesAPIService()
    return _SERVICE


class APIInternalContinuationProvider:
    """Core-owned native API dispatch; durable acceptance is separate from result."""

    revalidate_dispatched = True

    def __init__(self, service, domain_store, *, scoped_admissions=None, scoped_source=None):
        self.service = service
        self.domain_store = domain_store
        self.detail = None
        self.scoped_admissions = scoped_admissions
        self.scoped_source = scoped_source

    @staticmethod
    def _has_uncertain_effect(conn, workflow_id):
        from storage import hosted_postgres as hosted

        if hosted.is_postgres(conn):
            hosted.require_tables(conn, "semantier_effect_outbox")
            unknown = conn.execute(
                "SELECT 1 FROM semantier_effect_outbox WHERE workflow_id=%s AND state IN ('DISPATCHING','EFFECT_UNKNOWN') LIMIT 1",
                (workflow_id,),
            ).fetchone()
        else:
            unknown = (
                conn.execute(
                    "SELECT 1 FROM semantier_effect_outbox WHERE workflow_id=? AND state IN ('DISPATCHING','EFFECT_UNKNOWN') LIMIT 1",
                    (workflow_id,),
                ).fetchone()
                if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='semantier_effect_outbox'"
                ).fetchone()
                else None
            )
        return bool(unknown)

    def _check_scoped_case(self, record, *, check_native_session=True, committed=False):
        import json

        from agents.gateway_identity import resolve_workspace_paths
        from agents.meeting_api_origin import verify_scoped_meeting_admission_source
        from contracts.workflow_execution import hash_value, verify_meeting_binding

        _, home = resolve_workspace_paths(record.workspace_id)
        expected_path = (home / "state.db").resolve()
        if (self.domain_store.path.resolve() != expected_path
                or self.scoped_admissions.db_path.resolve() != expected_path):
            raise ValueError("scoped continuation store changed")
        if self.scoped_admissions.get(record.continuation_id) != record:
            raise ValueError("scoped continuation admission changed")
        case = self.domain_store.get_negotiation(record.workflow_id)
        origin = json.loads(case["actor_origin_json"])
        binding = json.loads(case["workflow_binding_json"])
        if self.scoped_source is not None and origin["sessiondb_scope"] != list(self.scoped_source.identity):
            raise PermissionError("scoped Meeting continuation source mismatch")
        if (
            case["workspace_id"] != record.workspace_id
            or case["organization_id"] != origin["organization_id"]
            or case["creator_user_id"] != origin["actor_user_id"]
            or case["status"] in {"consented", "requester_decided", "cancelled", "expired", "failed"}
            or case["workflow_binding_hash"] != hash_value(binding)
            or origin["workflow_binding_hash"] != case["workflow_binding_hash"]
            or origin["definition_hash"] != binding["definitionArtifactHash"]
            or origin["execution_hash"] != binding["executionHash"]
        ):
            raise ValueError("scoped continuation Meeting binding changed")
        verify_meeting_binding(binding, organization_id=case["organization_id"],
                               workspace_id=case["workspace_id"])
        payload = json.loads(record.payload_json)
        version = payload["expected_domain_version"]
        if (type(version) is not int or version < 1
                or payload.get("negotiation_id") != record.workflow_id
                or payload.get("message_event_id") != record.event_id):
            raise ValueError("scoped continuation event binding changed")
        if committed:
            return origin
        with self.domain_store._connect() as conn:
            if self._has_uncertain_effect(conn, record.workflow_id):
                raise ValueError("unresolved effect blocks scoped continuation")
            if self.domain_store.negotiation_event_count(record.workflow_id, conn=conn) != version:
                raise ValueError("scoped continuation domain version changed")
        if check_native_session:
            verify_scoped_meeting_admission_source(record, origin, check_native_session=True)
        return origin

    def _check_scoped_result(self, record):
        import json
        from contracts.workflow_execution import hash_value

        origin = self._check_scoped_case(record, check_native_session=False, committed=True)
        result = self.domain_store.get_api_continuation_result(record.workflow_id, record.continuation_id)
        payload = json.loads(record.payload_json)
        if result is None:
            raise ScopedMeetingResultUnavailable("scoped Meeting result unavailable")
        if (result.get("continuation_id") != record.continuation_id
                or result.get("workflow_id") != record.workflow_id or result.get("event_id") != record.event_id
                or result.get("input_hash") != record.payload_hash or result.get("origin_hash") != hash_value(origin)
                or result.get("workflow_binding_hash") != origin["workflow_binding_hash"]
                or result.get("resulting_version") != payload["expected_domain_version"] + 1
                or not isinstance(result.get("response"), str) or not result["response"]
                or result.get("response_hash") != hash_value(result["response"])):
            raise PermissionError("scoped Meeting result unavailable or changed")
        return origin, result

    async def dispatch(self, record):
        import dataclasses
        import json
        from agents.internal_continuation import (
            UNAVAILABLE,
            REJECTED_STALE,
            REJECTED_AUTHORITY,
            ACCEPTED,
            ALREADY_ACCEPTED,
        )
        from agents.sessiondb_dev_selector import (
            development_postgres_sessiondb, scoped_development_sessiondb_configured,
        )

        if development_postgres_sessiondb():
            self.detail = None
            if self.scoped_admissions is not None and scoped_development_sessiondb_configured():
                try:
                    await asyncio.to_thread(self._check_scoped_case, record)
                except (PermissionError, KeyError, TypeError, ValueError):
                    self.detail = "scoped_meeting_admission_unverified"
                else:
                    self.detail = "scoped_meeting_writer_verified"
            return UNAVAILABLE

        from agents.auth_session import RequestContext
        from agents.durable_event_arbitration import StaleWorkflowVersion
        from agents.gateway_identity import (
            get_user_record,
            get_user_organization_context,
            ensure_workspace_paths,
        )
        from contracts.workflow_execution import (
            authorize_meeting_requester_mutation,
            hash_value,
            verify_meeting_binding,
        )
        from gateway.config import GatewayConfig, Platform
        from gateway.session import SessionStore
        from gateway.execution_boundary import ExecutionBoundaryRequest
        from agents.hermes_boundary_provider import SemantierExecutionBoundaryProvider
        from agents.internal_continuation import ContinuationAdmissionStore, derive_continuation_id
        import hashlib

        admitted = ContinuationAdmissionStore(self.domain_store.path).get(
            record.continuation_id
        )
        if (
            admitted != record
            or hashlib.sha256(record.payload_json.encode()).hexdigest()
            != record.payload_hash
            or derive_continuation_id(
                workspace_id=record.workspace_id,
                workflow_id=record.workflow_id,
                event_id=record.event_id,
                session_key=record.session_key,
                payload_json=record.payload_json,
            )
            != record.continuation_id
        ):
            return REJECTED_STALE
        case = self.domain_store.get_negotiation(record.workflow_id)
        origin = json.loads(case.get("actor_origin_json") or "null")
        payload = json.loads(record.payload_json)
        if payload.get("kind") != "AGENT_CONTINUE":
            return REJECTED_STALE
        if (
            origin is None
            or origin.get("schema_version") != "meeting_api_actor_origin.v1"
            or origin.get("adapter_owner") != "semantier_embedded_api"
            or payload.get("api_actor_origin_hash") != hash_value(origin)
            or record.session_key != origin["session_key"]
            or record.workspace_id != origin["workspace_id"]
        ):
            return REJECTED_STALE
        user = get_user_record(origin["actor_user_id"])
        org = get_user_organization_context(origin["actor_user_id"]) or {}
        if (
            not user
            or user.get("workspace_id") != origin["workspace_id"]
            or org.get("organization_id") != origin["organization_id"]
        ):
            return REJECTED_AUTHORITY
        root, home = ensure_workspace_paths(origin["workspace_id"])
        if self.domain_store.path.resolve() != (home / "state.db").resolve():
            return REJECTED_STALE
        ctx = RequestContext(
            authenticated=True,
            user_id=origin["actor_user_id"],
            organization_id=origin["organization_id"],
            workspace_id=origin["workspace_id"],
            workspace_slug=user.get("workspace_slug") or origin["workspace_id"],
            workspace_root=root,
            hermes_home=home,
        )
        try:
            authorize_meeting_requester_mutation(case, ctx.user_id, ctx)
            binding = json.loads(case["workflow_binding_json"])
            verify_meeting_binding(
                binding,
                organization_id=ctx.organization_id,
                workspace_id=ctx.workspace_id,
            )
            if hash_value(binding) != origin["workflow_binding_hash"] or case[
                "status"
            ] in {"consented", "requester_decided", "cancelled", "expired", "failed"}:
                return REJECTED_STALE
        except (PermissionError, ValueError):
            return REJECTED_AUTHORITY
        adapter = self.service._adapter
        if adapter is None:
            return UNAVAILABLE
        db = adapter._ensure_session_db()
        routes = SessionStore(
            adapter._session_db_home() / "sessions", GatewayConfig(), session_db=db
        )
        routes._db = db
        entry = routes.lookup_by_session_key(record.session_key)
        row = db.get_session(origin["session_id"])
        if (
            entry is None
            or entry.session_id != origin["session_id"]
            or entry.origin is None
            or entry.origin.to_dict() != origin["source"]
            or entry.origin.platform != Platform.API_SERVER
            or not row
            or row.get("ended_at") is not None
            or row.get("session_key") != record.session_key
        ):
            return REJECTED_STALE
        from storage import hosted_postgres as hosted
        with self.domain_store._connect() as conn:
            unknown = self._has_uncertain_effect(conn, record.workflow_id)
        if unknown:
            self.detail = "unknown_effect_blocks_continuation"
            return UNAVAILABLE
        result = self.domain_store.get_api_continuation_result(
            record.workflow_id, record.continuation_id
        )
        if result is not None and (
            result["origin_hash"] != hash_value(origin)
            or result["input_hash"] != record.payload_hash
            or result["response_hash"] != hash_value(result["response"])
        ):
            return REJECTED_STALE
        was_completed = result is not None
        if result is None:
            if db.has_platform_message_id(entry.session_id, record.continuation_id):
                self.detail = "accepted_but_incomplete"
                return UNAVAILABLE
            # Persist acceptance before the model. Crash/lease expiry never resends
            # the internal turn; another owner sees this marker and parks.
            holder = f"pid={__import__('os').getpid()}:api-continuation:{__import__('uuid').uuid4()}"
            if not db.try_acquire_session_turn_lease(
                entry.session_id, holder, ttl_seconds=120
            ):
                return UNAVAILABLE
            try:
                if db.has_platform_message_id(entry.session_id, record.continuation_id):
                    return UNAVAILABLE
                db.append_message(
                    entry.session_id,
                    "user",
                    record.payload_json,
                    platform_message_id=record.continuation_id,
                    display_kind="hidden",
                    display_metadata={"internal": True, "allow_gateway_control": False},
                    turn_lease_holder=holder,
                )
                boundary = SemantierExecutionBoundaryProvider().resolve(
                    ExecutionBoundaryRequest(
                        source="api_server",
                        session_id=entry.session_id,
                        user_id=ctx.user_id,
                        workspace_id=ctx.workspace_id,
                        metadata={"transport": "internal_continuation"},
                    )
                )
                # This continuation produces clarification text only. It cannot
                # dispatch arbitrary tools or consequential external effects.
                boundary = dataclasses.replace(
                    boundary,
                    policy=dataclasses.replace(boundary.policy, allowed_tool_names=()),
                )
                history = db.get_messages_as_conversation(entry.session_id)
                output, _ = await adapter._run_agent(
                    record.payload_json,
                    history,
                    session_id=entry.session_id,
                    gateway_session_key=record.session_key,
                    execution_boundary=boundary,
                    internal_continuation_id=record.continuation_id,
                    internal_turn_lease_holder=holder,
                    resume_unanswered_turn=True,
                )
                if output.get("session_id", entry.session_id) != entry.session_id:
                    return REJECTED_STALE
                if (
                    output.get("interrupted")
                    or output.get("error")
                    or not output.get("final_response")
                ):
                    return UNAVAILABLE

                def commit(conn):
                    if not db._session_turn_lease_key_on_conn(conn, entry.session_id):
                        raise ValueError("API_LEASE_REQUIRED")
                    lease = conn.execute(
                        "SELECT holder,expires_at FROM session_turn_leases WHERE conversation_id=?",
                        (db._session_turn_lease_key_on_conn(conn, entry.session_id),),
                    ).fetchone()
                    if (
                        not lease
                        or lease["holder"] != holder
                        or lease["expires_at"] <= __import__("time").time()
                    ):
                        raise ValueError("API_STALE_OWNER")
                    current_route = conn.execute(
                        "SELECT entry_json FROM gateway_routing WHERE scope=? AND session_key=?",
                        (routes._routing_scope(), record.session_key),
                    ).fetchone()
                    current_row = conn.execute(
                        "SELECT ended_at FROM sessions WHERE id=?", (entry.session_id,)
                    ).fetchone()
                    if (
                        not current_route
                        or json.loads(current_route[0])["session_id"]
                        != entry.session_id
                        or not current_row
                        or current_row["ended_at"] is not None
                    ):
                        raise ValueError("API_STALE_ORIGIN")
                    return self.domain_store.commit_api_continuation_result(
                        record,
                        response=str(output.get("final_response") or ""),
                        runtime_context=ctx,
                    )

                try:
                    if getattr(db,"backend",None)=="postgresql":
                        with self.domain_store._connect() as conn:
                            hosted.begin_write(conn)
                            db.assert_api_continuation_origin_on_conn(
                                conn,session_id=entry.session_id,holder=holder,
                                routing_scope=routes._routing_scope(),session_key=record.session_key,
                            )
                            result=self.domain_store.commit_api_continuation_result(
                                record,response=str(output.get("final_response") or ""),
                                runtime_context=ctx,connection=conn,
                            )
                    else:
                        result = db._execute_write(commit)
                except PermissionError:
                    return REJECTED_AUTHORITY
                except (ValueError, StaleWorkflowVersion):
                    return REJECTED_STALE
                if result is None:
                    return REJECTED_STALE
            finally:
                db.release_session_turn_lease(entry.session_id, holder)
        # Current authority is checked again by the domain owner before returning
        # stored outcomes; projection is not a bypass around revoked membership.
        try:
            authorize_meeting_requester_mutation(
                self.domain_store.get_negotiation(record.workflow_id), ctx.user_id, ctx
            )
        except (PermissionError, ValueError):
            return REJECTED_AUTHORITY
        try:
            db.append_internal_result(
                entry.session_id,
                result["response"],
                result_id=record.continuation_id + ":result",
                result_hash=result["response_hash"],
            )
        except Exception:
            self.detail = "committed_result_projection_pending"
            return UNAVAILABLE
        return ALREADY_ACCEPTED if was_completed else ACCEPTED


async def recover_authenticated_api_session(ctx, session_id):
    """Scope cold recovery to existing admitted Meeting work for this authenticated conversation."""
    from agents.sessiondb_dev_selector import development_postgres_sessiondb

    if development_postgres_sessiondb():
        raise PermissionError("cloud_sessiondb_isolation_unqualified")
    import sqlite3
    import json
    from agents.gateway_identity import get_user_record, get_user_organization_context

    path = ctx.hermes_home / "state.db"
    from storage import hosted_postgres as hosted
    if hosted.enabled():
        from agents.internal_continuation import ContinuationAdmissionStore
        store=ContinuationAdmissionStore(path)
        with store._connect() as conn:
            rows=conn.execute(
                "SELECT continuation_id,payload_json,state FROM semantier_internal_continuations WHERE session_key=%s",
                (session_id,),
            ).fetchall()
    else:
        if not path.is_file():
            return []
        with sqlite3.connect(path) as conn:
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name='semantier_internal_continuations'"
            ).fetchone():
                return []
            rows = conn.execute(
                "SELECT continuation_id,payload_json,state FROM semantier_internal_continuations WHERE session_key=?",
                (session_id,),
            ).fetchall()
    api_rows = [r for r in rows if "api_actor_origin_hash" in json.loads(r[1])]
    if not api_rows:
        return []
    user = get_user_record(ctx.user_id)
    org = get_user_organization_context(ctx.user_id) or {}
    if (
        not ctx.authenticated
        or not user
        or user.get("workspace_id") != ctx.workspace_id
        or org.get("organization_id") != ctx.organization_id
    ):
        raise PermissionError("API_CONTINUATION_CURRENT_AUTHORITY_REQUIRED")
    if not any(r[2] == "PENDING" for r in api_rows):
        return []
    service = get_embedded_hermes_api_service()
    await service.ensure_started()
    return await service.recover_meeting_continuations(path, session_key=session_id)

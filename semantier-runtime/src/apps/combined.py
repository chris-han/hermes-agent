"""Canonical HTTP composition, selected explicitly by deployment configuration."""
import os

from agents.session_mode import SessionMode, workspace_session_mode

_credential_fd = os.environ.pop("SEMANTIER_SESSIONDB_DEV_CREDENTIAL_FD", None)
_credential_socket = os.environ.pop("SEMANTIER_SESSIONDB_DEV_CREDENTIAL_SOCKET", None)
if _credential_fd is not None or _credential_socket is not None:
    from agents.task_process_boundary import load_scoped_runtime_credentials, scoped_runtime_credentials_loaded

    from storage.hosted_postgres import enabled as hosted_postgres_enabled

    if (os.environ.get("SEMANTIER_ENVIRONMENT") != "development"
            or workspace_session_mode() is SessionMode.LOCAL or not hosted_postgres_enabled()):
        raise RuntimeError("scoped Runtime credential descriptor requires DEVELOPMENT PostgreSQL")
    if "HERMES_DATABASE_URL" in os.environ:
        raise RuntimeError("scoped Runtime credential descriptor forbids a shared Hermes database login")
    if _credential_socket is not None:
        if _credential_socket != "1" or _credential_fd is not None:
            raise RuntimeError("invalid scoped Runtime credential transport selection")
        if not scoped_runtime_credentials_loaded():
            from agents.sessiondb_dev_handoff import receive_local_credentials

            receive_local_credentials()
    else:
        load_scoped_runtime_credentials(_credential_fd)
    from agents.auth_db_postgres import connection as identity_connection, ensure_auth_db
    from agents.sessiondb_dev_selector import _require_identity_login_without_session_access
    from eos.db import get_conn as eos_connection
    from eos.postgres import require_ready as require_eos_ready

    with identity_connection() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        _require_identity_login_without_session_access(conn)
    ensure_auth_db()
    with eos_connection() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        require_eos_ready(conn)
elif (os.environ.get("SEMANTIER_ENVIRONMENT") == "development"
      and "SEMANTIER_SESSIONDB_DEV_CREDENTIAL_MAP" in os.environ):
    if workspace_session_mode() is not SessionMode.LOCAL:
        from agents.task_process_boundary import protect_runtime_process

        protect_runtime_process()

from agents.cloud_mode import require_managed_runtime

require_managed_runtime()

if os.environ.get("SEMANTIER_RUNTIME_MODE") == "tasks":
    from agents.task_api import create_app
    app = create_app()
else:
    # ---------------------------------------------------------------------------
    # apps/combined.py — canonical combined Semantier HTTP application
    #
    # Owns the FastAPI app instance and exposes execute() for programmatic use.
    # Composes the existing Cloud, runtime and EOS HTTP routers and lifecycles.
    # CLI and Hermes gateway startup are exposed from agents.launcher.
    # ---------------------------------------------------------------------------

    import logging
    import asyncio
    import os
    from contextlib import asynccontextmanager

    from eos.runtime_entry import execute_with_governance

    try:
        from fastapi import FastAPI
        from fastapi.middleware.cors import CORSMiddleware
        from eos.api import router as eos_router
        from agents.semantic_completion_api import router as semantic_completion_router
        from agents.webapi_gateway import router as webapi_gateway_router

        PUBLIC_INGRESS_ROUTERS = (
            eos_router,
            semantic_completion_router,
            webapi_gateway_router,
        )

        def _embedded_gateway_enabled() -> bool:
            value = os.environ.get("SEMANTIER_RUNTIME_EMBED_GATEWAY", "").strip().lower()
            return value in {"1", "true", "yes", "on"}

        @asynccontextmanager
        async def lifespan(_app: FastAPI):
            from agents.hermes_embedded_api import get_embedded_hermes_api_service

            api_service = get_embedded_hermes_api_service()
            gateway_service = None
            native_meeting_task = None
            persistent_work_task = None
            china_law_task = None
            platform_public_data_task = None
            managed_model_listener = None
            weixin_meeting_task = None
            if _embedded_gateway_enabled():
                from agents.hermes_embedded_gateway import (
                    get_embedded_hermes_gateway_service,
                )

                from agents.sessiondb_dev_selector import development_postgres_sessiondb

                if development_postgres_sessiondb():
                    logging.getLogger(__name__).warning(
                        "Embedded gateway and native meeting polling unavailable: cloud_sessiondb_isolation_unqualified"
                    )
                else:
                    gateway_service = get_embedded_hermes_gateway_service()
                    await gateway_service.ensure_started()
            from agents.model_gateway.runtime import start_gateway, stop_gateway
            from services.filex_service import start_filex, stop_filex

            try:
                await start_filex(_app)
                private_weixin = os.environ.get("SEMANTIER_MANAGED_PRIVATE_MODEL") == "1"
                if private_weixin or os.environ.get("SEMANTIER_HOSTED_CORE_EXECUTION") == "1":
                    from agents.managed_model_grant import configured_managed_model_owner, listen_managed_model_grants

                    managed_model_listener = await listen_managed_model_grants(core_chat_only=not private_weixin)
                if private_weixin:
                    from services.weixin_meeting_admission import start_hosted_agreement_recovery

                    weixin_meeting_task = start_hosted_agreement_recovery(configured_managed_model_owner())
                await start_gateway(_app)
                if getattr(_app.state,'independent_tasks',None) is not None:
                    from agents.hermes_upstream import UpstreamInstallation
                    UpstreamInstallation.from_environment().verify()
                    from agents.task_service import evidence_owner
                    store,_=evidence_owner();store.close()
                from agents.client_operations.runtime import start as start_client_operations
                await start_client_operations(_app)
                api_service.start_development_meeting_dispatch()
                from agents.persistent_work_readback import start_protected_scheduler
                persistent_work_task = start_protected_scheduler(_app)
                china_law_schedule = getattr(_app.state, "china_law_schedule", None)
                if china_law_schedule is not None:
                    from services.core_one_shot_timer_service import bounded_poll

                    china_law_task = asyncio.create_task(
                        bounded_poll(china_law_schedule.tick, interval=1),
                        name="china-law-scheduled-work",
                    )
                platform_public_data = getattr(_app.state, "platform_public_data", None)
                if platform_public_data is not None:
                    from services.core_one_shot_timer_service import bounded_poll
                    platform_public_data_task = asyncio.create_task(
                        bounded_poll(platform_public_data.tick, interval=1), name="platform-public-data-worker",
                    )
                if gateway_service is not None and os.environ.get('SEMANTIER_STORAGE_BACKEND') == 'postgresql':
                    from services.native_meeting_continuation_service import NativeMeetingLifecycle
                    from services.core_one_shot_timer_service import bounded_poll
                    native_meetings = NativeMeetingLifecycle()
                    native_meeting_task = asyncio.create_task(bounded_poll(native_meetings.tick),
                                                              name='native-meeting-continuations')
                yield
            finally:
                if platform_public_data_task is not None:
                    platform_public_data_task.cancel()
                    await asyncio.gather(platform_public_data_task, return_exceptions=True)
                    await asyncio.to_thread(platform_public_data.executor.shutdown)
                if china_law_task is not None:
                    china_law_task.cancel()
                    await asyncio.gather(china_law_task, return_exceptions=True)
                    await asyncio.to_thread(china_law_schedule.executor.shutdown)
                if persistent_work_task is not None:
                    persistent_work_task.cancel()
                    await asyncio.gather(persistent_work_task, return_exceptions=True)
                await api_service.stop_development_meeting_dispatch()
                if native_meeting_task is not None:
                    native_meeting_task.cancel()
                    await asyncio.gather(native_meeting_task, return_exceptions=True)
                from agents.client_operations.runtime import stop as stop_client_operations
                await stop_client_operations(_app)
                if weixin_meeting_task is not None:
                    weixin_meeting_task.cancel()
                    await asyncio.gather(weixin_meeting_task, return_exceptions=True)
                if managed_model_listener is not None:
                    managed_model_listener.close()
                    await managed_model_listener.wait_closed()
                await stop_filex(_app)
                await stop_gateway(_app)
                if getattr(_app.state,'independent_tasks',None) is not None:
                    await asyncio.to_thread(_app.state.independent_tasks.shutdown)
                if gateway_service is not None:
                    try:
                        await gateway_service.shutdown()
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "embedded gateway shutdown failed"
                        )
                await api_service.shutdown()
                core_work_execution = getattr(_app.state, "core_work_execution", None)
                if core_work_execution is not None:
                    await asyncio.to_thread(core_work_execution.shutdown)
                from agents.auth_db_postgres import close_pool
                close_pool()

        _DEFAULT_CORS_ALLOWED_ORIGINS = (
            "http://localhost:3300",
            "http://127.0.0.1:3300",
            "http://localhost:3301",
            "http://127.0.0.1:3301",
            "http://localhost:4300",
            "http://127.0.0.1:4300",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        )

        def _cors_allowed_origins() -> tuple[str, ...]:
            override = os.environ.get("SEMANTIER_CORS_ALLOWED_ORIGINS", "").strip()
            if not override:
                return _DEFAULT_CORS_ALLOWED_ORIGINS
            return tuple(origin.strip() for origin in override.split(",") if origin.strip())

        def create_app() -> FastAPI:
            runtime_app = FastAPI(title="Semantier Runtime", lifespan=lifespan)
            runtime_app.state.separate_workspace_filesystem = (
                os.environ.get("SEMANTIER_IDENTITY_SEPARATE_WORKSPACE_FILESYSTEM") == "1"
            )
            from fastapi.responses import JSONResponse
            from storage.hosted_postgres import HostedStorageUnavailable

            @runtime_app.exception_handler(HostedStorageUnavailable)
            async def core_authority_unavailable(_request, _error):
                return JSONResponse(status_code=503, content={"detail": {
                    "code": "core_work_authority_unavailable",
                    "message": "Core Work authority is not ready.",
                }})

            if os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") == "1":
                from agents.model_gateway.runtime import validate_split_application
                validate_split_application(os.environ)
                runtime_app.state.model_gateway_native_only = True
            if os.environ.get("SEMANTIER_STORAGE_BACKEND") == "postgresql":
                from psycopg import OperationalError
                from fastapi.responses import JSONResponse

                @runtime_app.exception_handler(OperationalError)
                async def authoritative_storage_unavailable(_request, error):
                    state = error.sqlstate
                    if state is not None and not (state.startswith("08") or state in {"57P01", "57P02", "57P03"}):
                        raise error
                    return JSONResponse(status_code=503, content={"detail": {
                        "code": "authoritative_storage_unavailable",
                        "message": "Authoritative storage is temporarily unavailable.",
                    }})
            dashboard_dir = os.environ.get("SEMANTIER_MODEL_GATEWAY_DASHBOARD_DIR")
            if dashboard_dir and os.environ.get("SEMANTIER_MODEL_GATEWAY_ENABLED", "").lower() in {"1", "true", "yes", "on"}:
                from fastapi.staticfiles import StaticFiles

                runtime_app.mount("/ui", StaticFiles(directory=dashboard_dir, html=True), name="model-gateway-dashboard")
                runtime_app.mount("/litellm-asset-prefix", StaticFiles(directory=dashboard_dir), name="model-gateway-assets")
            # Browser-driven workflows (dev tooling, e2e gates, embedded
            # workspaces) hit the gateway from a different origin than the
            # Vite/dev server they boot from. Without this middleware, the
            # browser blocks credentialed cross-origin POSTs at the CORS
            # preflight stage, which silently breaks auth-gated flows
            # (`/auth/password/login`, `/auth/context`, ...). The default
            # allowlist is dev-safe (localhost/127.0.0.1 on common dev ports);
            # prod operators must set `SEMANTIER_CORS_ALLOWED_ORIGINS` to the
            # exact workspace origins they intend to serve.
            runtime_app.add_middleware(
                CORSMiddleware,
                allow_origins=list(_cors_allowed_origins()),
                allow_credentials=True,
                allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                allow_headers=[
                    "accept",
                    "authorization",
                    "content-type",
                    "cookie",
                    "x-requested-with",
                ],
                max_age=600,
            )
            if os.environ.get('SEMANTIER_HERMES_UPSTREAM_ROOT'):
                from agents.task_service import TaskService
                from agents.task_api import register_task_routes,hosted_task_context
                runtime_app.state.independent_tasks=TaskService()
                register_task_routes(runtime_app,runtime_app.state.independent_tasks,hosted_task_context)
            from agents.task_api import register_core_work_routes, hosted_task_context
            from agents.hosted_core_execution import HostedCoreExecution
            from services.core_scheduled_work_service import CoreScheduledWorkService

            china_law_binding = os.environ.get("SEMANTIER_CHINA_LAW_SCHEDULE")
            protected_scheduler_enabled = os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") == "1"
            # Resolve this factory only inside the signed Workspace scheduler
            # scope. The combined app's identity login cannot read that store.
            scheduled_work = (
                (lambda: CoreScheduledWorkService(None))
                if protected_scheduler_enabled and not china_law_binding
                else None
            )
            register_core_work_routes(
                runtime_app,
                context_owner=hosted_task_context,
                managed_execution=None,
                scheduled_work=scheduled_work,
                execution_for_request=HostedCoreExecution,
                include_meeting_work=False,
                include_scheduled_work=scheduled_work is not None,
                scheduled_work_read_only=True,
                include_dev_operations_attach=(
                    scheduled_work is not None
                    and os.environ.get("SEMANTIER_ENVIRONMENT") == "development"
                    and bool(os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK_WORKSPACE"))
                ),
            )
            hosted_core_execution = os.environ.get("SEMANTIER_HOSTED_CORE_EXECUTION") == "1"
            hosted_core_history = os.environ.get("SEMANTIER_HOSTED_CORE_HISTORY") == "1"
            if hosted_core_execution or hosted_core_history:
                from agents.task_api import hosted_task_context
                from agents.webapi.core_conversation_history_routes import router as core_history_router

                if hosted_core_execution:
                    from agents.hosted_core_execution import HostedCoreExecution
                    from agents.webapi.core_conversation_routes import router as core_chat_router

                    runtime_app.include_router(core_chat_router(
                        context=hosted_task_context, execution_for_request=HostedCoreExecution,
                    ))
                runtime_app.include_router(core_history_router(context=hosted_task_context))
            if china_law_binding:
                import json
                from agents.webapi.china_law_schedule_routes import router as china_law_router
                from services.china_law_scheduled_work import CloudChinaLawSchedule

                schedule = CloudChinaLawSchedule(json.loads(china_law_binding))
                runtime_app.state.china_law_schedule = schedule
                runtime_app.include_router(china_law_router(schedule))
            if os.environ.get("SEMANTIER_PLATFORM_PUBLIC_DATA_PIPELINES") == "1":
                from agents.webapi.platform_public_data_routes import (
                    router as platform_public_data_router, consumer_router,
                )
                from services.platform_data_scheduler import PlatformDataScheduler
                runtime_app.state.platform_public_data = PlatformDataScheduler()
                runtime_app.include_router(platform_public_data_router(runtime_app.state.platform_public_data))
                runtime_app.include_router(consumer_router(runtime_app.state.platform_public_data.pipelines))
            for router in PUBLIC_INGRESS_ROUTERS:
                runtime_app.include_router(router)
            return runtime_app

        app = create_app()

        @app.post("/execute")
        def execute_endpoint(req: dict):
            return execute(req)

    except ImportError as exc:
        raise RuntimeError("Semantier API application initialization failed") from exc


    def execute(req: dict) -> dict:
        """Programmatic governed execution entrypoint for Semantier adapters."""
        return execute_with_governance(
            org_id=req["org_id"],
            J_t=req["justification"],
            pi_t=req["program"],
            semantic_projection_input=req["semantic_projection_input"],
            ontology=req["ontology"],
            sandbox=req.get("sandbox"),
            idem_store=None,
            post_validator=lambda *args: {"status": "ok"},
        )

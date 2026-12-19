from __future__ import annotations

import asyncio
import os

from fastapi import APIRouter

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response

from agents.route_policy import forwarded_upstream_allowed
from agents.webapi.deps import require_authenticated_context as _require_authenticated_context
from agents.webapi.embedded_proxy_service import _forward_embedded_request

router = APIRouter(tags=["webapi-gateway"])


def _split_application_ready() -> bool:
    from psycopg import Error
    from agents.auth_db_postgres import connection
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured
    from agents.task_process_boundary import scoped_runtime_credentials_protected

    if not scoped_development_sessiondb_configured() or not scoped_runtime_credentials_protected():
        return False
    try:
        with connection() as conn:
            conn.execute("SELECT 1")
    except (Error, RuntimeError):
        return False
    return True


async def _application_health(request: Request, path: str) -> Response:
    model_gateway = getattr(request.app.state, "model_gateway", None)
    if getattr(model_gateway, "enabled", False):
        if request.method == "HEAD":
            return Response(status_code=200)
        return JSONResponse({"status": "ok", "model_gateway": "managed"})

    if os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") != "1":
        return await _forward_embedded_request(request, path)

    ready = await asyncio.to_thread(_split_application_ready)
    status = 200 if ready else 503
    if request.method == "HEAD":
        return Response(status_code=status)
    return JSONResponse({"status": "ok" if ready else "unavailable"}, status_code=status)


@router.api_route(
    "/health",
    methods=["GET", "HEAD"],
)
async def health(request: Request) -> Response:
    return await _application_health(request, "/health")


@router.api_route(
    "/health/detailed",
    methods=["GET", "HEAD"],
)
async def health_detailed(request: Request) -> Response:
    return await _application_health(request, "/health/detailed")


@router.api_route(
    "/v1/{upstream_path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
)
async def proxy_v1(request: Request, upstream_path: str) -> Response:
    target = f"/v1/{upstream_path}"
    if not forwarded_upstream_allowed(target):
        raise HTTPException(status_code=404, detail="Not found")
    if getattr(request.app.state, "model_gateway_native_only", False):
        raise HTTPException(status_code=503, detail="model gateway disabled")
    _require_authenticated_context(request)
    if target.startswith("/api/config") and request.method not in {"GET", "HEAD"}:
        raise HTTPException(status_code=405, detail="Configuration introspection is read-only; use the validated model assignment owner.")
    return await _forward_embedded_request(request, target)


@router.api_route(
    "/api/{upstream_path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
)
async def proxy_api(request: Request, upstream_path: str) -> Response:
    target = f"/api/{upstream_path}"
    if not forwarded_upstream_allowed(target):
        raise HTTPException(status_code=404, detail="Not found")
    _require_authenticated_context(request)
    if target.startswith("/api/config") and request.method not in {"GET", "HEAD"}:
        raise HTTPException(status_code=405, detail="Configuration introspection is read-only; use the validated model assignment owner.")
    return await _forward_embedded_request(request, target)

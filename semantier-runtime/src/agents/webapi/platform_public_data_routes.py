"""Admin Operations entry points for the optional protected platform pipeline owner."""
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from agents.webapi.deps import require_authenticated_context, require_hosted_csrf
from agents.durable_responsibility import DurableResponsibilityError


def router(schedule):
    r = APIRouter(tags=["platform-public-data"])
    async def call(request, fn, *args, **kwargs):
        try:
            context = await run_in_threadpool(require_authenticated_context, request)
            if request.method != "GET":
                require_hosted_csrf(request)
            result = await run_in_threadpool(fn, context, *args, **kwargs)
        except PermissionError:
            raise HTTPException(403, "Current platform pipeline authority required") from None
        except KeyError:
            raise HTTPException(404, "Platform pipeline or adapter not found") from None
        except (ValueError, TypeError, DurableResponsibilityError):
            raise HTTPException(409, "Platform pipeline request or version conflicts") from None
        return JSONResponse(result, headers={"Cache-Control": "no-store", "Vary": "Cookie"})

    @r.get("/api/admin/operations/public-data-pipelines")
    async def list_pipelines(request: Request, after: str = "", limit: int = 50):
        return await call(request, schedule.list, after=after, limit=limit)

    @r.post("/api/admin/operations/public-data-pipelines")
    async def create(request: Request, body: dict):
        fields = {"title", "scheduled_at", "adapter_id", "source", "rights_basis",
                  "redistribution", "consumers"}
        if set(body) - {"transform"} != fields:
            raise HTTPException(422, "Exact platform source, schedule and publication rights required")
        return await call(request, schedule.create, **body)

    @r.get("/api/admin/operations/public-data-pipelines/{pipeline_id}")
    async def read(request: Request, pipeline_id: str, after_ordinal: int = 0, limit: int = 50):
        return await call(request, schedule.read, pipeline_id, after_ordinal=after_ordinal, limit=limit)

    @r.post("/api/admin/operations/public-data-pipelines/{pipeline_id}/action")
    async def action(request: Request, pipeline_id: str, body: dict):
        return await call(request, schedule.action, pipeline_id, body)

    @r.post("/api/admin/operations/public-data-pipelines/{pipeline_id}/consumers")
    async def consumers(request: Request, pipeline_id: str, body: dict):
        return await call(request, schedule.consumers, pipeline_id, body)

    @r.post("/api/admin/operations/public-data-pipelines/{pipeline_id}/revoke")
    async def revoke(request: Request, pipeline_id: str, body: dict):
        if set(body) != {"generation"} or type(body["generation"]) is not int:
            raise HTTPException(422, "Exact current generation required")
        return await call(request, schedule.revoke, pipeline_id, generation=body["generation"])

    return r


def _application_public_read(request, ctx, product_id):
    from contracts.platform_data_pipeline import _id

    keys = [key for key, _ in request.query_params.multi_items()]
    if len(keys) != len(set(keys)) or set(keys) - {"release_id", "occurrence_id"}:
        raise ValueError("Exact public-data pin query required")
    for value in request.query_params.values():
        _id(value)
    headers = request.headers
    if "x-semantier-application" not in headers and "x-semantier-installation" not in headers:
        return None
    if headers.getlist("x-semantier-application") != [product_id]:
        raise PermissionError("Application product unavailable")
    from agents.webapi import system_skill_service

    # During a staggered host upgrade an application cannot inherit the
    # ordinary signed consumer path when installation authority is absent.
    require = getattr(system_skill_service, "require_application_operation", None)
    if require is None:
        raise PermissionError("Application authority unavailable")
    selection = require(request, ctx, "public-data.read")
    if selection is None:
        raise PermissionError("Application selection unavailable")
    return selection


def consumer_router(pipelines):
    """A read-only public-source projection, not an application entitlement grant."""
    r = APIRouter(tags=["platform-public-data"])

    @r.get("/api/public-data-pipelines/{pipeline_id}/products/{product_id}")
    async def get_public_data(request: Request, pipeline_id: str, product_id: str,
                              release_id: str | None = None, occurrence_id: str | None = None):
        try:
            ctx = await run_in_threadpool(require_authenticated_context, request)
            selected = await run_in_threadpool(_application_public_read, request, ctx, product_id)
            result = await run_in_threadpool(pipelines.read_for_product, ctx,
                product_id=product_id, pipeline_id=pipeline_id, release_id=release_id,
                occurrence_id=occurrence_id)
            if selected is not None:
                fresh = await run_in_threadpool(require_authenticated_context, request)
                current = await run_in_threadpool(_application_public_read, request, fresh, product_id)
                if current != selected:
                    raise PermissionError("Application selection retired")
        except PermissionError:
            raise HTTPException(403, "Current product public-source grant required") from None
        except (KeyError, ValueError):
            raise HTTPException(404, "Public-source release not available") from None
        return JSONResponse(result, headers={"Cache-Control": "no-store", "Vary": "Cookie"})

    return r

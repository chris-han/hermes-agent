"""Signed admission and readback for the configured Cloud China-law series."""

import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from agents.auth_session import request_context_from_request
from agents.durable_responsibility import DurableResponsibilityError


def router(schedule):
    routes = APIRouter(prefix="/api/scheduled-work")

    async def call(request, work_id, method, payload=None):
        ctx = await asyncio.to_thread(request_context_from_request, request)
        if not ctx.authenticated:
            raise HTTPException(401, "Authentication required")
        try:
            return await asyncio.to_thread(schedule.request, ctx, work_id, method, payload)
        except PermissionError as exc:
            raise HTTPException(403, "Current scheduled-work authority required") from exc
        except KeyError as exc:
            raise HTTPException(404, "Scheduled work not found") from exc
        except DurableResponsibilityError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @routes.post("")
    async def create(request: Request):
        row, created = await call(request, schedule.work_id, "create", await request.json())
        return JSONResponse(content=row, status_code=201 if created else 200)

    @routes.get("")
    async def list_configured(request: Request):
        try:
            result = await call(request, schedule.work_id, "read")
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            return {"items": []}
        return {"items": [result]}

    @routes.get("/{work_id}")
    async def read(work_id: str, request: Request):
        return await call(request, work_id, "read")

    @routes.post("/{work_id}/actions")
    async def action(work_id: str, request: Request):
        return await call(request, work_id, "action", await request.json())

    return routes

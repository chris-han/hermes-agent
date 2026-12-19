"""Authenticated facade and restricted CLI transport for personal mutable files."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from urllib.parse import quote
import re

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from agents.model_gateway.auth import csrf
from agents.webapi.deps import require_authenticated_context
from services.filex_service import configured_service

router = APIRouter(tags=["file-sync"])
MAX_BODY = 32 * 1024 * 1024


async def bounded_body(request, limit=MAX_BODY):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, "File sync request too large")
        body.extend(chunk)
    return bytes(body)


def private(response):
    response.headers["Cache-Control"] = "private, no-store"
    return response


@router.post("/api/file-sync/binding")
async def enable(request: Request):
    ctx = require_authenticated_context(request)
    csrf(request)
    row = await asyncio.to_thread(configured_service(request).provision, ctx)
    # Only Electron main consumes the native credential. Web uses the facade.
    return private(
        Response(
            json.dumps(
                {
                    "userId": row["user_id"],
                    "workspaceId": row["workspace_id"],
                    "remoteRoot": row["remote_root"],
                    "token": row["token"],
                    "enginePath": "/api/file-sync/engine",
                    "version": "0.61.1",
                }
            ),
            media_type="application/json",
        )
    )


@router.delete("/api/file-sync/binding")
async def disable(request: Request):
    ctx = require_authenticated_context(request)
    csrf(request)
    await asyncio.to_thread(configured_service(request).revoke, ctx)
    return private(Response(status_code=204))


def captured_file_owner(request, ctx):
    # Consistency assertions fence stale tabs; RequestContext still owns access.
    uid = request.headers.get("x-semantier-user-id") or request.query_params.get(
        "expectedUserId"
    )
    wid = request.headers.get("x-semantier-workspace-id") or request.query_params.get(
        "expectedWorkspaceId"
    )
    if uid != ctx.user_id or wid != ctx.workspace_id:
        raise HTTPException(
            409,
            "Workspace identity changed. Refresh before reading or saving synced files.",
        )


@router.get("/api/file-sync/files")
async def files(request: Request, path: str = "", download: bool = False):
    ctx = require_authenticated_context(request)
    captured_file_owner(request, ctx)
    service = configured_service(request)
    row = await asyncio.to_thread(service.binding, ctx)
    remote = service.remote_path(row, path)
    if download:
        return await download_response(
            service,
            row["token"],
            {"path": remote, "action": "download"},
            {"Range": request.headers.get("range", "bytes=0-")},
            filename=path.rsplit("/", 1)[-1],
        )
    data = await asyncio.to_thread(service.client.index, row['token'], remote)
    if any(not entry.path.startswith(row['remote_root']) for entry in data.files):
        raise HTTPException(503, 'File sync listing escaped its personal root')
    return private(
        Response(
            json.dumps(
                {
                    "files": [
                        {
                            "name": f.basename,
                            "path": f.path[len(row["remote_root"]) :],
                            "type": "folder" if f.type == "dir" else "file",
                            "size": f.size,
                            "modifiedAt": datetime.fromtimestamp(
                                f.last_modified / 1000, timezone.utc
                            ).isoformat(),
                        }
                        for f in data.files
                    ]
                }
            ),
            media_type="application/json",
        )
    )


@router.post("/api/file-sync/files")
async def save(request: Request):
    ctx = require_authenticated_context(request)
    captured_file_owner(request, ctx)
    csrf(request)
    try:
        body = json.loads(await bounded_body(request, 1024 * 1024))
    except (ValueError, UnicodeError):
        raise HTTPException(422, "Invalid text edit") from None
    if (
        not isinstance(body, dict)
        or set(body) != {"path", "content"}
        or not isinstance(body["content"], str)
    ):
        raise HTTPException(422, "Expected path and text content")
    service = configured_service(request)
    row = await asyncio.to_thread(service.binding, ctx)
    remote = service.remote_path(row, body["path"])
    if (
        not body["path"]
        .lower()
        .endswith((".md", ".txt", ".json", ".yaml", ".yml", ".csv"))
    ):
        raise HTTPException(415, "This file is download-only")
    result = await asyncio.to_thread(
        service.call,
        "POST",
        "/api/files/save-text",
        token=row["token"],
        json={"path": remote, "content": body["content"]},
    )
    return private(Response(result.content, media_type="application/json"))


def permitted_engine_path(method, path, action):
    if path == "api/files/manager":
        return action in (
            {"index", "download", "changes", "space"}
            if method == "GET"
            else {"upload", "newfolder", "rename", "delete"}
            if method == "POST"
            else set()
        )
    if method == "POST" and path in {
        "api/files/move",
        "api/files/copy",
        "api/files/delete",
        "api/files/upload/begin",
    }:
        return True
    return bool(
        re.fullmatch(
            r"api/files/(?:ops/[0-9]+|upload/[A-Za-z0-9_-]+(?:/commit)?)", path
        )
    ) and method in {"GET", "POST", "PUT", "DELETE"}


async def engine_owner(service, token):
    row = await asyncio.to_thread(service.token_owner, token)
    if not row:
        raise HTTPException(401, "File sync credential revoked")
    from agents.gateway_identity import get_user_record

    user = await asyncio.to_thread(get_user_record, row['user_id'])
    if (not user or user.get("workspace_id") != row['workspace_id']
            or user.get('disabled') or user.get('status', 'active') != 'active'):
        raise HTTPException(403, "Personal Workspace ownership changed")
    return row


class FilexStreamingResponse(StreamingResponse):
    """Close the upstream even if disconnect precedes the first body iteration."""
    def __init__(self, *args, filex_client, download, **kwargs):
        super().__init__(*args, **kwargs)
        self._filex_client, self._download = filex_client, download

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._filex_client.close_download(self._download)


async def download_response(service, token, params, headers, filename=None):
    await engine_owner(service, token)
    handle = await service.client.open_download(token, params, headers)
    upstream = handle.response

    async def chunks():
        transferred = 0
        try:
            async for chunk in upstream.aiter_raw(64 * 1024):
                # Stop rather than deliver buffered bytes after revocation or a
                # governed identity change. Filex owns the transfer/baseline.
                await engine_owner(service, token)
                transferred += len(chunk)
                if handle.length is not None and transferred > handle.length:
                    raise HTTPException(503, 'File sync download exceeded its bounds')
                yield chunk
            if handle.length is not None and transferred != handle.length:
                raise HTTPException(503, 'File sync download ended before its bounds')
        except httpx.HTTPError:
            raise HTTPException(503, 'File sync download interrupted') from None
        finally:
            await service.client.close_download(handle)

    safe = {
        k: v
        for k, v in upstream.headers.items()
        if k.lower()
        in {"content-type", "content-range", "accept-ranges", "content-disposition"}
    }
    if handle.length is not None:
        safe["content-length"] = str(handle.length)
    if filename is not None:
        safe.update(
            {
                "content-disposition": "attachment; filename*=UTF-8''"
                + quote(filename, safe=""),
                "content-type": "application/octet-stream",
                "x-content-type-options": "nosniff",
            }
        )
    return private(
        FilexStreamingResponse(chunks(), status_code=upstream.status_code, headers=safe,
                               filex_client=service.client, download=handle)
    )


@router.api_route(
    "/api/file-sync/engine/{path:path}", methods=["GET", "POST", "PUT", "DELETE"]
)
async def engine(request: Request, path: str):
    # This public transport has mandatory per-user possession authentication.
    # No WebSocket/protocol/admin/share/search/configuration door is exposed.
    query_keys = [key for key, _ in request.query_params.multi_items()]
    if len(query_keys) != len(set(query_keys)):
        raise HTTPException(422, "Ambiguous engine query")
    deliveries = request.method == "GET" and path == "semantier/filehelper-deliveries"
    if not deliveries and not permitted_engine_path(
        request.method, path, request.query_params.get("action", "index")
    ):
        raise HTTPException(404, "Not found")
    service = configured_service(request)
    token = request.headers.get("authorization", "").removeprefix("Bearer ")
    if not token or request.headers.get("authorization") != "Bearer " + token:
        raise HTTPException(401, "File sync credential required")
    owner = await engine_owner(service, token)
    if deliveries:
        from uuid import NAMESPACE_URL, uuid5

        from agents.weixin_filehelper_hosted import pending_deliveries

        if set(query_keys) - {"after"}:
            raise HTTPException(422, "Invalid File Transfer page query")
        root = "ws-" + uuid5(NAMESPACE_URL, "semantier-filex:" + owner["user_id"]).hex + "://"
        await asyncio.to_thread(
            service.call, "GET", "/api/files/manager", token=token,
            params={"action": "space", "path": root},
        )
        try:
            rows = await asyncio.to_thread(pending_deliveries, owner, request.query_params.get("after", ""))
        except PermissionError:
            raise HTTPException(403, "Scoped File Transfer access is unavailable") from None
        await engine_owner(service, token)
        return private(JSONResponse(rows))
    if (
        request.method == "GET"
        and path == "api/files/manager"
        and request.query_params.get("action") == "download"
    ):
        return await download_response(
            service,
            token,
            list(request.query_params.multi_items()),
            {"Range": request.headers.get("range", "bytes=0-")},
        )
    body = await bounded_body(request)
    # Copy only transport headers, never incoming cookies/admin credentials/host.
    headers = {
        key: request.headers[key]
        for key in ("content-type", "range", "content-range", "x-filex-upload-offset")
        if key in request.headers
    }
    result = await asyncio.to_thread(
        service.call,
        request.method,
        "/" + path,
        token=token,
        params=list(request.query_params.multi_items()),
        content=body,
        transport_headers=headers,
    )
    await engine_owner(service, token)
    return private(
        Response(
            result.content,
            status_code=result.status_code,
            headers={
                k: v
                for k, v in result.headers.items()
                if k.lower()
                in {
                    "content-type",
                    "content-range",
                    "accept-ranges",
                    "content-disposition",
                }
            },
        )
    )

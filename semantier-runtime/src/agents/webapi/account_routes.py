"""Self-service settings and session revocation shared by the two HTTP apps."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from agents.auth_db import get_user_settings_for_user, upsert_user_settings_for_user
from agents.auth_session import (
    VT_BROWSER_SESSION_COOKIE,
    VT_SESSION_COOKIE,
    revoke_vt_session_token,
)
from agents.route_policy import classify_authorization_class
from agents.webapi.deps import require_route_authorization

router = APIRouter(tags=["authentication"])


@router.get("/auth/settings")
async def auth_settings_get(request: Request):
    ctx = require_route_authorization(
        request,
        authorization_class=classify_authorization_class("GET", "/auth/settings"),
        route_hint="GET /auth/settings",
    )
    return {"ok": True, "payload": {"settings": get_user_settings_for_user(ctx.user_id)}}


@router.patch("/auth/settings")
async def auth_settings_patch(request: Request):
    authz_class = classify_authorization_class("PATCH", "/auth/settings")
    ctx = require_route_authorization(
        request,
        authorization_class=authz_class,
        route_hint="PATCH /auth/settings",
    )
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    incoming_settings = body.get("settings")
    if not isinstance(incoming_settings, dict):
        incoming_settings = {}
    persisted = upsert_user_settings_for_user(ctx.user_id, incoming_settings)
    return {
        "ok": True,
        "payload": {
            "settings": persisted,
        },
    }


@router.post("/auth/logout")
async def auth_logout(request: Request):
    revoke_vt_session_token(request.cookies.get(VT_SESSION_COOKIE))
    response = JSONResponse({"ok": True})
    response.delete_cookie(VT_SESSION_COOKIE, path="/")
    response.delete_cookie(VT_BROWSER_SESSION_COOKIE, path="/")
    response.delete_cookie("semantier_journey", path="/")
    return response

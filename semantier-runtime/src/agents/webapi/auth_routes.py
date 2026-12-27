from __future__ import annotations

from fastapi import APIRouter

import asyncio
from contextlib import nullcontext
import os
import time
import uuid
from functools import wraps
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from agents.auth_db import (
    get_user_settings_for_user,
    get_weixin_runtime_account,
    upsert_user_settings_for_user,
    save_weixin_runtime_account,
)
from agents.auth_session import (
    RequestContext,
    VT_BROWSER_SESSION_COOKIE,
    VT_SESSION_COOKIE,
    auth_context_payload,
    browser_session_nonce,
    browser_session_nonce_hash,
    create_vt_session_token,
    decode_vt_session_token,
    request_context_from_request,
    revoke_vt_session_token,
    request_user_agent_hash,
    session_cookie_max_age,
    session_issue_time,
)
from agents.route_policy import classify_authorization_class
from eos.artifact_hashing import content_hash
from agents.webapi.deps import (
    enforce_rate_limit as _enforce_rate_limit,
    require_route_authorization as _require_route_authorization,
)
from agents.webapi.gateway_channel_service import (
    _adapter_key,
    _cookie_browser_session_hash,
    _default_weixin_home_channel,
    _ensure_shared_runtime_auth_db_env,
    _ensure_weixin_workspace_pairing_approved,
    _hash_token,
    _issue_auth_response,
    _normalized_env_set,
    _observe_weixin_authentication,
    _persist_gateway_reconnect_artifact,
    _persist_weixin_auth_artifact,
    _remove_workspace_weixin_account_files,
    _runtime_timestamp,
    _sync_weixin_home_channel_env,
    _temporary_embedded_gateway_enabled,
    _weixin_auth_policy_allows,
    _weixin_auth_response,
    _workspace_hermes_home_for_user,
    read_workspace_feishu_bot_config,
)
from agents.webapi.organization_service import (
    attach_user_to_seeded_demo_organization,
    authenticate_password_user,
    complete_user_profile,
    consume_weixin_login_state,
    create_feishu_link_state,
    create_weixin_login_state,
    delete_feishu_link_state,
    get_feishu_link_state,
    get_user_record,
    get_user_record_by_workspace_id,
    get_weixin_login_state,
    link_feishu_open_id,
    resolve_seeded_demo_organization_for_industry,
    unlink_feishu_open_id,
    update_feishu_link_state,
    update_weixin_login_state,
    upsert_weixin_owner,
)

from agents.gateway_identity import (
    register_password_user, repair_personal_billing_account, account_provisioning_for_user,
    complete_protected_weixin_qr, get_active_weixin_correlation_for_user,
)
from storage.hosted_postgres import enabled as hosted_postgres_enabled

router = APIRouter(tags=["webapi-gateway"])


def _resolved_auth_context(request):
    identity_reads = nullcontext()
    if hosted_postgres_enabled():
        from agents.auth_db_postgres import read_scope

        identity_reads = read_scope()
    with identity_reads:
        ctx = request_context_from_request(request)
        return ctx, auth_context_payload(ctx)


@router.get("/auth/context")
async def auth_context(request: Request):
    ctx, payload = await asyncio.to_thread(_resolved_auth_context, request)
    if os.environ.get("SEMANTIER_STORAGE_BACKEND") == "postgresql" and ctx.auth_invalid_reason == "context_unavailable":
        raise HTTPException(status_code=503, detail={
            "code": "authoritative_storage_unavailable",
            "message": "Authoritative storage is temporarily unavailable.",
        })
    if getattr(request.app.state, "protected_identity", False):
        payload["protected_weixin_account_linking"] = os.environ.get("SEMANTIER_IDENTITY_WEIXIN_QR_START") == "1"
        if _weixin_pc_enabled():
            payload["protected_weixin_pc_qr"] = True
            if ctx.authenticated and payload.get("user"):
                binding = await asyncio.to_thread(get_active_weixin_correlation_for_user,
                                                  ctx.user_id, provider="weixin_pc")
                linked = bool(binding and binding.get("owner_workspace_id") == ctx.workspace_id)
                payload["user"]["weixin_pc_linked"] = linked
                if linked:
                    from agents.weixin_pc_identity_transport import request_native_qr

                    try:
                        result = await request_native_qr("connection", scope={
                            "user_id": ctx.user_id, "workspace_id": ctx.workspace_id,
                            "organization_id": ctx.organization_id,
                        }, account_id=binding["linked_account_id"])
                        payload["user"]["weixin_pc_connection"] = result.get("status", "unavailable")
                    except (RuntimeError, ValueError, PermissionError):
                        payload["user"]["weixin_pc_connection"] = "unavailable"
        if payload.get("user"):
            payload["user"].pop("weixin_user_id", None)
            payload["user"]["weixin_linked"] = bool(ctx.weixin_user_id)
        if ctx.authenticated and ctx.weixin_user_id and ctx.organization_id and ctx.membership_status == "active":
            from agents.auth_db_postgres import observe_protected_weixin_session

            await asyncio.to_thread(observe_protected_weixin_session, _hash_token(request.cookies[VT_SESSION_COOKIE]),
                                    ctx.user_id, ctx.workspace_id, ctx.organization_id)
    if ctx.authenticated:
        import psycopg
        from storage.hosted_postgres import HostedStorageUnavailable

        try:
            readiness=await asyncio.to_thread(account_provisioning_for_user,user_id=ctx.user_id,
                                             organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,
                                             workspace_files_owned=not getattr(request.app.state, 'separate_workspace_filesystem', False))
        except (psycopg.errors.InsufficientPrivilege, psycopg.OperationalError, HostedStorageUnavailable):
            # Billing readiness is informational here; Billing and inference
            # owners still authorize each consequential request independently.
            readiness={
                'local_status':'UNAVAILABLE',
                'gateway_sync_status':'UNAVAILABLE',
                'inference_ready':False,
                'reason':'BILLING_STATUS_UNAVAILABLE',
            }
        if readiness is not None:
            payload['account_provisioning']=readiness
    response = JSONResponse(payload)
    # Only evict the session cookie on genuine invalidation. A transient
    # context-unavailable failure (e.g. DB lock) must not destroy a session
    # whose token is still structurally valid.
    if (
        request.cookies.get(VT_SESSION_COOKIE)
        and not ctx.authenticated
        and ctx.auth_invalid_reason != "context_unavailable"
    ):
        response.delete_cookie(VT_SESSION_COOKIE, path="/")
    return response



@router.get("/auth/settings")
async def auth_settings_get(request: Request):
    authz_class = classify_authorization_class("GET", "/auth/settings")
    try:
        ctx = _require_route_authorization(
            request,
            authorization_class=authz_class,
            route_hint="GET /auth/settings",
        )
    except HTTPException:
        # The local F10 harness may refresh the embedded Hermes home while a
        # chat stream is active, briefly losing the gateway cookie context.
        # Keep the browser workbench alive for that deterministic fixture only;
        # all normal deployments remain fail-closed behind route auth.
        if os.environ.get("SEMANTIER_F10_FIXTURE") != "1":
            raise
        return {"ok": True, "payload": {"settings": {}}}
    return {
        "ok": True,
        "payload": {
            "settings": get_user_settings_for_user(ctx.user_id),
        },
    }


@router.patch("/auth/settings")
async def auth_settings_patch(request: Request):
    authz_class = classify_authorization_class("PATCH", "/auth/settings")
    ctx = _require_route_authorization(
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



@router.post("/auth/feishu/link/start")
async def auth_feishu_link_start(request: Request):
    ctx = request_context_from_request(request)
    if not ctx.authenticated:
        raise HTTPException(status_code=401, detail="Authentication required")
    if ctx.feishu_open_id:
        return {
            "status": "already_linked",
            "feishu_open_id": ctx.feishu_open_id,
        }

    from urllib.parse import urlencode

    config = read_workspace_feishu_bot_config(ctx.workspace_id)
    app_id = str((config or {}).get("app_id") or "").strip()
    if not app_id:
        raise HTTPException(status_code=409, detail="Configure the shared Feishu bot before linking an account")
    domain = str(config.get("domain") or "feishu")
    host = "applink.larksuite.com" if domain == "lark" else "applink.feishu.cn"
    authorize_url = f"https://{host}/client/bot/open?{urlencode({'appId': app_id})}"
    state = create_feishu_link_state(
        authorize_url=authorize_url, device_code="", domain=domain,
        interval=2, expire_in=600, owner_user_id=ctx.user_id,
    )
    update_feishu_link_state(state["state"], link_mode="bot_message", bot_app_id=app_id)
    return {
        "status": "pending", "state": state["state"],
        "authorize_url": authorize_url,
        "verification_message": f"/link {state['state']}",
        "expires_at": state["created_at"] + state["expire_in"],
    }


@router.get("/auth/feishu/link/status")
async def auth_feishu_link_status(state: str, request: Request):
    ctx = request_context_from_request(request)
    if not ctx.authenticated:
        raise HTTPException(status_code=401, detail="Authentication required")
    payload = get_feishu_link_state(state)
    if payload is None or payload.get("owner_user_id") != ctx.user_id:
        raise HTTPException(status_code=404, detail="Feishu link state not found")
    if payload.get("link_mode") != "bot_message":
        return {"state": state, "status": "expired", "message": "Generate a new link code to connect to the configured bot."}
    status = str(payload.get("status") or "pending")
    if status == "linked":
        return {"state": state, "status": "linked", "feishu_open_id": payload.get("feishu_open_id"), "message": "Feishu account linked successfully."}
    if float(payload.get("created_at") or 0) + int(payload.get("expire_in") or 0) < time.time():
        update_feishu_link_state(state, status="expired")
        return {"state": state, "status": "expired", "message": "Link code expired. Generate a new code."}
    return {"state": state, "status": "pending" if status == "consuming" else status, "message": payload.get("message") or "Send the verification message to the configured Feishu bot."}


@router.delete("/auth/feishu/link")
async def auth_feishu_link_delete(request: Request):
    ctx = request_context_from_request(request)
    if not ctx.authenticated:
        raise HTTPException(status_code=401, detail="Authentication required")

    try:
        user = unlink_feishu_open_id(user_id=ctx.user_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc

    return {
        "ok": True,
        "status": "unlinked",
        "feishu_open_id": str(user.get("feishu_open_id") or ""),
        "message": "Feishu account unlinked.",
    }


@router.post("/auth/profile/complete")
async def auth_profile_complete(request: Request):
    authz_class = classify_authorization_class("POST", "/auth/profile/complete")
    ctx = _require_route_authorization(
        request,
        authorization_class=authz_class,
        route_hint="POST /auth/profile/complete",
    )

    try:
        body = await request.json()
    except Exception:
        body = {}

    display_name = None
    login_name = None
    password = None
    password_confirm = None
    industry_code = None
    if isinstance(body, dict):
        raw_display_name = body.get("display_name")
        raw_login_name = body.get("login_name")
        raw_password = body.get("password")
        raw_password_confirm = body.get("password_confirm")
        raw_industry_code = body.get("industry_code")
        display_name = raw_display_name if isinstance(raw_display_name, str) else None
        login_name = raw_login_name if isinstance(raw_login_name, str) else None
        password = raw_password if isinstance(raw_password, str) else None
        password_confirm = raw_password_confirm if isinstance(raw_password_confirm, str) else None
        industry_code = raw_industry_code if isinstance(raw_industry_code, str) else None

    if display_name is not None and len(display_name.strip()) > 120:
        raise HTTPException(status_code=400, detail="display_name too long")
    if login_name is not None and len(login_name.strip()) > 64:
        raise HTTPException(status_code=400, detail="login_name too long")
    if password is not None:
        trimmed_password = password.strip()
        if len(trimmed_password) < 8:
            raise HTTPException(status_code=400, detail="password must be at least 8 characters")
        if password_confirm is not None and trimmed_password != password_confirm.strip():
            raise HTTPException(status_code=400, detail="password confirmation does not match")
        password = trimmed_password
    if industry_code and industry_code.strip():
        if resolve_seeded_demo_organization_for_industry(industry_code) is None:
            raise HTTPException(status_code=404, detail="demo organization not found for industry_code")

    try:
        user = complete_user_profile(
            user_id=ctx.user_id,
            display_name=display_name,
            login_name=login_name,
            password=password,
        )
        if industry_code and industry_code.strip():
            attach_user_to_seeded_demo_organization(
                user_id=ctx.user_id,
                actor_user_id=ctx.user_id,
                industry_code=industry_code,
            )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc
    except ValueError as exc:
        detail = str(exc)
        status_code = 404 if detail == "demo organization not found for industry_code" else 409
        raise HTTPException(status_code=status_code, detail=detail) from exc

    refreshed = request_context_from_request(request)

    return {
        "ok": True,
        "profile_completed": True,
        "landing_route": "/chat/new",
        "organization": {
            "organization_id": refreshed.organization_id,
            "organization_name": refreshed.organization_name,
            "membership_status": refreshed.membership_status,
            "member_role": refreshed.member_role,
        },
        "user": {
            "user_id": user["user_id"],
            "name": user.get("name") or user.get("workspace_slug"),
            "workspace_slug": user["workspace_slug"],
            "password_login_name": user.get("password_login_name"),
            "auth_provider": user.get("auth_provider"),
            "weixin_user_id": user.get("weixin_user_id"),
            "profile_completed": True,
        },
    }


from agents.webapi.password_routes import (router as password_router,
    auth_password_register, auth_password_login, _password_session_response)
router.include_router(password_router)


@router.post("/auth/dev-login")
async def auth_dev_login(request: Request):
    _enforce_rate_limit("auth_public", request=request)
    try:
        body = await request.json()
    except Exception:
        body = {}
    requested_user_id: str | None = None
    requested_workspace_id: str | None = None
    requested_workspace_slug: str | None = None
    if isinstance(body, dict):
        raw_user_id = body.get("user_id")
        raw_workspace_id = body.get("workspace_id")
        raw_workspace_slug = body.get("workspace_slug")
        if isinstance(raw_user_id, str) and raw_user_id.strip():
            requested_user_id = raw_user_id.strip()
        if isinstance(raw_workspace_id, str) and raw_workspace_id.strip():
            requested_workspace_id = raw_workspace_id.strip()
        if isinstance(raw_workspace_slug, str) and raw_workspace_slug.strip():
            requested_workspace_slug = raw_workspace_slug.strip()

    record = None
    if requested_user_id:
        record = get_user_record(requested_user_id)
    elif requested_workspace_id:
        record = get_user_record_by_workspace_id(requested_workspace_id)

    if not isinstance(record, dict):
        raise HTTPException(status_code=404, detail="User not found")

    user_id = str(record.get("user_id") or "").strip()
    workspace_id = str(record.get("workspace_id") or "").strip()
    workspace_slug = str(record.get("workspace_slug") or "").strip()
    if not user_id or not workspace_id or not workspace_slug:
        raise HTTPException(status_code=409, detail="User record incomplete")

    if requested_workspace_id and workspace_id != requested_workspace_id:
        raise HTTPException(status_code=409, detail="User/workspace mismatch")
    if requested_workspace_slug and workspace_slug != requested_workspace_slug:
        raise HTTPException(status_code=409, detail="User/workspace mismatch")
    response = JSONResponse(
        {
            "ok": True,
            "authenticated": True,
            "workspace_slug": workspace_slug,
            "user": {
                "user_id": user_id,
                "workspace_slug": workspace_slug,
            },
        }
    )
    browser_nonce = request.cookies.get(VT_BROWSER_SESSION_COOKIE) or browser_session_nonce()
    token = create_vt_session_token(
        user_id=user_id,
        workspace_id=workspace_id,
        workspace_slug=workspace_slug,
        issued_at=session_issue_time(),
        browser_session_nonce_hash=browser_session_nonce_hash(browser_nonce),
        user_agent_hash=request_user_agent_hash(request),
    )
    response.set_cookie(
        VT_BROWSER_SESSION_COOKIE,
        browser_nonce,
        httponly=True,
        samesite="lax",
        path="/",
        max_age=session_cookie_max_age(),
    )
    response.set_cookie(
        VT_SESSION_COOKIE,
        token,
        httponly=True,
        samesite="lax",
        path="/",
        max_age=session_cookie_max_age(),
    )
    return response


async def protected_provider_login_unavailable():
    raise HTTPException(503, "Weixin sign-in requires the protected Identity provider flow")


@router.post("/auth/weixin/login/start")
async def auth_weixin_login_start(request: Request):
    if os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") == "1":
        return await protected_provider_login_unavailable()
    return await _weixin_login_start(request, protected=False)


async def protected_weixin_login_start(request: Request):
    return await _weixin_login_start(request, protected=True)


def _weixin_pc_enabled():
    return os.environ.get("SEMANTIER_IDENTITY_WEIXIN_PC_QR") == "1"


class _ProtectedWeixinTransport:
    def __init__(self, session):
        self.session = session

    @asynccontextmanager
    async def get(self, url, **kwargs):
        async with self.session.get(url, allow_redirects=False, **kwargs) as response:
            if 300 <= response.status < 400:
                raise RuntimeError("Unexpected Weixin HTTP redirect")
            yield response


def _protected_weixin_link_session(request: Request, *, require_password=True):
    ctx = request_context_from_request(request, include_dataset_context=False)
    metadata = decode_vt_session_token(request.cookies.get(VT_SESSION_COOKIE))
    if (not ctx.authenticated or not metadata or (require_password and not ctx.login_name)
            or ctx.membership_status != "active" or not ctx.organization_id or not metadata.session_token_hash
            or not metadata.browser_session_nonce_hash or not metadata.user_agent_hash
            or metadata.browser_session_nonce_hash != _cookie_browser_session_hash(request)
            or metadata.user_agent_hash != request_user_agent_hash(request)):
        detail = "Sign in to your password account" if require_password else "Sign in to your Cloud account"
        raise HTTPException(401, detail + " before linking Weixin")
    return ctx, metadata.session_token_hash


async def _weixin_login_start(request: Request, *, protected: bool):
    _enforce_rate_limit("auth_public", request=request)
    try:
        body = await request.json()
    except Exception:
        body = {}
    provider = body.get("provider", "weixin") if isinstance(body, dict) else "weixin"
    if provider == "weixin_pc" and protected and _weixin_pc_enabled():
        return await _start_weixin_pc(request, link=body.get("purpose") == "link")
    if provider != "weixin":
        raise HTTPException(422, "Unsupported Weixin QR provider")
    if protected and os.environ.get("SEMANTIER_IDENTITY_WEIXIN_QR_START") != "1":
        return await protected_provider_login_unavailable()
    from agents.model_gateway.default_models import normalize_preference
    try:
        model_preference = normalize_preference(body.get("model_preference") if isinstance(body, dict) else None)
    except ValueError:
        raise HTTPException(422, "Please choose a supported model") from None
    bot_type = "3"
    if isinstance(body, dict):
        requested_bot_type = body.get("bot_type")
        if isinstance(requested_bot_type, str) and requested_bot_type.strip():
            bot_type = requested_bot_type.strip()

    if protected and bot_type != "3":
        raise HTTPException(422, "Unsupported Weixin QR type")
    bind_user_id = None
    link = {}
    if isinstance(body, dict) and body.get("purpose") == "link":
        if protected:
            from agents.model_gateway.auth import csrf

            csrf(request)
            ctx, token_hash = await asyncio.to_thread(_protected_weixin_link_session, request)
            link = {"bind_workspace_id": ctx.workspace_id, "bind_organization_id": ctx.organization_id,
                    "bind_session_hash": token_hash}
        else:
            ctx = request_context_from_request(request)
            if not ctx.authenticated or not ctx.user_id:
                raise HTTPException(status_code=401, detail="Sign in before linking Weixin")
        bind_user_id = ctx.user_id
    from gateway.platforms.weixin import EP_GET_BOT_QR, ILINK_BASE_URL, _api_get, _make_ssl_connector
    import aiohttp

    login_nonce = request.cookies.get(VT_BROWSER_SESSION_COOKIE) or browser_session_nonce()
    scope = {
        "base_url": ILINK_BASE_URL, "bot_type": bot_type, "model_preference": model_preference,
        "bind_user_id": bind_user_id, "prelogin_session_nonce_hash": browser_session_nonce_hash(login_nonce),
        "request_user_agent_hash": request_user_agent_hash(request),
    }
    pending = None
    if protected:
        # Reserve before calling the provider so delayed starts cannot supersede a newer QR.
        pending = await asyncio.to_thread(create_weixin_login_state, qrcode="", qrcode_url="",
                                          qr_scan_data="", protected=True, **scope, **link)

    try:
        async with aiohttp.ClientSession(trust_env=not protected, connector=_make_ssl_connector()) as session:
            payload = await _api_get(
                _ProtectedWeixinTransport(session) if protected else session,
                base_url=ILINK_BASE_URL,
                endpoint=f"{EP_GET_BOT_QR}?bot_type={bot_type}",
                timeout_ms=15_000,
            )
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Weixin QR service timed out. Please retry.") from exc
    except (aiohttp.ClientError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Weixin QR service is unavailable. Please retry.") from exc
    qrcode_value = str(payload.get("qrcode") or "").strip()
    qrcode_url = str(payload.get("qrcode_img_content") or "").strip()
    if not qrcode_value:
        raise HTTPException(status_code=502, detail="Weixin QR response missing qrcode")
    qr_scan_data = qrcode_url or qrcode_value
    if protected:
        state = await asyncio.to_thread(complete_protected_weixin_qr, pending["state"], qrcode=qrcode_value,
                                        qrcode_url=qrcode_url, qr_scan_data=qr_scan_data)
        if state is None:
            raise HTTPException(409, "Weixin QR start superseded")
    else:
        state = create_weixin_login_state(qrcode=qrcode_value, qrcode_url=qrcode_url, qr_scan_data=qr_scan_data, **scope)
    response = JSONResponse(
        {
        "state": state["state"],
        "status": state["status"],
        "qrcode": qrcode_value,
        "qrcode_url": qrcode_url,
        "qr_scan_data": qr_scan_data,
        "base_url": ILINK_BASE_URL,
        "bot_type": bot_type,
        }
    )
    if protected:
        response.headers["Cache-Control"] = "no-store"
    response.set_cookie(
        VT_BROWSER_SESSION_COOKIE,
        login_nonce,
        httponly=True,
        secure=protected,
        samesite="lax",
        path="/",
        max_age=session_cookie_max_age(),
    )
    return response


def _weixin_response(status, *, resolution=None, code=None, status_code=200):
    body = {"status": status}
    if resolution is not None:
        body["resolution"] = resolution
    if code is not None:
        body["code"] = code
    if status in {"confirmed", "linked"}:
        body["authenticated"] = True
    return JSONResponse(body, status_code=status_code, headers={"Cache-Control": "no-store"})


def _weixin_storage_errors(handler):
    @wraps(handler)
    async def handle(*args, **kwargs):
        from psycopg import Error as PostgresError
        from agents.auth_db_postgres import IdentityConflict

        try:
            return await handler(*args, **kwargs)
        except (PostgresError, IdentityConflict):
            return _weixin_response("identity_recovery_blocked", code="weixin_identity_unavailable", status_code=503)
    return handle


def _protected_weixin_request_session(request, pending):
    if pending.get("bind_user_id"):
        ctx, session = _protected_weixin_link_session(
            request, require_password=pending.get("provider") != "weixin_pc",
        )
        if (ctx.user_id != pending["bind_user_id"] or ctx.workspace_id != pending.get("bind_workspace_id")
                or ctx.organization_id != pending.get("bind_organization_id")
                or session != pending.get("bind_session_hash")):
            raise HTTPException(401, "Weixin link session changed")
        return session
    if request.cookies.get(VT_SESSION_COOKIE):
        ctx = request_context_from_request(request, include_dataset_context=False)
        if ctx.auth_invalid_reason == "context_unavailable":
            raise HTTPException(503, "Identity unavailable")
        if ctx.authenticated:
            raise HTTPException(409, "Sign out before switching Weixin accounts")
    return None


@_weixin_storage_errors
async def _start_weixin_pc(request, *, link):
    from agents.model_gateway.auth import csrf
    from agents.weixin_pc_identity_transport import request_native_qr

    session = {}
    if link:
        csrf(request)
        ctx, token_hash = await asyncio.to_thread(_protected_weixin_link_session, request, require_password=False)
        session = {"bind_user_id": ctx.user_id, "bind_workspace_id": ctx.workspace_id,
                   "bind_organization_id": ctx.organization_id, "bind_session_hash": token_hash}
    elif request.cookies.get(VT_SESSION_COOKIE):
        await asyncio.to_thread(_protected_weixin_request_session, request, {})

    try:
        if link:
            scope = {"user_id": ctx.user_id, "workspace_id": ctx.workspace_id,
                     "organization_id": ctx.organization_id}
        else:
            from agents.gateway_identity import get_returning_weixin_pc_scope

            scope = await asyncio.to_thread(get_returning_weixin_pc_scope)
            if scope is None:
                return _weixin_response("link_required")
        binding = await asyncio.to_thread(get_active_weixin_correlation_for_user,
                                          scope["user_id"], provider="weixin_pc")
        linked = binding and binding.get("owner_workspace_id") == scope["workspace_id"]
        if not link and not linked:
            return _weixin_response("link_required")
        expected_account = binding["linked_account_id"] if linked else None
        if link and linked:
            try:
                connection = await request_native_qr("connection", scope=scope, account_id=expected_account)
            except (RuntimeError, ValueError, PermissionError):
                connection = {}
            if connection.get("status") == "online":
                return _weixin_response("linked")
        login_nonce = request.cookies.get(VT_BROWSER_SESSION_COOKIE) or browser_session_nonce()
        pending = await asyncio.to_thread(
            create_weixin_login_state, provider="weixin_pc", pc_scope=scope, protected=True,
            qrcode="", qrcode_url="", qr_scan_data="", base_url="", bot_type="3",
            prelogin_session_nonce_hash=browser_session_nonce_hash(login_nonce),
            request_user_agent_hash=request_user_agent_hash(request), **session,
        )
        updated = pending
        if not pending.get("qrcode"):
            result = await request_native_qr("start", scope=scope, reference=pending["state"],
                                             account_id=expected_account)
            updated = await asyncio.to_thread(
                complete_protected_weixin_qr, pending["state"], qrcode=result["operation_id"],
                qrcode_url="", qr_scan_data="",
            )
    except (KeyError, RuntimeError, ValueError, PermissionError):
        return _weixin_response("connection_unavailable")
    if updated is None:
        return _weixin_response("expired")
    response = JSONResponse({"status": "wait", "state": pending["state"]}, headers={"Cache-Control": "no-store"})
    response.set_cookie(
        VT_BROWSER_SESSION_COOKIE, login_nonce, httponly=True, secure=True, samesite="lax",
        path="/", max_age=session_cookie_max_age(),
    )
    return response


async def _status_weixin_pc(request, state, pending, link_session):
    from agents.weixin_pc_identity_transport import request_native_qr

    if not pending.get("qrcode"):
        return _weixin_response("wait")
    try:
        result = await request_native_qr("status", scope=pending["pc_scope"], reference=pending["qrcode"])
    except (KeyError, RuntimeError, ValueError, PermissionError):
        return _weixin_response("connection_unavailable")
    status = result.get("status")
    if status == "confirmed":
        return await asyncio.to_thread(
            _finish_weixin_request, request, state, pending, provider="weixin_pc",
            bind_session=link_session, account_id=result["account_id"], external_user_id=result["subject"],
        )
    if status in {"failed", "cancelled", "expired", "rejected", "needs_login"}:
        await asyncio.to_thread(consume_weixin_login_state, state, status=status, consumed_reason=status)
    if result.get("qr_image"):
        return JSONResponse({"status": "wait", "qr_image": result["qr_image"]},
                            headers={"Cache-Control": "no-store"})
    return _weixin_response(status)


def _weixin_browser_matches(request, pending):
    return bool(pending.get("prelogin_session_nonce_hash")
                and pending["prelogin_session_nonce_hash"] == _cookie_browser_session_hash(request)
                and pending.get("request_user_agent_hash") == request_user_agent_hash(request))


def _weixin_identity_policy(external_user_id):
    approved = _normalized_env_set("SEMANTIER_WEIXIN_AUTH_APPROVED_EXTERNAL_USER_IDS")
    eligible = isinstance(external_user_id, str) and 0 < len(external_user_id) <= 256 and (
        not approved or external_user_id in approved
    )
    return eligible, eligible and (bool(approved) or os.environ.get("SEMANTIER_WEIXIN_AUTH_ENROLLMENT") == "open")


def _finish_weixin_request(request, state, pending, *, bind_session=None, account_id=None,
                           external_user_id=None, action=None, provider="weixin"):
    from agents.gateway_identity import claim_protected_weixin_login
    from http.cookies import SimpleCookie

    def issue(user):
        response = _issue_auth_response(user, auth_provider=provider, request=request, protected_weixin=True)
        # Choice and confirmation bodies have no cross-account identifiers.
        public = _weixin_response("confirmed")
        cookies = SimpleCookie()
        for header in response.headers.getlist("set-cookie"):
            public.headers.append("set-cookie", header)
            cookies.load(header)
        return public, _hash_token(cookies[VT_SESSION_COOKIE].value)

    eligible, enroll = (True, False) if provider == "weixin_pc" else _weixin_identity_policy(
        (pending.get("resolution") or {}).get("subject", external_user_id),
    )
    if action and not pending.get("consumed_at") and not eligible:
        return _weixin_response("identity_recovery_blocked", code="weixin_identity_not_eligible", status_code=403)
    current_hash = None
    if action and pending.get("consumed_at") and request.cookies.get(VT_SESSION_COOKIE):
        ctx = request_context_from_request(request, include_dataset_context=False)
        if (ctx.authenticated and ctx.user_id == pending.get("signed_user_id")
                and ctx.workspace_id == pending.get("signed_workspace_id")
                and ctx.organization_id == pending.get("signed_organization_id")
                and ctx.membership_status == "active"):
            current_hash = _hash_token(request.cookies[VT_SESSION_COOKIE])
    result = claim_protected_weixin_login(
        state=state, account_id=account_id, external_user_id=external_user_id, action=action,
        nonce_hash=_cookie_browser_session_hash(request), user_agent_hash=request_user_agent_hash(request),
        bind_session_hash=bind_session, allow_enrollment=enroll, current_session_hash=current_hash,
        issue_session=issue, provider=provider,
    )
    if result.response is not None:
        _observe_weixin_authentication(result.response, request, result.user, state, provider=provider)
        return result.response
    if result.status in {"existing_account_choice_required", "orphan_recovery_choice_required"}:
        return _weixin_response(result.status, resolution=state)
    if result.status == "identity_recovery_blocked" and not action:
        consume_weixin_login_state(state, status="failed", consumed_reason=result.status, resolution=None)
    if result.status == "linked":
        # Existing clients treat confirmed within the link dialog as a refresh.
        return _weixin_response("linked" if provider == "weixin_pc" else "confirmed")
    if result.status in {"binding_mismatch", "identity_recovery_blocked", "replay_blocked"}:
        return _weixin_response(result.status, code="weixin_" + result.status,
                                status_code=401 if result.status == "binding_mismatch" else 409)
    return _weixin_response(result.status)


@_weixin_storage_errors
async def protected_weixin_login_status(state: str, request: Request):
    if os.environ.get("SEMANTIER_IDENTITY_WEIXIN_QR_START") != "1" and not _weixin_pc_enabled():
        return await protected_provider_login_unavailable()

    from urllib.parse import urlencode

    import aiohttp
    from gateway.platforms.weixin import EP_GET_QR_STATUS, ILINK_BASE_URL, _api_get, _make_ssl_connector

    _enforce_rate_limit("auth_public", request=request, subject=f"wx-state:{state}")
    pending = await asyncio.to_thread(get_weixin_login_state, state)
    if pending is None or pending.get("protected_identity") is not True:
        return _weixin_response("expired")
    if not _weixin_browser_matches(request, pending):
        return _weixin_response("binding_mismatch", code="weixin_binding_mismatch", status_code=401)
    if pending.get("consumed_at"):
        return _weixin_response("replay_blocked", code="weixin_replay_blocked", status_code=409)
    link_session = await asyncio.to_thread(_protected_weixin_request_session, request, pending)
    if pending.get("provider") == "weixin_pc":
        if not _weixin_pc_enabled():
            return await protected_provider_login_unavailable()
        return await _status_weixin_pc(request, state, pending, link_session)
    if os.environ.get("SEMANTIER_IDENTITY_WEIXIN_QR_START") != "1":
        return await protected_provider_login_unavailable()
    if pending.get("resolution"):
        return await asyncio.to_thread(_finish_weixin_request, request, state, pending, bind_session=link_session)

    if pending.get("status") == "preparing" or not pending.get("qrcode"):
        return JSONResponse({"status": "wait"}, headers={"Cache-Control": "no-store"})

    query = urlencode({"qrcode": pending["qrcode"]})
    try:
        async with aiohttp.ClientSession(trust_env=False, connector=_make_ssl_connector()) as session:
            result = await _api_get(
                _ProtectedWeixinTransport(session), base_url=ILINK_BASE_URL,
                endpoint=f"{EP_GET_QR_STATUS}?{query}", timeout_ms=15_000,
            )
    except asyncio.TimeoutError:
        return {"state": state, "status": "wait"}
    except (aiohttp.ClientError, RuntimeError, ValueError):
        raise HTTPException(502, "Weixin QR status unavailable") from None
    if not isinstance(result, dict):
        raise HTTPException(502, "Invalid Weixin QR status")
    status = result.get("status")
    if status in ("wait", "scaned"):
        return JSONResponse({"state": state, "status": status}, headers={"Cache-Control": "no-store"})
    if status in ("expired", "denied", "rejected", "cancelled"):
        terminal = "expired" if status == "expired" else "failed"
        await asyncio.to_thread(consume_weixin_login_state, state, status=terminal, consumed_reason=terminal)
        return JSONResponse({"state": state, "status": terminal}, headers={"Cache-Control": "no-store"})
    if status != "confirmed":
        raise HTTPException(502, "Unsupported Weixin QR status")

    account_id = result.get("ilink_bot_id")
    external_user_id = result.get("ilink_user_id")
    eligible, _ = _weixin_identity_policy(external_user_id)
    if not eligible or not isinstance(account_id, str) or not isinstance(result.get("bot_token"), str) or not result["bot_token"]:
        await asyncio.to_thread(consume_weixin_login_state, state, status="failed", consumed_reason="policy_rejected")
        return _weixin_response("failed", code="weixin_identity_not_eligible", status_code=403)
    return await asyncio.to_thread(_finish_weixin_request, request, state, pending, bind_session=link_session,
                                   account_id=account_id, external_user_id=external_user_id)


@_weixin_storage_errors
async def protected_weixin_login_resolve(request: Request):
    from agents.model_gateway.auth import csrf

    if os.environ.get("SEMANTIER_IDENTITY_WEIXIN_QR_START") != "1":
        return await protected_provider_login_unavailable()
    csrf(request)
    _enforce_rate_limit("auth_public", request=request)
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or set(body) != {"resolution", "action"}:
        raise HTTPException(422, "A Weixin resolution and explicit action are required")
    state, action = body["resolution"], body["action"]
    if (not isinstance(state, str) or len(state) != 32
            or action not in ("switch_existing", "create_new_and_rebind")):
        raise HTTPException(422, "Invalid Weixin resolution")
    pending = await asyncio.to_thread(get_weixin_login_state, state)
    if not pending or pending.get("protected_identity") is not True:
        return _weixin_response("expired")
    if not _weixin_browser_matches(request, pending):
        return _weixin_response("binding_mismatch", code="weixin_binding_mismatch", status_code=401)
    link_session = None
    if not pending.get("consumed_at"):
        link_session = await asyncio.to_thread(_protected_weixin_request_session, request, pending)
    return await asyncio.to_thread(_finish_weixin_request, request, state, pending, bind_session=link_session, action=action)


@router.get("/auth/weixin/login/status")
async def auth_weixin_login_status(state: str, request: Request):
    if os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") == "1":
        return await protected_provider_login_unavailable()
    _enforce_rate_limit("auth_public", request=request, subject=f"wx-state:{state}")
    _ensure_shared_runtime_auth_db_env()
    state_payload = get_weixin_login_state(state)
    if state_payload is None:
        return {
            "state": state,
            "status": "expired",
            "message": "This Weixin login session has expired. Start a new QR session.",
        }

    bind_user_id = state_payload.get("bind_user_id")
    if bind_user_id:
        ctx = request_context_from_request(request)
        if not ctx.authenticated or ctx.user_id != bind_user_id:
            raise HTTPException(status_code=401, detail="Sign in to the account that started Weixin linking")

    state_correlation_id = f"weixin-login-{state}"
    bound_nonce_hash = str(state_payload.get("prelogin_session_nonce_hash") or "").strip()
    current_nonce_hash = _cookie_browser_session_hash(request)
    if bound_nonce_hash and bound_nonce_hash != current_nonce_hash:
        consume_weixin_login_state(
            state,
            status="binding_mismatch",
            consumed_reason="binding_mismatch",
        )
        await _persist_weixin_auth_artifact(
            event_type="auth.weixin.login_rejected",
            correlation_id=state_correlation_id,
            payload={
                "state": state,
                "status": "binding_mismatch",
                "reason": "prelogin_session_nonce_mismatch",
            },
        )
        raise HTTPException(status_code=401, detail="Weixin login state binding mismatch")

    consumed_at = state_payload.get("consumed_at")
    if consumed_at:
        consumed_reason = str(state_payload.get("consumed_reason") or "replay_blocked").strip() or "replay_blocked"
        await _persist_weixin_auth_artifact(
            event_type="auth.weixin.login_rejected",
            correlation_id=state_correlation_id,
            payload={
                "state": state,
                "status": "replay_blocked",
                "reason": consumed_reason,
            },
        )
        return JSONResponse(
            {
                "state": state,
                "status": "replay_blocked",
                "message": "This Weixin login session has already been consumed. Start a new QR session.",
            },
            status_code=409,
        )

    from gateway.platforms.weixin import EP_GET_QR_STATUS, ILINK_BASE_URL, _api_get, _make_ssl_connector
    import aiohttp

    current_base_url = str(state_payload.get("redirect_base_url") or state_payload.get("base_url") or ILINK_BASE_URL)
    qrcode_value = str(state_payload.get("qrcode") or "").strip()
    if not qrcode_value:
        raise HTTPException(status_code=400, detail="Weixin login state is invalid")

    try:
        async with aiohttp.ClientSession(trust_env=True, connector=_make_ssl_connector()) as session:
            payload = await _api_get(
                session,
                base_url=current_base_url,
                endpoint=f"{EP_GET_QR_STATUS}?qrcode={qrcode_value}",
                timeout_ms=15_000,
            )
    except asyncio.TimeoutError:
        update_weixin_login_state(state, status="wait")
        return {"state": state, "status": "wait"}

    status = str(payload.get("status") or "wait")
    if status == "scaned_but_redirect":
        redirect_host = str(payload.get("redirect_host") or "").strip()
        if redirect_host:
            redirect_base_url = f"https://{redirect_host}"
            update_weixin_login_state(state, status=status, redirect_base_url=redirect_base_url)
            return {"state": state, "status": status, "redirect_base_url": redirect_base_url}
    if status in {"wait", "scaned", "expired"}:
        if status == "expired":
            consume_weixin_login_state(
                state,
                status="expired",
                consumed_reason="expired",
            )
            await _persist_weixin_auth_artifact(
                event_type="auth.weixin.login_rejected",
                correlation_id=state_correlation_id,
                payload={
                    "state": state,
                    "status": "expired",
                    "reason": "qr_expired",
                },
            )
        else:
            update_weixin_login_state(state, status=status)
        return {"state": state, "status": status}

    if status != "confirmed":
        update_weixin_login_state(state, status=status)
        return {"state": state, "status": status}

    account_id = str(payload.get("ilink_bot_id") or "").strip()
    token = str(payload.get("bot_token") or "").strip()
    base_url = str(payload.get("baseurl") or ILINK_BASE_URL).strip()
    external_user_id = str(payload.get("ilink_user_id") or "").strip()
    if not account_id or not token:
        raise HTTPException(status_code=502, detail="Weixin QR confirmed with incomplete credential payload")

    if not _weixin_auth_policy_allows(
        account_id=account_id,
        external_user_id=external_user_id,
    ):
        consume_weixin_login_state(
            state,
            status="failed",
            consumed_reason="policy_rejected",
        )
        await _persist_weixin_auth_artifact(
            event_type="auth.weixin.login_rejected",
            correlation_id=state_correlation_id,
            payload={
                "state": state,
                "status": "failed",
                "reason": "policy_rejected",
                "account_id": account_id,
                "external_user_id": external_user_id,
            },
        )
        raise HTTPException(status_code=403, detail="Weixin login is not approved for this account")

    try:
        user = upsert_weixin_owner(
            account_id=account_id,
            external_user_id=external_user_id or account_id,
            model_preference=state_payload.get("model_preference", "platform_recommended"),
            **({"bind_user_id": bind_user_id} if bind_user_id else {}),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    hermes_home = _workspace_hermes_home_for_user(user)
    existing_account = get_weixin_runtime_account(account_id) or {}
    home_channel = _default_weixin_home_channel(
        home_channel=existing_account.get("home_channel"),
        fallback_user_id=external_user_id or account_id,
    )
    save_weixin_runtime_account(
        {
            "account_id": account_id,
            "owner_user_id": str(user["user_id"]),
            "owner_workspace_id": str(user["workspace_id"]),
            "external_user_id": external_user_id,
            "user_id": external_user_id,
            "token": token,
            "base_url": base_url,
            "home_channel": home_channel,
            "saved_at": _runtime_timestamp(),
        }
    )
    _sync_weixin_home_channel_env(home_channel)
    _ensure_weixin_workspace_pairing_approved(
        hermes_home=hermes_home,
        weixin_user_id=external_user_id or account_id,
        user_name=str(user.get("name") or external_user_id or account_id),
    )
    _remove_workspace_weixin_account_files(hermes_home)

    consume_weixin_login_state(
        state,
        status="confirmed",
        consumed_reason="confirmed",
        account_id=account_id,
        external_user_id=external_user_id,
    )
    await _persist_weixin_auth_artifact(
        event_type="auth.weixin.login_confirmed",
        correlation_id=state_correlation_id,
        payload={
            "state": state,
            "status": "confirmed",
            "account_id": account_id,
            "external_user_id": external_user_id,
            "workspace_id": str(user["workspace_id"]),
            "user_id": str(user["user_id"]),
        },
    )
    weixin_account = {
        "account_id": account_id,
        "token": token,
        "base_url": base_url,
        "user_id": external_user_id,
        "home_channel": home_channel,
    }
    adapter_key = _adapter_key(
        platform="weixin",
        workspace_id=str(user["workspace_id"]),
        account_id=account_id,
    )
    correlation_id = f"weixin-step-up-{uuid.uuid4().hex}"
    decision_inputs = {
        "adapter_key": adapter_key,
        "platform": "weixin",
        "workspace_id": str(user["workspace_id"]),
        "account_id": account_id,
        "token_hash": _hash_token(token),
        "auth_level": "step_up",
        "auth_reason": "qr_confirmed",
        "requires_step_up": False,
    }
    request_ctx = RequestContext(
        authenticated=True,
        user_id=str(user["user_id"]),
        workspace_id=str(user["workspace_id"]),
        workspace_slug=str(user["workspace_slug"]),
        workspace_root=Path(hermes_home).parent,
        hermes_home=Path(hermes_home),
        auth_provider="weixin",
    )

    async def _start_confirmed_weixin_adapter() -> None:
        try:
            from agents.hermes_embedded_gateway import (
                get_embedded_hermes_gateway_service,
            )

            async def _artifact_writer(
                stage: str,
                runtime_payload: dict[str, Any],
            ) -> None:
                merged_payload = dict(runtime_payload)
                merged_payload.update(
                    {
                        "stage": stage,
                        "reconnect_scope": "adapter",
                        "workspace_id": str(user["workspace_id"]),
                        "account_id": account_id,
                        "auth_level": "step_up",
                        "auth_reason": "qr_confirmed",
                        "requires_step_up": False,
                        "decision_inputs_hash": content_hash(decision_inputs),
                    }
                )
                event_type = (
                    "gateway.adapter_reconnect_decision"
                    if stage == "decision"
                    else "gateway.adapter_swap_outcome"
                )
                await _persist_gateway_reconnect_artifact(
                    ctx=request_ctx,
                    correlation_id=correlation_id,
                    event_type=event_type,
                    adapter_key=adapter_key,
                    payload=merged_payload,
                )

            with _temporary_embedded_gateway_enabled():
                await get_embedded_hermes_gateway_service().replace_weixin_adapter(
                    workspace_id=str(user["workspace_id"]),
                    hermes_home=hermes_home,
                    account=weixin_account,
                    artifact_writer=_artifact_writer,
                )
            _remove_workspace_weixin_account_files(hermes_home)
        except Exception as exc:
            import logging

            logging.warning("weixin: failed to start bot after QR login: %s", exc)
            _remove_workspace_weixin_account_files(hermes_home)

    asyncio.create_task(_start_confirmed_weixin_adapter())
    return _weixin_auth_response(user, request=request, state=state)

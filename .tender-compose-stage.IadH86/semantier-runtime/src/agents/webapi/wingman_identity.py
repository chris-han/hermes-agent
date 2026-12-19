"""Private split-Identity mutation for the existing Wingman preference."""

import os
from functools import partial
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictBool
from starlette.concurrency import run_in_threadpool

from agents.auth_session import VT_BROWSER_SESSION_COOKIE, VT_SESSION_COOKIE
from agents.model_gateway.auth import csrf
from agents.scheduled_wingman_arming import ScheduledWingmanArming, ScheduledWingmanPermit, issue_scheduled_wingman_permit
from agents.webapi.deps import require_authenticated_context


DESIRED_STATE_PATH = "/api/internal/winman/desired-state"
SCHEDULED_ARMING_PATH = "/api/internal/winman/scheduled-arming"
PROFILE_MATERIALIZATION_PATH = "/api/internal/winman/profile/materialize"


def _scope(context):
    return {key: getattr(context, key) for key in ("user_id", "workspace_id", "organization_id")}


class DesiredStateCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool
    expected_scope: dict[str, str]


class ProfileMaterializationCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_scope: dict[str, str]


async def write_desired_state(request: Request, command: DesiredStateCommand):
    context = require_authenticated_context(request)
    csrf(request)
    if command.expected_scope != _scope(context):
        raise HTTPException(409, "Current account or workspace changed")
    from agents.gateway_identity import set_wingman_desired_state

    try:
        desired = await run_in_threadpool(set_wingman_desired_state, context, command.enabled)
    except PermissionError as exc:
        raise HTTPException(403, "Current Wingman owner required") from exc
    return JSONResponse(desired, headers={"Cache-Control": "no-store"})


async def materialize_profile(request: Request, command: ProfileMaterializationCommand):
    """Materialize the authenticated owner's native Wingman profile in Identity."""
    context = require_authenticated_context(request)
    csrf(request)
    if command.expected_scope != _scope(context):
        raise HTTPException(409, "Current account or workspace changed")

    def provision():
        from agents.wingman_profile_lifecycle import materialize_wingman_profile

        materialize_wingman_profile(context)

    try:
        await run_in_threadpool(provision)
    except PermissionError as exc:
        raise HTTPException(403, "Current Wingman owner required") from exc
    except Exception as exc:
        raise HTTPException(503, "Wingman profile is unavailable") from exc
    return JSONResponse({"version": 1, "ready": True}, headers={"Cache-Control": "no-store"})


async def authorize_scheduled_arming(request: Request, arming: ScheduledWingmanArming):
    context = require_authenticated_context(request)
    csrf(request)
    try:
        permit = await run_in_threadpool(issue_scheduled_wingman_permit, context, arming)
    except PermissionError as exc:
        raise HTTPException(403, "Current scheduled Wingman authorization required") from exc
    return JSONResponse(permit.model_dump(mode="json"), headers={"Cache-Control": "no-store"})


def _identity_target():
    origin = os.environ.get("SEMANTIER_WORKSPACE_IDENTITY_URL", "")
    target = urlsplit(origin)
    if (target.scheme != "http" or not target.hostname or target.port is None
            or target.username or target.password or target.query or target.fragment or target.path):
        raise ValueError("Private Identity origin required")
    return origin


def _signed_cookies(request):
    return {name: request.cookies[name] for name in (VT_SESSION_COOKIE, VT_BROWSER_SESSION_COOKIE)
            if name in request.cookies}


def main_arming_issuer(request: Request):
    """Create a request-local issuer for a same-origin Main JSON command."""
    public = os.environ.get("SEMANTIER_CLOUD_PUBLIC_ORIGIN") or str(request.base_url)
    if (request.headers.get("origin") != public.rstrip("/")
            or request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json"):
        raise HTTPException(403, "Same-origin Main arming required")
    return partial(_request_arming_permit, _signed_cookies(request))


def _request_arming_permit(cookies, arming):
    try:
        origin = _identity_target()
        with httpx.Client(base_url=origin, cookies=cookies, follow_redirects=False, trust_env=False, timeout=12) as client:
            response = client.post(SCHEDULED_ARMING_PATH, json=arming.model_dump(mode="json"),
                                   headers={"Origin": origin, "X-Semantier-CSRF": "1"})
        if response.status_code in (401, 403, 409):
            raise HTTPException(response.status_code, "Current Wingman owner required")
        if response.status_code != 200:
            raise ValueError("Scheduled arming permit unavailable")
        permit = ScheduledWingmanPermit.model_validate(response.json())
        if permit.arming != arming:
            raise ValueError("Scheduled arming permit changed")
        return permit
    except (httpx.RequestError, ValueError):
        raise HTTPException(503, "Protected Wingman Identity service is unavailable") from None


async def write_split_desired_state(request, context, enabled):
    if request.headers.get("x-semantier-csrf") != "1":
        raise HTTPException(403, "CSRF header required")
    if not context.organization_id:
        raise HTTPException(403, "Current Wingman owner required")
    try:
        origin = _identity_target()
        cookies = _signed_cookies(request)
        async with httpx.AsyncClient(base_url=origin, cookies=cookies, follow_redirects=False,
                                     trust_env=False, timeout=12) as client:
            response = await client.put(DESIRED_STATE_PATH, json={"expected_scope": _scope(context), "enabled": enabled},
                                        headers={"Origin": origin, "X-Semantier-CSRF": "1"})
        if response.status_code in (401, 403, 409):
            raise HTTPException(response.status_code, "Current Wingman owner required")
        if response.status_code != 200:
            raise ValueError
        desired = response.json()
        if (not isinstance(desired, dict) or set(desired) != {"version", "enabled", "revision"}
                or type(desired["version"]) is not int or desired["version"] != 1
                or desired["enabled"] is not enabled
                or type(desired["revision"]) is not int or desired["revision"] < int(enabled)):
            raise ValueError
        return desired
    except (httpx.RequestError, ValueError):
        raise HTTPException(503, "Protected Wingman Identity service is unavailable") from None


async def materialize_split_wingman_profile(request, context):
    """Ask protected Identity to materialize the current signed owner's profile."""
    import httpx

    if not request.headers.get("x-semantier-csrf") == "1" or not context.organization_id:
        raise HTTPException(403, "Current Wingman owner required")
    try:
        origin = _identity_target()
        cookies = _signed_cookies(request)
        async with httpx.AsyncClient(base_url=origin, cookies=cookies, follow_redirects=False,
                                     trust_env=False, timeout=12) as client:
            response = await client.post(
                PROFILE_MATERIALIZATION_PATH,
                json={"expected_scope": _scope(context)},
                headers={"Origin": origin, "X-Semantier-CSRF": "1"},
            )
        if response.status_code in (401, 403, 409):
            raise HTTPException(response.status_code, "Current Wingman owner required")
        result = response.json() if response.status_code == 200 else None
        if result != {"version": 1, "ready": True}:
            raise ValueError("Wingman profile owner response differs")
    except HTTPException:
        raise
    except (httpx.RequestError, ValueError):
        raise HTTPException(503, "Protected Wingman Identity service is unavailable") from None

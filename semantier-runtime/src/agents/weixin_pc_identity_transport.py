"""Private Identity-to-worker bridge for the already provisioned PC connector."""

import asyncio
import base64
import json
import re
from types import SimpleNamespace

import httpx

KIND = "weixin-pc-identity-v1"
IDENTITY_UID = 24004
_OWNER_FIELDS = ("user_id", "workspace_id", "organization_id")


async def request_native_qr(operation, *, scope, reference=None, account_id=None):
    from agents.wingman_inference_service import dispatch

    packet = json.dumps({"kind": KIND, "operation": operation, "scope": scope,
                         "reference": reference, "account_id": account_id}).encode()
    try:
        async with asyncio.timeout(80 if operation == "start" else 16):
            raw = await dispatch(packet)
    except TimeoutError:
        raise RuntimeError("Personal Weixin connection unavailable") from None
    result = json.loads(raw)
    if not isinstance(result, dict) or "error" in result:
        raise RuntimeError("Personal Weixin connection unavailable")
    return result


def handle_native_qr(packet, connector_for_owner):
    if connector_for_owner is None or set(packet) != {"kind", "operation", "scope", "reference", "account_id"}:
        return {"error": "unavailable"}
    operation, scope, reference, account_id = (
        packet[key] for key in ("operation", "scope", "reference", "account_id")
    )
    if (not isinstance(scope, dict) or set(scope) != set(_OWNER_FIELDS)
            or not all(isinstance(value, str) and value for value in scope.values())
            or (account_id is not None and (not isinstance(account_id, str) or not account_id))):
        return {"error": "denied"}
    if operation == "connection":
        if reference is not None:
            return {"error": "denied"}
    elif (operation not in {"start", "status"} or not isinstance(reference, str)
          or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", reference)):
        return {"error": "denied"}

    try:
        with connector_for_owner(SimpleNamespace(**scope)) as connector:
            login = connector.login
            if account_id is not None and login.account_id != account_id:
                return {"error": "denied"}
            if operation == "connection":
                return {"status": login.connection_state(read_token=connector.read_token)}
            if operation == "start":
                connector.ensure_daemon()
                started = login.begin("cloud-qr:" + reference, force_qr=True)
                return {"operation_id": started.operation_id}

            status = login.status(reference).state
            if status == "succeeded":
                subject = login.confirmed_qr_subject(reference, read_token=connector.read_token)
                if subject is not None:
                    return {"status": "confirmed", "account_id": login.account_id, "subject": subject}
                return {"status": "failed"}
            image = login.qr_for_owner(reference) if status == "awaiting_scan" else None
            if image is not None:
                if len(image) > 64 * 1024:
                    return {"status": "failed"}
                return {"status": "wait", "qr_image": "data:image/png;base64," + base64.b64encode(image).decode("ascii")}
            if status in {"failed", "cancelled", "expired", "rejected", "needs_login"}:
                return {"status": status}
            return {"status": "scanned" if status in {"awaiting_approval", "authenticating"} else "wait"}
    except (httpx.HTTPError, OSError, RuntimeError, ValueError):
        return {"error": "unavailable"}

"""Trusted client for account-scoped agent-wechat operations."""

from dataclasses import dataclass
import re
from urllib.parse import quote, urlsplit

import httpx


WEIXIN_LOGIN_TIMEOUT_SECONDS = 300
WEIXIN_LOGIN_TERMINAL_STATES = frozenset({
    "succeeded", "failed", "cancelled", "expired", "rejected", "needs_login",
})


@dataclass(frozen=True)
class LoginStatus:
    operation_id: str
    state: str


class NativeWeixinLogin:
    """Expose status without returning native result data to the tool caller."""

    def __init__(self, client, origin, account_id, *, login_token):
        url = urlsplit(origin)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}
                or url.username is not None or url.password is not None
                or url.path not in {"", "/"} or url.query or url.fragment):
            raise PermissionError("The Weixin daemon must use private loopback")
        if not account_id or account_id in {".", ".."} or not login_token:
            raise ValueError("A bound Weixin account and login credential are required")
        self._client = client
        self._base = origin.rstrip("/") + "/v1/accounts/" + quote(account_id, safe="") + "/"
        self._account_id = account_id
        self._login_token = login_token

    @property
    def account_id(self):
        return self._account_id

    def connection_state(self, *, read_token):
        """Check the exact account with a separate account-read credential."""
        result = self._account_status(read_token)
        state = result.get("connection")
        if state == "online" and result.get("authenticated") is True:
            return "online"
        if state in ("disconnected", "reconnecting"):
            return state
        raise ValueError("Invalid native Weixin connection status")

    def _account_status(self, read_token):
        if not read_token:
            raise PermissionError("A Weixin account read credential is required")
        result = self._request("GET", "", token=read_token)
        if result.get("id") != self._account_id or result.get("nativeRuntime") is not True:
            raise PermissionError("Native Weixin account binding changed")
        return result

    def find_saved_peer(self, name, *, read_token):
        """Read one exact saved friend by any of the native contact fields."""
        if not read_token:
            raise PermissionError("A Weixin account read credential is required")
        if not isinstance(name, str) or not 0 < len(name.strip()) <= 200:
            raise ValueError("A bounded Weixin recipient search is required")
        name = name.strip()
        if name.startswith("id:"):
            wechat_id = name.removeprefix("id:").strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", wechat_id):
                raise ValueError("An exact WeChat ID is required")
            result = self._request("POST", "search/contacts", json={"query": wechat_id}, token=read_token)
            if result.get("source") != "wechat":
                raise ValueError("Invalid native Weixin contact discovery")
            peer_id = result.get("contactId")
            if (not isinstance(peer_id, str) or not 0 < len(peer_id) <= 256
                    or peer_id in {".", "..", "filehelper"} or peer_id.endswith("@chatroom")):
                # An opaque discovery reference does not establish an existing friend.
                return {"state": "not_found"}
            label = result.get("displayName")
            return {
                "state": "found", "peer_id": peer_id,
                "display_name": label if isinstance(label, str) and 0 < len(label) <= 200 else peer_id,
                "matched_fields": ["wechat_id"],
            }
        query = name.casefold()
        matches = {}
        generation = None
        cursor = None
        seen_cursors = set()
        for _ in range(4):
            params = {"search": name, "limit": 50}
            if cursor is not None:
                params["cursor"] = cursor
            page = self._request("GET", "contacts", params=params, token=read_token)
            items, coverage = page.get("items"), page.get("coverage")
            source = page.get("sourceGeneration")
            if (not isinstance(items, list) or len(items) > 50
                    or not isinstance(coverage, dict) or not isinstance(source, str) or not source
                    or (generation is not None and source != generation)):
                raise ValueError("Invalid native Weixin contact page")
            generation = source
            if coverage.get("partial") is not False:
                return {"state": "selection_required"}
            for item in items:
                if not isinstance(item, dict) or item.get("relation") != "friend":
                    continue
                peer_id = item.get("id")
                if (not isinstance(peer_id, str) or not 0 < len(peer_id) <= 256
                        or peer_id != item.get("username") or peer_id in {".", "..", "filehelper"}
                        or peer_id.endswith("@chatroom")):
                    continue
                fields = [
                    key for key in ("username", "alias", "remark", "nickname", "displayName")
                    if isinstance(item.get(key), str) and item[key].strip().casefold() == query
                ]
                if fields:
                    label = item.get("displayName")
                    matches[peer_id] = {
                        "state": "found", "peer_id": peer_id,
                        "display_name": label if isinstance(label, str) and 0 < len(label) <= 200 else peer_id,
                        "matched_fields": fields,
                    }
                    if len(matches) > 1:
                        return {"state": "selection_required"}
            cursor = page.get("nextCursor")
            if cursor is None:
                return next(iter(matches.values()), {"state": "not_found"})
            if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
                raise ValueError("Invalid native Weixin contact cursor")
            seen_cursors.add(cursor)
        return {"state": "selection_required"}

    def begin(self, attempt_key, *, force_qr=False):
        """Begin or recover the same bounded login attempt."""
        if not isinstance(attempt_key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", attempt_key):
            raise ValueError("A stable login attempt key is required")
        return self._status(self._request(
            "POST", "auth/login", headers={"Idempotency-Key": attempt_key},
            json={"strategy": "qr" if force_qr else "auto", "allowQr": True, "timeoutSeconds": WEIXIN_LOGIN_TIMEOUT_SECONDS,
                  "qrRefresh": {"mode": "manual"}},
        ))

    def _operation(self, operation_id):
        if not isinstance(operation_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", operation_id):
            raise ValueError("Invalid login operation identifier")
        operation = self._request("GET", "login-attempts/" + operation_id)
        status = self._status(operation)
        if status.operation_id != operation_id:
            raise PermissionError("Native Weixin login operation changed")
        return status, operation

    def status(self, operation_id):
        status, _ = self._operation(operation_id)
        return status

    def confirmed_qr_subject(self, operation_id, *, read_token):
        """Resolve the subject of a completed native QR operation on this slot."""
        status, operation = self._operation(operation_id)
        result = operation.get("result")
        if (status.state != "succeeded" or not isinstance(result, dict)
                or result.get("method") != "approved_login"):
            return None
        account = self._account_status(read_token)
        subject = account.get("ownUsername")
        if account.get("authenticated") is not True or account.get("connection") != "online":
            return None
        if not isinstance(subject, str) or not 0 < len(subject) <= 256:
            raise ValueError("Native Weixin subject unavailable")
        return subject

    def cancel(self, operation_id):
        status, _ = self._operation(operation_id)
        if status.state in WEIXIN_LOGIN_TERMINAL_STATES:
            return status
        cancelled = self._status(self._request("POST", "login-attempts/" + operation_id + "/cancel"))
        if cancelled.operation_id != operation_id:
            raise PermissionError("Native Weixin login operation changed")
        return cancelled

    def qr_for_owner(self, operation_id):
        """Fetch the exact pending QR generation observed by the task owner."""
        status, operation = self._operation(operation_id)
        if status.state != "awaiting_scan":
            return None
        challenge = operation.get("result")
        if not isinstance(challenge, dict) or challenge.get("qrAvailable") is not True:
            return None
        generation = challenge.get("qrGeneration")
        if type(generation) is not int or not 1 <= generation < 2**64:
            raise ValueError("Invalid native Weixin QR generation")
        response = self._send(
            "GET", "login-attempts/" + operation_id + "/qr",
            params={"generation": generation}, stream=True,
        )
        try:
            if response.status_code in {404, 409}:
                return None
            response.raise_for_status()
            if response.headers.get("content-type", "").split(";", 1)[0] != "image/png":
                raise ValueError("Invalid native Weixin QR content type")
            image = bytearray()
            for chunk in response.iter_bytes(chunk_size=8192):
                image.extend(chunk)
                if len(image) > 256 * 1024:
                    raise ValueError("Native Weixin QR image exceeds the size limit")
            if not image.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid native Weixin QR image")
            return bytes(image)
        finally:
            response.close()

    def _request(self, method, route, **kwargs):
        response = self._send(method, route, **kwargs)
        try:
            response.raise_for_status()
            return response.json()
        finally:
            response.close()

    def _send(self, method, route, *, headers=None, stream=False, token=None, **kwargs):
        request = self._client.build_request(
            method, self._base + route if route else self._base.rstrip("/"),
            headers={**(headers or {}), "Authorization": "Bearer " + (token or self._login_token)},
            **kwargs,
        )
        request.headers.pop("cookie", None)
        return self._client.send(request, follow_redirects=False, stream=stream)

    def _status(self, result):
        if result.get("accountId") != self._account_id or result.get("kind") != "login":
            raise PermissionError("Native Weixin login is outside the bound account")
        operation_id, state = result.get("id"), result.get("state")
        if (not isinstance(operation_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", operation_id)
                or not isinstance(state, str) or not re.fullmatch(r"[a-z_]{1,40}", state)):
            raise ValueError("Invalid native Weixin login status")
        return LoginStatus(operation_id, state)

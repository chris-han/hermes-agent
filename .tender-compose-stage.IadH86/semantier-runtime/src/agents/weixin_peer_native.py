"""Bound personal-peer operations over the existing agent-wechat loopback API."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import re
from urllib.parse import quote, urlsplit

import httpx

from services.filex_binary_transfer import MAX_FILE_BYTES


@dataclass(frozen=True)
class WeixinPeerSend:
    account_id: str
    thread_id: str
    operation_id: str
    state: str
    message_id: str | None

    @property
    def delivery_state(self) -> str:
        """WeChat acceptance is not proof that the recipient read the message."""
        return "provider_accepted" if self.state in {"accepted", "available"} and self.message_id else self.state


class NativeWeixinPeer:
    """Client pinned to one verified direct peer; never a general account sender."""

    def __init__(self, client, origin, account_id, peer_id, *, read_token, send_token=None, new_peer_remark=None):
        url = urlsplit(origin)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}
                or url.username is not None or url.password is not None
                or url.path not in {"", "/"} or url.query or url.fragment):
            raise PermissionError("The Weixin daemon must use private loopback")
        if not account_id or account_id in {".", ".."} or not read_token:
            raise ValueError("A bound Weixin account and read credential are required")
        if (not peer_id or peer_id in {".", "..", "filehelper"}
                or peer_id.endswith("@chatroom")):
            raise ValueError("A direct personal Weixin peer is required")
        self._client = client
        self._base = origin.rstrip("/") + "/v1/accounts/" + quote(account_id, safe="") + "/"
        self.account_id = account_id
        self.peer_id = peer_id
        self._read_token = read_token
        self._send_token = send_token
        self._new_peer_remark = new_peer_remark

    def _request(self, method, route, *, send=False, missing=False, stream=False, **kwargs):
        token = self._send_token if send else self._read_token
        if not token:
            raise PermissionError("Weixin send permission is unavailable")
        headers = kwargs.pop("headers", {})
        request = self._client.build_request(
            method, self._base + route,
            headers={**headers, "Authorization": "Bearer " + token}, **kwargs,
        )
        request.headers.pop("cookie", None)
        response = self._client.send(request, stream=stream, follow_redirects=False)
        if missing and response.status_code == 404:
            response.close()
            return None
        if not response.is_success:
            response.close()
            response.raise_for_status()
        return response

    def thread(self):
        """Resolve the pinned direct destination, including an approved first chat."""
        encoded_peer = quote(self.peer_id, safe="")
        response = self._request(
            "GET", "threads/" + encoded_peer, missing=bool(self._new_peer_remark), timeout=25,
        )
        if response is None:
            contact = self._request("GET", "contacts/" + encoded_peer).json()
            remark = contact.get("remark")
            if (contact.get("id") != self.peer_id or contact.get("username") != self.peer_id
                    or contact.get("relation") != "friend" or not isinstance(remark, str)
                    or remark.strip().casefold() != self._new_peer_remark.strip().casefold()):
                raise PermissionError("Native Weixin contact is not the approved first-chat peer")
            return {"accountId": self.account_id, "id": self.peer_id, "peerId": self.peer_id,
                    "kind": "direct", "displayName": remark.strip()}
        result = response.json()
        if (result.get("accountId") != self.account_id or result.get("id") != self.peer_id
                or result.get("peerId") != self.peer_id or result.get("kind") != "direct"):
            raise PermissionError("Native Weixin chat is not the bound direct peer")
        return result

    def threads(self, *, cursor=None, limit=100):
        """Read one saved chat page, retaining coverage and continuation metadata."""
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 200:
            raise ValueError("Invalid native chat page size")
        params = {"limit": limit}
        if cursor is not None:
            if not isinstance(cursor, str) or not cursor:
                raise ValueError("Invalid native chat page cursor")
            params["cursor"] = cursor
        result = self._request("GET", "threads", params=params).json()
        items = result.get("items")
        if (not isinstance(items, list) or not isinstance(result.get("sourceGeneration"), str)
                or not isinstance(result.get("coverage"), dict)
                or result.get("nextCursor") is not None and not isinstance(result.get("nextCursor"), str)):
            raise ValueError("Invalid native Weixin chat page")
        return result

    def events(self, *, after):
        """Read a bounded native page; the caller journals before acknowledging."""
        if not isinstance(after, str) or not after.isascii() or not after.isdecimal():
            raise ValueError("A native event cursor is required")
        page = self._request("GET", "events", params={"after": after, "limit": 100}).json()
        items = page.get("items")
        if (not isinstance(items, list) or not isinstance(page.get("nextCursor"), str)):
            raise ValueError("Invalid native Weixin event page")
        return page

    def event_tail(self):
        """Capture the provider event boundary without exposing saved history."""
        page = self._request("GET", "events", params={"newest": "true", "limit": 1}).json()
        cursor = page.get("nextCursor")
        if not isinstance(cursor, str) or not re.fullmatch(r"0|[1-9][0-9]{0,18}", cursor):
            raise ValueError("Invalid native Weixin event cursor")
        return cursor

    def incoming_text(self, event):
        """Resolve one committed event for the bound peer into readable text."""
        if not isinstance(event, dict) or event.get("kind") != "message.committed":
            return None
        data = event.get("data")
        if not isinstance(data, dict) or data.get("threadId") != self.peer_id:
            return None
        message_id = data.get("messageId")
        if not isinstance(message_id, str) or not message_id or message_id in {".", ".."}:
            raise ValueError("A native Weixin message identity is required")
        result = self._request("GET", "messages/" + quote(message_id, safe="")).json()
        if (result.get("accountId"), result.get("threadId"), result.get("id")) != (
            self.account_id, self.peer_id, message_id,
        ):
            raise PermissionError("Native Weixin message differs from the bound event")
        quote_reply = result.get("type") == 49 and result.get("appMessageType") == 57
        if result.get("direction") != "incoming" or not (result.get("type") == 1 or quote_reply):
            return None
        if result.get("senderId") != self.peer_id:
            raise PermissionError("Incoming Weixin text is outside the bound peer")
        body = result.get("body")
        if not isinstance(body, str) or not body.strip() or len(body.encode("utf-8")) > 65536:
            return None
        created_at = result.get("createdAt")
        if created_at is not None:
            if not isinstance(created_at, str):
                raise ValueError("Invalid native Weixin message timestamp")
            instant = datetime.fromisoformat(created_at)
            if instant.tzinfo is None:
                raise ValueError("Native Weixin message timestamp requires a timezone")
            created_at = instant.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        reply = {"message_id": message_id, "text": body, "created_at": created_at}
        quoted = result.get("quote")
        if quote_reply and isinstance(quoted, dict) and quoted.get("direction") == "outgoing":
            parent = quoted.get("serverId")
            if isinstance(parent, str) and re.fullmatch(r"[1-9][0-9]{0,19}", parent):
                reply["quoted_outgoing_server_id"] = parent
        return reply

    def acknowledge(self, consumer, cursor):
        if not isinstance(consumer, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", consumer):
            raise ValueError("Invalid native event consumer")
        if not isinstance(cursor, str) or not cursor.isascii() or not cursor.isdecimal():
            raise ValueError("Invalid native event cursor")
        self._request(
            "POST", "consumers/" + quote(consumer, safe="") + "/ack",
            json={"cursor": cursor},
        )

    def send_text(self, text, idempotency_key):
        return self.send_text_to(self.peer_id, text, idempotency_key)

    def send_text_to(self, thread_id, text, idempotency_key):
        self._assert_peer(thread_id)
        self._require_send_token()
        if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 65536:
            raise ValueError("A bounded non-empty Weixin message is required")
        self._validate_key(idempotency_key)
        self.thread()
        result = self._request(
            "POST", "sends", send=True, headers={"Idempotency-Key": idempotency_key},
            json={"threadId": self.peer_id, "text": text},
        ).json()
        return self._send_result(result)

    def send_file(self, filename, content, idempotency_key):
        self._assert_peer(self.peer_id)
        self._require_send_token()
        if (not isinstance(filename, str) or not filename or "/" in filename or "\\" in filename
                or filename in {".", ".."}):
            raise ValueError("A safe attachment filename is required")
        if not isinstance(content, bytes) or not 0 < len(content) <= MAX_FILE_BYTES:
            raise ValueError("A bounded Weixin attachment is required")
        self._validate_key(idempotency_key)
        self.thread()
        digest = sha256(content).hexdigest()
        source = self._request("POST", "uploads", send=True, files={
            "file": (filename, content, "application/octet-stream"),
        }).json()
        if source.get("byteLength") != len(content) or source.get("sha256") != digest:
            raise RuntimeError("Native staged file differs from the selected bytes")
        result = self._request(
            "POST", "sends", send=True, headers={"Idempotency-Key": idempotency_key},
            json={"kind": "file", "sourceId": source["id"], "threadId": self.peer_id},
        ).json()
        return self._send_result(result)

    def lookup(self, idempotency_key):
        self._validate_key(idempotency_key)
        response = self._request(
            "GET", "sends/by-idempotency-key", send=True, missing=True,
            params={"key": idempotency_key},
        )
        return None if response is None else self._send_result(response.json())

    def _assert_peer(self, thread_id):
        if thread_id != self.peer_id:
            raise PermissionError("Native Weixin operation is outside the bound direct peer")

    def _require_send_token(self):
        if not self._send_token:
            raise PermissionError("Weixin send permission is unavailable")

    @staticmethod
    def _validate_key(key):
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", key):
            raise ValueError("A stable native send idempotency key is required")

    def _send_result(self, result):
        thread = result.get("destination", result.get("threadId"))
        if result.get("accountId") != self.account_id or thread != self.peer_id:
            raise PermissionError("Native Weixin send result is outside the bound direct peer")
        operation_id = result.get("id")
        state = result.get("state")
        message_id = result.get("serverId", result.get("serverMessageId"))
        if not isinstance(operation_id, str) or not operation_id or not isinstance(state, str):
            raise ValueError("Invalid native Weixin send status")
        if message_id is not None and (not isinstance(message_id, str) or not message_id or message_id == "0"):
            raise ValueError("Invalid native Weixin message receipt")
        return WeixinPeerSend(self.account_id, self.peer_id, operation_id, state, message_id)

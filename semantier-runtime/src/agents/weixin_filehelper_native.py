"""Constrained client for the existing agent-wechat PC daemon."""

from hashlib import sha256
from time import monotonic, sleep
from urllib.parse import quote, urlsplit

import httpx

from agents.weixin_filehelper_export import FilehelperSendReceipt
from agents.weixin_filehelper_import import (
    FILEHELPER_THREAD_ID, FilehelperAttachment, import_filehelper_attachment,
)
from services.filex_binary_transfer import MAX_FILE_BYTES


class NativeFilehelper:
    def __init__(self, client, origin, account_id, *, read_token, send_token=None):
        url = urlsplit(origin)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}
                or url.username is not None or url.password is not None
                or url.path not in {"", "/"} or url.query or url.fragment):
            raise ValueError("The Weixin daemon must use private loopback")
        if not account_id or account_id in {".", ".."} or not read_token:
            raise ValueError("A bound Weixin account and scoped read credential are required")
        self._client = client
        self._base = origin.rstrip("/") + "/v1/accounts/" + quote(account_id, safe="") + "/"
        self.account_id = account_id
        self._read_token = read_token
        self._send_token = send_token

    def _request(self, method, route, *, send=False, missing=False, stream=False, **kwargs):
        token = self._send_token if send else self._read_token
        if not token:
            raise PermissionError("Weixin send permission is unavailable")
        headers = kwargs.pop("headers", {})
        request = self._client.build_request(
            method, self._base + route,
            headers={**headers, "Authorization": "Bearer " + token},
            **kwargs,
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

    def events(self, *, after):
        """Read a bounded replay page. The daemon's expired-cursor error propagates."""
        page = self._request("GET", "events", params={"after": after, "limit": 100}).json()
        return page["items"]

    def acknowledge(self, consumer, cursor):
        self._request("POST", "consumers/" + quote(consumer, safe="") + "/ack", json={"cursor": cursor})

    def import_event(self, event, *, filex, inbox, consumer, is_export_echo, before_ack=None):
        cursor = event["cursor"]
        if not isinstance(cursor, str) or not cursor.isascii() or not cursor.isdecimal():
            raise ValueError("Invalid native event cursor")
        def finish():
            if before_ack is not None:
                before_ack(cursor)
            self.acknowledge(consumer, cursor)

        data = event["data"]
        if event["kind"] != "message.committed" or data.get("threadId") != FILEHELPER_THREAD_ID:
            finish()
            return None
        message_id = data["messageId"]
        route = "messages/" + quote(message_id, safe="")
        message = self._request("GET", route).json()
        if message["threadId"] != FILEHELPER_THREAD_ID or message["id"] != message_id:
            raise PermissionError("Native message differs from the File Transfer event")
        try:
            assets = self._request("GET", route + "/media").json()["items"]
        except httpx.HTTPStatusError as error:
            response = error.response
            if response.status_code != 409 or response.json().get("error", {}).get("code") != "unsupported_application_media":
                raise
            finish()
            return None
        attachments = [item for item in assets if item["kind"] == "file"]
        if not attachments:
            finish()
            return None
        if len(attachments) != 1:
            raise ValueError("File Transfer message has an ambiguous attachment")
        if is_export_echo(message.get("serverId")):
            finish()
            return None
        asset = attachments[0]
        if asset["accountId"] != self.account_id or asset["messageId"] != message_id:
            raise PermissionError("Attachment is outside the bound native message")
        advertised = asset.get("advertisedByteLength")
        if advertised is not None and not 0 < advertised <= MAX_FILE_BYTES:
            raise ValueError("Native attachment exceeds the bounded import size")
        asset_id = quote(asset["id"], safe="")
        if asset["state"] != "available":
            job = self._request("POST", route + "/media-transfers", json={
                "messageId": message_id, "assetId": asset["id"], "quality": "best",
            }).json()
            job_route = "jobs/" + quote(job["id"], safe="")
            deadline = monotonic() + 20
            while job["state"] in {"queued", "running"} and monotonic() < deadline:
                sleep(0.2)
                job = self._request("GET", job_route).json()
            if job["state"] != "available":
                raise RuntimeError("Native attachment download is unfinished or unavailable")
            asset = self._request("GET", "media/" + asset_id).json()

        if (asset["accountId"] != self.account_id or asset["messageId"] != message_id
                or asset["state"] != "available" or asset["kind"] != "file"):
            raise PermissionError("Native attachment scope changed during download")
        if advertised is not None and advertised != asset["byteLength"]:
            raise ValueError("Native attachment length differs from the advertised size")
        attachment = FilehelperAttachment(
            self.account_id, FILEHELPER_THREAD_ID, message_id, cursor,
            asset["filename"], asset["byteLength"], sha256_hex=asset["sha256"],
        )
        return import_filehelper_attachment(
            attachment, account_id=self.account_id, inbox=inbox, filex=filex,
            is_export_echo=lambda _: False,
            download=lambda _: self._download_bytes(asset_id, attachment.size),
            acknowledge=lambda _: finish(),
        )

    def _download_bytes(self, asset_id, expected_size):
        response = self._request(
            "GET", "media/" + asset_id + "/content", stream=True,
            headers={"Accept-Encoding": "identity"},
        )
        try:
            body = bytearray()
            for chunk in response.iter_bytes():
                if len(body) + len(chunk) > expected_size:
                    raise ValueError("Native attachment exceeds its verified length")
                body.extend(chunk)
            return bytes(body)
        finally:
            response.close()

    def send(self, account_id, thread, filename, data, key):
        if account_id != self.account_id or thread != FILEHELPER_THREAD_ID:
            raise PermissionError("Only the bound owner's File Transfer may receive this file")
        source = self._request("POST", "uploads", send=True, files={
            "file": (filename, data, "application/octet-stream"),
        }).json()
        if source["byteLength"] != len(data) or source["sha256"] != sha256(data).hexdigest():
            raise RuntimeError("Native staged file differs from the selected FileX bytes")
        job = self._request("POST", "sends", send=True, headers={"Idempotency-Key": key}, json={
            "kind": "file", "sourceId": source["id"], "threadId": FILEHELPER_THREAD_ID,
        }).json()
        return self._receipt(job)

    def lookup(self, account_id, key):
        if account_id != self.account_id:
            raise PermissionError("Native lookup is outside the bound account")
        response = self._request("GET", "sends/by-idempotency-key", send=True, missing=True, params={"key": key})
        return None if response is None else self._receipt(response.json())

    def _receipt(self, job):
        if (job["accountId"] != self.account_id or job["threadId"] != FILEHELPER_THREAD_ID
                or job["kind"] != "send"):
            raise PermissionError("Native job is outside the bound File Transfer")
        remote_id = job.get("serverMessageId")
        if job["state"] not in {"accepted", "available"} or not remote_id or remote_id == "0":
            return None
        return FilehelperSendReceipt(self.account_id, FILEHELPER_THREAD_ID, remote_id, job["id"])

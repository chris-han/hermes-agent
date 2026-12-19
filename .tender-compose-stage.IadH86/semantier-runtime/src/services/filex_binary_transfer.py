"""Binary transport through the existing personal FileX engine facade."""

from hashlib import sha256
import re
from time import monotonic, sleep
from urllib.parse import urlsplit

import httpx

MAX_FILE_BYTES = 32 * 1024 * 1024


class FilexBinaryTransfer:
    def __init__(self, client: httpx.Client, origin: str, token: str, root: str, *, native_engine: bool = False):
        url = urlsplit(origin)
        loopback = url.hostname in {"127.0.0.1", "::1", "localhost"}
        if (
            not url.hostname
            or not (url.scheme == "https" or url.scheme == "http" and loopback)
            or url.path not in {"", "/"}
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Expected a private loopback or HTTPS Runtime origin")
        if not re.fullmatch(r"ws-[A-Za-z0-9_-]+://", root) or not token:
            raise ValueError("Expected the current personal FileX binding")
        if native_engine and (url.scheme != "http" or not loopback):
            raise ValueError("Native FileX engine must use private loopback")
        self._client = client
        prefix = "" if native_engine else "/api/file-sync/engine"
        self._base = origin.rstrip("/") + prefix + "/api/files/"
        self._token = token
        self._root = root

    def _request(self, method: str, endpoint: str, *, stream: bool = False, **kwargs):
        headers = kwargs.pop("headers", {})
        request = self._client.build_request(
            method, self._base + endpoint,
            headers={**headers, "Authorization": "Bearer " + self._token},
            **kwargs,
        )
        request.headers.pop("cookie", None)
        return self._client.send(request, stream=stream, follow_redirects=False)

    def _path(self, path: str) -> str:
        if any(not part or part in {".", ".."} for part in path.split("/")) or any(
            character in path for character in ("\\", ":", "\x00")
        ):
            raise ValueError("Expected a relative FileX file path")
        return self._root + path

    def verify_binding(self) -> None:
        """Verify current owner access without reading files or changing state."""
        response = self._request("GET", "manager", params={"action": "space", "path": self._root})
        try:
            response.raise_for_status()
        finally:
            response.close()

    def read_bytes(self, path: str) -> bytes | None:
        response = self._request(
            "GET", "manager", stream=True,
            params={"action": "download", "path": self._path(path)},
            headers={"Range": "bytes=0-", "Accept-Encoding": "identity"},
        )
        try:
            if response.status_code == 404:
                return None
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > MAX_FILE_BYTES:
                    raise ValueError("File exceeds the bounded transfer size")
            return bytes(body)
        finally:
            response.close()

    def import_bytes(self, path: str, content: bytes) -> bool:
        """Commit without overwrite and require exact readback before reporting success."""
        if not 0 < len(content) <= MAX_FILE_BYTES:
            raise ValueError("File exceeds the bounded transfer size or is empty")
        existing = self.read_bytes(path)
        if existing is not None:
            if existing != content:
                raise FileExistsError("FileX path already contains different bytes")
            return False

        directory, _, name = path.rpartition("/")
        response = self._request("POST", "upload/begin", json={
            "path": self._root + directory,
            "name": name,
            "size": len(content),
            "hash": "sha256:" + sha256(content).hexdigest(),
        })
        response.raise_for_status()
        upload = response.json()
        upload_id = upload.get("id")
        chunk_size = upload.get("chunk_size")
        if (
            not isinstance(upload_id, str) or re.fullmatch(r"[A-Za-z0-9_-]+", upload_id) is None
            or type(chunk_size) is not int or chunk_size <= 0 or upload.get("offset") != 0
        ):
            raise RuntimeError("Invalid FileX upload reservation")

        endpoint = "upload/" + upload_id
        for start in range(0, len(content), chunk_size):
            chunk = content[start:start + chunk_size]
            end = start + len(chunk)
            response = self._request("PUT", endpoint, content=chunk, headers={
                "Content-Type": "application/octet-stream",
                "Content-Range": f"bytes {start}-{end - 1}/{len(content)}",
            })
            response.raise_for_status()
            if response.json().get("offset") != end:
                raise RuntimeError("FileX did not acknowledge the uploaded chunk")

        committed = self._request("POST", endpoint + "/commit", params={"expect": "none"})
        if committed.status_code in {409, 412} and self.read_bytes(path) == content:
            return False
        committed.raise_for_status()
        result = committed.json()
        if result.get("path") != path:
            raise RuntimeError("FileX committed an unexpected path")
        deadline = monotonic() + 20
        while True:
            readback = self.read_bytes(path)
            if readback == content:
                return True
            if readback is not None or not result.get("op_id") or monotonic() >= deadline:
                raise RuntimeError("FileX committed bytes could not be verified")
            sleep(0.2)

    def delete(self, path: str) -> bool:
        """Move one exact file into FileX trash and require live-path absence."""
        directory,_,name=path.rpartition('/')
        response = self._request("POST", "manager", params={"action": "delete"}, json={
            "path": self._root+directory, "items": [{"path": self._path(path)}],
        })
        existed = response.status_code not in {404,410}
        if existed: response.raise_for_status()
        response.close()
        if self.read_bytes(path) is not None:
            raise RuntimeError("FileX deleted bytes remain readable")
        return existed

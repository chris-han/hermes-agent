"""Private transport for a current-owner Wingman read under a separate host UID."""

import asyncio
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import socket
import struct

from .sessiondb_dev_history_worker import _PACKET_LIMIT

_logger = logging.getLogger(__name__)

RUNTIME_UID = 24002
BROKER_UID = 24006
HISTORY_UID = 12345
SOCKET_ENV = "SEMANTIER_WINMAN_HISTORY_SOCKET"
_REQUEST_LIMIT = _PACKET_LIMIT + 1024
_RESPONSE_LIMIT = 8 * 1024 * 1024


def _peer_uid(writer):
    peer = writer.get_extra_info("socket")
    return struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]


async def request_history(path, packet, session_id, *, roster, params=None):
    async with asyncio.timeout(45):
        reader, writer = await asyncio.open_unix_connection(path, limit=_RESPONSE_LIMIT + 1)
        try:
            if _peer_uid(writer) != BROKER_UID:
                raise PermissionError("independent history supervisor required")
            request = {"packet": json.loads(packet), "session_id": session_id, "roster": roster}
            if params is not None:
                request["params"] = params
            writer.write(json.dumps(request).encode() + b"\n")
            await writer.drain()
            reply = await reader.readline()
            if not reply or len(reply) > _RESPONSE_LIMIT:
                raise RuntimeError("protected history supervisor did not complete")
            return json.loads(reply)["payload"]
        finally:
            writer.close()


def _history_params(request):
    packet, session, roster = request["packet"], request["session_id"], request["roster"]
    scope = packet["scope"]
    if (not isinstance(scope, list) or len(scope) != 3
            or not all(isinstance(part, str) and part for part in scope)
            or packet["parent_uid"] != BROKER_UID or packet["worker_uid"] != HISTORY_UID
            or not isinstance(session, str) or type(roster) is not bool):
        raise PermissionError("invalid history scope")
    owner = packet.get("winman_owner")
    if scope[2].startswith("winman-native-"):
        if (not isinstance(owner, str) or not owner or scope[2] != "winman-native-" + owner
                or "params" in request or (roster and session != "Bot Chat")
                or (not roster and not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", session))):
            raise PermissionError("invalid Wingman history command")
        return {"roster": "1"} if roster else None

    params = request.get("params")
    prefix = scope[1] + ":"
    if ("winman_owner" in packet or roster or not session.startswith(prefix)
            or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", session[len(prefix):])
            or not isinstance(params, dict)
            or set(params) not in ({"limit", "offset", "order"}, {"limit", "offset", "order", "after_id"})
            or any(not isinstance(value, str) for value in params.values())
            or not re.fullmatch(r"[0-9]{1,3}", params["limit"]) or int(params["limit"]) > 500
            or params["order"] not in ("oldest", "latest")
            or not re.fullmatch(r"[0-9]{1,19}", params["offset"])
            or ("after_id" in params and (params["order"] != "oldest" or int(params["offset"])
                                         or not re.fullmatch(r"[0-9]{1,19}", params["after_id"])))):
        raise PermissionError("invalid Main history command")
    return params


async def _handle(reader, writer):
    from functools import partial
    from .sessiondb_dev_history_dispatch import (
        history_listener_payload, launch_history_worker, supervised_history_listener,
    )

    stage = "request"
    try:
        if _peer_uid(writer) != RUNTIME_UID:
            return
        async with asyncio.timeout(40):
            frame = await reader.readline()
            if not frame.endswith(b"\n") or len(frame) > _REQUEST_LIMIT:
                return
            request = json.loads(frame)
            required = {"packet", "session_id", "roster"}
            if not isinstance(request, dict) or set(request) not in (required, required | {"params"}):
                return
            params = _history_params(request)
            packet, session = request["packet"], request["session_id"]
            encoded = json.dumps(packet).encode() + b"\n"
            if len(encoded) > _PACKET_LIMIT:
                return
            async def read_history():
                nonlocal stage
                stage = "worker_start"
                async with supervised_history_listener(
                    encoded, partial(launch_history_worker, worker_uid=HISTORY_UID),
                ) as port:
                    stage = "snapshot_read"
                    result = await history_listener_payload(port, packet["key"], session, params)
                    stage = "worker_exit"
                return result

            operation = asyncio.create_task(read_history())
            peer_closed = asyncio.create_task(reader.read(1))
            try:
                finished, _ = await asyncio.wait((operation, peer_closed), return_when=asyncio.FIRST_COMPLETED)
                if peer_closed in finished:
                    return
                payload = await operation
            finally:
                operation.cancel()
                peer_closed.cancel()
                await asyncio.gather(operation, peer_closed, return_exceptions=True)
            stage = "reply"
            reply = json.dumps({"payload": payload}).encode() + b"\n"
            if len(reply) <= _RESPONSE_LIMIT:
                writer.write(reply)
                await writer.drain()
    except (OSError, TimeoutError, ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError) as error:
        _logger.warning("Confined history request failed stage=%s category=%s", stage, type(error).__name__)
    finally:
        writer.close()


async def serve(path):
    if os.getresuid() != (BROKER_UID,) * 3 or not path.is_absolute():
        raise PermissionError("independent history supervisor identity required")
    if Path("/proc/self/attr/current").read_text().strip() != "semantier-winman-worker-v1 (enforce)":
        raise PermissionError("history supervisor AppArmor profile required")
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    if (status["NoNewPrivs"].strip() != "1" or status["Seccomp"].strip() != "2"
            or any(int(status[key], 16) for key in ("CapEff", "CapPrm", "CapBnd", "CapAmb"))
            or any("DSN" in key or "DATABASE_URL" in key for key in os.environ)):
        raise PermissionError("confined history supervisor required")
    parent = path.parent.stat()
    if parent.st_uid != BROKER_UID or parent.st_mode & 0o022:
        raise PermissionError("history socket directory must be supervisor-controlled")
    lock = os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_socket():
            path.unlink()
        server = await asyncio.start_unix_server(_handle, path, limit=_REQUEST_LIMIT + 1)
        try:
            path.chmod(0o666)  # Both ends authenticate the Linux peer UID.
            async with server:
                await server.serve_forever()
        finally:
            path.unlink(missing_ok=True)
    finally:
        os.close(lock)


if __name__ == "__main__":
    asyncio.run(serve(Path(os.environ[SOCKET_ENV])))

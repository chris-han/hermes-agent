"""Lease a FileX Workspace binding to a signed session or current managed task."""

import asyncio
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import select
import stat
import struct
import threading
from uuid import NAMESPACE_URL, uuid5


CONTROL = Path("/run/filex-control")
APPLICATION_SOCKET = CONTROL / "application" / "lease.sock"
HOST_SOCKET = CONTROL / "host" / "lease.sock"
EXPORTS = Path("/app/filex-mounts")
APPLICATION_UID = 24002
AGENT_UID = 24005
READY = b"ready\n"


def _peer_uid(connection):
    return struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]


def _key(user_id):
    return "ws-" + uuid5(NAMESPACE_URL, "semantier-filex:" + user_id).hex


def _connect(path, packet, *, peer_uid=None, timeout=30):
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.settimeout(timeout)
        client.connect(str(path))
        if peer_uid is not None and _peer_uid(client) != peer_uid:
            raise PermissionError("Unexpected FileX mount peer")
        client.sendall(json.dumps(packet).encode() + b"\n")
        with client.makefile("rb") as response:
            if response.readline(len(READY) + 1) != READY:
                raise RuntimeError("FileX mount lease unavailable")
        return client
    except BaseException:
        client.close()
        raise


def revoke_workspace_mount(user_id, token):
    with _connect(HOST_SOCKET, {"key": _key(user_id), "revoke": sha256(token.encode("ascii")).hexdigest()}):
        pass


def _acquire(service, token, user_id, workspace_id):
    from agents.auth_session import _context_from_identity_payload, decode_vt_session_token

    payload = decode_vt_session_token(token)
    if payload is None:
        raise PermissionError("Current signed FileX Workspace session required")
    context = _context_from_identity_payload(payload, check_session=True)
    if (not context.authenticated or context.membership_status != "active"
            or (user_id, workspace_id) != (context.user_id, context.workspace_id)):
        raise PermissionError("FileX Workspace mount scope changed")
    return _open_workspace_export(service, context)


def _open_workspace_export(service, context, *, duration_seconds=None):
    key = _key(context.user_id)
    # Keep lookup and handoff ordered with binding revoke/rotation.
    with service.store.transaction(context) as connection:
        binding = service.store.get(context, connection)
        if binding["remote_root"] != key + "://":
            raise PermissionError("FileX Workspace remote changed")
        packet = {"key": key, "token": binding["token"]}
        if duration_seconds is not None:
            packet["duration_seconds"] = duration_seconds
        return _connect(HOST_SOCKET, packet)


def _validate_work(packet):
    from agents.corework_execution import scheduler_storage
    from agents.durable_responsibility import ResponsibilityClaim
    from services.core_scheduled_work_service import live_context
    from services.core_work_service import CoreWorkService, lock

    fields = {"user_id", "workspace_id", "workspace_slug", "organization_id",
              "work_id", "run_id", "claim"}
    if set(packet) != fields or any(
        not isinstance(packet[key], str) or not 0 < len(packet[key]) <= 256
        for key in fields - {"claim"}
    ):
        raise ValueError("Invalid managed FileX mount request")
    claim_fields = {"responsibility_id", "owner_id", "lease_epoch", "lease_expires_at", "checkpoint_version"}
    raw = packet["claim"]
    if (not isinstance(raw, dict) or set(raw) != claim_fields
            or any(type(raw[key]) is not int or raw[key] < 0 for key in ("lease_epoch", "checkpoint_version"))
            or any(not isinstance(raw[key], str) or not 0 < len(raw[key]) <= 256
                   for key in ("responsibility_id", "owner_id", "lease_expires_at"))):
        raise ValueError("Invalid managed FileX mount claim")
    scope = {key: packet[key] for key in ("user_id", "workspace_id", "workspace_slug", "organization_id")}
    context = live_context(scope, hosted=True)
    if any(getattr(context, key) != value for key, value in scope.items()):
        raise PermissionError("Managed FileX workspace authority changed")
    with scheduler_storage(context, workspace=True), lock(context, packet["work_id"]):
        row = CoreWorkService().validate_execution(
            context, packet["work_id"], claim=ResponsibilityClaim(**raw), run_id=packet["run_id"],
        )
        if row["input"].get("connector") != "weixin_pc" or not row["input"].get("native_origin"):
            raise PermissionError("Managed FileX export requires an assigned Wingman WeChat task")
    return context


def _work_socket_timeout():
    from agents.weixin_pc_connection import WEIXIN_RUN_TIMEOUT_SECONDS

    # The mount is already open during the Worker launch-time authorization.
    return WEIXIN_RUN_TIMEOUT_SECONDS + 90 + 5


def _acquire_work(service, packet):
    return _open_workspace_export(
        service, _validate_work(packet), duration_seconds=_work_socket_timeout() + 10,
    )


async def _serve(service, reader, writer):
    from fastapi import HTTPException

    lease = None
    try:
        if _peer_uid(writer.get_extra_info("socket")) != AGENT_UID:
            return
        async with asyncio.timeout(2):
            packet = json.loads(await reader.readline())
        if not isinstance(packet, dict):
            return
        is_work = "claim" in packet
        if is_work:
            lease = await asyncio.to_thread(_acquire_work, service, packet)
            await asyncio.to_thread(_validate_work, packet)
        else:
            if (set(packet) != {"token", "user", "workspace"}
                    or any(not isinstance(value, str) or not 0 < len(value) <= 8192 for value in packet.values())):
                return
            lease = await asyncio.to_thread(_acquire, service, packet["token"], packet["user"], packet["workspace"])
        writer.write(READY)
        await writer.drain()
        async with asyncio.timeout(_work_socket_timeout() if is_work else 90):
            if not is_work:
                await reader.read(1)
            else:
                while True:
                    try:
                        await asyncio.wait_for(reader.read(1), timeout=2)
                        break
                    except TimeoutError:
                        if select.select([lease], [], [], 0)[0]:
                            return
                        await asyncio.to_thread(_validate_work, packet)
    except (OSError, HTTPException, RuntimeError, ValueError, KeyError):
        return
    finally:
        if lease is not None:
            lease.close()
        writer.close()
        await writer.wait_closed()


async def listen(service):
    if APPLICATION_SOCKET.exists() or APPLICATION_SOCKET.is_symlink():
        info = APPLICATION_SOCKET.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
            raise RuntimeError("Unexpected FileX lease socket owner")
        APPLICATION_SOCKET.unlink()
    listener = await asyncio.start_unix_server(
        lambda reader, writer: _serve(service, reader, writer),
        path=APPLICATION_SOCKET, limit=12288,
    )
    APPLICATION_SOCKET.chmod(0o666)  # Admission also requires Linux peer UID and the current signed scope.
    return listener


def is_filex_mount(path):
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields, filesystem = line.split(" - ", 1)
        fields = fields.split()
        if fields[4] == str(path):
            return (filesystem.split()[:2] == ["fuse.filex", "filex"]
                    and "rw" in fields[5].split(","))
    return False


@contextmanager
def workspace_mount(boundary, token):
    if os.environ.get("SEMANTIER_FILEX_HOSTED_VFS") != "1":
        yield None
        return
    if not isinstance(token, str) or not token:
        raise PermissionError("Signed Workspace mount session required")
    key = _key(boundary.user_id)
    path = EXPORTS / key
    if re.fullmatch(r"[A-Za-z0-9_.-]+", boundary.paths.hermes_home.name) is None:
        raise PermissionError("Invalid hosted Workspace path")
    with _connect(APPLICATION_SOCKET, {
        "token": token, "user": boundary.user_id, "workspace": boundary.workspace_id,
    }, peer_uid=APPLICATION_UID):
        if not is_filex_mount(path):
            raise RuntimeError("FileX Workspace mount is unavailable")
        yield path, boundary.paths.hermes_home / "synced-files"


@contextmanager
def managed_work_mount(context, work_id, run_id, claim, *, cancelled):
    """Provide only the existing FileX export while the task claim is live."""
    if os.environ.get("SEMANTIER_FILEX_HOSTED_VFS") != "1":
        yield None
        return
    packet = {key: getattr(context, key) for key in ("user_id", "workspace_id", "workspace_slug", "organization_id")}
    packet.update(work_id=work_id, run_id=run_id, claim=asdict(claim))
    path = EXPORTS / _key(context.user_id)
    deadline = datetime.fromisoformat(claim.lease_expires_at.replace("Z", "+00:00"))
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    if cancelled.is_set() or remaining <= 0:
        raise PermissionError("Current managed FileX task claim required")
    # Application verifies the task claim before and after opening the host export.
    with _connect(APPLICATION_SOCKET, packet, peer_uid=APPLICATION_UID, timeout=min(90, remaining)) as lease:
        if not is_filex_mount(path):
            raise RuntimeError("FileX Workspace mount is unavailable")
        finished = threading.Event()

        def observe():
            while not finished.is_set():
                ready, _, _ = select.select([lease], [], [], .25)
                if ready:
                    if not finished.is_set():
                        cancelled.set()
                    return

        watcher = threading.Thread(target=observe, daemon=True)
        watcher.start()
        try:
            yield path, context.workspace_root / "synced-files"
        finally:
            finished.set()
            watcher.join()


def read_mounted_file(root, relative):
    """Read one bounded regular file under the acquired export without symlink traversal."""
    from contextlib import ExitStack
    from services.filex_binary_transfer import MAX_FILE_BYTES

    parts = relative.split("/")
    if any(not part or part in {".", ".."} or "\\" in part or ":" in part or "\0" in part for part in parts):
        raise ValueError("Exact relative FileX file required")
    directory_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    try:
        with ExitStack() as descriptors:
            directory = os.open(root, directory_flags)
            descriptors.callback(os.close, directory)
            for part in parts[:-1]:
                directory = os.open(part, directory_flags, dir_fd=directory)
                descriptors.callback(os.close, directory)
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, "rb") as source:
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    raise ValueError("A regular FileX file is required")
                payload = source.read(MAX_FILE_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(payload) > MAX_FILE_BYTES:
        raise ValueError("File exceeds the bounded transfer size")
    return payload

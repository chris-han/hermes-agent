"""Parent-side handoff to a supervised DEVELOPMENT history worker."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
import json
import os
from pathlib import Path
import secrets
import sys

from .sessiondb_dev_history_worker import _PACKET_LIMIT


@contextmanager
def history_snapshot_packet(selected, *, worker_uid, supervisor_uid):
    """Lease the independently verified reader snapshot across a supervised read."""
    pair = selected._history_role_pair
    if not selected.read_only or not pair or selected._expected_role != pair[1]:
        raise PermissionError("independent history reader required")
    if type(worker_uid) is not int or worker_uid <= 0 or worker_uid == supervisor_uid:
        raise PermissionError("independent history worker identity required")
    key = secrets.token_hex(24)
    packet = dict(
        dsn=selected._dsn, scope=selected.scope.identity,
        home=str(Path("/tmp") / selected.scope.workspace_id),
        role=selected._expected_role, database=selected._expected_database,
        key=key, worker_uid=worker_uid, parent_uid=supervisor_uid, role_pair=pair,
    )
    owner = selected._bound_user
    if owner and selected.scope.source_store_id == "winman-native-" + owner:
        packet["winman_owner"] = owner
    with selected._transaction(read_only=True, repeatable_read=True) as conn:
        capture = conn.execute(
            "SELECT pg_catalog.pg_export_snapshot() AS snapshot, "
            "pg_catalog.to_regrole(pg_catalog.quote_ident(current_user))::oid AS role_oid",
        ).fetchone()
        snapshot, role_oid = capture["snapshot"], capture["role_oid"]
        encoded = (json.dumps({**packet, "snapshot": snapshot, "role_oid": role_oid}) + "\n").encode()
        if len(encoded) > _PACKET_LIMIT:
            raise ValueError("history worker packet too large")
        yield encoded, key, snapshot, role_oid


@asynccontextmanager
async def supervised_history_listener(encoded, launch_worker):
    """Deliver one sealed frame and reap the listener before relinquishing it."""
    async with launch_worker() as process:
        try:
            async with asyncio.timeout(15):
                process.stdin.write(encoded)
                await process.stdin.drain()
                ready = await process.stdout.readuntil(b"\n")
                if not 2 <= len(ready) <= 6 or not ready[:-1].isdigit():
                    raise RuntimeError("invalid history worker readiness")
                port = int(ready)
                if not 1 <= port <= 65535:
                    raise RuntimeError("invalid history worker port")
            yield port
        finally:
            process.stdin.close()
        if await asyncio.wait_for(process.wait(), timeout=15) != 0:
            raise RuntimeError("history worker failed")


@asynccontextmanager
async def open_history_listener(selected, launch_worker, *, worker_uid):
    """Keep the current selection leased until the supervisor has reaped its worker."""
    with history_snapshot_packet(selected, worker_uid=worker_uid, supervisor_uid=os.geteuid()) as packet:
        encoded, key, snapshot, role_oid = packet
        async with supervised_history_listener(encoded, launch_worker) as port:
            yield port, key, snapshot, role_oid


@asynccontextmanager
async def launch_history_worker(*, worker_uid):
    """Start the Runtime worker with private mounts and process namespace."""
    from .task_process_boundary import isolated_command

    source = Path(__file__).resolve().parents[2]
    runtime_source = source / "src"
    hermes_source = source / "hermes-agent"
    command = isolated_command(
        [sys.executable, "-B", "-m", "agents.sessiondb_dev_history_worker"],
        writable=(),
        readonly=(sys.prefix, runtime_source, hermes_source),
        cwd="/tmp",
        isolated_uid=worker_uid,
    )
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, limit=16,
        env={"HOME": "/tmp", "PATH": os.defpath, "PYTHONPATH": os.pathsep.join(
            (str(runtime_source), str(hermes_source)),
        )},
    )
    try:
        yield process
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()


class WorkspaceHistoryClientDisconnected(Exception):
    """The Workspace relay closed its request during the history exchange."""


async def _read_until_disconnect(exchange, disconnected):
    exchange = asyncio.create_task(exchange)
    watcher = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait((exchange, watcher), return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            watcher.result()
            raise WorkspaceHistoryClientDisconnected
        return exchange.result()
    finally:
        for task in (exchange, watcher):
            task.cancel()
        await asyncio.gather(exchange, watcher, return_exceptions=True)


async def read_workspace_history(context, selected, session_id, *, limit, offset, latest, after_id,
                                 disconnected=None):
    """Fetch the exact authorized messages without opening a writer in the worker."""
    params = {"limit": str(limit), "offset": str(offset), "order": "latest" if latest else "oldest"}
    if after_id is not None:
        params["after_id"] = str(after_id)
    return await _read_history(context, selected, session_id, params=params, disconnected=disconnected)


async def read_wingman_history(context, selected, session_id):
    """Fetch the protected profile's canonical Bot Chat snapshot."""
    return await _read_history(context, selected, session_id, wingman=True)


async def read_wingman_profile(context, selected):
    """Discover the canonical chat without starting a live profile."""
    return await _read_history(context, selected, selected.CANONICAL_BOT_CHAT_TITLE,
                               params={"roster": "1"}, wingman=True, roster=True)


async def history_listener_payload(port, key, session_id, params):
    from aiohttp import ClientSession, ClientTimeout
    from yarl import URL

    async with ClientSession(timeout=ClientTimeout(total=10)) as client:
        url = URL.build(scheme="http", host="127.0.0.1", port=port,
                        path=f"/api/sessions/{session_id}/messages")
        async with client.get(url, params=params, headers={"Authorization": f"Bearer {key}"},
                              allow_redirects=False) as response:
            if response.status == 404:
                return None
            if response.status != 200:
                raise PermissionError("scoped history listener unavailable")
            return await response.json()


@asynccontextmanager
async def _history_snapshot(selected, session_id, *, params, wingman, roster, snapshot_check=None, disconnected=None):
    from functools import partial
    from .sessiondb_dev_history_broker import BROKER_UID, HISTORY_UID, SOCKET_ENV, request_history

    path = os.getenv(SOCKET_ENV)
    if path:
        with history_snapshot_packet(selected, worker_uid=HISTORY_UID, supervisor_uid=BROKER_UID) as packet:
            encoded, _, snapshot, role_oid = packet
            broker_read = request_history(path, encoded, session_id, roster=roster,
                                          params=None if wingman else params)
            if disconnected is not None:
                broker_read = _read_until_disconnect(broker_read, disconnected)
            continuation_role = None
            if snapshot_check is None:
                payload = await broker_read
            else:
                # Drain both operations before releasing the exported snapshot,
                # even when the broker fails or its caller is cancelled.
                pending = asyncio.gather(broker_read, asyncio.to_thread(snapshot_check, snapshot),
                                         return_exceptions=True)
                cancelled = False
                while not pending.done():
                    try:
                        await asyncio.shield(pending)
                    except asyncio.CancelledError:
                        cancelled = True
                if cancelled:
                    raise asyncio.CancelledError
                payload, continuation_role = pending.result()
                if isinstance(payload, BaseException):
                    raise payload
                if payload is not None and isinstance(continuation_role, BaseException):
                    raise continuation_role
            yield payload, snapshot, role_oid, continuation_role
        return
    uid = 12345 if os.geteuid() != 12345 else 12346
    launch = partial(launch_history_worker, worker_uid=uid)
    async with open_history_listener(selected, launch, worker_uid=uid) as (port, key, snapshot, role_oid):
        yield await history_listener_payload(port, key, session_id, params), snapshot, role_oid, None


async def _read_history(context, selected, session_id, *, params=None, wingman=False, roster=False,
                        disconnected=None):
    from .sessiondb_dev_execution import require_no_pending_api_continuation
    from .sessiondb_principal import VerifiedPostgreSQLSessionDB

    def check_snapshot(snapshot):
        return require_no_pending_api_continuation(context, selected, session_id, snapshot=snapshot)

    async with _history_snapshot(selected, session_id, params=params, wingman=wingman, roster=roster,
                                 snapshot_check=None if wingman else check_snapshot,
                                 disconnected=disconnected) as readback:
        payload, snapshot, role_oid, continuation_role = readback
        if payload is None:
            return None
        if wingman:
            lineage = payload.pop("lineage", None)
            canonical = payload.get("canonical_session", {})
            if (not isinstance(lineage, list)
                    or any(not isinstance(item, str) or not item for item in lineage)
                    or (lineage and (not isinstance(canonical, dict) or canonical.get("id") != lineage[0]
                                     or canonical.get("resolved_id") != lineage[-1]))
                    or (not lineage and canonical is not None)):
                raise PermissionError("scoped Wingman listener returned invalid data")
            result = {
                "bot_id": "bot_" + selected.home.name.removeprefix("winman-"),
                "native_profile_id": str(selected.home),
            }
            if roster:
                result["profile"] = {"name": selected.home.name, "path": str(selected.home),
                                     "canonical_session": canonical}
                result["bot_mode_protocol"] = False
            else:
                if (not lineage or session_id not in (lineage[0], lineage[-1])
                        or payload.get("session_id") != lineage[-1]
                        or not isinstance(payload.get("display_messages"), list)):
                    raise PermissionError("scoped Wingman listener returned invalid data")
                result.update(payload)
        else:
            if payload.get("session_id") != session_id or not isinstance(payload.get("data"), list):
                raise PermissionError("scoped history listener returned invalid data")
            lineage = session_id
            result = payload["data"]
        if continuation_role is None:
            continuation_role = await asyncio.to_thread(
                require_no_pending_api_continuation, context, selected, lineage, snapshot=snapshot,
            )
        current_continuation_role = await asyncio.to_thread(
            require_no_pending_api_continuation, context, selected, lineage,
        )
        if current_continuation_role != continuation_role:
            raise PermissionError("scoped continuation principal changed")
        # A transcript snapshot can predate newly granted catalog privileges.
        # Verify the same login against the current catalog while the outer
        # authorization lease is still held. Do not reacquire that lease.
        with VerifiedPostgreSQLSessionDB(
            selected._dsn, selected.scope, home=selected.home, expected_role=selected._expected_role,
            expected_database=selected._expected_database, require_development_genesis=True,
            read_only=True, history_role_pair=selected._history_role_pair, expected_role_oid=role_oid,
        ):
            return result

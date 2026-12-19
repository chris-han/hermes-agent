"""Private bootstrap for an isolated DEVELOPMENT history listener."""

import asyncio
import hmac
import json
import os
from pathlib import Path
import re
import sys


_PACKET_LIMIT = 16_384
_WORKER_LIFETIME_S = 30


def _read_packet():
    if any(name.removeprefix("_HERMES_FORCE_").upper().startswith("SEMANTIER_SESSIONDB_DEV_")
           or name.removeprefix("_HERMES_FORCE_").upper() in {"HERMES_DATABASE_URL", "SEMANTIER_DATABASE_URL"}
           for name in os.environ):
        raise PermissionError("unexpected inherited database configuration")
    line = sys.stdin.buffer.readline(_PACKET_LIMIT + 1)
    if len(line) > _PACKET_LIMIT or not line.endswith(b"\n"):
        raise ValueError("invalid history worker packet")
    packet = json.loads(line)
    expected = {"dsn", "scope", "home", "role", "database", "key", "worker_uid", "parent_uid", "role_pair", "snapshot", "role_oid"}
    if not isinstance(packet, dict) or not set(packet) in (expected, expected | {"winman_owner"}):
        raise ValueError("invalid history worker packet")
    uid, parent_uid = packet["worker_uid"], packet["parent_uid"]
    if (type(uid) is not int or type(parent_uid) is not int or uid <= 0 or uid == parent_uid
            or os.geteuid() != uid or os.getegid() != uid):
        raise PermissionError("independent history worker identity required")
    pair = packet["role_pair"]
    if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
            or any(not isinstance(role, str) or not role for role in pair)
            or packet["role"] != pair[1]):
        raise PermissionError("independent history reader required")
    if not isinstance(packet["key"], str) or not re.fullmatch(r"[0-9a-f]{48}", packet["key"]):
        raise ValueError("invalid history listener key")
    if not isinstance(packet["snapshot"], str) or not packet["snapshot"]:
        raise ValueError("invalid history snapshot")
    if type(packet["role_oid"]) is not int or packet["role_oid"] <= 0:
        raise ValueError("invalid history reader identity")
    return packet


async def _serve(packet, ready):
    from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB
    from aiohttp import web
    from hermes_constants import set_hermes_home_override, reset_hermes_home_override
    from hermes_state_postgresql import SessionScope

    async def read_snapshot(read):
        def run():
            with db.history_read_batch():
                return read()
        return await asyncio.to_thread(run)

    async def read_main(request):
        session_id = request.match_info["session_id"]
        query = request.query
        order = query.get("order", "latest" if "limit" not in query else "oldest")
        try:
            limit = min(500, int(query.get("limit", "500")))
            offset = int(query.get("offset", "0"))
            after = int(query["after_id"]) if "after_id" in query else None
        except ValueError:
            raise web.HTTPBadRequest() from None
        if (order not in ("oldest", "latest") or limit < 0 or offset < 0
                or (after is not None and (after < 0 or offset or order != "oldest"))):
            raise web.HTTPBadRequest()

        def read():
            if db.development_session_creation_pending(session_id) or not db.get_session(session_id):
                return None
            return db.get_messages(session_id, limit=limit, offset=offset, latest=order == "latest",
                                   include_ancestors=False, **({"after_id": after} if after is not None else {}))

        messages = await read_snapshot(read)
        if messages is None:
            raise web.HTTPNotFound()
        fields = (
            "id", "message_id", "message_sequence", "role", "content", "timestamp",
            "tool_calls", "tool_call_id", "tool_name", "finish_reason", "reasoning",
            "reasoning_content", "display_metadata",
        )
        return web.json_response({
            "session_id": session_id,
            "data": [{field: row[field] for field in fields if field in row} for row in messages],
        })

    async def read_wingman(request):
        from agents.sessiondb_wingman_history import project_wingman_history

        payload = await read_snapshot(lambda: project_wingman_history(
            db, wingman_owner, request.match_info["session_id"],
            roster=request.query.get("roster") == "1",
        ))
        if payload is None:
            raise web.HTTPNotFound()
        return web.json_response(payload)

    scope = SessionScope(*packet["scope"])
    wingman_owner = packet.get("winman_owner")
    if scope.source_store_id.startswith("winman-native-"):
        if not isinstance(wingman_owner, str) or not wingman_owner or scope.source_store_id != "winman-native-" + wingman_owner:
            raise PermissionError("invalid Wingman history scope")
    elif "winman_owner" in packet:
        raise PermissionError("invalid Wingman history scope")
    home = Path(packet["home"])
    if not home.is_absolute() or home.name != scope.workspace_id or ".." in home.parts:
        raise ValueError("invalid history worker home")
    token = set_hermes_home_override(home)
    try:
        with VerifiedPostgreSQLSessionDB(
            packet["dsn"], scope, home=home, expected_role=packet["role"],
            expected_database=tuple(packet["database"]), require_development_genesis=True,
            read_only=True, history_role_pair=tuple(packet["role_pair"]), history_snapshot=packet["snapshot"],
            expected_role_oid=packet["role_oid"],
        ) as db:
            async def handle(request):
                authorization = request.headers.get("Authorization", "").encode()
                if not hmac.compare_digest(authorization, ("Bearer " + packet["key"]).encode()):
                    raise web.HTTPUnauthorized()
                return await (read_wingman(request) if wingman_owner is not None else read_main(request))

            app = web.Application()
            app.router.add_get("/api/sessions/{session_id}/messages", handle, allow_head=False)
            runner = web.AppRunner(app, access_log=None)
            transport = None
            try:
                await runner.setup()
                await web.TCPSite(runner, "127.0.0.1", 0).start()
                reader = asyncio.StreamReader()
                transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                    lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer,
                )
                ready.write(str(runner.addresses[0][1]) + "\n")
                ready.flush()
                async with asyncio.timeout(_WORKER_LIFETIME_S):
                    if await reader.read(1):
                        raise ValueError("unexpected worker input")
            finally:
                if transport is not None:
                    transport.close()
                await runner.cleanup()
    finally:
        reset_hermes_home_override(token)


def main():
    ready = sys.stdout
    sys.stdout = sys.stderr
    try:
        asyncio.run(_serve(_read_packet(), ready))
    except Exception:
        # Keep DSNs and private data out of the readiness and error channels.
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

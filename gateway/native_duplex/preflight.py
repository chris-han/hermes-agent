"""Authenticated profile-only preparation; never a Chat, microphone or lease."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path


def verify_preflight(connection, hello, expected, *, kind="voice.preflight"):
    from gateway.session_authorities import require_serving
    from hermes_cli.profiles import profile_matches_home

    owner, actor = connection.authority, connection.actor
    require_serving(owner)
    if (not connection.native_owner or actor.profile_id != owner.profile_id
            or not {"session:read", "session:submit"} <= actor.capabilities
            or (owner.instance_id, owner.epoch) != expected
            or owner.retiring or owner.runner._draining):
        raise PermissionError("native preparation unavailable")
    if (set(hello) != {"type", "epoch", "profile", "locale"}
            or hello["type"] != kind
            or not all(isinstance(value, str) and value for value in hello.values())
            or not re.fullmatch(r"[0-9a-f-]{36}", hello["epoch"])
            or not profile_matches_home(hello["profile"], Path(owner.profile_id))):
        raise PermissionError("wrong preparation scope")


async def serve_preflight(runner, ws, connection, hello, settings, language, get_service):
    owner = connection.authority
    expected = owner.instance_id, owner.epoch
    verify_preflight(connection, hello, expected)
    preference = await asyncio.to_thread(settings)
    if not language(hello["locale"], preference):
        raise PermissionError("native preparation language unavailable")

    service, client = get_service(runner), object()
    service.watch(client, passive=True)
    reader = asyncio.create_task(ws.receive())
    try:
        while True:
            verify_preflight(connection, hello, expected)
            preference = await asyncio.to_thread(settings)
            if not language(hello["locale"], preference):
                raise PermissionError("native preparation language unavailable")
            # Read-only heartbeat. No Chat, witness, start, PCM or client command.
            await ws.send_json({"type": "voice.preflight.status", "epoch": hello["epoch"],
                                "profile": hello["profile"], "instance": expected[0],
                                "modelAvailability": service.model_availability})
            done, _ = await asyncio.wait({reader}, timeout=3.)
            if done:
                if reader.result()["type"] == "websocket.disconnect":
                    return
                raise PermissionError("preparation does not accept commands")
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        await service.unwatch(client)

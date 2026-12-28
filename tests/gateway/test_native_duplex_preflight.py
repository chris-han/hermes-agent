"""Profile preparation is passive; only an authenticated chat can activate voice."""
from types import SimpleNamespace

import pytest

from gateway.native_duplex.preflight import serve_preflight


def setup():
    profile = "/tmp/native-profile"
    owner = SimpleNamespace(profile_id=profile, instance_id="instance", epoch=42,
                            retiring=False, runner=SimpleNamespace(_draining=False))
    actor = SimpleNamespace(profile_id=profile, capabilities={"session:read", "session:submit"})
    conn = SimpleNamespace(authority=owner, actor=actor, native_owner=True)
    hello = {"type": "voice.preflight", "profile": "default",
             "locale": "en", "epoch": "01234567-1234-1234-1234-123456789abc"}

    class Service:
        def __init__(self):
            self.events = []
            self.model_availability = "unknown"

        def watch(self, key, *, passive):
            assert passive
            self.events.append(("watch", key))

        async def unwatch(self, key):
            self.events.append(("unwatch", key))

    return conn, hello, Service()


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["websocket.disconnect", "websocket.receive"])
async def test_preflight_owns_only_passive_watch_and_rejects_every_command(monkeypatch, wire):
    conn, hello, service = setup()
    monkeypatch.setattr("hermes_cli.profiles.profile_matches_home", lambda key, _: key == "default")
    sent = []

    async def receive():
        return {"type": wire, "text": '{"type":"voice.start"}'}

    async def send(msg):
        sent.append(msg)

    ws = SimpleNamespace(receive=receive, send_json=send)
    async def run():
        await serve_preflight(None, ws, conn, hello, lambda: "follow-ui", lambda *_: "en", lambda _: service)

    if wire == "websocket.disconnect":
        await run()
    else:
        with pytest.raises(PermissionError):
            await run()
    assert [op for op, _ in service.events] == ["watch", "unwatch"]
    assert service.events[0][1] is service.events[1][1]
    assert sent == [{"type": "voice.preflight.status", "epoch": hello["epoch"],
                     "profile": "default", "instance": "instance", "modelAvailability": "unknown"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["not-native", "wrong-profile", "no-rights", "retiring", "settings", "language", "session"])
async def test_preflight_rejects_before_qualification(monkeypatch, invalid):
    conn, hello, service = setup()
    monkeypatch.setattr("hermes_cli.profiles.profile_matches_home", lambda key, _: key == "default")
    changes = {
        "not-native": lambda: setattr(conn, "native_owner", False),
        "wrong-profile": lambda: hello.update(profile="other"),
        "no-rights": conn.actor.capabilities.clear,
        "retiring": lambda: setattr(conn.authority, "retiring", True),
        "session": lambda: hello.update(session="forged"),
    }
    if invalid in changes:
        changes[invalid]()

    def settings():
        if invalid == "settings":
            raise PermissionError()
        return "follow-ui"

    with pytest.raises(PermissionError):
        await serve_preflight(None, object(), conn, hello, settings,
                              lambda *_: None if invalid == "language" else "en", lambda _: service)
    assert not service.events

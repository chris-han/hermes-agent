"""The authenticated socket is a device transport, never an action or speech-text API."""
import asyncio
import struct
from types import SimpleNamespace

import pytest

from gateway.native_duplex.speech import FRAME_BYTES, PLAY_BYTES
from gateway.native_duplex.stream import VoiceStream
from gateway.run_api import GatewayRuntimeAPI

SCOPE = {"epoch": "fresh", "profile": "default", "session": "chat"}


class Owner:
    def __init__(self):
        self.requests = []
        self.waiting = asyncio.Event()
        self.done = asyncio.Event()
        self.done.set()
        self.epoch = None
        self.state = "ready"
        self.model_availability = "available"
        self.calls = []
        self.frames = {}
        self.sent = []

    def verify(self):
        if self.state == "revoked":
            raise PermissionError()

    def history(self):
        return "we discussed timing"

    def status(self, key):
        return self.state

    async def start(self, *args):
        self.calls.append(("start", args))
        return True

    def invalidate(self):
        pass

    async def call(self, key, op, data=b"", **kw):
        self.calls.append((op, kw))
        if op == "listen":
            return self.frames[kw["frame"]]
        return {"accepted": True}, b""

    async def end(self, key):
        self.calls.append(("end", key))

    async def submit(self, stamp, words):
        self.requests.append((stamp, words))
        return SimpleNamespace(origin=stamp[2])

    async def wait(self, turn):
        self.waiting.set()
        await self.done.wait()

    async def answer(self, turn):
        assert self.done.is_set()
        return "trusted answer"

    async def send_json(self, message):
        self.sent.append(message)

    async def send_bytes(self, data):
        self.sent.append(data)


class Route:
    def __init__(self, host):
        self.host = host

    def start(self, epoch, language):
        self.host.epoch = epoch

    def end(self):
        self.host.epoch = None

    def __getattr__(self, key):
        return getattr(self.host, key)


def create(phrase="verbatim"):
    host = Owner()
    for frame in range(25):
        meta = dict(frame=frame, onset=frame == 2, interrupted=None, finished=None,
                    echo=False, processing_us=13000)
        audio = b""
        if frame in (9, 17):
            meta["preview" if frame == 9 else "complete"] = [2, 4, frame]
            audio = bytes(FRAME_BYTES * (frame + 1))
        host.frames[frame] = meta, audio
    key = object()
    stream = VoiceStream(host, host, Route(host), key, SCOPE, lambda _: phrase)
    return host, stream


def packet(frame):
    return struct.pack("<I", frame) + bytes(FRAME_BYTES)


def command(op, **fields):
    return {**SCOPE, "type": "voice." + op, **fields}


@pytest.mark.asyncio
async def test_clock_is_only_server_emitted_and_tracks_each_processed_microphone_frame():
    host, stream = create()
    await stream.control(command("start"), "zh")
    with pytest.raises(ValueError):
        await stream.control(command("clock", frame=0), "zh")
    meta = host.frames[0][0]
    meta.update(processing_us=21500, echo=True)
    await stream.audio(packet(0))
    assert host.sent[-1] == command(
        "clock", frame=0, onset=False, end=False, echo=True,
        processingUs=21500, synthesisUs=0, first=False,
    )
    await stream.audio(packet(1))
    await stream.audio(packet(2))
    ticks = [event for event in host.sent if event["type"] == "voice.clock"]
    assert [tick["frame"] for tick in ticks] == [0, 1, 2] and ticks[2]["onset"]
    assert not host.requests
    await stream.stop()


@pytest.mark.asyncio
async def test_passive_handshake_has_no_microphone_privilege_or_answer_input():
    host, stream = create()
    with pytest.raises(PermissionError):
        await stream.audio(packet(0))
    for msg in (command("start", epoch="old"), command("start", profile="foreign"),
                command("start", session="gone"), command("start", text="inject"),
                command("answer", text="not from chat"), command("tool_call")):
        with pytest.raises((PermissionError, ValueError)):
            await stream.control(msg, "zh")
    assert not host.requests and not host.calls
    host.state = "memory"
    with pytest.raises(PermissionError):
        await stream.control(command("start"), "zh")
    assert not host.calls


@pytest.mark.asyncio
async def test_current_complete_evidence_to_one_protected_response_and_exact_cut():
    host, stream = create()
    await stream.control(command("start"), "en")
    assert host.calls[0][1][-2:] == ("en", "we discussed timing")
    for frame in range(17):
        await stream.audio(packet(frame))
    assert not host.requests
    await stream.audio(packet(17))
    await stream.pending
    await stream.flush()
    await stream.pending
    await stream.flush()
    assert host.requests == [([2, 4, 17], "verbatim")]
    assert host.calls[-1] == ("answer", dict(text="trusted answer", origin=17, generation=1))
    host.frames[18][0]["audio"] = [1, 0]
    host.frames[18] = host.frames[18][0], bytes(PLAY_BYTES)
    await stream.audio(packet(18))
    assert host.sent[-1] == struct.pack("<II", 1, 0) + bytes(PLAY_BYTES)
    host.frames[19][0]["interrupted"] = [1, "model_yield"]
    await stream.audio(packet(19))
    assert host.sent[-1] == command("yield", generation=1, reason="model_yield")
    await stream.stop()
    assert host.epoch is None
    assert host.calls[-1][0] == "end"


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [True, False])
async def test_settled_reply_needs_no_extra_microphone_frame_and_disconnect_wins(disconnect):
    from gateway.native_duplex.session import Availability

    host, stream = create()
    await stream.control(command("start"), "zh")
    for frame in range(18):
        await stream.audio(packet(frame))
    await stream.pending
    await stream.flush()
    await stream.pending
    gate = Availability(stream, "zh", "current")
    gate.next = float("inf")
    settled = asyncio.Event()
    original = host.call

    async def call(*args, **kwargs):
        answer = await original(*args, **kwargs)
        settled.set()
        return answer

    async def receive():
        if not disconnect:
            await settled.wait()
        return {"type": "websocket.disconnect"}

    host.call, host.receive = call, receive
    try:
        await asyncio.wait_for(gate.serve(), 1)
        assert settled.is_set() is not disconnect
        assert stream.sequence == 18
        if not disconnect:
            message = host.sent[-1]
            duration = message["preparationUs"]
            assert type(duration) is int and duration >= 0
            assert message == command("reply", generation=1, preparationUs=duration)
    finally:
        await stream.stop()


@pytest.mark.asyncio
async def test_uncertain_spelling_needs_exact_current_confirmation_and_is_revoked_on_new_onset():
    host, stream = create("kuda")
    await stream.control(command("start"), "zh")
    for frame in range(18):
        await stream.audio(packet(frame))
    await stream.pending
    await stream.flush()
    review = host.sent[-1]
    assert review["type"] == "voice.review" and review["text"] == "CUDA"
    assert not host.requests
    with pytest.raises(ValueError):
        await stream.control(command("confirm", origin=17, text="rewrite"), "zh")
    host.frames[18][0]["onset"] = True
    await stream.audio(packet(18))
    await stream.control(command("confirm", origin=17), "zh")
    assert not host.requests
    await stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("origin,ticket", [(b"http://localhost", True), (None, False), (None, True)])
async def test_duplex_marker_never_falls_through_to_a_browser_or_worker(origin, ticket):
    class Store:
        def redeem(self, value, **kw):
            assert kw["purpose"] == "interactive"
            raise PermissionError()
    runner = SimpleNamespace(session_runtime_descriptor={"state": "ready"}, _draining=False,
                             session_ticket_store=Store())
    app = GatewayRuntimeAPI(lambda *args: pytest.fail("browser fallback"), runner, SimpleNamespace())
    protocols = b"hermes-gateway-v1, hermes-duplex-v1"
    if ticket:
        protocols += b", hermes-gateway-ticket.invalid"
    headers = [(b"host", b"127.0.0.1:8321"), (b"sec-websocket-protocol", protocols)]
    if origin:
        headers.append((b"origin", origin))
    scope = dict(type="websocket", path="/api/ws", headers=headers, client=("127.0.0.1", 8133),
                 query_string=b"native_dial=9ac01202-b028-406f-b024-d8ed47685bec")
    sent = []
    async def send(event):
        sent.append(event)
    await app(scope, None, send)
    assert sent[0]["type"] == "websocket.close" and sent[0]["code"] == 4403


@pytest.mark.asyncio
async def test_voice_status_keeps_model_supply_separate_from_start_eligibility(tmp_path, monkeypatch):
    from gateway.native_duplex.session import Availability

    host, stream = create()
    config = tmp_path / "config.yaml"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("hermes_cli.config.get_config_path", lambda: config)
    monkeypatch.setattr("gateway.native_duplex.session._settings", lambda: "follow-ui")
    gate = Availability(stream, "zh", "current")
    host.state = "pressure"
    await gate.refresh(force=True)
    assert host.sent[-1]["modelAvailability"] == "available"
    assert not host.sent[-1]["ready"] and host.sent[-1]["reason"] == "pressure"
    host.state = "ready"
    host.model_availability = "unavailable"
    await gate.refresh(force=True)
    assert host.sent[-1]["modelAvailability"] == "unavailable"
    assert not host.sent[-1]["ready"] and host.sent[-1]["reason"] == "unsupported"
    assert not host.calls


@pytest.mark.asyncio
async def test_cold_witness_keeps_authorized_status_heartbeat_and_never_claims_ready(monkeypatch):
    import threading
    from gateway.native_duplex.session import Availability

    host, stream = create()
    stream.decode = None
    gate = Availability(stream, "zh", "current")
    release = threading.Event()
    decoder = lambda _: "test"
    def load():
        release.wait(2)
        return decoder
    monkeypatch.setattr("gateway.native_duplex.session.open_witness", load)
    ticks = []
    async def refresh():
        assert stream.decode is None
        ticks.append(True)
        if len(ticks) == 3:
            release.set()
    gate.refresh = refresh
    try:
        await gate.prepare_witness(timeout=.5, interval=.01)
        assert len(ticks) >= 3 and stream.decode is decoder
        assert not host.calls
    finally:
        release.set()


@pytest.mark.asyncio
async def test_cold_witness_timeout_does_not_grant_capture(monkeypatch):
    import threading
    from gateway.native_duplex.session import Availability

    host, stream = create()
    stream.decode = None
    gate = Availability(stream, "zh", "current")
    release = threading.Event()
    def load():
        release.wait(2)
        return lambda _: "late"
    monkeypatch.setattr("gateway.native_duplex.session.open_witness", load)
    async def refresh():
        assert stream.decode is None
    gate.refresh = refresh
    try:
        with pytest.raises(TimeoutError, match="witness bootstrap deadline"):
            await gate.prepare_witness(timeout=.03, interval=.01)
        assert stream.decode is None and not host.calls
    finally:
        release.set()


async def _pending_turn():
    host, stream = create("first question")
    host.done.clear()
    await stream.control(command("start"), "zh")
    for frame in range(18):
        await stream.audio(packet(frame))
    await stream.pending
    await stream.flush()
    await asyncio.wait_for(host.waiting.wait(), 3)
    assert host.requests == [([2, 4, 17], "first question")]
    return host, stream


async def _candidate(host, stream, phrase):
    stream.decode = lambda _: phrase
    for frame in range(18, 34):
        meta = dict(frame=frame, onset=frame == 18, interrupted=None, finished=None,
                    echo=False, processing_us=13000)
        data = b""
        if frame in (25, 33):
            meta["preview" if frame == 25 else "complete"] = [18, 20, frame]
            data = bytes(FRAME_BYTES * (frame - 18 + 6))
        host.frames[frame] = meta, data
        await stream.audio(packet(frame))
    # The socket waits for completion. Only flush consumes a rejected reading.
    await asyncio.wait({stream.pending})
    await stream.flush()


@pytest.mark.asyncio
@pytest.mark.parametrize("follow_up", ["", "kuda", "changed question", "stop"])
async def test_slow_answer_waits_for_confirmed_input_and_never_crosses_turns(follow_up):
    host, stream = await _pending_turn()
    original = stream.pending
    try:
        await _candidate(host, stream, follow_up if follow_up != "stop" else "kuda")
        if follow_up in ("kuda", "stop"):
            assert host.sent[-1]["type"] == "voice.review"
            assert not original.cancelled()
            host.done.set()
            await original
            await stream.flush()
            assert not any(op == "answer" for op, _ in host.calls)
            if follow_up == "stop":
                await stream.control(command("abort"), "zh")
                assert stream.pending is None
                assert not any(op == "answer" for op, _ in host.calls)
                return
            await stream.control(command("reject", origin=33), "zh")
        elif not follow_up:
            assert stream.pending is original and not original.cancelled()
            assert host.sent[-1]["type"] == "voice.thinking"
        else:
            assert original.cancelled()
        host.done.set()
        if stream.pending:
            await stream.pending
            await stream.flush()
        await stream.flush()
        expected = 33 if follow_up == "changed question" else 17
        assert [call for op, call in host.calls if op == "answer"] == [
            dict(text="trusted answer", origin=expected, generation=1),
        ]
        assert len(host.requests) == (2 if expected == 33 else 1)
    finally:
        await stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["submission", "playback"])
async def test_refused_turn_does_not_leave_voice_thinking(refusal):
    host, stream = create()
    call = host.call

    async def refuse_submission(stamp, words):
        raise ValueError("stale utterance")

    async def refuse_playback(key, op, data=b"", **kw):
        if op == "answer":
            return {"accepted": False}, b""
        return await call(key, op, data, **kw)

    if refusal == "submission":
        host.submit = refuse_submission
    else:
        host.call = refuse_playback
    await stream.control(command("start"), "en")
    try:
        for i in range(18):
            await stream.audio(packet(i))
        for _ in range(2):
            await asyncio.wait({stream.pending})
            await stream.flush()
        assert not stream.playing and not stream.pending
        assert host.sent[-1]["type"] == ("voice.unclear" if refusal == "submission" else "voice.inChat")
    finally:
        await stream.stop()

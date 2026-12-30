"""The authenticated socket is a device transport, never an action or speech-text API."""
import asyncio
import json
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
        self.dialogue_history = SimpleNamespace()

    def verify(self):
        if self.state == "revoked":
            raise PermissionError()

    def history(self):
        return "we discussed timing"

    def status(self, key):
        return self.state

    async def start(self, *args, voice):
        assert voice == "clara"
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

    def backend_model(self):
        return ""

    def persona(self):
        return ""

    def active(self):
        return bool(self.epoch)

    async def stage_dialogue(self, *args, **kw):
        pass

    async def project_dialogue(self):
        pass

    async def submit(self, stamp, words, *, frame):
        self.requests.append((stamp, words, frame))
        return SimpleNamespace(origin=stamp[2])

    async def control_snapshot(self, target):
        return target

    async def wait(self, turn):
        self.waiting.set()
        await self.done.wait()

    async def answer(self, turn):
        assert self.done.is_set()
        return "trusted answer"

    async def answer_current(self, turn):
        return self.active()

    release_answer = answer_current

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


def create(*, proposal=True):
    host = Owner()
    for frame in range(70):
        meta = dict(frame=frame, onset=frame == 2, interrupted=None, finished=None,
                    echo=False, processing_us=13000)
        if frame == 23:
            meta["complete"] = [2, 10, 23]
        if frame == 24 and proposal:
            meta["interaction"] = [dict(kind="delegate_proposal", generation=1,
                                        proposal=dict(text="native task", kind="task"))]
        host.frames[frame] = meta, b""
    key = object()
    return host, VoiceStream(host, host, Route(host), key, SCOPE)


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
    for frame in range(24):
        await stream.audio(packet(frame))
    assert not host.requests
    await stream.audio(packet(24))
    await stream.pending
    await stream.flush()
    assert host.requests == [([2, 10, 23], "native task", 24)]
    assert host.calls[-1] == ("interaction_result", dict(text="trusted answer", origin=23, status="done"))
    host.frames[25][0].update(started=1, result_origin=23, audio=[1, 0])
    host.frames[25] = host.frames[25][0], bytes(PLAY_BYTES)
    await stream.audio(packet(25))
    assert host.sent[-1] == struct.pack("<II", 1, 0) + bytes(PLAY_BYTES)
    host.frames[26][0]["interrupted"] = [1, "model_yield"]
    await stream.audio(packet(26))
    assert host.sent[-1] == command("yield", generation=1, reason="model_yield")
    await stream.stop()
    assert host.epoch is None and host.calls[-1][0] == "end"


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [True, False])
async def test_settled_reply_needs_no_extra_microphone_frame_and_disconnect_wins(disconnect):
    from gateway.native_duplex.session import Availability

    host, stream = create()
    await stream.control(command("start"), "zh")
    for frame in range(25):
        await stream.audio(packet(frame))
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
        assert stream.sequence == 25
        if not disconnect:
            assert host.calls[-1][0] == "interaction_result"
    finally:
        await stream.stop()


@pytest.mark.asyncio
async def test_client_cannot_submit_a_transcript_or_force_dispatch():
    host, stream = create(proposal=False)
    await stream.control(command("start"), "zh")
    for frame in range(26):
        await stream.audio(packet(frame))
    for op in ("delegate", "confirm", "answer", "resolve"):
        with pytest.raises(ValueError):
            await stream.control(command(op, origin=23, text="rewritten"), "zh")
    assert not host.requests and not stream.pending
    assert not any(m["type"] in ("voice.review", "voice.checking") for m in host.sent)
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
    host.root = tmp_path
    monkeypatch.setattr("gateway.native_duplex.session.selection_ready", lambda _: "clara")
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


    host.model_availability = "available"
    await gate.refresh(force=True)
    assert host.sent[-1]["ready"]
    assert host.sent[-1]["preparation"] is None and not host.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["provider", "invalid", "withdrawn", "cancel"])
async def test_failed_or_interrupted_task_never_announces_success(reason):
    host, stream = create()
    host.done.clear()
    async def fail(turn):
        raise (OSError if reason == "provider" else ValueError)("failure")
    if reason != "cancel":
        host.wait = fail
    await stream.control(command("start"), "zh")
    for frame in range(25):
        await stream.audio(packet(frame))
    if reason == "cancel":
        await host.waiting.wait()
        await stream.control(command("abort"), "zh")
        assert host.sent[-1]["type"] == "voice.yield"
    else:
        await asyncio.sleep(0)
        await stream.flush()
        assert host.calls[-1][0] == "interaction_result"
        assert host.calls[-1][1]["status"] == "failed"
    assert not stream.pending
    assert not any(m["type"] == "voice.reply" for m in host.sent)
    await stream.stop()


@pytest.mark.asyncio
async def test_accepted_task_progress_uses_internal_origin_once_without_new_text():
    host, stream = create()
    host.done.clear()
    await stream.control(command("start"), "zh")
    for frame in range(25):
        await stream.audio(packet(frame))
    with pytest.raises(ValueError):
        await stream.control(command("interaction_progress", origin=23), "zh")
    assert not any(key == "interaction_progress" for key, _ in host.calls)
    await host.waiting.wait()
    await stream.flush()
    await stream.flush()
    assert [kw for key, kw in host.calls if key == "interaction_progress"] == [{"origin": 23}]
    assert len(host.requests) == 1
    await stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("cut", ["settled", "aborted", "revoked"])
async def test_no_progress_after_settlement_stop_or_revocation(cut):
    host, stream = create()
    host.done.clear()
    await stream.control(command("start"), "zh")
    for frame in range(25):
        await stream.audio(packet(frame))
    await host.waiting.wait()
    if cut == "settled":
        host.done.set()
        await stream.pending
        await stream.flush()
    elif cut == "aborted":
        await stream.control(command("abort"), "zh")
        await stream.flush()
    else:
        host.state = "revoked"
        with pytest.raises(PermissionError):
            await stream.flush()
        host.state = "ready"
    assert not any(key == "interaction_progress" for key, _ in host.calls)
    await stream.stop()


@pytest.mark.asyncio
async def test_stale_stamp_and_second_proposal_cannot_dispatch():
    host, stream = create()
    host.done.clear()
    host.frames[0][0]["interaction"] = host.frames[24][0]["interaction"]
    host.frames[25][0]["interaction"] = host.frames[24][0]["interaction"]
    await stream.control(command("start"), "zh")
    for frame in range(26):
        await stream.audio(packet(frame))
    await host.waiting.wait()
    assert len(host.requests) == 1 and host.requests[0][-1] == 24
    await stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("cut", ["none", "same-frame", "onset", "settled", "abort", "yield"])
async def test_review_is_actionable_only_after_the_matching_playback_drains(cut):
    host, stream = create()
    host.done.clear()
    host.frames[26][0]["onset"] = True
    host.frames[48][0]["complete"] = [26, 35, 48]
    host.frames[50 if cut == "same-frame" else 49][0]["started"] = 1
    host.frames[50][0]["interaction"] = [dict(
        kind="delegate_proposal", generation=2,
        proposal=dict(kind="cancel", text="请取消刚才的任务。"),
    )]
    host.frames[52][0]["finished"] = 1
    if cut == "onset":
        host.frames[51][0]["onset"] = True
    if cut == "yield":
        host.frames[51][0]["interrupted"] = [1, "user_talk_over"]
    await stream.control(command("start"), "zh")
    try:
        for frame in range(51):
            await stream.audio(packet(frame))
            if frame == 24:
                await asyncio.wait_for(host.waiting.wait(), 1)
        review = command("review", origin=48, text="请取消刚才的任务。")
        assert review not in host.sent
        await stream.control(command("confirm", origin=48), "zh")
        if cut == "settled":
            host.done.set()
            await stream.pending
        if cut == "abort":
            await stream.control(command("abort"), "zh")
        for frame in (51, 52):
            await stream.audio(packet(frame))
        await stream.control(command("drained", generation=0), "zh")
        assert review not in host.sent
        await stream.control(command("drained", generation=1), "zh")
        if cut in ("none", "same-frame"):
            assert host.sent[-1] == review
            await stream.control(command("drained", generation=1), "zh")
            assert host.sent.count(review) == 1
            await stream.control(command("reject", origin=48), "zh")
            assert host.sent[-1] == command("listening")
        else:
            assert review not in host.sent
        assert stream.review is None
        assert len(host.requests) == 1
    finally:
        await stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["drain", "onset", "settled", "proposal", "rejected"])
async def test_short_hint_never_interrupts_playback_or_replaces_a_review(outcome):
    host, stream = create()
    host.done.clear()
    host.frames[26][0]["onset"] = True
    host.frames[42][0].update(short=True, complete=[26, 29, 42])
    host.frames[43][0]["started"] = 1
    host.frames[45][0]["finished"] = 1
    if outcome == "onset":
        host.frames[44][0]["onset"] = True
    if outcome == "proposal":
        host.frames[43][0]["interaction"] = [dict(
            kind="delegate_proposal", generation=2, proposal=dict(kind="cancel", text="请取消。"))]
    if outcome == "rejected":
        host.frames[43][0]["interaction"] = [dict(kind="delegate_rejected", generation=2)]
    await stream.control(command("start"), "zh")
    try:
        for frame in range(44):
            await stream.audio(packet(frame))
            if frame == 24:
                await asyncio.wait_for(host.waiting.wait(), 2)
        assert command("controlHint", frame=42) in host.sent
        await stream.control(command("reviewCancel", frame=41), "zh")
        await stream.control(command("reviewCancel", frame=42), "zh")
        await stream.control(command("confirm", frame=42), "zh")
        assert stream.playing and not any(op == "abort" for op, _ in host.calls)
        assert not any(msg["type"] == "voice.cancelReview" for msg in host.sent)
        if outcome == "settled":
            host.done.set()
            await asyncio.wait_for(stream.pending, 2)
        for frame in (44, 45):
            await stream.audio(packet(frame))
        await stream.control(command("drained", generation=1), "zh")
        if outcome in ("drain", "rejected"):
            assert host.sent[-1] == command("cancelReview", frame=42)
            await stream.control(command("reject", frame=42), "zh")
        elif outcome == "proposal":
            assert host.sent[-1] == command("review", origin=42, text="请取消。")
            await stream.control(command("reject", origin=42), "zh")
        else:
            assert command("cancelReview", frame=42) not in host.sent
            if outcome == "settled":
                assert command("controlClosed") in host.sent
        assert len(host.requests) == 1
    finally:
        await stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["settlement", "cancel"])
async def test_cancel_and_terminal_observer_never_retire_each_other(first):
    host, stream = create()
    host.done.clear()
    host.frames[40][0].update(short=True)
    awake, reading, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original = host.wait
    attempts = []

    async def wait(turn):
        await original(turn)
        awake.set()

    async def answer(turn):
        reading.set()
        await release.wait()
        return "A result"

    async def cancel(snapshot):
        attempts.append(snapshot)
        # The real cancellation transaction wakes the terminal observer
        # before returning its verified receipt to the voice controls.
        host.done.set()
        await awake.wait()
        return "cancelled"

    host.wait, host.answer, host.cancel = wait, answer, cancel
    await stream.control(command("start"), "en")
    try:
        for frame in range(41):
            await stream.audio(packet(frame))
            if frame == 24:
                await asyncio.wait_for(host.waiting.wait(), 2)
        await stream.control(command("reviewCancel", frame=40), "en")
        assert host.sent[-1] == command("cancelReview", frame=40)
        if first == "settlement":
            host.done.set()
            await asyncio.wait_for(reading.wait(), 2)
        await asyncio.wait_for(stream.control(command("confirm", frame=40), "en"), 2)
        if first == "settlement":
            assert not attempts and host.sent[-1] == command("inChat")
        else:
            assert not reading.is_set() and attempts == [23]
            assert host.sent[-1] == command("yield", generation=0, reason="stopped")
        await stream.audio(packet(41))
    finally:
        release.set()
        await stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("late", ["task", "cancel"])
async def test_short_choice_cannot_become_fresh_work_or_repeat_a_rejected_stop(late):
    host, stream = create()
    host.done.clear()
    host.frames[26][0]["onset"] = True
    host.frames[46][0].update(short=True, complete=[26, 33, 46])
    host.frames[47][0]["interaction"] = [dict(
        kind="delegate_proposal", generation=2, proposal=dict(kind=late, text="Change the task."))]
    await stream.control(command("start"), "en")
    try:
        for frame in range(47):
            await stream.audio(packet(frame))
            if frame == 24:
                await asyncio.wait_for(host.waiting.wait(), 2)
        assert host.sent[-1] == command("controlHint", frame=46)
        if late == "task":
            host.done.set()
            await asyncio.wait_for(stream.pending, 2)
            await stream.flush()
        else:
            await stream.control(command("reviewCancel", frame=46), "en")
            await stream.control(command("reject", frame=46), "en")
        await stream.audio(packet(47))
        assert sum(op == "delegate" for op, _ in host.calls) == 1
        assert stream.review is None and len(host.requests) == 1
    finally:
        await stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["continue", "steer", "settled", "onset", "rejected"])
async def test_spoken_change_of_mind_waits_for_pending_task_review(outcome):
    host, stream = create()
    host.done.clear()
    for i in range(70, 117):
        host.frames[i] = dict(host.frames[69][0], frame=i), b""
    host.frames[24][0].update(started=1)
    host.frames[75][0].update(onset=True)
    host.frames[78][0].update(interrupted=(1, "user_talk_over"))
    host.frames[111][0].update(complete=[75, 98, 111])
    host.frames[112][0].update(started=2, interaction=[
        dict(kind="reply_text", delta="好的，我等你。"), dict(kind="text_finished")])
    host.frames[114][0].update(finished=2)
    proposal = dict(kind="delegate_proposal", proposal=dict(kind="task", text="改查明天的天气。"))
    if outcome == "steer":
        host.frames[113][0].update(interaction=[dict(kind="tool_started")])
    if outcome == "onset":
        host.frames[113][0].update(onset=True)
    if outcome == "rejected":
        host.frames[112] = dict(host.frames[69][0], frame=112, interaction=[dict(kind="delegate_rejected")]), b""
    if outcome in ("steer", "settled", "continue"):
        host.frames[115][0].update(interaction=[proposal])

    hint = command("controlHint", frame=111)
    await stream.control(command("start"), "zh")
    try:
        for i in range(115):
            await stream.audio(packet(i))
            if i == 24:
                await asyncio.wait_for(host.waiting.wait(), 2)
            if i == 111:
                await stream.control(command("reviewCancel", frame=111), "zh")
                assert stream.review is None and hint not in host.sent
        assert command("yield", generation=1, reason="user_talk_over", taskInChat=True) in host.sent
        if outcome != "rejected":
            assert hint not in host.sent
        if outcome == "settled":
            host.done.set()
            await asyncio.wait_for(stream.pending, 2)
            await stream.flush()
        await stream.control(command("drained", generation=2), "zh")
        if outcome in ("continue", "rejected"):
            assert host.sent.count(hint) == 1
            await stream.control(command("reviewCancel", frame=111), "zh")
            assert host.sent[-1] == command("cancelReview", frame=111)
            await stream.control(command("reject", frame=111), "zh")
        await stream.audio(packet(115))
        if outcome == "steer":
            assert command("steerReview", origin=111, text="改查明天的天气。") in host.sent
        else:
            assert stream.review is None
        if outcome not in ("continue", "rejected"):
            assert hint not in host.sent
        assert sum(op == "delegate" for op, _ in host.calls) == 1
        assert not any(op == "abort" for op, _ in host.calls)
    finally:
        await stream.stop()


@pytest.mark.asyncio
async def test_explicit_end_releases_live_before_independent_receipt(monkeypatch):
    from gateway.native_duplex.post_route import PostRoute
    from gateway.native_duplex.session import Availability

    host, stream = create(proposal=False)
    monkeypatch.setattr("gateway.native_duplex.post_route.capture_policy", lambda: "capture")
    calls, receipts = [], []

    class Provider:
        name = "fixture"
        def transcribe_pcm(self, pcm, *, model, language):
            assert host.epoch is None and host.calls[-1][0] == "end"
            calls.append(len(pcm))
            return {"success": True, "transcript": "fixture text"}

    monkeypatch.setattr("gateway.native_duplex.post_route.configured",
                        lambda: ({}, PostRoute(Provider(), "fixture-model", None)))

    async def tracked_write(owner, write):
        return write()

    monkeypatch.setattr("gateway.session_runtime_workers.tracked_write", tracked_write)
    host.owner = host
    host.dialogue_history.save_transcript = lambda epoch, timestamp, result, **timing: (
        receipts.append(result) or dict(result, epoch=epoch, ended_at=timestamp, retain_original=False))
    await stream.control(command("start"), "zh")
    await stream.audio(struct.pack("<I", 0) + struct.pack("<h", 3) * (FRAME_BYTES // 2))
    gate = Availability(stream, "zh", "current")
    gate.next = float("inf")
    messages = iter([{"type": "websocket.receive", "text": json.dumps(command("end"))}])

    async def receive():
        message = next(messages, None)
        if message:
            return message
        await asyncio.Event().wait()

    host.receive = receive
    await asyncio.wait_for(gate.serve(), 2)
    assert len(calls) == len(receipts) == 1 and not host.requests
    assert any(m.get("type") == "voice.ended" and m.get("transcriptionState") == "pending"
               for m in host.sent if isinstance(m, dict))
    assert host.sent[-1]["type"] == "voice.transcriptionComplete"
    assert host.sent[-1]["status"] == "completed" and "transcript" not in host.sent[-1]
    assert receipts[0]["segments"][0]["channel"] == "microphone"
    assert host._post_capture is None


@pytest.mark.asyncio
@pytest.mark.parametrize("policy,expected", [("disabled", "disabled"), ("unavailable", "unavailable"), ("capture", "busy")])
async def test_explicit_end_status_only_receipt(monkeypatch, policy, expected):
    from gateway.native_duplex.session import Availability
    host, stream = create(proposal=False)
    monkeypatch.setattr("gateway.native_duplex.post_route.capture_policy", lambda: policy)
    async def tracked_write(owner, write):
        return write()
    monkeypatch.setattr("gateway.session_runtime_workers.tracked_write", tracked_write)
    host.owner = host
    receipts = []
    host.dialogue_history.save_transcript = lambda epoch, timestamp, result, **timing: receipts.append((epoch, timestamp, result, timing))
    await stream.control(command("start"), "zh")
    if policy == "capture":
        host._post_capture = object()
    gate = Availability(stream, "zh", "current")
    await gate.handle({"text": json.dumps(command("end"))})
    assert host.epoch is None and gate.post_task is None
    epoch, timestamp, result, timing = receipts[0]
    assert len(epoch) == 32 and timestamp >= timing["started_at"] and timing["duration_ms"] >= 0
    assert result["status"] == expected and result["segments"] == []
    assert result["partial"] is (expected == "unavailable")
    assert host.sent[-1]["type"] == "voice.ended" and host.sent[-1]["transcriptionState"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("clock_regressed", [False, True])
async def test_native_end_timing_precedes_slow_stop_and_omits_regressed_wall_start(monkeypatch, clock_regressed):
    from gateway.native_duplex.session import Availability
    host, stream = create(proposal=False)
    wall = [100.0]
    ticks = [1_000_000_000]
    monkeypatch.setattr("gateway.native_duplex.stream.time", SimpleNamespace(time=lambda: wall[0]))
    monkeypatch.setattr("gateway.native_duplex.stream.perf_counter_ns", lambda: ticks[0])
    monkeypatch.setattr("gateway.native_duplex.post_route.capture_policy", lambda: "disabled")
    async def tracked_write(owner, write):
        return write()
    monkeypatch.setattr("gateway.session_runtime_workers.tracked_write", tracked_write)
    host.owner = host
    receipts = []
    host.dialogue_history.save_transcript = lambda epoch, timestamp, result, **timing: receipts.append((timestamp, timing))
    await stream.control(command("start"), "zh")
    wall[0] = 90.0 if clock_regressed else 102.0
    ticks[0] = 3_000_000_000
    stop = stream.stop
    async def slow_stop():
        wall[0] = 200.0
        ticks[0] = 100_000_000_000
        await stop()
    stream.stop = slow_stop
    gate = Availability(stream, "zh", "current")
    await gate.handle({"text": json.dumps(command("end"))})
    timestamp, timing = receipts[0]
    assert timestamp == (90.0 if clock_regressed else 102.0)
    assert timing["started_at"] == (None if clock_regressed else 100.0)
    assert timing["duration_ms"] == 2000
    assert host.epoch is None and host.sent[-1]["type"] == "voice.ended"


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["lost_after_end", "revoked_after_end", "pre_end_disconnect"])
async def test_native_explicit_end_cancelled_receipt_requires_current_scope(monkeypatch, scenario):
    from gateway.native_duplex.session import Availability
    host, stream = create(proposal=False)
    monkeypatch.setattr("gateway.native_duplex.post_route.capture_policy", lambda: "capture")
    async def tracked_write(owner, write):
        return write()
    monkeypatch.setattr("gateway.session_runtime_workers.tracked_write", tracked_write)
    host.owner = host
    receipts = []
    host.dialogue_history.save_transcript = lambda epoch, timestamp, result, **timing: receipts.append((epoch, result, timing))
    await stream.control(command("start"), "zh")
    gate = Availability(stream, "zh", "current")
    gate.next = float("inf")
    async def pending_finalizer(*args):
        await asyncio.Event().wait()
    gate.transcribe = pending_finalizer
    receive_count = 0
    async def receive():
        nonlocal receive_count
        receive_count += 1
        if scenario != "pre_end_disconnect" and receive_count == 1:
            return {"type": "websocket.receive", "text": json.dumps(command("end"))}
        if scenario == "revoked_after_end":
            host.state = "revoked"
        return {"type": "websocket.disconnect"}
    host.receive = receive
    await asyncio.wait_for(gate.serve(), 2)
    if scenario == "lost_after_end":
        assert host.epoch is None and len(receipts) == 1
        _, result, timing = receipts[0]
        assert result == {"status": "cancelled", "segments": [], "partial": True}
        assert timing["preserve_existing"] is True
    else:
        assert not receipts
    # A disconnected pre-End stream is subsequently stopped by _serve finally.
    if scenario == "pre_end_disconnect":
        await stream.stop()

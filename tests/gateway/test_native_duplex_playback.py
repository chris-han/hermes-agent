"""Presentation receipts describe device progress only, never authority or inferred words."""
import asyncio

import pytest

from gateway.native_duplex.speech import PLAY_BYTES
from tests.gateway.test_native_duplex_transport import command, create, packet


async def speaking(*, pending=False):
    host, stream = create(proposal=pending)
    host.done.clear()
    await stream.control(command("start"), "zh")
    for frame in range(24):
        await stream.audio(packet(frame))
    events = host.frames[24][0].setdefault("interaction", [])
    events[:0] = [dict(kind="reply_text", delta="First. "), dict(kind="tool_started" if pending else "text_finished")]
    host.frames[24][0].update(started=1, audio=[1, 0])
    host.frames[24] = host.frames[24][0], bytes(PLAY_BYTES)
    return host, stream


def progress(generation=1, queued=7680, played=360, state="playing", clock=True, audible=False):
    return command("presentation", generation=generation, queuedSamples=queued, playedSamples=played,
                   state=state, deviceClock=clock, audible=audible)


@pytest.mark.asyncio
async def test_short_onset_is_not_an_interruption_and_drain_requires_a_matching_generation():
    host, stream = await speaking()
    staged = []

    async def stage(origin, **fields):
        staged.append((origin, fields))
    host.stage_dialogue = stage
    try:
        host.frames[24][0]["interaction"].pop()
        host.frames[25][0].update(onset=True)
        host.frames[26][0].update(interaction=[dict(kind="reply_text", delta="Second."), dict(kind="text_finished")])
        host.frames[27][0].update(finished=1)
        for frame in range(24, 28):
            await stream.audio(packet(frame))
        await stream.control(progress(), "zh")
        await stream.control(progress(state="drained", played=7654, audible=True), "zh")
        await stream.control(command("drained", generation=1), "zh")
        await stream.control(progress(played=7680), "zh")
    finally:
        await stream.stop()
    closed = [(origin, row) for origin, row in staged if row["close"]]
    assert len(closed) == 1 and closed[0][0] == 23
    row = closed[0][1]
    assert row["assistant"] == "First. Second."
    assert row["playback"]["state"] == "drained"
    assert row["playback"]["queued_samples"] == 7680 and row["playback"]["played_samples"] == 7654
    assert row["playback"]["device_clock"] and row["playback"]["generation"] == 1
    assert [kw for kind, kw in host.calls if kind == "presented"] == [dict(generation=1)]
    assert not host.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    {"generation": True}, {"queuedSamples": 7681}, {"queuedSamples": -1}, {"playedSamples": True},
    {"audible": 0}, {"audible": True}, {"playedSamples": 0}, {"playedSamples": 7681}, {"deviceClock": 1}, {"state": "drained"},
    {"state": "heard"}, {"epoch": "retired"}, {"origin": 23}, {"text": "fake transcript"},
])
async def test_no_forged_or_regressing_device_receipts(change):
    host, stream = await speaking()
    try:
        await stream.audio(packet(24))
        await stream.control(progress(), "zh")
        with pytest.raises((PermissionError, ValueError)):
            await stream.control(progress() | change, "zh")
        assert not host.requests and stream.playing
    finally:
        await stream.stop()


@pytest.mark.asyncio
async def test_late_presentation_cannot_close_or_suppress_the_new_turn():
    host, stream = await speaking()
    rows = []

    async def stage(origin, **fields):
        if fields["close"]:
            rows.append((origin, fields))
    host.stage_dialogue = stage
    try:
        await stream.audio(packet(24))
        await stream.control(progress(played=0), "zh")
        host.frames[25][0].update(onset=True, interrupted=[1, "model_yield"])
        host.frames[47][0].update(complete=[25, 34, 47])
        host.frames[48][0].update(started=2, audio=[2, 0], interaction=[dict(kind="reply_text", delta="New.")])
        host.frames[48] = host.frames[48][0], bytes(PLAY_BYTES)
        for frame in range(25, 49):
            await stream.audio(packet(frame))
        await stream.control(progress(played=7680, state="interrupted"), "zh")
        await stream.control(command("drained", generation=1), "zh")
        assert stream.playing and not any(kind == "presented" for kind, _ in host.calls)
    finally:
        await stream.stop()
    assert [(origin, row["assistant"]) for origin, row in rows] == [(23, "First."), (47, "New.")]
    assert rows[0][1]["playback"]["played_samples"] == 0
    assert rows[0][1]["playback"]["state"] == "interrupted"
    assert rows[1][1]["playback"]["state"] != "drained"


@pytest.mark.asyncio
async def test_slow_history_cannot_block_yield_recording_or_the_next_microphone_tick():
    host, stream = await speaking(pending=True)
    stalled, release = asyncio.Event(), asyncio.Event()
    rows = []

    async def stage(origin, **fields):
        stalled.set()
        await release.wait()
        rows.append((origin, fields))
    host.stage_dialogue = stage
    host.frames[25][0].update(onset=True, interrupted=[1, "user_talk_over"])
    try:
        await asyncio.wait_for(stream.audio(packet(24)), .75)
        await asyncio.wait_for(stalled.wait(), .75)
        await asyncio.wait_for(host.waiting.wait(), .75)
        await stream.control(progress(played=400), "zh")
        await asyncio.wait_for(stream.audio(packet(25)), .75)
        assert host.sent[-1] == command("yield", generation=1, reason="user_talk_over", taskInChat=True)
        await stream.control(progress(played=562, state="interrupted"), "zh")
        await asyncio.wait_for(stream.audio(packet(26)), .75)
        assert not rows and not stream.playing
        assert stream.pending and not stream.pending.done() and len(host.requests) == 1
        release.set()
        await stream.writer.join()
        assert rows[-1][0] == 23 and rows[-1][1]["close"]
        assert rows[-1][1]["playback"]["state"] == "interrupted"
        assert rows[-1][1]["playback"]["played_samples"] == 562
        assert sum(bool(row["close"]) for _, row in rows) == 1
    finally:
        release.set()
        await stream.stop()


@pytest.mark.asyncio
async def test_history_failure_is_observable_on_stop_and_releases_the_lease():
    host, stream = await speaking()

    async def fail(*args, **fields):
        raise OSError("storage full")
    host.stage_dialogue = fail
    await stream.audio(packet(24))
    with pytest.raises(OSError, match="storage full"):
        await stream.stop()
    assert host.epoch is None and host.calls[-1][0] == "end"


@pytest.mark.asyncio
async def test_progress_and_terminal_playback_share_an_origin_not_a_generation(monkeypatch):
    clock_ns = 1_000_000_000
    monkeypatch.setattr("gateway.native_duplex.stream.perf_counter_ns", lambda: clock_ns)
    host, stream = await speaking(pending=True)
    try:
        await stream.audio(packet(24))
        await host.waiting.wait()
        host.frames[25][0].update(finished=1)
        await stream.audio(packet(25))
        await stream.control(progress(played=7680, state="drained"), "zh")
        await stream.control(command("drained", generation=1), "zh")
        host.done.set()
        await stream.pending
        clock_ns += 3_000_000
        await stream.flush()
        host.frames[26][0].update(started=2, result_origin=23)
        await stream.audio(packet(26))
        replies = [e for e in host.sent if isinstance(e, dict) and e["type"] == "voice.reply"]
        assert [(e["origin"], e["generation"], e["replyKind"]) for e in replies] == [
            (23, 1, "progress"), (23, 2, "result")]
        assert replies[0]["preparationUs"] == 0 and replies[1]["preparationUs"] == 3000
        assert not any("text" in e for e in replies)
    finally:
        await stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("block", ["answer", "projection"])
async def test_slow_terminal_or_projection_never_blocks_capture_and_user_stop(block):
    host, stream = await speaking(pending=True)
    waiting, release = asyncio.Event(), asyncio.Event()

    async def delay(*args):
        waiting.set()
        await release.wait()
        return "Too late." if block == "answer" else 0

    if block == "answer":
        host.answer = delay
    else:
        host.project_dialogue = delay
    try:
        await stream.audio(packet(24))
        await host.waiting.wait()
        host.done.set()
        await asyncio.sleep(0)
        delivery = asyncio.create_task(stream.flush())
        await asyncio.wait_for(waiting.wait(), 1)
        # A ready event may run before the separately scheduled flush.
        await asyncio.wait({delivery}, timeout=.5)
        assert delivery.done()
        await asyncio.wait_for(stream.audio(packet(25)), .5)
        await asyncio.wait_for(stream.control(command("abort"), "zh"), .5)
        assert not stream.playing and host.sent[-1]["type"] == "voice.yield"
        if block == "answer":
            assert not any(k == "interaction_result" for k, _ in host.calls)
    finally:
        release.set()
        await delivery
        await stream.stop()
    assert sum(k == "interaction_result" for k, _ in host.calls) == (block == "projection")


@pytest.mark.asyncio
async def test_tool_slot_after_a_spoken_ack_corrects_one_generation_only():
    host, stream = await speaking()
    try:
        await stream.audio(packet(24))
        host.frames[25][0].update(interaction=[dict(kind="tool_started")])
        host.frames[26][0].update(interaction=[dict(kind="delegate_proposal", proposal=dict(
            kind="task", text="Please calculate."))])
        await stream.audio(packet(25))
        await stream.audio(packet(26))
        await host.waiting.wait()
        assert stream.playback.kind == "progress"
        messages = [e for e in host.sent if isinstance(e, dict)]
        assert [e for e in messages if e["type"] == "voice.progress"] == [
            command("progress", origin=23, generation=1)]
        assert sum(e["type"] == "voice.reply" for e in messages) == 1
        assert len(host.requests) == 1
    finally:
        await stream.stop()


@pytest.mark.asyncio
async def test_device_progress_through_leading_silence_is_not_an_audible_reply():
    host, stream = await speaking()
    try:
        await stream.audio(packet(24))
        await stream.control(progress(played=1200, audible=False), "zh")
        assert not any(op == "presented" for op, _ in host.calls)
        assert stream.playback.played == 1200
        await stream.control(progress(played=2880, audible=True), "zh")
        await stream.control(progress(played=3600, audible=True), "zh")
        assert sum(op == "presented" for op, _ in host.calls) == 1
        assert stream.playback.snapshot(stream.epoch)["audible"] is True
        with pytest.raises(ValueError):
            await stream.control(progress(played=4000, audible=False), "zh")
    finally:
        await stream.stop()

@pytest.mark.asyncio
async def test_stop_while_terminal_reply_is_behind_ack_leaves_task_in_chat():
    host, stream = await speaking(pending=True)
    try:
        await stream.audio(packet(24))
        await host.waiting.wait()
        host.done.set()
        await stream.pending
        await stream.flush()
        assert stream.response is None and stream.terminal and stream.playing
        await stream.control(command("abort"), "zh")
        assert host.sent[-1] == command("yield", generation=1, taskInChat=True, reason="stopped")
        assert stream.terminal is None and not stream.playing
    finally:
        await stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("arrival", ["before", "crossed", "partial", "unannounced", "abort", "missing", "cut"])
async def test_device_drain_and_remote_yield_keep_one_final_cursor(arrival):
    host, stream = create()
    host.done.clear()
    host.frames[23][0].pop("complete")
    task = host.frames[24][0].pop("interaction")
    host.frames[55][0].update(complete=[2, 42, 55])
    host.frames[56][0].update(started=1, interaction=[dict(kind="reply_text", delta="First.")])
    host.frames[57][0].update(interaction=[dict(kind="tool_started"), *task])
    for index in range(10):
        frame = host.frames[56 + index][0]
        frame.update(audio=[1, index])
        host.frames[56 + index] = frame, bytes(PLAY_BYTES)
    if arrival != "unannounced":
        host.frames[66][0].update(finished=1)
    host.frames[67][0].update(onset=True, interrupted=[1, "user_talk_over"])
    rows = []

    async def stage(origin, **fields):
        rows.append((origin, fields))

    host.stage_dialogue = stage
    final = progress(queued=76800, played=72000, state="drained", audible=True)
    await stream.control(command("start"), "en")
    try:
        for i in range(67):
            await stream.audio(packet(i))
            if i == 57:
                await asyncio.wait_for(host.waiting.wait(), 2)
        await stream.control(progress(queued=61440, played=50337, audible=True), "en")
        if arrival == "before":
            await stream.control(final, "en")
        if arrival == "abort":
            await stream.control(command("abort"), "en")
        else:
            await stream.audio(packet(67))
        await stream.writer.join()
        assert not stream.playing
        if arrival == "crossed":
            await stream.control(progress(queued=69120, played=58497, audible=True), "en")
            with pytest.raises(PermissionError):
                await stream.control(final | {"epoch": "other"}, "en")
            with pytest.raises(ValueError):
                await stream.control(final | {"generation": 2}, "en")
        if arrival == "partial":
            with pytest.raises(ValueError):
                await stream.control(final | {"queuedSamples": 69120, "playedSamples": 58497}, "en")
        elif arrival == "cut":
            await stream.control(final | {"state": "interrupted"}, "en")
        elif arrival not in ("missing", "before"):
            await stream.control(final, "en")
        await stream.control(command("drained", generation=1), "en")
        assert not any(op == "drained" for op, _ in host.calls)
        assert sum(op == "presented" for op, _ in host.calls) == 1
    finally:
        await stream.stop()

    closed = [(origin, fields["playback"]) for origin, fields in rows if fields["close"]]
    assert len(closed) == 1
    origin, cursor = closed[0]
    assert (origin, cursor["generation"], cursor["kind"]) == (55, 1, "progress")
    if arrival in ("before", "crossed"):
        assert not any(row["playback"]["state"] == "interrupted" for _, row in rows)
        assert cursor["state"] == "drained"
    else:
        assert cursor["state"] == "interrupted"
    expected = (76800, 72000) if arrival in ("before", "crossed", "cut") else (61440, 50337)
    assert (cursor["queued_samples"], cursor["played_samples"]) == expected


@pytest.mark.asyncio
async def test_fast_native_packet_pins_played_samples_and_rejects_mid_epoch_changes():
    host, stream = await speaking()
    try:
        host.frames[24] = host.frames[24][0], bytes(6400 * 2)
        await stream.audio(packet(24))
        await stream.control(progress(queued=6400, played=6400, audible=True), "zh")
        assert stream.playback.played == 6400
        with pytest.raises(ValueError, match="unexpected native playback"):
            await stream._output([1, 1], bytes(PLAY_BYTES))
    finally:
        await stream.stop()

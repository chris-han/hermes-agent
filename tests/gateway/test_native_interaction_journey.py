"""Actual candidate worker/stream and canonical local admission; synthetic audio kernels only."""
import asyncio
import struct
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gateway import run
from gateway.config import GatewayConfig
from gateway.native_duplex.authority import Chat
from gateway.native_duplex.channel import exchange_frame
from gateway.native_duplex.engine import Conversation
from gateway.native_duplex.floor import PAD, START, END
from gateway.native_duplex.interaction import TOOL_OPEN, TOOL_CLOSE
from gateway.native_duplex.stream import VoiceStream
from gateway.session import SessionStore
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import Principal
from gateway.session_local import create_local_session
from hermes_state_runtime import claim_session_input, list_session_admissions, settle_session_input
from tests.gateway.test_native_duplex_engine import Native, SILENCE, SPEECH


class SyntheticInteraction(Native):
    """Produces controlled model token choices, not actual model inference."""
    def __init__(self, predictions, delegate_words="Look it up", kind="task"):
        self.predictions = predictions
        self.frame_id = 0
        self.delegate_words = delegate_words
        self.delegate_kind = kind
    def start(self, *args):
        if len(args) >= 2:  # Thinker epoch, not the synthetic Talker
            self.frame_id = 0
        super().start(*args)
    def enable_interaction(self, *, delegate_enabled=False):
        self.calls.append(("enable", delegate_enabled))
    def interaction_step(self, *args, **kwargs):
        self.calls.append(("physical", self.frame_id))
        value = self.predictions.get(self.frame_id, PAD)
        self.frame_id += 1
        return SimpleNamespace(token=value), .001
    def interaction_tool_step(self, token):
        self.calls.append(("tool_slot", token))
        return SimpleNamespace(token={TOOL_OPEN:28, 28:TOOL_CLOSE, TOOL_CLOSE:END}[token])
    def discard_tool(self):
        self.calls.append(("discard_tool",))
    def finish_tool(self):
        self.interaction_tool_step(TOOL_CLOSE)
        return END
    def interaction_result(self, text, status):
        self.calls.append(("result", text, status))
        return [12, 13]
    def interaction_header(self, **kwargs):
        return SimpleNamespace(token=25)
    def decode_interaction(self, ids):
        if ids[0] == TOOL_OPEN:
            return ("<tool_call><function=delegate><parameter=text>" + self.delegate_words
                    + "</parameter><parameter=kind>" + self.delegate_kind + "</parameter></function></tool_call>")
        return "Local answer."


@pytest.mark.asyncio
@pytest.mark.parametrize("valid_delegate", [True, False])
async def test_native_local_audio_while_hermes_work_is_pending(tmp_path, monkeypatch, valid_delegate):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store._db, adapters={}, _draining=False,
                             _adapter_for_source=lambda source: None, _cached_agent_for=lambda route: None)
    owner = await initialize_session_authority(runner, profile_id="p", instance_id="current")
    db = owner.db
    actor = Principal("human", "p", frozenset({"session:create", "session:read", "session:submit"}), "voice")
    ref = create_local_session(owner, actor, dict(request_id="mic", source="gui", cwd=str(tmp_path),
                                                   model="thinking-model", toolsets=[]))
    owner.sessions[ref.session_id].subscribers["window"] = replace(actor, transport_id="desktop")
    owner._schedule = lambda ref: None
    route = Chat(SimpleNamespace(actor=actor, native_owner=True, authority=owner), ref)
    # First utterance closes at 20, native Thinker proposes work at 21.
    # Next utterance closes at 44, local sentence at 45.
    model = SyntheticInteraction({21: TOOL_OPEN, 45: START, 46: END},
                                 "Native model task", "task" if valid_delegate else "cancel")
    state = SimpleNamespace(epoch=None, conversation=Conversation(
        model, model, model, model, lambda _: [13, 14]))
    events, audio = [], []
    submitted = asyncio.Event()

    class Device:
        def status(self, key): return "ready"
        async def start(self, key, epoch, language, history, **identity):
            reply, _ = exchange_frame(state, dict(op="start", epoch=epoch, language=language, history=history, **identity), b"")
            return reply["op"] == "started"
        async def call(self, key, op, data=b"", **fields):
            return exchange_frame(state, dict(epoch=state.epoch, op=op, **fields), data)
        async def end(self, key):
            await self.call(key, "end")
        async def send_json(self, msg):
            events.append((msg["type"], msg.get("generation")))
            if msg["type"] == "voice.delegateSubmitted":
                submitted.set()
        async def send_bytes(self, data):
            audio.append(struct.unpack_from("<II", data))
    device = Device()
    scope = dict(epoch="window", profile="p", session=ref.session_id)
    stream = VoiceStream(device, device, route, object(), scope)

    def rows():
        return list_session_admissions(db, session_id=ref.session_id, pending_only=False)
    async def frame(block):
        await stream.audio(struct.pack("<I", stream.sequence) + block)
    async def say():
        for block in [SPEECH] * 8 + [SILENCE] * 13:
            await frame(block)

    await stream.control(dict(scope, type="voice.start"), "en")
    try:
        await say()
        assert not rows()  # Audio alone must never submit.
        for _ in range(3):
            await frame(SILENCE)
        if valid_delegate:
            # The DB may become visible before the async receipt returns.
            await asyncio.wait_for(submitted.wait(), 3)
            assert len(rows()) == 1
            assert rows()[0]["payload"]["text"] == "Native model task"
            assert rows()[0]["payload"]["surface_v1"]["native_duplex"]["utterance"] == {
                "start": 0, "last": 7, "end": 20, "frame": 21, "epoch": stream.epoch, "kind": "task"}
            assert ("voice.delegateSubmitted", None) in events
            started = claim_session_input(db, epoch=owner.epoch, session_id=ref.session_id)
            assert started["status"] == "started"
        else:
            await asyncio.sleep(0)
            assert not rows() and stream.response is None
            assert ("voice.delegateRejected", None) in events

        await say()
        assert len(rows()) == int(valid_delegate)
        assert not audio
        # Local native text -> existing Talker, not a terminal Chat answer.
        for _ in range(3):
            await frame(SILENCE)
        assert ("voice.reply", 1) in events and audio[0] == (1, 0)
        assert not any(call[0] == "result" for call in model.calls)
        if valid_delegate:
            assert rows()[0]["status"] == "started" and not stream.response.done()

        for _ in range(4):
            await frame(SPEECH)
        assert ("voice.yield", 1) in events
        old_count = len(audio)
        if valid_delegate:
            staged = [item for _, item in route.dialogue_history.pending()]
            assert any(item['user'] is None and item['assistant'] == 'Local answer.' for item in staged)
            # The running Hermes writer still owns the canonical transcript.
            assert route.dialogue_history.project() == 0
        for _ in range(13):
            await frame(SILENCE)
        assert len(audio) == old_count
        assert len(rows()) == int(valid_delegate)
        if valid_delegate:
            result = {"result": {"final_response": "Trusted task result", "messages": []}, "usage": {}}
            settle_session_input(db, epoch=owner.epoch, admission_id=started["admission_id"],
                                 generation=started["generation"], outcome="completed", result=result)
            await owner._resolve_settled_waiter(started["admission_id"], {})
            await asyncio.wait_for(stream.response, 3)
            await stream.flush()
            await frame(SILENCE)
            # A later confirmed utterance defers the old result to Chat.
            assert not any(call[0] == "result" for call in model.calls)
            assert len(audio) == old_count and events.count(("voice.reply", 1)) == 1
        from gateway.session_local_recovery import local_history
        assert model.frame_id == stream.sequence
        history = local_history(owner, ref)
        assert not any(row.get('role') == 'user' for row in history)
        assert sum(row.get('content') == 'Local answer.' for row in history) == 1
        assert route.dialogue_history.project() == 0
    finally:
        await stream.stop()
        db.close()


@pytest.mark.asyncio
async def test_cold_owner_recovers_unclosed_local_receipt_without_duplicate_or_provider(tmp_path, monkeypatch):
    from gateway.native_duplex.history import project_owner_idle
    from gateway.session_local_recovery import local_history

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store._db, adapters={}, _draining=False,
                             _adapter_for_source=lambda source: None, _cached_agent_for=lambda route: None)
    owner = await initialize_session_authority(runner, profile_id="p", instance_id="current")
    db = owner.db
    actor = Principal("human", "p", frozenset({"session:create", "session:read", "session:submit"}), "voice")
    ref = create_local_session(owner, actor, dict(request_id="cold", source="gui", cwd=str(tmp_path),
                                                   model="thinking-model", toolsets=[]))
    owner.sessions[ref.session_id].subscribers["window"] = replace(actor, transport_id="desktop")
    route = Chat(SimpleNamespace(actor=actor, native_owner=True, authority=owner), ref)
    route.start("cold-native-epoch", "en")
    try:
        await route.stage_dialogue(15, user="Original local question")
        await route.stage_dialogue(15, assistant="Local answer")
        runner._native_voice = SimpleNamespace(lease=object())
        assert project_owner_idle(owner, ref, actor) == 0  # Current live voice owns this unclosed record.
        assert not local_history(owner, ref)
        route.end()
        runner._native_voice.lease = None
        events = owner.sessions[ref.session_id].event_stream
        epoch, seq = events.watermark()
        revision = owner._handle(ref).revision
        assert project_owner_idle(owner, ref, actor) == 1
        assert owner._handle(ref).revision == revision + 1
        changed = events.since(epoch, seq)["events"]
        assert len(changed) == 1 and changed[0]["type"] == "session.updated"
        assert changed[0]["payload"]["history_changed"] is True
        assert changed[0]["payload"]["session_id"] == ref.session_id
        rows = local_history(owner, ref)
        assert [(row["role"], row["content"]) for row in rows] == [
            ("user", "Original local question"), ("assistant", "Local answer")]
        assert project_owner_idle(owner, ref, actor) == 0
        assert not route.dialogue_history.pending()
        assert not list_session_admissions(db, session_id=ref.session_id, pending_only=False)

        # A second canonical session on the same owner/profile cannot inherit
        # the preceding conversation, even when reusing the native worker.
        new_ref = create_local_session(owner, actor, dict(
            request_id="new-native", source="gui", cwd=str(tmp_path), model="thinking-model", toolsets=[]))
        assert new_ref.session_id != ref.session_id
        owner.sessions[new_ref.session_id].subscribers["window"] = replace(actor, transport_id="desktop")
        other = Chat(SimpleNamespace(actor=actor, native_owner=True, authority=owner), new_ref)
        assert "Original local question" in route.history() and "Local answer" in route.history()
        assert other.history() == ""
        model = SyntheticInteraction({0: START, 1: END, 20: START, 21: END})
        state = SimpleNamespace(epoch=None, conversation=Conversation(
            model, model, model, model, lambda _: [13, 14]))
        for target, epoch in ((route, "reopen"), (other, "different")):
            target.start(epoch, "en")
            meta, _ = exchange_frame(state, dict(op="start", epoch=epoch,
                                                  language="en", history=target.history()), b"")
            assert meta["epoch"] == epoch
            if epoch == "different":
                with pytest.raises(ValueError, match="inactive native epoch"):
                    exchange_frame(state, dict(op="listen", epoch="reopen", frame=0), SILENCE)
            for sequence in range(4):
                meta, _ = exchange_frame(state, dict(op="listen", epoch=epoch, frame=sequence), SILENCE)
                assert "audio" not in meta and "interaction" not in meta
            # Ordinary text in the SAME session uses its canonical queue
            # independent of the live native microphone and never grants a
            # different epoch permission to speak.
            if epoch == "different":
                from gateway.session_contract import Submission
                owner._schedule = lambda ref: None
                receipt = await owner.submit(actor, Submission(
                    "typed-during-native", new_ref, {"text": "Typed request"}, "queue"))
                assert receipt.ref == new_ref and receipt.status == "queued"
                assert len(list_session_admissions(db, session_id=new_ref.session_id, pending_only=False)) == 1
            for sequence in range(4, 20):
                meta, _ = exchange_frame(state, dict(op="listen", epoch=epoch, frame=sequence),
                                         SPEECH if sequence < 7 else SILENCE)
            assert meta["complete"] == [4, 6, 19]
            with pytest.raises(ValueError):
                exchange_frame(state, dict(op="resolve", epoch=epoch, origin=19,
                                           accepted=True, words="forged transcript"), b"")
            for sequence in range(20, 23):
                meta, _ = exchange_frame(state, dict(op="listen", epoch=epoch, frame=sequence), SILENCE)
            assert meta["audio"] == [1, 0]
            meta, _ = exchange_frame(state, dict(op="end", epoch=epoch), b"")
            assert meta["op"] == "ended" and state.epoch is None
            target.end()
    finally:
        db.close()


def test_private_channel_reports_span_without_copying_microphone_audio():
    model = SyntheticInteraction({})
    state = SimpleNamespace(epoch=None, conversation=Conversation(
        model, model, model, model, lambda _: [13, 14]))
    exchange_frame(state, dict(op="start", epoch="overlap", language="en", history=""), b"")
    try:
        for sequence in range(16):
            value = SPEECH if sequence < 3 else SILENCE
            meta, block = exchange_frame(state, dict(op="listen", epoch="overlap", frame=sequence), value)
            assert not block and "preview" not in meta
        assert meta["complete"] == [0, 2, 15] and "audio" not in meta
    finally:
        exchange_frame(state, dict(op="end", epoch="overlap"), b"")


def test_native_acknowledgment_audio_precedes_delegate_and_backchannel_has_no_ack():
    from gateway.native_duplex.speech import WAIT, PLAY_BYTES

    class AckModel(SyntheticInteraction):
        def decode_interaction(self, ids):
            if ids[0] == TOOL_OPEN:
                return "<tool_call><function=delegate><parameter=text>Look it up</parameter></function></tool_call>"
            return "好的。"
        def start_stream(self, chunks):
            self.calls.append(("stream_start", chunks))
            self.waiting = False
        def append_stream(self, chunks, *, final=False):
            self.calls.append(("stream_append", chunks, final))
        def step(self, *args):
            if args:
                return super().step(*args)
            if not self.waiting:
                self.waiting = True
                return bytes(PLAY_BYTES)
            return WAIT

    model = AckModel({21: START, 25: TOOL_OPEN})
    c = Conversation(model, model, model, model, lambda _: [13, 14])
    c.start("zh", "")
    try:
        for sequence in range(21):
            frame = c.ingest(sequence, SPEECH if sequence < 8 else SILENCE)
            assert not frame.audio and not frame.interaction
        opening = c.ingest(21, SILENCE)
        assert opening.started == 1 and opening.audio is None
        assert c.ingest(22, SILENCE).audio == (1, 0, bytes(PLAY_BYTES))
        assert not c.take_delegate(20, 22)
        assert c.ingest(23, SILENCE).audio is None
        assert c.ingest(24, SILENCE).audio is None
        events = c.ingest(25, SILENCE).interaction
        assert [e.kind for e in events] == ["tool_started", "delegate_proposal"]
        assert c.take_delegate(20, 25)
        assert not c.take_delegate(20, 25)
        assert any(item[0] == "stream_append" and item[-1] for item in model.calls)
        frames = [c.ingest(sequence, SPEECH) for sequence in range(26, 30)]
        assert frames[-1].interrupted == (1, "user_talk_over")
        assert c.ingest(30, SILENCE).audio is None
        assert not c.take_delegate(20, 25)
    finally:
        c.end()


@pytest.mark.parametrize("history", ["previous assistant response", ""])
def test_fresh_native_epoch_never_speaks_until_current_input_is_complete(history):
    # Simulate hostile stale lexical START/END predictions on silent input,
    # independently of whether the correct scoped history is nonempty.
    model = SyntheticInteraction({0: START, 1: END, 20: START, 21: END})
    c = Conversation(model, model, model, model, lambda _: [13, 14])
    c.start("zh", history)
    try:
        assert ("start", "zh", history) in model.calls
        for sequence in range(4):
            frame = c.ingest(sequence, SILENCE)
            assert frame.audio is None and frame.started is None and not frame.interaction
        for sequence in range(4, 20):
            frame = c.ingest(sequence, SPEECH if sequence < 7 else SILENCE)
        assert frame.complete is not None
        assert frame.complete.completed == 19
        for sequence in range(20, 23):
            frame = c.ingest(sequence, SILENCE)
        assert frame.audio is not None and frame.audio[:2] == (1, 0)
    finally:
        c.end()

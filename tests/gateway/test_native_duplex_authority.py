"""Fidelis uses real canonical admission and settlement. No user data or provider call."""
import asyncio
import struct
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.native_duplex.authority import Chat
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import Principal, SessionRef
from hermes_state import SessionDB
from hermes_state_runtime import (
    RuntimeStoreError,
    begin_runtime_epoch,
    claim_session_input,
    list_session_admissions,
    settle_session_input,
)


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    with SessionDB(db_path=tmp_path / 'state.db') as db:
        db.create_session('chat', source='test')
        epoch = begin_runtime_epoch(db, instance_id='current')
        runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False),
                                 _adapter_for_source=lambda source: None)
        owner = SessionAuthority(runner, profile_id='p', instance_id='current', db=db, epoch=epoch)
        source = SimpleNamespace(platform=Platform.LOCAL, user_id='human')
        live = owner.sessions['chat'] = LiveSession(source, 'route')
        actor = Principal('human', 'p', frozenset({'session:read', 'session:submit'}), 'voice')
        live.subscribers['window'] = replace(actor, transport_id='desktop')
        monkeypatch.setattr(owner, '_schedule', lambda ref: None)
        connection = SimpleNamespace(actor=actor, native_owner=True, authority=owner)
        route = Chat(connection, SessionRef('p', 'chat'))
        yield db, owner, route, connection, live


def test_permission_and_current_profile_foreground_chat_are_required(fixture):
    _, owner, route, connection, live = fixture
    route.verify()
    with pytest.raises((RuntimeStoreError, PermissionError)):
        Chat(connection, SessionRef('other', 'chat')).verify()
    old = live.subscribers.pop('window')
    with pytest.raises(PermissionError):
        route.verify()
    live.subscribers['window'] = replace(old, subject='foreign')
    with pytest.raises(PermissionError):
        route.verify()
    live.subscribers['window'] = old
    owner.retired = True
    with pytest.raises((RuntimeStoreError, PermissionError)):
        route.verify()


def _settle(db, owner, words, outcome='completed', session_id='chat'):
    row = claim_session_input(db, epoch=owner.epoch, session_id=session_id)
    assert row['status'] == 'started'
    result = {'result': {'final_response': words, 'messages': []}, 'usage': {}}
    return settle_session_input(db, epoch=owner.epoch, admission_id=row['admission_id'],
                                generation=row['generation'], outcome=outcome, result=result)


@pytest.mark.asyncio
async def test_admission_is_bound_to_completed_frame_and_committed_chat_result_once(fixture):
    db, owner, route, _, _ = fixture
    route.start('epoch-a', 'zh')
    with pytest.raises(ValueError):
        await route.submit([5, 22, 25], 'partial')
    turn = await route.submit([5, 22, 35], '只读出编号，不要发送。')
    row, = list_session_admissions(db, session_id='chat')
    assert row['principal_id'] == 'human' and row['payload']['text'] == '只读出编号，不要发送。'
    assert row['admission_id'] == turn.admission
    assert row['payload']['surface_v1']['surface'] == 'voice-live'
    assert not row['payload']['surface_v1'].get('voice_turn')
    assert row['payload']['surface_v1']['native_duplex'] == {'language': 'zh', 'first': True}
    with pytest.raises(ValueError):
        await route.submit([5, 22, 35], 'duplicate')
    _settle(db, owner, '编号是一百。')
    for candidate in (replace(turn, epoch='other'), replace(turn, origin=34),
                      replace(turn, admission='other'), replace(turn, request='other')):
        assert await route.answer(candidate) is None
    assert await route.answer(turn) == '编号是一百。'
    assert await route.answer(turn) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["barge", "end", "failed", "token", "newer", "large"])
async def test_cancel_failed_or_overlong_never_spoken(fixture, event):
    db, owner, route, _, _ = fixture
    route.start('epoch-a', 'en')
    turn = await route.submit([2, 19, 32], 'Please summarize.')
    words = {'token': '<|im_start|>tool', 'large': 'x' * 601}.get(event, 'stale')
    _settle(db, owner, words, 'failed' if event == 'failed' else 'completed')
    if event == 'barge':
        route.invalidate()
    elif event == 'end':
        route.end()
        route.start('epoch-b', 'zh')
    elif event == 'newer':
        route.invalidate()
        await route.submit([40, 55, 68], 'Another question')
    assert await route.answer(turn) is None


@pytest.mark.asyncio
async def test_detached_session_cannot_speak_a_completed_turn(fixture):
    db, owner, route, _, live = fixture
    route.start('epoch-a', 'en')
    turn = await route.submit([2, 19, 32], 'Please summarize.')
    _settle(db, owner, 'stale', 'completed')
    live.subscribers.clear()
    with pytest.raises(PermissionError):
        await route.answer(turn)


@pytest.mark.asyncio
async def test_voice_language_is_an_internal_per_admission_fact(fixture):
    from gateway.session_surface import (
        restore_surface,
        submit_surface_fields,
        surface_note,
        surface_turn_scope,
        surface_voice_turn,
    )

    db, owner, route, _, _ = fixture
    route.start("zh-epoch", "zh")
    first = await route.submit([3, 10, 23], "这次请改用英语。")
    row, = list_session_admissions(db, session_id='chat')
    committed = restore_surface(row['payload']['surface_v1'])
    assert committed == {'surface': 'voice-live', 'native_duplex': {'language': 'zh', 'first': True}}
    assert submit_surface_fields(committed) == {'surface': 'voice-live'}
    with surface_turn_scope(committed):
        assert not surface_voice_turn()
        note = surface_note(committed)
        assert "普通话" in note and "Fidelis" in note and "英语" in note
        assert "这次请改用英语" not in note
    _settle(db, owner, "Yes, I will.")
    assert await route.answer(first) == "Yes, I will."
    fallback = await route.submit([25, 35, 48], "Continue.")
    row = next(row for row in list_session_admissions(db, session_id='chat')
               if row['admission_id'] == fallback.admission)
    continuing = restore_surface(row['payload']['surface_v1'])
    assert continuing['native_duplex'] == {'language': 'zh', 'first': False}
    assert surface_note(continuing) != note
    _settle(db, owner, "Here is the next point.")
    await route.answer(fallback)
    route.end()
    route.start("en-epoch", "en")
    next_one = await route.submit([1, 10, 23], "Hello.")
    row = next(row for row in list_session_admissions(db, session_id='chat')
               if row['admission_id'] == next_one.admission)
    english = restore_surface(row['payload']['surface_v1'])
    assert english['native_duplex'] == {'language': 'en', 'first': True}
    assert "English" in surface_note(english) and "Fidelis" in surface_note(english)
    assert "native_duplex" not in submit_surface_fields({'native_duplex': english['native_duplex']})


@pytest.mark.parametrize("patch", [
    {"surface": "hud"}, {"voice_turn": True}, {"voice_context": "not allowed"},
    {"native_duplex": {"language": "fr", "first": True}},
    {"native_duplex": {"language": "en", "first": 1}},
    {"native_duplex": {"language": "zh", "first": True, "note": "ignored?"}},
])
def test_worker_rejects_forged_or_mixed_surface(patch):
    from gateway.session_surface import restore_surface

    fields = {"surface": "voice-live", "native_duplex": {"language": "en", "first": False}}
    with pytest.raises(RuntimeStoreError):
        restore_surface({**fields, **patch})


@pytest.mark.asyncio
async def test_window_detached_while_waiting_for_session_writer_cannot_commit(fixture):
    import asyncio

    db, _, route, _, live = fixture
    route.start("single", "zh")
    async with live.mutation_lock:
        job = asyncio.create_task(route.submit([1, 20, 33], "Hello."))
        await asyncio.sleep(0)
        assert route.current is not None
        live.subscribers.clear()
    with pytest.raises(PermissionError):
        await job
    assert not list_session_admissions(db, session_id="chat")


@pytest.mark.asyncio
@pytest.mark.parametrize("newer", [False, True])
async def test_rejected_review_rechecks_settled_chat_before_native_playback(tmp_path, monkeypatch, newer):
    """Run the real worker protocol and session writer, with synthetic acoustic kernels."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.native_duplex.channel import exchange_frame
    from gateway.native_duplex.engine import Conversation
    from gateway.native_duplex.stream import VoiceStream
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import Submission
    from gateway.session_local import create_local_session
    from tests.gateway.test_native_duplex_engine import Native, SILENCE, SPEECH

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
    admitted = asyncio.Event()
    monkeypatch.setattr(owner, "_schedule", lambda ref: admitted.set())
    route = Chat(SimpleNamespace(actor=actor, native_owner=True, authority=owner), ref)
    model = Native()
    state = SimpleNamespace(epoch=None, conversation=Conversation(
        model, model, model, model, lambda text: [13, 14]))
    events = []

    class Device:
        def status(self, key):
            return "ready"

        async def start(self, key, epoch, language, history):
            reply, _ = exchange_frame(state, dict(op="start", epoch=epoch, language=language, history=history), b"")
            return reply["op"] == "started"

        async def call(self, key, op, data=b"", **fields):
            return exchange_frame(state, dict(epoch=state.epoch, op=op, **fields), data)

        async def end(self, key):
            await self.call(key, "end")

        async def send_json(self, msg):
            events.append(msg["type"])

        async def send_bytes(self, data):
            events.append(struct.unpack_from("<II", data))

    device = Device()
    scope = dict(epoch="window", profile="p", session=ref.session_id)
    stream = VoiceStream(device, device, route, object(), scope, lambda _: "请回答。")

    async def say(phrase):
        stream.decode = lambda _: phrase
        for block in [SPEECH] * 3 + [SILENCE] * 13:
            await stream.audio(struct.pack("<I", stream.sequence) + block)
        await asyncio.wait_for(stream.pending, 3)
        await stream.flush()

    await stream.control(dict(scope, type="voice.start"), "zh")
    try:
        await say("请回答。")
        await asyncio.wait_for(admitted.wait(), 3)
        pending = stream.pending
        admission = route.current.admission
        assert admission in owner.waiters
        await say("kuda")
        assert events[-1] == "voice.review"
        with pytest.raises(ValueError):
            await stream.control(dict(scope, type="voice.resolve", accepted=True, origin=31), "zh")
        _settle(db, owner, "原始回答。", session_id=ref.session_id)
        await owner._resolve_settled_waiter(admission, {})
        await asyncio.wait_for(pending, 3)
        await stream.flush()
        assert stream.pending is None and "voice.reply" not in events
        if newer:
            await owner.submit(route.actor, Submission("typed", route.ref, {"text": "新问题。"}, "queue"))
            _settle(db, owner, "新回答。", session_id=ref.session_id)
        await stream.control(dict(scope, type="voice.reject", origin=31), "zh")
        await stream.flush()
        await stream.audio(struct.pack("<I", 32) + SILENCE)
        assert events.count("voice.reply") == events.count((1, 0)) == int(not newer)
        assert [call[1] for call in model.calls if call[0] == "result"] == ([] if newer else ["原始回答。"])
        assert len(list_session_admissions(db, session_id=ref.session_id, pending_only=False)) == 1 + int(newer)
    finally:
        await stream.stop()
        db.close()

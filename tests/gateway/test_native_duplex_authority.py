"""Fidelis uses real canonical admission and settlement. No user data or provider call."""
import asyncio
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
        await route.submit([5, 22, 25], 'partial', frame=26)
    turn = await route.submit([5, 22, 35], '只读出编号，不要发送。', frame=36)
    row, = list_session_admissions(db, session_id='chat')
    assert row['principal_id'] == 'human' and row['payload']['text'] == '只读出编号，不要发送。'
    assert row['admission_id'] == turn.admission
    assert row['payload']['surface_v1']['surface'] == 'voice-live'
    assert not row['payload']['surface_v1'].get('voice_turn')
    assert row['payload']['surface_v1']['native_duplex'] == {
        'language': 'zh', 'first': True,
        'utterance': dict(epoch='epoch-a', start=5, last=22, end=35, frame=36, kind='task')}

    with pytest.raises(ValueError):
        await route.submit([5, 22, 35], 'duplicate', frame=36)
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
    turn = await route.submit([2, 19, 32], 'Please summarize.', frame=33)
    words = {'token': '<|im_start|>tool', 'large': 'x' * 601}.get(event, 'stale')
    _settle(db, owner, words, 'failed' if event == 'failed' else 'completed')
    if event == 'barge':
        route.invalidate()
    elif event == 'end':
        route.end()
        route.start('epoch-b', 'zh')
    elif event == 'newer':
        route.invalidate()
        await route.submit([40, 55, 68], 'Another question', frame=69)
    assert await route.answer(turn) is None


@pytest.mark.asyncio
async def test_detached_session_cannot_speak_a_completed_turn(fixture):
    db, owner, route, _, live = fixture
    route.start('epoch-a', 'en')
    turn = await route.submit([2, 19, 32], 'Please summarize.', frame=33)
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
    first = await route.submit([3, 10, 23], "这次请改用英语。", frame=24)
    row, = list_session_admissions(db, session_id='chat')
    committed = restore_surface(row['payload']['surface_v1'])
    assert committed['native_duplex']['utterance']['frame'] == 24
    assert committed['native_duplex']['first'] is True
    assert submit_surface_fields(committed) == {'surface': 'voice-live'}
    with surface_turn_scope(committed):
        assert not surface_voice_turn()
        note = surface_note(committed)
        assert "普通话" in note and "Fidelis" in note and "英语" in note
        assert "这次请改用英语" not in note
    _settle(db, owner, "Yes, I will.")
    assert await route.answer(first) == "Yes, I will."
    fallback = await route.submit([25, 35, 48], "Continue.", frame=49)
    row = next(row for row in list_session_admissions(db, session_id='chat')
               if row['admission_id'] == fallback.admission)
    continuing = restore_surface(row['payload']['surface_v1'])
    assert continuing['native_duplex']['first'] is False and continuing['native_duplex']['language'] == 'zh'
    assert surface_note(continuing) != note
    _settle(db, owner, "Here is the next point.")
    await route.answer(fallback)
    route.end()
    route.start("en-epoch", "en")
    next_one = await route.submit([1, 10, 23], "Hello.", frame=24)
    row = next(row for row in list_session_admissions(db, session_id='chat')
               if row['admission_id'] == next_one.admission)
    english = restore_surface(row['payload']['surface_v1'])
    assert english['native_duplex']['first'] is True and english['native_duplex']['language'] == 'en'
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

    fields = {"surface": "voice-live", "native_duplex": {"language": "en", "first": False,
        "utterance": dict(epoch="live", start=1, last=10, end=23, frame=24, kind="task")}}
    with pytest.raises(RuntimeStoreError):
        restore_surface({**fields, **patch})


@pytest.mark.asyncio
async def test_window_detached_while_waiting_for_session_writer_cannot_commit(fixture):
    db, _, route, _, live = fixture
    route.start("single", "zh")
    async with live.mutation_lock:
        job = asyncio.create_task(route.submit([1, 20, 33], "Hello.", frame=34))
        await asyncio.sleep(0)
        assert route.current is not None
        live.subscribers.clear()
    with pytest.raises(PermissionError):
        await job
    assert not list_session_admissions(db, session_id="chat")


@pytest.mark.asyncio
async def test_replayed_or_foreign_action_frame_cannot_admit(fixture):
    db, _, route, _, _ = fixture
    route.start("current", "zh")
    for frame in (False, -1, 21, 21.99):
        with pytest.raises(ValueError):
            await route.submit([1, 10, 23], "bad", frame=frame)
    assert not list_session_admissions(db, session_id="chat")


@pytest.mark.asyncio
async def test_typed_successor_invalidates_settled_voice_result(fixture):
    from gateway.session_contract import Submission
    db, owner, route, _, _ = fixture
    route.start("live", "zh")
    turn = await route.submit([1, 10, 23], "请回答。", frame=24)
    _settle(db, owner, "过期回答。")
    await owner.submit(route.actor, Submission("typed", route.ref, {"text": "新问题。"}, "queue"))
    _settle(db, owner, "新回答。")
    assert await route.answer(turn) is None


@pytest.mark.parametrize("proposal", [
    "先别操作，等我说完。", "请暂时不要搜索。", "我还没有说完", "等一下，先停止。",
    "等等。", "等等，我改变主意了。", "等等，我改变主意了，先别发。",
    "等一下，我改变主意了，请不要继续。", "等等，改成，等我说完。",
    "等等，我改变主意了，/approve", "等等，我改变主意了，我还没有问完。",
    "等等，我改变主意了，只是不想继续。", "等等，我改变主意了，请。",
    "Wait, I changed my mind, please do not send this.", "Wait, I changed my mind.",
    "Do not look it up.", "Please don't send this yet.", "Wait a second.", "I'm not finished.",
])
@pytest.mark.asyncio
async def test_withheld_or_incomplete_request_never_enters_chat(fixture, proposal):
    db, _, route, _, _ = fixture
    route.start("voice", "zh")
    with pytest.raises(ValueError):
        await route.submit([1, 17, 30], proposal, frame=31)
    assert not list_session_admissions(db, session_id="chat")
    assert route.current is None and route.latest == -1


def test_backend_name_is_resolved_only_from_the_authenticated_chat(fixture, monkeypatch):
    from gateway import session_local

    _, owner, route, _, _ = fixture
    calls = []
    def info(resolved, ref):
        calls.append((resolved, ref))
        return {"model": "team/selected.v2"}

    monkeypatch.setattr(session_local, "local_session_info", info)
    assert route.backend_model() == "team/selected.v2"
    assert calls == [(owner, route.ref)]
    for invalid in ("model\nclaim", "wrong<|im_end|>", "scheme://private", "x" * 400, None):
        monkeypatch.setattr(session_local, "local_session_info", lambda *args: {"model": invalid})
        assert not route.backend_model()
    owner.sessions["chat"].subscribers.clear()
    with pytest.raises(PermissionError):
        route.backend_model()


@pytest.mark.asyncio
@pytest.mark.parametrize("proposal", [
    "等等，我改变主意了，只说火车的优点。",
    "等一下，我改主意了，请只列出作者，不要联网。",
    "Wait, I changed my mind. Please summarize the first paragraph only.",
])
async def test_explicit_correction_keeps_its_full_context_and_limits(fixture, proposal):
    db, _, route, _, _ = fixture
    route.start("voice", "zh")
    await route.submit([1, 17, 30], proposal, frame=31)
    row, = list_session_admissions(db, session_id="chat")
    assert row["payload"]["text"] == proposal


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["reject", "confirm", "no-control", "running", "claimed"])
async def test_pending_voice_control_needs_one_bound_confirmation_and_leaves_typed_work(fixture, decision):
    from gateway.native_duplex.stream import VoiceStream
    from gateway.session_contract import Submission
    from gateway.session_controls import AuthorityConnection

    db, owner, original, _, _ = fixture
    messages, calls = [], []

    class Device:
        def status(self, key):
            return "ready"

        async def send_json(self, message):
            messages.append(message)

        async def call(self, key, op):
            calls.append(op)

    device = Device()
    capabilities = ["session:read", "session:submit"]
    if decision != "no-control":
        capabilities.append("session:control")
    connection = AuthorityConnection(owner, device, dict(
        provider="local", user_id="human", native_bootstrap=True, profile_id="p",
        instance_id="current", capabilities=capabilities))
    route = Chat(connection, original.ref)
    route.start("live", "zh")
    turn = await route.submit([1, 10, 23], "请整理资料。", frame=24)
    await owner.submit(route.actor, Submission("typed", route.ref, {"text": "另一份资料。"}, "queue"))
    scope = dict(epoch="window", profile="p", session=route.ref.session_id)
    stream = VoiceStream(device, device, route, "worker", scope)
    stream.epoch, stream.delegated_origin = route.epoch, turn.origin
    stream.response = asyncio.create_task(route.wait(turn))
    stream.stamp = (30, 44, 57)

    stops = []

    def claim():
        running = claim_session_input(db, epoch=owner.epoch, session_id="chat")
        assert running["admission_id"] == turn.admission
        owner.adopt_agent("chat", running["generation"], SimpleNamespace(hard_interrupt=lambda: stops.append("stop")))

    def statuses():
        rows = list_session_admissions(db, session_id="chat", pending_only=False)
        return {row["admission_id"]: (row["status"], row["outcome"]) for row in rows}

    if decision == "running":
        claim()
    try:
        await stream._delegate({"kind": "cancel", "text": "请取消。"}, 58)
        if decision == "no-control":
            assert messages[-1]["type"] == "voice.inChat" and stream.review is None
        else:
            assert messages[-1]["type"] == "voice.review" and messages[-1]["origin"] == 57
        queued = statuses()
        assert len(queued) == 2
        expected_voice = "started" if decision == "running" else "queued"
        assert queued[turn.admission] == (expected_voice, None)
        assert all(value == ("queued", None) for key, value in queued.items() if key != turn.admission)
        confirm = dict(scope, type="voice.confirm", origin=57)
        with pytest.raises(PermissionError):
            await stream.control(dict(confirm, session="foreign"), "zh")
        await stream.control(dict(confirm, origin=56), "zh")
        assert statuses() == queued and not calls
        expected = queued.copy()
        if decision == "claimed":
            claim()
            expected[turn.admission] = ("started", None)
        control = dict(confirm, type="voice.reject") if decision == "reject" else confirm
        await stream.control(control, "zh")
        if decision in ("no-control", "claimed"):
            assert messages[-1]["type"] == "voice.inChat"
        if decision == "running":
            assert messages[-1] == dict(scope, type="voice.yield", generation=stream.generation,
                                        reason="stopped", taskInChat=True)
            assert stream.response is not None and not stream.response.done()
        if decision == "confirm":
            expected[turn.admission] = ("terminal", "cancelled")
        await stream.control(confirm, "zh")
        assert stream.review is None and statuses() == expected
        assert calls == (["abort"] if decision in ("confirm", "running") else [])
        assert stops == (["stop"] if decision == "running" else [])
        if decision == "confirm":
            assert messages[-1]["type"] == "voice.yield" and "taskInChat" not in messages[-1]
    finally:
        await stream._discard()
        route.end()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,mode", [
    ("task", "apply"), ("interrupt", "apply"), ("task", "queued"),
    ("task", "denied"), ("task", "reject"), ("task", "settled"),
    ("task", "newer"), ("task", "unavailable"), ("task", "declined"),
])
async def test_voice_follow_up_targets_only_the_confirmed_running_admission(fixture, kind, mode):
    from gateway.native_duplex.stream import VoiceStream
    from gateway.session_contract import Submission
    from gateway.session_controls import AuthorityConnection

    db, owner, original, _, _ = fixture
    events, steers = [], []

    class Device:
        def status(self, key):
            return "ready"

        async def send_json(self, message):
            events.append(message)

    device = Device()
    rights = ["session:read", "session:submit"]
    if mode != "denied":
        rights.append("session:control")
    connection = AuthorityConnection(owner, device, dict(
        provider="local", user_id="human", native_bootstrap=True,
        profile_id="p", instance_id="current", capabilities=rights))
    route = Chat(connection, original.ref)
    route.start("live", "zh")
    turn = await route.submit([1, 10, 23], "请比较火车和飞机。", frame=24)
    typed = await owner.submit(route.actor, Submission("typed", route.ref, {"text": "另一项。"}, "queue"))
    text = "等等，我改变主意了，只说火车的优点。"

    def steer(words):
        steers.append(words)
        return mode != "declined"

    if mode != "queued":
        row = claim_session_input(db, epoch=owner.epoch, session_id="chat")
        assert row["admission_id"] == turn.admission
        agent = SimpleNamespace() if mode == "unavailable" else SimpleNamespace(steer=steer)
        owner.adopt_agent("chat", row["generation"], agent)

    scope = dict(epoch="window", profile="p", session="chat")
    stream = VoiceStream(device, device, route, "worker", scope)
    stream.epoch, stream.delegated_origin = route.epoch, turn.origin
    stream.response = asyncio.create_task(route.wait(turn))
    stream.stamp = (30, 44, 57)
    try:
        await stream._delegate(dict(kind=kind, text=text), 58)
        if mode == "denied":
            assert events[-1]["type"] == "voice.steerUnavailable" and stream.review is None
        else:
            assert events[-1] == dict(scope, type="voice.steerReview", origin=57, text=text)
        send = dict(scope, type="voice.steer", origin=57)
        with pytest.raises(ValueError):
            await stream.control(dict(send, text="replacement"), "zh")
        with pytest.raises(PermissionError):
            await stream.control(dict(send, session="foreign"), "zh")
        await stream.control(dict(send, origin=56), "zh")
        await stream.control(dict(send, type="voice.confirm"), "zh")
        assert not steers and (stream.review is None) == (mode == "denied")
        if mode in ("newer", "settled"):
            settle_session_input(db, epoch=owner.epoch, admission_id=turn.admission,
                                 generation=row["generation"], outcome="completed", result={})
            if mode == "newer":
                later = claim_session_input(db, epoch=owner.epoch, session_id="chat")
                assert later["admission_id"] == typed.admission_id
                owner.adopt_agent("chat", later["generation"], agent)
        if mode == "reject":
            await stream.control(dict(send, type="voice.reject"), "zh")
        await stream.control(send, "zh")
        await stream.control(send, "zh")
        assert stream.review is None
        assert steers == ([text] if mode in ("apply", "declined") else [])
        outcome = {"apply": "steerQueued", "reject": "listening"}.get(mode, "steerUnavailable")
        assert events[-1]["type"] == "voice." + outcome
        rows = list_session_admissions(db, session_id="chat", pending_only=False)
        assert {row["admission_id"] for row in rows} == {typed.admission_id, turn.admission}
        assert not any(row["outcome"] == "cancelled" for row in rows)
    finally:
        await stream._discard()
        route.end()


async def _controlled_turn(fixture):
    from gateway.session_controls import AuthorityConnection

    db, owner, original, _, _ = fixture
    connection = AuthorityConnection(owner, SimpleNamespace(), dict(
        provider="local", user_id="human", native_bootstrap=True, profile_id="p",
        instance_id="current", capabilities=["session:read", "session:submit", "session:control"]))
    route = Chat(connection, original.ref)
    route.start("live", "zh")
    turn = await route.submit([1, 10, 23], "整理这份资料。", frame=24)
    return db, owner, route, turn


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before", "commit", "steer"])
async def test_control_snapshot_never_upgrades_a_queue_review_to_a_running_control(fixture, monkeypatch, when):
    db, owner, route, turn = await _controlled_turn(fixture)
    snapshot = await route.control_snapshot(turn.origin)
    assert snapshot.status == "queued" and snapshot.execution_generation is None
    effects = []

    def start():
        row = claim_session_input(db, epoch=owner.epoch, session_id="chat")
        assert row["admission_id"] == turn.admission
        owner.adopt_agent("chat", row["generation"], SimpleNamespace(
            hard_interrupt=lambda: effects.append("stop"), steer=effects.append))

    if when == "commit":
        commit = owner._commit_cancel

        async def race(ref, admission, before):
            start()
            return await commit(ref, admission, before)

        monkeypatch.setattr(owner, "_commit_cancel", race)
    else:
        start()
    if when == "steer":
        assert not await route.steer(turn.origin, (30, 44, 57), "只说重点。", frame=58, snapshot=snapshot)
    else:
        assert await route.cancel(snapshot) is None
    assert not effects
    receipt = await owner.receipt(route.actor, route.ref, turn.admission)
    assert receipt.status == "started" and receipt.execution_generation == 1


@pytest.mark.asyncio
async def test_control_snapshot_interrupt_is_a_request_once_and_never_a_settled_cancellation(fixture):
    from dataclasses import FrozenInstanceError

    db, owner, route, turn = await _controlled_turn(fixture)
    row = claim_session_input(db, epoch=owner.epoch, session_id="chat")
    effects = []
    owner.adopt_agent("chat", row["generation"], SimpleNamespace(hard_interrupt=lambda: effects.append("stop")))
    assert await route.control_snapshot(turn.origin + 1) is None
    prior = await route.control_snapshot(turn.origin)
    snapshot = await route.control_snapshot(turn.origin)
    assert snapshot.turn is turn and snapshot.execution_generation == row["generation"]
    with pytest.raises(FrozenInstanceError):
        snapshot.status = "queued"
    assert await route.cancel(prior) is None
    assert await route.cancel(replace(snapshot)) is None
    assert await route.cancel(snapshot) == "interrupt_requested"
    assert await route.cancel(snapshot) is None
    assert effects == ["stop"]
    receipt = await owner.receipt(route.actor, route.ref, turn.admission)
    assert receipt.status == "started" and receipt.outcome is None
    settle_session_input(db, epoch=owner.epoch, admission_id=turn.admission,
                         generation=row["generation"], outcome="interrupted")
    assert await route.control_snapshot(turn.origin) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replacement", "detached", "revoked", "epoch"])
async def test_control_snapshot_loses_authority_on_turn_or_foreground_change(fixture, change):
    _, owner, route, turn = await _controlled_turn(fixture)
    snapshot = await route.control_snapshot(turn.origin)
    if change == "replacement":
        route.current = replace(turn)
        assert await route.cancel(snapshot) is None
    else:
        if change == "detached":
            owner.sessions["chat"].subscribers.clear()
        elif change == "revoked":
            route.connection.actor = replace(route.actor, capabilities=frozenset({"session:read", "session:submit"}))
        else:
            route.epoch = "other"
        with pytest.raises(PermissionError):
            await route.cancel(snapshot)
    assert (await owner.receipt(route.actor, route.ref, turn.admission)).status == "queued"


@pytest.mark.asyncio
async def test_control_snapshot_stale_cancel_cannot_stop_a_typed_successor(fixture):
    from gateway.session_contract import Submission

    db, owner, route, turn = await _controlled_turn(fixture)
    typed = await owner.submit(route.actor, Submission("typed", route.ref, {"text": "另一项。"}, "queue"))
    row = claim_session_input(db, epoch=owner.epoch, session_id="chat")
    snapshot = await route.control_snapshot(turn.origin)
    settle_session_input(db, epoch=owner.epoch, admission_id=turn.admission,
                         generation=row["generation"], outcome="completed", result={})
    later = claim_session_input(db, epoch=owner.epoch, session_id="chat")
    effects = []
    owner.adopt_agent("chat", later["generation"], SimpleNamespace(hard_interrupt=lambda: effects.append("stop")))
    assert later["admission_id"] == typed.admission_id and later["generation"] != row["generation"]
    assert await route.cancel(snapshot) is None
    assert not effects
    assert (await owner.receipt(route.actor, route.ref, typed.admission_id)).status == "started"


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["wait", "answer"])
async def test_live_owner_receipt_does_not_stall_microphone_when_publication_lock_is_held(fixture, phase, monkeypatch):
    import threading

    db, owner, route, _, live = fixture
    route.start("live", "en")
    turn = await route.submit([1, 10, 23], "Please calculate.", frame=24)
    _settle(db, owner, "Two.")
    entered, release = threading.Event(), threading.Event()
    reading, loop = asyncio.Event(), asyncio.get_running_loop()
    published = owner.published_receipt

    def observed(*args):
        loop.call_soon_threadsafe(reading.set)
        return published(*args)

    monkeypatch.setattr(owner, "published_receipt", observed)

    def contend():
        with live.event_stream.lock:
            entered.set()
            release.wait(2)

    writer = asyncio.create_task(asyncio.to_thread(contend))
    assert await asyncio.to_thread(entered.wait, 2)
    pending = asyncio.create_task(getattr(route, phase)(turn))
    try:
        # A synchronous lock wait prevents this loop from even accepting a Stop.
        await asyncio.wait_for(reading.wait(), 2)
        assert not pending.done() and not writer.done()
    finally:
        release.set()
        await writer
        result = await pending
    if phase == "answer":
        assert result == "Two."
    assert turn.admission not in owner.waiters


@pytest.mark.parametrize("turn,expected", [
    ({"complete": True, "final_assistant_row_id": 8, "row_ids": [3, 8]}, 8),
    ({"complete": False, "final_assistant_row_id": 8, "row_ids": [8]}, None),
    ({"complete": True, "final_assistant_row_id": 8, "row_ids": [7]}, None),
    ({"complete": True, "final_assistant_row_id": True, "row_ids": [1]}, None),
    (None, None),
])
def test_voice_reuses_only_a_bound_complete_assistant_row(turn, expected):
    from gateway.native_duplex.authority import ReleasedAnswer
    assert ReleasedAnswer.from_turn(turn).assistant_row_id == expected


@pytest.mark.asyncio
async def test_prepared_result_cannot_cross_a_typed_successor(fixture):
    from gateway.session_contract import Submission

    db, owner, route, _, _ = fixture
    route.start("live", "en")
    turn = await route.submit([1, 10, 23], "Please calculate.", frame=24)
    _settle(db, owner, "Two.")
    assert await route.answer(turn) == "Two."
    await owner.submit(route.actor, Submission("typed", route.ref, {"text": "A new task."}, "queue"))
    _settle(db, owner, "New result.")
    assert not await route.release_answer(turn)
    assert not await route.release_answer(turn)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["proposal", "cancel", "steer"])
async def test_publication_contention_defers_voice_control_without_holding_the_microphone(fixture, phase):
    import threading

    db, owner, route, turn = await _controlled_turn(fixture)
    live = owner.sessions["chat"]
    effects = []
    if phase == "steer":
        row = claim_session_input(db, epoch=owner.epoch, session_id="chat")
        owner.adopt_agent("chat", row["generation"], SimpleNamespace(steer=effects.append))
    snapshot = None if phase == "proposal" else await route.control_snapshot(turn.origin)
    entered, release = threading.Event(), threading.Event()

    def contention():
        with live.event_stream.lock:
            entered.set()
            return release.wait(2)

    writer = asyncio.create_task(asyncio.to_thread(contention))
    assert await asyncio.to_thread(entered.wait, 2)
    try:
        if snapshot is None:
            assert await route.control_snapshot(turn.origin) is None
        elif phase == "steer":
            assert not await route.steer(turn.origin, (30, 44, 57), "只说重点。", frame=58, snapshot=snapshot)
        else:
            assert await route.cancel(snapshot) is None
        assert route._reviewed is None
    finally:
        release.set()
        assert await writer, "control blocked behind the publisher"
    assert not effects
    assert (await owner.receipt(route.actor, route.ref, turn.admission)).status == (
        "started" if phase == "steer" else "queued")
    assert await route.cancel(snapshot) is None


@pytest.mark.asyncio
async def test_failed_initial_read_does_not_orphan_a_voice_waiter(fixture, monkeypatch):
    _, owner, route, turn = await _controlled_turn(fixture)

    def failed(*args):
        raise OSError("admission store unavailable")

    monkeypatch.setattr(owner, "published_receipt", failed)
    with pytest.raises(OSError, match="admission store"):
        await route.wait(turn)
    assert turn.admission not in owner.waiters


@pytest.mark.asyncio
async def test_accepted_terminal_reply_cannot_start_after_a_typed_successor(fixture):
    from gateway.native_duplex.stream import VoiceStream
    from gateway.session_contract import Submission
    from tests.gateway.test_native_duplex_transport import Owner, SCOPE, packet

    db, owner, route, turn = await _controlled_turn(fixture)
    _settle(db, owner, "Two.")
    assert await route.answer(turn) == "Two."
    device = Owner()
    stream = VoiceStream(device, device, route, "key", SCOPE)
    stream.epoch, stream.language, stream.delegated_origin = route.epoch, "zh", turn.origin
    stream.response = asyncio.get_running_loop().create_future()
    stream.response.set_result((turn, "Two.", True))
    try:
        await stream.flush()
        assert any(op == "interaction_result" and fields["status"] == "done" for op, fields in device.calls)
        await owner.submit(route.actor, Submission("typed", route.ref, {"text": "Another task."}, "queue"))
        _settle(db, owner, "Later.")
        from gateway.native_duplex.speech import PLAY_BYTES
        device.frames[0] = dict(frame=0, onset=False, interrupted=None, finished=None, echo=False,
                                processing_us=1, started=1, result_origin=turn.origin, audio=[1, 0]), bytes(PLAY_BYTES)
        await stream.audio(packet(0))
        assert not stream.playing and not any(isinstance(msg, bytes) for msg in device.sent)
        assert "abort" in [op for op, _ in device.calls]
        assert all(msg.get("replyKind") != "result" for msg in device.sent)
        assert any(msg["type"] == "voice.inChat" for msg in device.sent)
        device.frames[1] = dict(frame=1, onset=True, interrupted=None, finished=None, echo=False,
                                processing_us=1), b""
        await stream.audio(packet(1))
        assert stream.sequence == 2
    finally:
        await stream.stop()


@pytest.mark.asyncio
async def test_native_voice_records_are_actor_scoped_display_only_and_page_stable(fixture):
    from gateway.native_duplex.records import read_records
    db, owner, route, connection, live = fixture
    ref = SessionRef("p", "chat")
    actor = connection.actor
    desktop = live.subscribers["window"]
    reader = SimpleNamespace(authority=owner, actor=desktop, subscriptions={"chat": "window"})
    result = {"status": "completed", "partial": False, "segments": [
        {"channel": "microphone", "offset_ms": 0, "text": "fixture evidence", "boundary_known": True}]}
    initial = len(db.get_messages("chat"))
    ids = ["a" * 32, "b" * 32, "c" * 32]
    for epoch, timestamp in zip(ids, [1.0, 2.0, 2.0]):
        route.dialogue_history.save_transcript(epoch, timestamp, result, started_at=0.5, duration_ms=1000)
    route.dialogue_history.save_transcript(ids[0], 1.0, result, started_at=0.5, duration_ms=1000)
    preserved = route.dialogue_history.save_transcript(ids[0], 1.0,
        {"status": "cancelled", "segments": [], "partial": True},
        started_at=0.5, duration_ms=1000, preserve_existing=True)
    assert preserved["status"] == "completed"
    with pytest.raises(ValueError):
        route.dialogue_history.save_transcript(ids[0], 1.0, {**result, "partial": True},
                                               started_at=0.5, duration_ms=1000)
    page = await read_records(reader, ref, {"session_id": "chat", "limit": 2})
    assert [r["record_id"] for r in page["records"]] == ["native_voice_session:" + e for e in ids[:0:-1]]
    assert all(r["role"] == "system" and r["content"] == "" and "row_id" not in r for r in page["records"])
    next_page = await read_records(reader, ref, {"session_id": "chat", "limit": 2, "before": page["next_cursor"]})
    assert [r["record_id"] for r in next_page["records"]] == ["native_voice_session:" + ids[0]]
    assert next_page["next_cursor"] is None
    assert len(db.get_messages("chat")) == initial and not list_session_admissions(db, session_id="chat")
    for bad in [True, 0, 51, -1]:
        with pytest.raises(RuntimeStoreError):
            await read_records(reader, ref, {"session_id": "chat", "limit": bad})
    foreign = SimpleNamespace(authority=owner, actor=replace(desktop, subject="foreign"), subscriptions={"chat": "window"})
    with pytest.raises(RuntimeStoreError):
        await read_records(foreign, ref, {"session_id": "chat"})
    live.subscribers.pop("window")
    with pytest.raises(RuntimeStoreError):
        await read_records(reader, ref, {"session_id": "chat"})
    reopened = replace(actor, transport_id="new-desktop")
    live.subscribers["reopen"] = reopened
    reader.actor = reopened
    reader.subscriptions = {"chat": "reopen"}
    assert len((await read_records(reader, ref, {"session_id": "chat"}))["records"]) == 3


@pytest.mark.parametrize("enabled,existing", [(True, None), (False, None), (True, "Keep this name")])
def test_end_names_untitled_live_session_without_a_chat_turn(fixture, monkeypatch, enabled, existing):
    db, _, route, _, _ = fixture
    monkeypatch.setattr("agent.title_generator._auto_title_enabled", lambda: enabled)
    if existing:
        db.set_session_title("chat", existing)
    receipt = dict(status="unavailable", segments=[], partial=True)
    history = route.dialogue_history
    before = len(db.get_messages("chat"))
    history.save_transcript("f" * 32, 1700000030., receipt, started_at=1700000000.)
    expected = "Live · 2023-11-14 22:13 UTC" if enabled and not existing else existing
    assert db.get_session_title("chat") == expected
    if enabled and not existing:
        assert db.get_session_title_source("chat") == "derived"
    history.save_transcript("a" * 32, 1700001130., receipt, started_at=1700001100.)
    assert db.get_session_title("chat") == expected
    assert len(db.get_messages("chat")) == before


@pytest.mark.asyncio
async def test_end_fifo_outlives_detached_chat_and_does_not_wait_for_live(fixture, monkeypatch):
    from threading import Event
    from gateway.native_duplex.post_transcription import PostCapture
    from gateway.native_duplex.post_queue import PostQueue
    from gateway.native_duplex.post_route import PostRoute
    from gateway.native_duplex.records import read_records

    db, owner, route, connection, live = fixture
    started, release = Event(), Event()
    calls = []

    class Local:
        name = "sensevoice"

        def transcribe_pcm(self, pcm, **kwargs):
            calls.append(pcm[0])
            if pcm[0] == 1:
                started.set()
                assert release.wait(10)
            return {"success": True, "transcript": f"sample {pcm[0]}"}

    decoder = Local()
    monkeypatch.setattr("gateway.native_duplex.post_route.configured",
                        lambda: ({}, PostRoute(decoder, "sensevoice-small-int8", None)))
    queue = PostQueue(max_jobs=2)
    owner.runner._native_voice = SimpleNamespace(transcriptions=queue, lease=None)
    reader = SimpleNamespace(authority=owner, actor=live.subscribers['window'], subscriptions={'chat': 'window'})
    db.create_session("second", source="test")
    second = owner.sessions["second"] = LiveSession(live.source, "route2")
    second.subscribers['window2'] = reader.actor
    reader.subscriptions["second"] = "window2"
    other = Chat(connection, SessionRef('p', 'second'))

    async def states(ref):
        rows = (await read_records(reader, ref, {}))["records"]
        return [r["display_metadata"]["native_voice_session"] for r in rows]

    async def submit(r, n):
        cap = PostCapture(str(n) * 32)
        cap.mic(0, bytes([n, 0]) * 1280)
        status = await queue.submit(r.ended_history(), cap, 1700000000. + n, started_at=1700000000., duration_ms=n * 1000)
        return status, cap

    try:
        s1, a = await submit(route, 1)
        assert s1 == "queued" and await asyncio.to_thread(started.wait, 5)
        assert (await states(route.ref))[0]["status"] == "transcribing"
        assert db.get_session_title('chat')
        live.subscribers.clear()
        s2, b = await submit(other, 2)
        assert s2 == "queued" and calls == [1]
        assert (await states(other.ref))[0]["status"] == "queued"
        s3, c = await submit(other, 3)
        assert s3 == "busy" and c.bytes == 0
        assert db.set_session_title("second", "Updated manually")
        owner.runner._native_voice.lease = object()
        release.set()
        await asyncio.wait_for(queue.join(), 8)
        live.subscribers['window'] = reader.actor
        assert calls == [1, 2] and not a.bytes and not b.bytes
        assert (await states(route.ref))[0]["segments"][0]["text"] == "sample 1"
        rows = await states(other.ref)
        assert [v["status"] for v in rows] == ["busy", "completed"]
        assert rows[1]["segments"][0]["text"] == "sample 2"
        assert db.get_session_title("second") == "Updated manually"
        assert owner.runner._native_voice.lease is not None
        assert not db.get_messages("chat") and not db.get_messages("second")
    finally:
        release.set()
        await queue.close()


@pytest.mark.asyncio
async def test_orphaned_progress_is_interrupted_on_reopen(fixture):
    from gateway.native_duplex.records import read_records

    _, owner, route, _, live = fixture
    reader = SimpleNamespace(authority=owner, actor=live.subscribers['window'], subscriptions={'chat': 'window'})
    result = {"status": "queued", "partial": False, "segments": []}
    route.dialogue_history.save_transcript("d" * 32, 1700000042., result)
    rows = (await read_records(reader, route.ref, {}))["records"]
    item = rows[0]["display_metadata"]["native_voice_session"]
    assert item["status"] == "cancelled" and item["partial"]
    detached = route.ended_history()
    live.subscribers.clear()
    detached.chat.verify()
    owner.sessions["chat"] = LiveSession(live.source, "replacement")
    with pytest.raises(PermissionError):
        detached.chat.verify()


@pytest.mark.asyncio
async def test_completion_after_snapshot_is_not_mislabelled_cancelled(fixture):
    from gateway.native_duplex.records import read_records

    _, owner, route, _, live = fixture
    reader = SimpleNamespace(authority=owner, actor=live.subscribers['window'], subscriptions={'chat': 'window'})
    history = route.dialogue_history
    epoch = "a" * 32
    history.save_transcript(epoch, 1700000042., dict(status="queued", partial=False, segments=[]))
    history.save_transcript(epoch, 1700000042., dict(status="transcribing", partial=False, segments=[]),
                            expected_status="queued")
    loop = asyncio.get_running_loop()

    def absent_after_commit(key):
        assert asyncio.get_running_loop() is loop
        assert key == history.post_prefix + epoch
        history.save_transcript(epoch, 1700000042., dict(status="completed", partial=False, segments=[]),
                                expected_status="transcribing")
        return False

    queue = SimpleNamespace(active=absent_after_commit)
    owner.runner._native_voice = SimpleNamespace(transcriptions=queue)
    rows = (await read_records(reader, route.ref, {}))["records"]
    assert rows[0]["display_metadata"]["native_voice_session"]["status"] == "completed"


@pytest.mark.asyncio
async def test_unexpected_decoder_error_fails_one_record_and_releases_next(fixture, monkeypatch):
    from gateway.native_duplex.post_queue import PostQueue
    from gateway.native_duplex.post_transcription import PostCapture
    from gateway.native_duplex.records import read_records

    _, owner, route, _, live = fixture
    reader = SimpleNamespace(authority=owner, actor=live.subscribers['window'], subscriptions={'chat': 'window'})
    queue = PostQueue()
    owner.runner._native_voice = SimpleNamespace(transcriptions=queue)

    def decode(scope):
        raise KeyError("recognizer failed")

    monkeypatch.setattr("gateway.native_duplex.post_route.configured", lambda: ({}, None))
    first, second = PostCapture("a" * 32), PostCapture("b" * 32)
    first.mic(0, b"\1\0" * 1280)
    first.transcribe = decode
    for i, capture in enumerate((first, second)):
        assert await queue.submit(route.ended_history(), capture, 1700000001. + i) == "queued"
    await asyncio.wait_for(queue.join(), 5)
    rows = (await read_records(reader, route.ref, {}))["records"]
    assert [r["display_metadata"]["native_voice_session"]["status"] for r in rows] == ["unavailable", "failed"]
    assert not first.bytes and not first.microphone
    await queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('stop', ['close', 'revoke', 'finish'])
async def test_fifo_caps_bytes_and_never_replays_an_epoch(fixture, monkeypatch, stop):
    from threading import Event
    from gateway.native_duplex.post_transcription import PostCapture
    from gateway.native_duplex.post_queue import PostQueue
    from gateway.native_duplex.post_route import PostRoute
    from gateway.native_duplex.records import read_records

    _, owner, route, _, live = fixture
    queue = PostQueue(max_jobs=4, max_bytes=2 * 2560)
    reader = SimpleNamespace(authority=owner, actor=live.subscribers['window'], subscriptions={'chat': 'window'})
    owner.runner._native_voice = SimpleNamespace(transcriptions=queue)
    started, release = Event(), Event()
    calls = []

    def transcribe(pcm, **kwargs):
        calls.append(pcm[0])
        started.set()
        assert release.wait(8)
        return {'success': True, 'transcript': 'fixture'}

    local = SimpleNamespace(name='sensevoice', transcribe_pcm=transcribe)
    monkeypatch.setattr("gateway.native_duplex.post_route.configured",
                        lambda: ({}, PostRoute(local, "sensevoice-small-int8", None)))
    captures = []

    async def submit(n):
        item = PostCapture(str(n) * 32)
        item.mic(0, bytes([n, 0]) * 1280)
        captures.append(item)
        return await queue.submit(route.ended_history(), item, 1700000000. + n)

    async def results():
        data = await read_records(reader, route.ref, {})
        return [row['display_metadata']['native_voice_session']['status'] for row in data['records']]

    try:
        assert await submit(1) == 'queued'
        assert await asyncio.to_thread(started.wait, 5)
        assert await submit(2) == 'queued'
        assert await submit(2) == 'queued' and not captures[-1].bytes
        assert await submit(3) == 'busy' and not captures[-1].bytes
        assert await results() == ['busy', 'queued', 'transcribing']
        closing = None
        if stop == 'close':
            closing = asyncio.create_task(queue.close())
            await asyncio.sleep(0)
            assert queue.closed
        elif stop == 'revoke':
            owner.sessions['chat'] = LiveSession(live.source, 'newer route')
        release.set()
        await asyncio.wait_for(queue.join(), 8)
        if closing:
            await closing
        if stop == 'revoke':
            # Restoration of read rights cannot restore discarded audio.
            owner.sessions['chat'] = live
        if stop == 'finish':
            assert await submit(1) == 'completed'
            await queue.join()
            assert calls == [1, 2] and await results() == ['busy', 'completed', 'completed']
        else:
            assert calls == [1] and await results() == ['busy', 'cancelled', 'cancelled']
        assert all(not item.bytes and not item.microphone for item in captures)
    finally:
        release.set()
        await queue.close()

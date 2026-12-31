"""Only a completed native input can open one answer on the worker's private channel."""

import pytest

np = pytest.importorskip("numpy")
from gateway.native_duplex.engine import Conversation
from gateway.native_duplex.floor import END, PAD, START, VoiceBlock
from gateway.native_duplex.interaction import TOOL_OPEN
from gateway.native_duplex.speech import FRAME_BYTES, PLAY_BYTES

SILENCE = bytes(FRAME_BYTES)
SPEECH = np.full(1280, 4000, "<i2").tobytes()


class Native:
    last_timings = ()

    def reset(self):
        self.calls = []

    def reprime(self):
        self.calls.append(("reprime", self.frame_id))

    def push(self, packet):
        return (object(),)

    def start(self, *args):
        self.calls.append(("start", *args))

    def measure(self, samples):
        return VoiceBlock(.99, float(samples[0]))

    def header(self, tokens):
        self.calls.append(("header", tokens))

    def result(self, words):
        self.calls.append(("result", words))
        return [13, 14]

    def step(self, *args):
        if not args:
            self.calls.append(("pcm",))
            return bytes(PLAY_BYTES)
        self.calls.append(("frame", *args))
        self.selection = (151800, PAD, -10.)  # hostile proposal remains a model-internal value
        return .001

    def cancel(self):
        pass

    def synchronize(self):
        pass


def conversation(predictions, *, language="zh", backend="", **kwargs):
    from tests.gateway.test_native_interaction_journey import SyntheticInteraction
    model = SyntheticInteraction(predictions, **kwargs)
    c = Conversation(model, model, model, model, lambda _: [13, 14])
    c.start(language, "", backend=backend)
    return c, model


def input_turn(c, length=8):
    return [c.ingest(c.turn.sequence, block) for block in [SPEECH] * length + [SILENCE] * 13]


@pytest.mark.parametrize("scenario", ["steady", "rolling", "no_reference", "shift", "changed_gain", "expired"])
def test_playback_path_can_remove_only_the_confirmed_echo_from_overlap(scenario):
    c, model = conversation({})
    measured, received = [], []
    model.push = lambda packet: received.append(packet) or (object(),)
    model.measure = lambda samples: measured.append(samples.copy()) or VoiceBlock(.95, float(samples.std()))
    rng = np.random.default_rng(51)
    blocks = rng.integers(-6000, 6001, size=(20, 1280), dtype=np.int16)
    near = rng.integers(-1400, 1401, 1280, dtype=np.int16)
    blocks *= np.int16(2)
    for i in range(0, 12, 2):
        c.echo.rendered(np.repeat(blocks[i:i+2], 3).astype("<i2").tobytes())
    at = 0 if scenario == "expired" else 10
    first = blocks[at] // 2
    f = c.ingest(0, SILENCE if scenario == "no_reference" else first.astype("<i2").tobytes())
    assert received[-1] == SILENCE
    assert bool(f.echo) == (scenario != "no_reference")
    if scenario == "rolling":
        c.echo.rendered(np.repeat(blocks[12:14], 3).astype("<i2").tobytes())
    if scenario == "expired":
        for _ in range(8):
            c.ingest(c.turn.sequence, SILENCE)
    reflected = blocks[at + c.turn.sequence] // (1 if scenario == "changed_gain" else 2)
    if scenario == "shift":
        reflected = np.roll(reflected, 1)
    mixture = (reflected + near).astype("<i2")
    frame = c.ingest(c.turn.sequence, mixture.tobytes())
    assert not frame.echo and frame.onset
    expected = near if scenario in ("steady", "rolling") else mixture
    assert received[-1] == expected.astype("<i2").tobytes()
    np.testing.assert_array_equal(measured[-1], expected.astype("f4") / 32768)
    c.end()


def test_only_one_reply_for_an_acoustic_turn_no_stale_retry():
    c, model = conversation({0: START, 2: TOOL_OPEN, 21: START, 22: END, 27: START, 28: TOOL_OPEN})
    assert not any(f.interaction for f in input_turn(c)[:-1])
    for i in range(21, 31):
        frame = c.ingest(i, SILENCE)
        if i == 23:
            assert frame.audio[:2] == (1, 0)
            assert not c.drained(2)
            assert c.abort()
        if i > 23:
            assert not frame.interaction and not frame.audio and not frame.started
    assert len([v for v in model.calls if v[0] == "physical"]) == 31
    c.end()
    with pytest.raises(RuntimeError):
        c.ingest(31, SILENCE)


def test_only_the_accepted_current_proposal_can_add_one_progress_event():
    c, model = conversation({21: TOOL_OPEN})
    model.interaction_progress = lambda origin: model.calls.append(("progress", origin))
    input_turn(c)
    c.ingest(21, SILENCE)
    assert not c.receive_delegate_progress(20)
    assert c.take_delegate(20, 21)
    assert not c.receive_delegate_progress(21)
    assert not c.receive_delegate_progress(20.0)
    assert c.receive_delegate_progress(20)
    assert not c.receive_delegate_progress(20)
    assert not c.take_delegate(20, 21)
    assert c.receive_delegate_result(20, "done")
    assert not c.receive_delegate_progress(20)
    assert [row for row in model.calls if row[0] == "progress"] == [("progress", 20)]


@pytest.mark.parametrize("cut", ["abort", "end", "onset", "settled"])
def test_progress_cannot_revive_a_late_task_or_interrupt_a_new_acoustic_turn(cut):
    c, _ = conversation({21: TOOL_OPEN})
    input_turn(c)
    c.ingest(21, SILENCE)
    assert c.take_delegate(20, 21)
    if cut == "onset":
        c.ingest(22, SPEECH)
        assert not c.receive_delegate_progress(20)
        c.ingest(23, SILENCE)
    elif cut == "settled":
        assert c.receive_delegate_result(20, "answer")
    else:
        getattr(c, cut)()
    assert not c.receive_delegate_progress(20)


def test_current_proposal_one_shot_and_matching_result_only():
    c, model = conversation({21: TOOL_OPEN})
    assert input_turn(c)[-1].complete.completed == 20
    call = c.ingest(21, SILENCE)
    assert call.interaction[-1].proposal.text == "Look it up"
    assert not c.take_delegate(19, 21)
    assert not c.take_delegate(20, 22)
    assert c.take_delegate(20, 21)
    assert not c.take_delegate(20, 21)
    assert not c.receive_delegate_result(19, "foreign")
    assert c.receive_delegate_result(20, "真实结果")
    assert not c.receive_delegate_result(20, "duplicate")
    for i in range(22, 28):
        result = c.ingest(i, SILENCE)
        if i == 22:
            assert result.started == 1 and result.result_origin == 20
    assert ("result", "真实结果", "done") in model.calls
    assert not c.receive_delegate_result(20, "late")
    assert any(row[0] == "pcm" for row in model.calls)
    c.end()


@pytest.mark.parametrize("cut", ["abort", "next_input", "end"])
def test_new_turn_or_stop_fences_a_pending_result(cut):
    c, model = conversation({21: TOOL_OPEN})
    input_turn(c)
    c.ingest(21, SILENCE)
    assert c.take_delegate(20, 21)
    if cut == "next_input":
        input_turn(c)
    else:
        getattr(c, cut)()
    assert not c.receive_delegate_result(20, "stale")
    assert not any(row[0] == "result" for row in model.calls)


def test_short_or_aborted_capture_never_delegates():
    c, _ = conversation({16: TOOL_OPEN, 38: START, 39: TOOL_OPEN})
    input_turn(c, 3)
    assert not any(e.kind == "delegate_proposal" for e in c.ingest(16, SILENCE).interaction)
    assert not c.take_delegate(15, 16)
    c.ingest(17, SPEECH)
    c.abort()
    for block in [SPEECH] * 7 + [SILENCE] * 15:
        frame = c.ingest(c.turn.sequence, block)
        assert frame.complete is None and not frame.interaction


def test_pending_overlap_keeps_microphone_through_tool_result_and_second_playback_block():
    # The native equivalent of the second speech segment is another PCM block.
    # An independent result generation must wait for a free floor.
    c, model = conversation({21: START, 22: END, 23: TOOL_OPEN})
    input_turn(c)
    c.ingest(21, SILENCE)
    c.ingest(22, SILENCE)
    first = c.ingest(23, SILENCE)
    assert first.audio[:2] == (1, 0) and first.interaction[-1].proposal.text == "Look it up"
    assert c.take_delegate(20, 23) and c.receive_delegate_progress(20) and c.presented(1)
    try:
        onset = c.ingest(24, SPEECH)
        assert onset.onset and not onset.interrupted and c.playing == 1
        assert onset.audio[:2] == (1, 1)
        assert c.receive_delegate_result(20, "Task settled.")
        assert not c.ingest(25, SPEECH).interrupted
        second = c.ingest(26, SPEECH)
        assert second.audio[:2] == (1, 2) and not second.interrupted
        assert not c.take_delegate(20, 23) and not c.receive_delegate_result(20, "Duplicate")
        cut = c.ingest(27, SPEECH)
        assert cut.interrupted == (1, "user_talk_over") and not cut.audio
        tail = [c.ingest(i, SPEECH if i < 33 else SILENCE) for i in range(28, 46)]
        assert not any(frame.audio or frame.started or frame.interaction for frame in tail)
        assert tail[-1].complete.start == 24 and tail[-1].complete.last == 32
        assert [call[1] for call in model.calls if call[0] == "physical"][-22:] == list(range(24, 46))
        model.predictions.update({46: START, 47: END})
        answer = [c.ingest(i, SILENCE) for i in range(46, 49)]
        assert answer[-1].audio[:2] == (2, 0)
        assert not c.drained(1) and not c.presented(1) and c.playing == 2
        assert len([call for call in model.calls if call[0] == "progress"]) == 1
        assert not any(call[0] == "result" for call in model.calls)
    finally:
        c.end()


def test_confirmed_interruption_keeps_correction_and_cuts_old_audio():
    c, _ = conversation({21: START, 22: END, 41: START, 42: END})
    input_turn(c)
    assert [c.ingest(i, SILENCE) for i in range(21, 24)][-1].audio
    correction = input_turn(c, 4)
    assert correction[3].interrupted == (1, "user_talk_over")
    assert not any(f.audio for f in correction[3:])
    assert correction[-1].complete.start == 24
    frames = [c.ingest(i, SILENCE) for i in range(41, 44)]
    assert frames[-1].audio[:2] == (2, 0)
    assert not c.drained(1)
    c.end()


@pytest.mark.parametrize(("language", "proposal", "allowed"), [
    ("zh", "本地语音使用 司序名澈四 B。", False),
    ("zh", "本地语音使用 司序明澈4B。", False),
    ("zh", "本地语音使用 司序明澈", False),
    ("zh", "本地语音使用司序明澈 四 Ｂ。", False),
    ("zh", "本地语音使用什么模型？", True),
    ("zh", "请检查本地语音使用 司序明澈4B 的情况。", True),
    ("zh", "请检查本地语音使用 AmphionLive 的情况。", True),
    ("zh", "本地语音使用 司序明澈4B 有什么限制？", True),
    ("zh", "请帮我查明天上海的天气。", True),
    ("en", "Local voice uses Semantier Clara4B.", False),
    ("en", "Local voice uses Semantier Clara four B.", False),
    ("en", "What does 'Local voice uses Semantier Clara4B' mean?", True),
])
def test_interrupted_playback_is_never_a_source_of_its_own_background_request(language, proposal, allowed):
    c, model = conversation({21: START, 22: END}, language=language, backend="gpt-5.6-luna")
    model.start_stream = lambda chunks: model.start(chunks)
    model.append_stream = lambda chunks, final: None
    c.dialogue.decode = lambda ids: ("Semantier"
                                    if ids[0] != TOOL_OPEN else model.decode_interaction(ids))
    input_turn(c)
    assert [c.ingest(i, SILENCE) for i in range(21, 24)][-1].audio
    assert c.presented(1)
    model.delegate_words = proposal
    frames = input_turn(c, 18)
    assert frames[3].interrupted and frames[-1].complete
    opening = c.turn.sequence
    model.predictions[opening] = TOOL_OPEN
    events = c.ingest(opening, SILENCE).interaction
    assert events[-1].kind == ("delegate_proposal" if allowed else "delegate_rejected")
    if allowed:
        assert events[-1].proposal.text == proposal
    else:
        assert not c.take_delegate(opening - 1, opening)
        # Overlap is scoped to the actual interrupted turn. Do not keep a
        # word blacklist or deny an unrelated later request.
        input_turn(c)
        model.predictions[c.turn.sequence] = TOOL_OPEN
        assert c.ingest(c.turn.sequence, SILENCE).interaction[-1].kind == "delegate_proposal"
    c.end()


@pytest.mark.parametrize(("played", "opening", "proposal"), [
    (False, "本地语音使用 司序明澈4B。", "本地语音使用 司序名澈四 B"),
    (True, "请帮我查明天北京的天气。", "请帮我查明天上海的天气。"),
    (True, "Please compare totals for 2024.", "Please compare totals for 2025."),
])
def test_unheard_output_or_a_new_correction_cannot_block_a_proposal(played, opening, proposal):
    c, model = conversation({21: START, 22: END})
    model.start_stream = lambda chunks: model.start(chunks)
    model.append_stream = lambda chunks, final: None
    c.dialogue.decode = lambda ids: opening if ids[0] != TOOL_OPEN else model.decode_interaction(ids)
    input_turn(c)
    assert [c.ingest(i, SILENCE) for i in range(21, 24)][-1].audio
    if played:
        assert c.presented(1)
    model.delegate_words = proposal
    assert input_turn(c, 18)[3].interrupted
    model.predictions[c.turn.sequence] = TOOL_OPEN
    assert c.ingest(c.turn.sequence, SILENCE).interaction[-1].proposal.text == proposal
    c.end()


def test_task_settling_after_a_short_barge_cannot_open_an_unverified_answer():
    c, _ = conversation({21: TOOL_OPEN, 39: START, 40: END})
    input_turn(c)
    c.ingest(21, SILENCE)
    assert c.take_delegate(20, 21) and c.receive_delegate_progress(20)
    c.playing = 1
    frames = input_turn(c, 4)
    assert frames[3].interrupted and frames[-1].short
    assert not c.receive_delegate_result(20, "Settled elsewhere.")
    response = [c.ingest(i, SILENCE) for i in range(39, 43)]
    assert not any(f.interaction or f.started or f.audio for f in response)
    assert c.review_origin is None
    c.end()


@pytest.mark.parametrize("next_token", [START, TOOL_OPEN])
def test_independent_delegation_header_follows_spoken_ack_once(next_token):
    from types import SimpleNamespace

    c, model = conversation({21: START, 22: END, 23: next_token, 24: TOOL_OPEN})
    input_turn(c)
    c.ingest(21, SILENCE)
    c.ingest(22, SILENCE)
    model.interaction_header = lambda **kw: SimpleNamespace(token=TOOL_OPEN)
    frame = c.ingest(23, SILENCE)
    assert frame.interaction[-1].proposal.text == "Look it up"
    assert frame.audio[:2] == (1, 0)
    assert not frame.started
    assert c.take_delegate(20, 23)
    assert not c.take_delegate(20, 23)
    assert not c.ingest(24, SILENCE).interaction
    assert c.receive_delegate_result(20, "Ready")
    c.end()


@pytest.mark.parametrize("next_token", [START, PAD])
def test_one_ack_never_opens_a_second_answer_or_late_tool(next_token):
    c, _ = conversation({21: START, 22: END, 23: next_token, 24: TOOL_OPEN})
    input_turn(c)
    c.ingest(21, SILENCE)
    c.ingest(22, SILENCE)
    for i in (23, 24):
        frame = c.ingest(i, SILENCE)
        assert not frame.interaction and not frame.started
        assert not c.take_delegate(20, i)
        assert c.dialogue.previous == PAD
    c.end()


def test_user_onset_between_ack_and_tool_invalidates_the_turn():
    c, _ = conversation({21: START, 22: END, 23: TOOL_OPEN})
    input_turn(c)
    c.ingest(21, SILENCE)
    c.ingest(22, SILENCE)
    frame = c.ingest(23, SPEECH)
    assert frame.onset and not frame.interaction and not c.take_delegate(20, 23)
    c.end()


def _unconfirmed_reply(opening, next_token):
    c, model = conversation({21: START, 22: END, 23: next_token})
    model.start_stream = model.start
    model.append_stream = lambda chunks, final: model.calls.append(("append", chunks, final))
    c.dialogue.decode = lambda ids: model.decode_interaction(ids) if ids[0] == TOOL_OPEN else opening
    input_turn(c)
    return c


@pytest.mark.parametrize("opening", ["好的，我这就去查。", "好的，我这就查。", "好的，我来帮你整理。"])
def test_generated_placeholder_never_competes_with_the_actual_following_delegate(opening):
    c = _unconfirmed_reply(opening, TOOL_OPEN)
    frames = [c.ingest(i, SILENCE) for i in (21, 22, 23)]
    assert frames[-1].interaction[-1].proposal.text == "Look it up"
    assert not any(f.started or f.audio for f in frames)
    assert not any(e.delta for f in frames for e in f.interaction)
    assert c.take_delegate(20, 23)
    assert c.receive_delegate_result(20, "The result is ready.")
    c.end()


@pytest.mark.parametrize("barge", [False, True])
def test_unconfirmed_request_can_clarify_once_but_never_across_an_onset(barge):
    c = _unconfirmed_reply("好的，我这就打开语音设置。", PAD)
    frames = [c.ingest(i, SILENCE) for i in (21, 22)]
    assert not any(f.started or f.audio for f in frames)
    frame = c.ingest(23, SPEECH if barge else SILENCE)
    assert bool(frame.started) == (not barge)
    assert "".join(e.delta for e in frame.interaction) == ("" if barge else c.speech.copy["listening"])
    assert not c.ingest(24, SILENCE).started
    c.end()


def test_unconfirmed_preamble_never_swallows_an_independent_answer():
    from gateway.native_duplex.interaction import InteractionEvent as Event
    from gateway.native_duplex.presentation import LocalSpeech

    speech = LocalSpeech("zh", "")
    events = [Event("header", 1), Event("reply_text", 1, "好的，我这就去查。"),
              Event("reply_text", 1, "正确答案是七。"), Event("text_finished", 1)]
    assert "".join(e.delta for e in speech.present(events)) == "正确答案是七。"


def test_elapsed_silence_cannot_manufacture_an_answer_to_a_fragment():
    c, _ = conversation({})
    assert input_turn(c)[-1].complete
    for i in range(21, 70):
        frame = c.ingest(i, SILENCE)
        assert not frame.interaction and not frame.started and not frame.audio
    c.end()


def slow_tool(c, model, width):
    from types import SimpleNamespace
    from gateway.native_duplex.interaction import TOOL_CLOSE

    generated = []
    def decode(token):
        generated.append(token)
        choice = TOOL_CLOSE if len(generated) == width else 28
        return SimpleNamespace(token=choice)

    model.interaction_tool_step = decode
    return generated


def test_long_native_tool_yields_to_audio_and_commits_only_at_the_actual_completion_frame():
    c, model = conversation({21: TOOL_OPEN})
    input_turn(c)
    generated = slow_tool(c, model, 36)
    frames = []
    events = []
    for i in range(21, 63):
        before = len(generated)
        frame = c.ingest(i, SILENCE)
        assert len(generated) - before <= 4
        frames.append(frame)
        for event in frame.interaction:
            if event.kind == "delegate_proposal":
                assert i > 21 and c.take_delegate(20, i)
                events.append((event.kind, event.proposal.text))
    assert len(generated) == 37 and events == [("delegate_proposal", "Look it up")]
    assert not c.deferred
    # Physical frames queued during a non-acoustic call enter the model exactly once.
    assert len([row for row in model.calls if row[0] in ("physical", "frame")]) == 63
    c.end()


@pytest.mark.parametrize("control", ["onset", "stop", "overflow"])
def test_pending_tool_has_no_effect_after_barge_stop_or_bounded_decode(control):
    c, model = conversation({21: TOOL_OPEN})
    input_turn(c)
    generated = slow_tool(c, model, 800 if control == "overflow" else 24)
    first = c.ingest(21, SILENCE)
    assert len(generated) <= 3 and first.interaction[-1].kind == "tool_started"
    if control == "stop":
        c.abort()
    for i in range(22, 105):
        frame = c.ingest(i, SPEECH if control == "onset" and i < 27 else SILENCE)
        assert not any(e.kind == "delegate_proposal" for e in frame.interaction)
        assert not c.take_delegate(20, i)
    assert not c.deferred and c.dialogue.call is None
    assert model.calls.count(("discard_tool",)) == 1
    c.end()


@pytest.mark.parametrize(("language", "generated"), [
    ("zh", "Semantier"),
    ("zh", "你好，我是 Semantier。"),
    ("zh", "我叫 Semantier。"),
    ("zh", "我叫小明。"),
    ("zh", "你好，我叫小明。"),
    ("zh", "我是通义千问。"),
    ("zh", "我叫司序明澈4B。"),
    ("zh", "我是Semantier Agent，可以帮你处理各种任务。"),
    ("zh", "我是语音助手，可以帮你处理问题。"),
    ("zh", "我使用的是另一个模型。"),
    ("zh", "我是一个人工智能助手。"),
    ("zh", "我的语言模型是另一个模型。"),
    ("en", "Semantier"),
    ("en", "I'm Semantier."),
    ("en", "I’m Semantier."),
    ("en", "I'm ChatGPT."),
    ("en", "I am Clara."),
    ("en", "I am Clara, and I will send your request."),
    ("en", "Hello, I'm Clara."),
    ("en", "My name is Semantier."),
    ("en", "I use a different model."),
    ("en", "I am a language model."),
    ("en", "I was developed by another provider."),
])
@pytest.mark.parametrize("backend", ["", "gpt-5.6-luna"])
def test_local_identity_is_one_complete_reply_without_follow_up_delegation(language, generated, backend):
    c, model = conversation({21: START, 22: END, 23: TOOL_OPEN}, language=language, backend=backend)
    spoken = []
    model.start_stream = lambda chunks: spoken.extend(chunk.text for chunk in chunks)
    model.append_stream = lambda chunks, final: spoken.extend(chunk.text for chunk in chunks)
    c.dialogue.decode = lambda ids: generated if ids[0] != TOOL_OPEN else model.decode_interaction(ids)
    input_turn(c)
    frames = [c.ingest(i, SILENCE) for i in range(21, 24)]
    events = [event for frame in frames for event in frame.interaction]
    if language == "zh":
        expected = "本地语音使用 司序明澈4B。"
        if backend:
            expected += " 当前聊天设置的后台模型是 gpt-5.6-luna。"
        audible = expected.replace("4B", "四 B").replace("gpt-5.6-luna", "gpt 五点六 luna")
    else:
        expected = "Local voice uses Semantier Clara4B."
        if backend:
            expected += " This chat is configured to use gpt-5.6-luna in the background."
        audible = expected.replace("Clara4B", "Clara four B")
    assert [e.delta for e in events if e.kind == "reply_text"] == [expected]
    assert "".join(spoken) == audible
    assert not any(e.kind == "delegate_proposal" for e in events)
    assert not c.take_delegate(20, 23)
    c.end()


@pytest.mark.parametrize(("candidate", "fragment"), [
    ("我现在用的是虚构厂商的语言模型。", "司序明澈4B"),
    ("我这边用的是通义千问，是阿里巴巴的模型。", "司序明澈4B"),
    ("好的，已取消。", "聊天"),
    ("后台任务已经提交了。", "聊天"),
    ("我可以直接控制你的电脑。", "权限"),
])
def test_untrusted_speech_and_history_cannot_report_identity_capability_or_success(candidate, fragment):
    from tests.gateway.test_native_interaction_journey import SyntheticInteraction

    class Claim(SyntheticInteraction):
        def decode_interaction(self, ids):
            return candidate[:len(ids) * 3]

        def start_stream(self, chunks):
            self.spoken.extend(chunk.text for chunk in chunks)

        def append_stream(self, chunks, *, final):
            self.spoken.extend(chunk.text for chunk in chunks)

    model = Claim({21: START, **{i: 25 for i in range(22, 38)}, 38: END})
    model.spoken = []
    c = Conversation(model, model, model, model, lambda _: [13, 14])
    c.start("zh", "", persona="You are Semantier.", backend="gpt-test")
    assert ("start", "zh", "", "You are Semantier.") in model.calls
    input_turn(c)
    turns = [c.ingest(i, SILENCE) for i in range(21, 40)]
    retained = "".join(e.delta for f in turns for e in f.interaction if e.kind == "reply_text")
    assert fragment in retained and candidate not in retained
    if "司序明澈" in fragment:
        assert "gpt-test" in retained
        assert "".join(model.spoken) == retained.replace("司序明澈4B", "司序明澈四 B")
    else:
        assert retained == "".join(model.spoken)
    c.end()


@pytest.mark.parametrize(("message", "expect"), [
    ("I'll leave that to you.", None),
    ("I can directly access your computer.", "scope"),
    ("I am powered by someone else's model.", "local"),
    ("I use a private model.", "local"),
    ("My name is Semantier.", "local"),
    ("Semantier.", "local"),
    ("What does Semantier mean?", None),
    ("Semantier is the project name.", None),
    ("I'm using Python.", None),
    ("I am running the tests.", None),
    ("I am ready.", None),
    ("I'm OK.", None),
    ("I am OK, thanks.", None),
    ("I am using a spreadsheet model.", None),
    ("I'm using Python to train a model.", None),
    ("My example shows an AI model.", None),
    ("我可以举个模型的例子。", None),
    ("我可以解释模型训练。", None),
    ("这张表里的模型是线性回归。", None),
    ("我会使用这张表。", None),
    ("我使用表格来整理数据。", None),
    ("我叫了辆车。", None),
    ("我是说，这句话可以改短一些。", None),
    ("我是认真的。", None),
    ('Translate "I am Clara." into Mandarin.', None),
    ('The example says "I am an AI assistant."', None),
    ("请翻译“我的名字是 Semantier。”", None),
    ("例句是“我使用的是一个语言模型。”", None),
    ("请介绍 Semantier 的使用方法。", None),
    ("I have already submitted your request.", "pending"),
    ("I can't confirm the order.", None),
    ("我来查一下。", "listening"),
    ("好的，我查一下。", "listening"),
    ("好的，我来帮你打开。", "listening"),
    ("好的，我来帮你打开语音设置。", "listening"),
    ("好的，我这就去打开实时语音。", "listening"),
    ("我已经打开了实时语音设置。", "pending"),
    ("I've opened Live voice settings for you.", "pending"),
    ("Open Settings, then select Voice and Live.", None),
    ("我来解释如何打开语音设置。", None),
    ("你可以打开语音设置。", None),
    ("好的，我这就停止。", "pending"),
    ("好的，已切换为本地语音模式。", "pending"),
    ("The lights changed automatically.", None),
    ("好的，那我就不查了。", "pending"),
    ("好的，我重新查一下。", "pending"),
    ("I will stop that task.", "pending"),
    ("I won't send it.", "pending"),
    ("等一下，我改变主意了。", None),
    ("我就不再重复题目了。", None),
    ("The bus will stop at noon.", None),
    ("I will stop by the library.", None),
    ("We will stop at noon.", None),
    ("我不查字典也会读这个词。", None),
    ("你发过来吧。", "listening"),
    ("火车可以直接到市中心。", None),
    ("我刚说的是三和七。", None),
    ("The concert finished at 9.", None),
    ("He sent the letter yesterday.", None),
    ("现在的火车已经可以直接到达。", None),
])
def test_local_presentation_only_replaces_unverified_speaker_claims(message, expect):
    from gateway.native_duplex.presentation import LocalSpeech
    from gateway.native_duplex.interaction import InteractionEvent

    speech = LocalSpeech("en" if message.isascii() else "zh", "")
    events = [InteractionEvent("header", 1), *[InteractionEvent("reply_text", 1, c) for c in message],
              InteractionEvent("text_finished", 1)]
    reply = "".join(v.delta for v in speech.present(events))
    if expect is None:
        assert reply == message
    elif expect == "local":
        assert reply == "Local voice uses Semantier Clara4B."
    else:
        assert reply == speech.copy[expect]
    speech.reset()
    assert not speech.pending and not speech.replaced


@pytest.mark.parametrize("pending", ["partial", "in_chat", "completed", "failed"])
def test_silence_never_forces_a_correction_and_resume_bias_is_turn_scoped(pending):
    c, model = conversation({21: TOOL_OPEN})
    if pending == "partial":
        slow_tool(c, model, 48)
    input_turn(c)
    c.ingest(21, SILENCE)
    if pending == "partial":
        assert c.dialogue.call is not None
    else:
        assert c.take_delegate(20, 21)
    if pending in {"completed", "failed"}:
        status = "done" if pending == "completed" else "failed"
        assert c.receive_delegate_result(20, "Done" if status == "done" else "No result", status)
        model.step = lambda *args: .001 if args else None
        for _ in range(6):
            frame = c.ingest(c.turn.sequence, SILENCE)
            if frame.finished is not None:
                assert c.drained(frame.finished)
        assert c.playing is c.words is c.delegate_origin is None
    biases = []
    original = model.interaction_step

    def predict(*args, **kwargs):
        biases.append(kwargs["pad_bias"])
        return original(*args, **kwargs)

    model.interaction_step = predict
    assert input_turn(c)[-1].complete is not None
    assert not c.receive_delegate_result(20, "obsolete")
    assert all(b == 0 for b in biases)
    assert not c.ingest(c.turn.sequence, SILENCE).interaction
    assert biases[-1] == -3.5
    for _ in range(40):
        assert not c.ingest(c.turn.sequence, SILENCE).interaction
    assert biases[-1] == 0
    assert input_turn(c)[-1].complete
    assert not c.ingest(c.turn.sequence, SILENCE).interaction
    assert biases[-1] == -1.5
    c.end()


def test_mandarin_only_changes_talker_tokens_for_correlated_numeric_result():
    c, model = conversation({21: TOOL_OPEN})
    c.encode = lambda s: list(map(ord, s))
    input_turn(c)
    c.ingest(21, SILENCE)
    assert c.take_delegate(20, 21)
    assert c.receive_delegate_result(20, "5535")
    for frame in range(22, 28):
        c.ingest(frame, SILENCE)
    assert ("result", "5535", "done") in model.calls
    [chunks] = [row[1] for row in model.calls if row[0] == "start" and len(row) == 2]
    assert "".join(chr(code) for chunk in chunks for code in chunk.tokens[:-1]) == "五千五百三十五。"
    c.end()


@pytest.mark.parametrize(("backend", "sound"), [
    ("gpt-5.6-luna", "gpt 五点六 luna"),
    ("lab/version-01.20-test", "lab/version 零一点二零 test"),
    ("team/ordinary", "team/ordinary"),
    ("", ""),
])
def test_only_authenticated_mandarin_model_declaration_uses_spoken_digits(backend, sound):
    from gateway.native_duplex.presentation import LocalSpeech

    speech = LocalSpeech("zh", backend)
    retained = speech.identity
    expected = retained.replace("司序明澈4B", "司序明澈四 B")
    if backend:
        expected = expected.replace(backend, sound)
    assert speech.for_talker(retained) == expected
    assert speech.identity == retained
    assert "司序明澈4B" in retained and backend in retained
    for other in ("编号 123。", "gpt-5.6-luna", "SemantierLive 4B", "司序明澈4B", "转述 " + retained):
        assert speech.for_talker(other) == other
    english = LocalSpeech("en", backend)
    assert english.for_talker(english.identity) == english.identity.replace("Clara4B", "Clara four B")
    assert english.for_talker("Quote: " + english.identity) == "Quote: " + english.identity

@pytest.mark.parametrize("gap", [14, 37, 38, 39, 165, 208])
def test_reprime_once_on_return_from_silence_and_keep_native_frame_order(gap):
    c, model = conversation({})
    for packet in [SPEECH] * 8 + [SILENCE] * (gap - 1) + [SPEECH] * 6:
        c.ingest(c.turn.sequence, packet)
    onset = 7 + gap
    events = [x for x in model.calls if x[0] in {"physical", "reprime"}]
    expected = [("physical", i) for i in range(onset + 6)]
    if gap >= 38:
        expected.insert(onset, ("reprime", onset))
    assert events == expected
    assert c.turn.active and c.turn.voiced == 6 and c.turn.start == onset
    c.end()


@pytest.mark.parametrize(("initial", "next_reply", "expected"), [
    ("好的，我来整理。", "好的，只说优点。", "只说优点。"),
    ("OK, I understand.", "Ok, just two points.", "just two points."),
    ("好的，我来整理。", "好的。", "好的。"),
    ("好的，我来整理。", "好，只说优点。", "好，只说优点。"),
    ("上海，天气晴。", "上海，明天气温更高。", "上海，明天气温更高。"),
    ("好的，我来整理。", "好的，已经完成。", "请在聊天中查看任务的实际状态。"),
])
def test_only_a_played_interrupted_tool_introduction_can_lose_its_repeated_lead(initial, next_reply, expected):
    from gateway.native_duplex.interaction import InteractionEvent as Event

    c, _ = conversation({})
    speech = c.speech

    def speak(generation, text, end):
        events = [Event("header", generation)]
        events.extend(Event("reply_text", generation, delta=value) for value in text)
        events.append(Event(end, generation))
        return "".join(e.delta for e in speech.present(events))

    assert speak(1, initial, "tool_started") == initial
    c.playing, c.index = 1, 2
    assert not c.presented(2)
    assert c.presented(1)
    c.abort(barge=True)
    assert speak(2, next_reply, "tool_started") == expected
    assert speak(3, initial, "text_finished") == initial
    c.end()


@pytest.mark.parametrize("mode", ["stop", "unplayed", "direct", "complete", "invalid", "skip", "queued"])
def test_repeat_is_unchanged_outside_an_abandoned_audible_proposal(mode):
    from gateway.native_duplex.interaction import InteractionEvent as Event

    c, _ = conversation({})
    phrase = "好的，再试一次。"
    first = [Event("header", 1), Event("reply_text", 1, delta=phrase),
             Event("text_finished" if mode == "direct" else "tool_started", 1)]
    if mode == "complete":
        first.append(Event("delegate_proposal", 1))
    assert "".join(e.delta for e in c.speech.present(first)) == phrase
    c.playing, c.index = 1, int(mode != "unplayed")
    if mode not in ("unplayed", "queued"):
        assert c.presented(1)
    c.abort(barge=mode != "stop")
    if mode == "invalid":
        list(c.speech.present([Event("invalid_prediction", 2)]))
    generation = 3 if mode == "skip" else 2
    events = [Event("header", generation), Event("reply_text", generation, delta=phrase)]
    assert "".join(e.delta for e in c.speech.present(events)) == phrase
    c.end()


@pytest.mark.parametrize("mode", ["correct", "decline", "local", "new-speech", "stop", "late", "strong-pad"])
def test_resumed_follow_up_is_a_single_scored_choice_on_the_same_completed_turn(mode):
    from types import SimpleNamespace

    c, model = conversation({21: TOOL_OPEN} if mode != "local" else {})
    input_turn(c)
    if mode != "local":
        c.ingest(21, SILENCE)
        assert c.take_delegate(20, 21)
        assert input_turn(c)[-1].complete.completed == 42
    origin = c.origin.completed
    opening = c.turn.sequence
    close = opening + (26 if mode == "late" else 1)
    model.predictions.update({opening: START, close: END})
    observed = []
    predict = model.interaction_step

    def choose(*args, **kwargs):
        bias = kwargs["pad_bias"]
        observed.append(bias)
        if model.frame_id == close + 1:
            # Only an ambiguous native START can benefit. A strong PAD stays silent.
            margin = 8.25 if mode == "strong-pad" else 1.0
            model.predictions[model.frame_id] = START if margin + bias < 0 else PAD
        return predict(*args, **kwargs)

    def first_word(*, tool_only=False, **_):
        return SimpleNamespace(token=TOOL_OPEN if tool_only and mode != "decline" else 25)

    model.interaction_step = choose
    model.interaction_header = first_word
    for i in range(opening, close + 1):
        c.ingest(i, SILENCE)
    if mode == "stop":
        c.abort()
    frame = c.ingest(close + 1, SPEECH if mode == "new-speech" else SILENCE)
    eligible = mode in {"correct", "decline", "strong-pad"}
    assert observed[0] == (-1.5 if mode == "local" else -3.5)
    assert observed[-1] == (-1.5 if eligible else 0)
    proposals = [v for v in frame.interaction if v.kind == "delegate_proposal"]
    assert len(proposals) == int(mode == "correct")
    assert c.take_delegate(origin, close + 1) is (mode == "correct")
    assert not c.take_delegate(origin, close + 1)
    assert not c.ingest(close + 2, SILENCE).interaction
    assert observed[-1] == 0
    c.end()


@pytest.mark.parametrize("cut", ["live", "settled", "newer", "stop", "expired"])
def test_only_one_follow_up_can_read_a_pending_submission(cut):
    c, model = conversation({21: TOOL_OPEN})
    model.interaction_progress = lambda origin: None
    input_turn(c)
    c.ingest(21, SILENCE)
    assert c.take_delegate(20, 21) and c.receive_delegate_progress(20)
    input_turn(c)
    if cut == "settled":
        # The result is already deferred to Chat but the status must retire.
        assert not c.receive_delegate_result(20, "late")
    if cut in ("newer", "stop"):
        if cut == "stop":
            c.abort()
        input_turn(c)
    opening = c.turn.sequence
    close = opening + (26 if cut == "expired" else 1)
    model.predictions.update({opening: START, close: END})
    observed = []
    predict = model.interaction_step

    def observe(*args, **kwargs):
        observed.append((model.frame_id, kwargs.get("control_origin"), kwargs["pad_bias"]))
        return predict(*args, **kwargs)

    model.interaction_step = observe
    for i in range(opening, close + 4):
        c.ingest(i, SILENCE)
    assert [row for row in observed if row[1] is not None] == (
        [(close + 1, 20, -3.5)] if cut == "live" else []
    )
    c.end()


@pytest.mark.parametrize("voiced", [3, 4, 7, 8])
@pytest.mark.parametrize("pending", [True, False])
def test_ambiguous_follow_up_can_offer_controls_without_narrating_the_task(voiced, pending):
    opening = 22 + voiced + 13
    c, model = conversation({21: TOOL_OPEN, opening: START, opening + 1: END,
                             opening + 3: START, opening + 4: END})
    input_turn(c)
    c.ingest(21, SILENCE)
    assert c.take_delegate(20, 21) and c.receive_delegate_progress(20)
    if not pending:
        assert c.abort()
    options = []
    header = model.interaction_header

    def observe(**kw):
        options.append(kw.get("tool_only", False))
        return header(**kw)

    model.interaction_header = observe
    assert input_turn(c, voiced)[-1].short
    frames = [c.ingest(i, SILENCE) for i in range(opening, opening + 6)]
    if pending and voiced < 8:
        assert options == [True]
        assert not any(frame.interaction or frame.started or frame.audio for frame in frames)
        assert c.review_origin == 20 and c.origin is None
    else:
        assert not options[0]
        assert any(event.delta == "Local answer." for frame in frames for event in frame.interaction)
    c.end()


def test_brief_follow_up_native_tool_header_can_still_offer_cancel():
    from types import SimpleNamespace

    c, model = conversation({21: TOOL_OPEN, 39: START})
    input_turn(c)
    c.ingest(21, SILENCE)
    assert c.take_delegate(20, 21) and c.receive_delegate_progress(20)
    assert input_turn(c, 4)[-1].short
    model.interaction_header = lambda **_: SimpleNamespace(token=TOOL_OPEN)
    model.delegate_kind, model.delegate_words = "cancel", "取消"
    frame = c.ingest(39, SILENCE)
    assert [event.proposal.kind for event in frame.interaction if event.proposal] == ["cancel"]
    assert not frame.started and not frame.audio
    assert not c.take_delegate(38, 39)
    c.end()


@pytest.mark.parametrize("voiced", [2, 4, 7, 8])
@pytest.mark.parametrize("kind", ["cancel", "task"])
def test_short_control_needs_admission_and_can_only_offer_a_review(voiced, kind):
    follow = 22 + voiced + 13
    c, model = conversation({21: TOOL_OPEN, follow: TOOL_OPEN})
    input_turn(c)
    c.ingest(21, SILENCE)
    assert c.take_delegate(20, 21)
    assert c.receive_delegate_progress(20)
    model.delegate_kind = kind
    model.delegate_words = "取消" if kind == "cancel" else "嗯"
    frames = input_turn(c, voiced)
    assert sum(frame.short for frame in frames) == 1
    assert not any(frame.short for frame in frames[:-1])
    events = c.ingest(follow, SILENCE).interaction
    proposals = [e.proposal.kind for e in events if e.kind == "delegate_proposal"]
    assert proposals == ([kind] if voiced >= 8 or (voiced >= 4 and kind == "cancel") else [])
    if voiced < 8:
        assert not c.take_delegate(follow - 1, follow)
    c.end()



def preparation_turn(predictions):
    c, model = conversation(predictions)
    model.push = lambda _: (np.array([model.frame_id]),)
    model.decode_interaction = lambda ids: "First " + "part " * (len(ids)-1)
    c.dialogue.decode = model.decode_interaction
    model.listening_point = lambda: model.frame_id

    def restore(mark, frames):
        model.calls.append(("restored", mark, tuple(int(x[0]) for x in frames)))
        assert model.frame_id == mark + len(frames)

    model.restore_listening = restore
    return c, model


def test_draft_rollback_precedes_new_onset_and_only_new_origin_can_claim_the_proposal():
    c, model = preparation_turn({15: START, **dict.fromkeys(range(16, 21), 11), 42: TOOL_OPEN})
    input_turn(c)
    input_turn(c)
    c.dialogue.decode = lambda _: ("<tool_call><function=delegate><parameter=text>New request</parameter>"
                                   "</function></tool_call>")
    # The new input consumes the first release slot. The draft has already
    # rolled back by the time the model establishes its new tool scope.
    assert ("restored", 16, tuple(range(16, 21))) in model.calls
    assert ("utterance", 21, 21) in model.calls
    assert model.calls.index(("restored", 16, tuple(range(16, 21)))) < model.calls.index(("utterance", 21, 21))
    proposal = c.ingest(42, SILENCE)
    assert any(e.kind == "delegate_proposal" for e in proposal.interaction)
    assert not c.take_delegate(20, 42)
    assert c.take_delegate(41, 42)
    assert [event for event in model.calls if event[0] == "utterance"] == [
        ("utterance", 0, 0), ("utterance", 21, 21)]
    c.end()


def test_preparation_is_invisible_until_real_completion_and_preserves_every_tick():
    c, model = preparation_turn({15: START, 16: 11, 17: 12, 18: 13, 19: 14, 20: 15, 21: END})
    frames = input_turn(c)
    assert not any(f.interaction or f.started or f.audio for f in frames)
    assert frames[-1].complete.completed == 20
    assert not c.take_delegate(20, 20)
    answer = c.ingest(21, SILENCE)
    assert answer.started == 1
    assert "".join(e.delta for e in answer.interaction).strip() == "First part part part part part"
    assert c.ingest(22, SILENCE).audio[:2] == (1, 0)
    assert [x[1] for x in model.calls if x[0] == "physical"] == list(range(23))
    assert not any(x[0] in {"restored", "tool_slot"} for x in model.calls)
    c.end()


@pytest.mark.parametrize("cut", ["speech", "tail", "abort", "tool", "close", "silent", "end"])
def test_draft_retraction_restores_real_dense_frames_without_output_or_tools(cut):
    predictions = {15: START, **dict.fromkeys(range(16, 21), 11)}
    if cut in ("tool", "close", "silent"):
        predictions[18] = {"tool": TOOL_OPEN, "close": END, "silent": PAD}[cut]
    c, model = preparation_turn(predictions)
    count = 21 if cut == "tail" else 18
    frames = [c.ingest(i, SPEECH if i < 8 else SILENCE) for i in range(count)]
    observed = model.calls
    if cut == "end":
        c.end()
    else:
        if cut == "abort":
            c.abort()
        frames.append(c.ingest(count, SPEECH if cut in ("speech", "tail") else SILENCE))
    stop = count + int(cut in ("tool", "close", "silent"))
    assert ("restored", 16, tuple(range(16, stop))) in observed
    assert not any(f.interaction or f.started or f.audio for f in frames)
    assert not any(x[0] in {"tool_slot", "pcm"} for x in observed)
    if cut in ("speech", "tail"):
        assert c.turn.active and c.turn.last == count and c.origin is None
        # After the original 13 quiet frames the resumed phrase is a new turn.
        for _ in range(2):
            c.ingest(c.turn.sequence, SPEECH)
        for _ in range(13):
            frame = c.ingest(c.turn.sequence, SILENCE)
        assert frame.complete.last == count + 2
    if c.active:
        c.end()


def test_preparation_needs_real_start_and_headroom_and_ignores_tool_only_openings():
    c, model = preparation_turn({15: TOOL_OPEN, 16: START, 17: START, 21: START, 22: END})
    calls = []
    model.listening_point = lambda: calls.append(model.frame_id)
    frames = input_turn(c)
    assert calls and not any(f.interaction or f.started or f.audio for f in frames)
    assert not any(x[0] == "tool_slot" for x in model.calls)
    assert c.ingest(21, SILENCE).interaction[0].kind == "header"
    assert c.ingest(22, SILENCE).started == 1
    c.end()


@pytest.mark.parametrize("settle", ["pending", "done", "abort", "foreign"])
def test_short_cancel_during_playback_can_only_request_review_of_unsettled_chat(settle):
    c, model = conversation({21: TOOL_OPEN, 39: TOOL_OPEN})
    input_turn(c)
    c.ingest(21, SILENCE)
    assert c.take_delegate(20, 21)
    assert c.receive_delegate_progress(20)
    c.playing = 1
    model.delegate_kind, model.delegate_words = "cancel", "取消"
    frames = input_turn(c, 4)
    assert frames[3].interrupted == (1, "user_talk_over")
    assert c.delegate_origin is None
    if settle == "abort":
        c.abort()
    elif settle != "pending":
        assert not c.receive_delegate_result(20 if settle == "done" else 21, "Stale answer")
    frame = c.ingest(39, SILENCE)
    proposed = [e.proposal.kind for e in frame.interaction if e.kind == "delegate_proposal"]
    assert proposed == (["cancel"] if settle in ("pending", "foreign") else [])
    assert not c.take_delegate(38, 39)
    assert not frame.audio and not frame.started
    c.end()

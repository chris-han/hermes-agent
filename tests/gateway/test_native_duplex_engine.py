"""Only a completed native input can open one answer on the worker's private channel."""

import pytest

np = pytest.importorskip("numpy")
from gateway.native_duplex.engine import Conversation
from gateway.native_duplex.floor import PAD, VoiceBlock
from gateway.native_duplex.speech import FRAME_BYTES, PLAY_BYTES

SILENCE = bytes(FRAME_BYTES)
SPEECH = np.full(1280, 4000, "<i2").tobytes()


class Native:
    last_timings = ()

    def reset(self):
        self.calls = []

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


@pytest.fixture
def live():
    voice = Native()
    voice.reset()
    c = Conversation(voice, voice, voice, voice, lambda text: [13, 14])
    c.start("zh", "上一轮")
    return c, voice


def utterance(c):
    for i in range(3):
        assert c.ingest(i, SPEECH).complete is None
    for i in range(3, 16):
        result = c.ingest(i, SILENCE)
    return result.complete


def test_only_full_current_once_without_proposal_dispatch(live):
    c, voice = live
    assert not c.answer(1, 0, "不能发送")
    done = utterance(c)
    assert done.completed == 15 and done.pcm == SPEECH * 3 + SILENCE * 13
    assert not any(call[0] in ("result", "pcm") for call in voice.calls)
    assert c.resolve_candidate(done.completed, True)
    assert not c.answer(1, 9, "过期")
    assert c.answer(1, 15, "收到。")
    assert not c.answer(1, 15, "重复")
    first = c.ingest(16, SILENCE)
    assert first.audio == (1, 0, bytes(PLAY_BYTES))
    assert c.ingest(17, SILENCE).audio[:2] == (1, 1)
    assert c.ingest(18, SILENCE).audio is None
    assert c.ingest(19, SILENCE).audio[:2] == (1, 2)
    assert sum(row[0] == "frame" and row[4] is not None for row in voice.calls) == 20
    assert [row[1] for row in voice.calls if row[0] == "header"] == [(151644, 77091, 198, 151667, 151668)]
    calls = [row[0] for row in voice.calls]
    assert calls.index("result") < calls.index("header") < calls.index("pcm")


def test_interruption_cancels_pending_and_keeps_mic(live):
    c, _ = live
    assert c.resolve_candidate(utterance(c).completed, True)
    assert c.answer(1, 15, "收到。")
    c.ingest(16, SILENCE)
    rows = [c.ingest(i, SPEECH) for i in range(17, 21)]
    assert rows[-1].interrupted == (1, "user_talk_over")
    assert rows[-1].audio is None
    assert c.ingest(21, SILENCE).audio is None
    assert not c.answer(1, 15, "迟到")
    for i in range(22, 34):
        done = c.ingest(i, SILENCE)
    assert done.complete.start == 17
    assert c.resolve_candidate(done.complete.completed, True)
    assert c.answer(2, done.complete.completed, "好的。")
    assert not c.drained(1)


def test_capture_holds_prior_origin_and_no_carry_between_sessions(live):
    c, _ = live
    done = utterance(c)
    assert c.resolve_candidate(done.completed, True)
    c.ingest(16, SPEECH)
    assert not c.answer(1, done.completed, "不再有效")
    c.end()
    assert not c.answer(2, done.completed, "旧轮次")
    with pytest.raises(RuntimeError):
        c.ingest(17, SILENCE)
    c.start("en", "")
    assert c.ingest(0, SILENCE).audio is None
    with pytest.raises(ValueError):
        c.ingest(2, SILENCE)



def test_preview_is_local_only_and_invalidated_by_continuation(live):
    c, voice = live
    c.ingest(0, SPEECH)
    for i in range(1, 6):
        p = c.ingest(i, SILENCE)
        assert p.complete is None
    assert p.preview.start == p.preview.last == 0
    assert p.preview.pcm == SPEECH + SILENCE * 5
    for i in range(6, 9):
        assert c.ingest(i, SILENCE).preview is None
    assert not c.answer(1, 8, "未完成")
    assert c.ingest(9, SPEECH).onset is False
    for i in range(10, 23):
        result = c.ingest(i, SILENCE)
        if i == 14:
            assert result.preview.last == 9
    assert result.complete.last == 9 and result.complete.completed == 22
    assert result.complete.pcm.startswith(p.preview.pcm + SILENCE * 3 + SPEECH)
    assert not any(call[0] == "result" for call in voice.calls)


def test_overlap_without_yield_cannot_submit_after_playback_ends(live):
    c, voice = live
    assert c.resolve_candidate(utterance(c).completed, True)
    assert c.answer(1, 15, "收到。")
    c.ingest(16, SILENCE)
    voice.step = lambda *args: .001 if args else None
    assert c.ingest(17, SPEECH).finished == 1
    c.ingest(18, SILENCE)
    assert c.drained(1)
    for i in range(19, 31):
        frame = c.ingest(i, SILENCE)
        assert frame.complete is None and frame.preview is None
    assert not c.answer(2, 30, "短促杂音")


@pytest.mark.parametrize("accepted", [False, True])
def test_worker_preserves_only_the_last_confirmed_physical_origin(live, accepted):
    c, _ = live
    first = utterance(c).completed
    assert not c.answer(1, first, "未确认")
    assert c.resolve_candidate(first, True)
    c.ingest(16, SPEECH)
    assert not c.answer(1, first, "候选发言中")
    for i in range(17, 30):
        frame = c.ingest(i, SILENCE)
    second = frame.complete.completed
    assert not c.answer(1, first, "等待识别")
    assert not c.answer(1, second, "未确认")
    assert not c.resolve_candidate(first, True)
    assert c.resolve_candidate(second, accepted)
    assert not c.resolve_candidate(second, not accepted)
    current, stale = (second, first) if accepted else (first, second)
    assert not c.answer(1, stale, "过期")
    assert c.answer(1, current, "可以。")
    assert not c.answer(1, current, "重复")


def test_abort_mid_capture_drops_the_rest_of_that_utterance(live):
    call, _ = live
    assert call.ingest(0, SPEECH).onset
    call.abort()
    for frame in range(1, 14):
        result = call.ingest(frame, SILENCE)
        assert result.preview is result.complete is None
    assert not call.resolve_candidate(13, True)
    assert call.ingest(14, SPEECH).onset
    for frame in range(15, 28):
        result = call.ingest(frame, SILENCE)
    assert result.complete.completed == 27
    assert call.resolve_candidate(27, True)

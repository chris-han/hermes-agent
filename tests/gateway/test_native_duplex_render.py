"""Independent native synthesis with bounded lookahead on a dedicated CUDA thread."""
from concurrent.futures import Future
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

from gateway.native_duplex.render import Rendering, WaveQueue


class Voice:
    def __init__(self, calls, gate):
        self.device = get_ident()
        self.calls = calls
        self.gate = gate
        self.last_timings = ()
        self.n = 0

    def start(self, chunks):
        assert self.device == get_ident()
        self.calls.append(("start", chunks))
        self.n = 0
        self.chunks = iter(chunks)

    def step(self):
        assert self.device == get_ident()
        self.n += 1
        data = next(self.chunks, None)
        if data:
            self.calls.append(("data", data))
            if self.n == 1:
                self.gate.set()
            self.last_timings = ()
            done = Future()
            done.set_result((data, self.n))
            return done
        return None

    def cancel(self):
        assert self.device == get_ident()
        self.calls.append(("cancel",))


def test_ordered_rendering_and_cancel_drops_inflight():
    gate, calls = Event(), []
    closed, created = [], []

    def new():
        voice = Voice(calls, gate)
        assert voice.device != get_ident_owner
        created.append(voice.device)
        return voice

    get_ident_owner = get_ident()
    out = Rendering(new, lambda: closed.append(get_ident()))
    try:
        out.start((b"one", b"two", b"three"))
        assert gate.wait(3)
        out.synchronize()
        assert calls[1:] == [("data", b"one"), ("data", b"two"), ("data", b"three")]
        assert out.step() == b"one" and out.last_timings == (1,)
        out.cancel()
        out.start((b"four",))
        assert out.step() == b"four" and out.last_timings == (1,)
        assert out.step() is None
        assert calls.count(("cancel",)) == 1
    finally:
        out.close()
    assert closed == created


def test_lookahead_failure_is_fenced_and_cannot_contaminate_the_next_reply():
    class SecondFails(Voice):
        def step(self):
            if self.n:
                self.gate.set()
                raise ValueError("second block failed")
            return super().step()

    out = Rendering(lambda: SecondFails([], Event()), lambda: None)
    try:
        out.start((b"first", b"second"))
        with pytest.raises(ValueError, match="second block"):
            out.synchronize()
        assert out.step() == b"first"
        out.cancel()
        with pytest.raises(ValueError, match="second block"):
            out.start((b"do not open",))
    finally:
        out.close()


def test_render_failure_reaches_worker_even_if_cancelled():
    class Failed(Voice):
        def step(self):
            self.gate.set()
            raise RuntimeError("native render failed")
    gate = Event()
    out = Rendering(lambda: Failed([], gate), lambda: None)
    try:
        out.start((b"one",))
        assert gate.wait(3)
        out.cancel()
        with pytest.raises(RuntimeError, match="native render failed"):
            out.synchronize()
    finally:
        out.close()


def test_second_patch_can_start_before_the_first_finishes_vocoding():
    first = Future()
    next_began = Event()

    class Slow(Voice):
        def step(self):
            if not self.n:
                self.n += 1
                return first
            next_began.set()
            return None

    out = Rendering(lambda: Slow([], Event()), lambda: None)
    try:
        out.start((b"one",))
        assert next_began.wait(2)
        first.set_result((b"first", 12))
        assert out.step() == b"first"
        assert out.last_timings == (12,)
        assert out.step() is None
    finally:
        if not first.done():
            first.cancel()
        out.close()


def test_vocoder_preserves_order_and_resets_only_at_a_new_prompt():
    main, events = get_ident(), []

    class Decoder:
        def __init__(self):
            self.thread = get_ident()
            assert self.thread != main

        def start(self):
            events.append("reset")

        def decode(self, data):
            assert self.thread == get_ident()
            events.append(data)
            return data

    queue = WaveQueue(Decoder, lambda: events.append("close"))
    try:
        queue.start()
        first = queue.decode(SimpleNamespace(get=lambda: b"one"))
        second = queue.decode(SimpleNamespace(get=lambda: b"two"))
        queue.start()
        third = queue.decode(SimpleNamespace(get=lambda: b"three"))
        assert [p.result()[0] for p in (first, second, third)] == [b"one", b"two", b"three"]
    finally:
        queue.close()
    assert events == ["reset", b"one", b"two", "reset", b"three", "close"]


def test_vocoder_failure_survives_generation_cancellation():
    class Fault(Voice):
        def step(self):
            done = Future()
            done.set_exception(ValueError("vocoder failed"))
            self.gate.set()
            return done

    gate = Event()
    out = Rendering(lambda: Fault([], gate), lambda: None)
    try:
        out.start((b"one",))
        assert gate.wait(2)
        out.cancel()
        with pytest.raises(ValueError, match="vocoder failed"):
            out.synchronize()
    finally:
        out.close()


def test_four_patch_ceiling_and_refill_never_sends_stale_audio():
    calls = []
    out = Rendering(lambda: Voice(calls, Event()), lambda: None)
    try:
        chunks = tuple(bytes([n]) for n in range(1, 10))
        out.start(chunks)
        out.synchronize()
        assert [c[1] for c in calls if c[0] == "data"] == list(chunks[:4])
        assert out.step() == chunks[0]
        out.synchronize()
        assert [c[1] for c in calls if c[0] == "data"] == list(chunks[:5])
        out.cancel()
        out.start((b"new",))
        assert out.step() == b"new"
        assert out.step() is None
        with pytest.raises(RuntimeError, match="inactive"):
            out.step()
    finally:
        out.close()


def test_stream_gap_does_not_duplicate_wait_or_skip_later_speech():
    from gateway.native_duplex.speech import WAIT

    class Stream(Voice):
        waiting = 0
        final = False

        def start_stream(self, chunks):
            self.start(chunks)

        def append_stream(self, chunks, *, final):
            self.chunks = iter(chunks)
            self.final = final

        def step(self):
            output = super().step()
            if output is None and not self.final:
                self.waiting += 1
                return WAIT
            return output

    stream = Rendering(lambda: Stream([], Event()), lambda: None)
    try:
        stream.start_stream((b"start",))
        stream.synchronize()
        assert stream.step() == b"start"
        assert stream.step() is WAIT
        assert stream._voice.waiting == 1
        stream.append_stream((b"more", b"end"), final=True)
        assert stream.step() == b"more"
        assert stream.step() == b"end"
        assert stream.step() is None
    finally:
        stream.close()

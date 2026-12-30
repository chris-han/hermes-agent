"""Time-to-first-speech scheduling keeps the autoregressive feedback for every patch."""
from collections import deque
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
from gateway.native_duplex.synthesis import Talker


class Tensor:
    shape = (1,)

    def __init__(self, value=None):
        self.value = value

    def copy(self, other):
        self.value = other.value

    def insert(self, other, pos=0):
        self.value = (pos, other.value)

    def zero(self):
        self.value = 0


def test_each_prompt_loads_one_real_seven_position_graph_without_residual_state():
    s = object.__new__(Talker)
    calls = []
    s.prompt = list(range(6))
    s.embedding = np.arange(16 * 1536, dtype="<u2").reshape(16, 1536)
    s.initial = SimpleNamespace(
        feed=lambda hidden: calls.append(hidden),
        run=lambda: calls.append("run"),
        o={"past7": Tensor("seven"), "final_output": Tensor("last")},
    )
    s.decoder = SimpleNamespace(i={"past": Tensor("old")})
    s.flow = SimpleNamespace(start=lambda output: calls.append(output.value))
    s.vocoder = SimpleNamespace(start=lambda: calls.append("vocoder"))
    s._seed = lambda: calls.append("prefix")
    s._decode = lambda: calls.append("decode")
    for token in (9, 8):
        s._prime(token)
        assert np.array_equal(calls[0], s.embedding[[0, 1, 2, 3, 4, 5, token]][None])
        assert calls[1:] == ["run", "last", "prefix", "vocoder", "decode"]
        assert s.decoder.i["past"].value == (0, "seven")
        assert (s.pos, s.index) == (7, 0)
        calls.clear()


def test_silence_snapshot_is_independent_of_audio_and_resets_each_chunk():
    s = object.__new__(Talker)
    s.device = SimpleNamespace(allocate=lambda shape: Tensor())
    s.silence = object()
    fb = s.feedback = SimpleNamespace(
        i={key: Tensor(99) for key in ("prev_tail", "cache")},
        o={key: Tensor() for key in ("tail", "embedding", "history", "current")},
        feed=lambda **kw: None,
    )
    s.decoder = SimpleNamespace(i={"hidden": Tensor()})
    calls = []

    def run():
        assert fb.i["prev_tail"].value == fb.i["cache"].value == 0
        for key, buf in fb.o.items():
            buf.value = key
        calls.append(True)

    fb.run = run
    s._prime_silence()
    for _ in range(2):
        for buf in (*fb.i.values(), *fb.o.values(), s.decoder.i["hidden"]):
            buf.value = "old generation"
        s._seed()
        assert fb.i["cache"].value == (0, "current")
        assert fb.i["prev_tail"].value == "tail"
        assert fb.o["history"].value == "history"
        assert s.decoder.i["hidden"].value == "embedding"
    assert calls == [True]


def test_feedback_decode_is_deferred_to_next_patch_before_next_token():
    s = object.__new__(Talker)
    s.queue = deque()
    s.flow = SimpleNamespace(advance=lambda *args: Tensor(1), release_tail=lambda: None)
    s.cancel()
    s.embedding = np.zeros((32, 1536), dtype="<u2")
    s.tokens = (11, 12, 13)
    events = []
    s._decode = lambda: events.append("decode")
    s.decoder = SimpleNamespace(feed=lambda **kw: events.append("token"))
    s.feedback = SimpleNamespace(i={"patch": Tensor()}, o={"history": Tensor(), "audio": Tensor()})
    s.random = np.random.default_rng(1)
    s._finished = lambda: s.index == 2
    s._return_patch = lambda: events.append("feedback")
    s.vocoder = SimpleNamespace(decode=lambda audio: events.append("pcm") or b"output")
    assert s.step() == b"output"
    assert events == ["token", "decode", "feedback", "pcm"]
    events.clear()
    assert s.step() == b"output"
    assert events == ["decode", "token", "decode", "feedback", "decode", "pcm"]
    assert s.step() is None
    s.cancel()
    assert not s.tokens and s.index == 0


def test_change_speaker_overwrites_the_one_modulation_and_resets_both_caches(tmp_path):
    original = np.arange(10 * 2 * 110 * 1024, dtype="<u2").reshape(10, 2, 110, 1024)
    path = tmp_path / "speaker.npz"
    np.savez(path, mods=original)
    events = []
    def zeroes():
        return SimpleNamespace(i={"cache": Tensor(12), "mods": Tensor(88)})
    speaker = object.__new__(Talker)
    speaker.device = SimpleNamespace(files={"speaker": path}, sync=lambda: events.append("sync"))
    updates = []
    target = SimpleNamespace(put=lambda x: updates.append(x.copy()))
    speaker.flow = SimpleNamespace(modulation=target, short=zeroes(), long=zeroes(), pages=[[Tensor(7)]],
                                   release_tail=lambda: events.append("retire"))
    speaker.tokens, speaker.queue, speaker.streaming = (), deque(), False
    speaker.condition(bytes(10 * 110 * 1024 * 2))
    assert speaker.flow.modulation is target
    assert speaker.flow.pages[0][0].value == 0
    assert events == ["retire", "sync"]
    for graph in (speaker.flow.short, speaker.flow.long):
        assert all(buffer.value == 0 for buffer in graph.i.values())
    assert not updates[0][:, 0].any()
    np.testing.assert_array_equal(updates[0][:, 1], original[:, 1])
    speaker.condition(None)
    np.testing.assert_array_equal(updates[1], original)
    with pytest.raises(ValueError):
        speaker.condition(b"bad")
    for key, value in (("tokens", (1, 2)), ("queue", deque([1])), ("streaming", True)):
        previous = getattr(speaker, key)
        setattr(speaker, key, value)
        with pytest.raises(RuntimeError):
            speaker.condition(None)
        setattr(speaker, key, previous)
    assert len(updates) == 2

"""Unpadded result insertion carries the last hidden row batch into the next stack."""
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
from gateway.native_duplex.dialog import Thinker


class Stack:
    def __init__(self, events, label):
        self.events, self.label = events, label
        self.i = {"past": self, "x": self}
        self.o = {"delta": label, "hidden": self}

    def resize(self, **dims):
        self.events.append((self.label, "axes", dims))

    def feed(self, **arrays):
        self.mask = arrays["mask"]
        self.rotary = arrays["rotary"]

    def copy(self, source, **options):
        self.events.append((self.label, "from", source, options))

    def view(self, shape, offset):
        return self.label, shape, offset

    def run(self):
        self.events.append((self.label, "run"))

    def insert(self, delta, start, count):
        self.events.append((self.label, "cache", delta, start, count))


@pytest.mark.parametrize("size", [1, 13, 43, 64])
def test_result_inserts_each_real_token_only_once_across_both_halves(size):
    events = []
    brain = object.__new__(Thinker)
    brain.position, brain.offset = 136, 100
    brain.mask = np.full((1, 1, 1536), -np.inf, dtype=np.float32)
    brain.stacks = [Stack(events, side) for side in ("lower", "upper")]
    source = SimpleNamespace()
    brain._message(source, size)
    assert brain.position == 136 + size
    assert np.all(brain.mask[:, :, 136:136+size] == 0)
    assert np.isneginf(brain.mask[:, :, 136+size:]).all()
    for stack in brain.stacks:
        assert np.array_equal(stack.rotary.reshape(-1), np.arange(236, 236 + size))
        assert stack.mask.shape == (1, size, 136 + size)
        assert np.isfinite(stack.mask).sum(axis=-1).tolist() == [list(range(137, 137 + size))]
    span = size * 2048
    expected = []
    for label in ("lower", "upper"):
        expected.extend([
            (label, "axes", {"length": 136 + size, "count": size}),
            (label, "from", source, {"size": span}),
            (label, "run"),
            (label, "cache", label, 136, size),
        ])
        source = (label, (1, size, 1024), 13 * span)
    assert events == expected


def test_acoustic_yield_uses_the_original_states_without_loading_a_lexical_proposal_head():
    calls = []
    hidden, dense, history = object(), object(), object()

    def tensor(label):
        return SimpleNamespace(copy=lambda value: calls.append((label, value)))

    def score(word):
        return SimpleNamespace(get=lambda: np.array([word], dtype="<u2"))

    brain = object.__new__(Thinker)
    brain._advance = lambda token, yielded, closed, features: hidden
    brain.physical, brain.valid = 36, list(range(37))
    brain.fusion = SimpleNamespace(i={"dense": dense})
    brain.yield_head = SimpleNamespace(
        i={k: tensor(k) for k in ("history", "hidden", "dense")},
        o={"next_history": history, "selected": score(0x3f80), "delta": score(0xc080)},
        feed=lambda text, valid: calls.append(("feed", text.item(), valid)),
        run=lambda: calls.append(("run",)),
    )
    assert brain.step(151643, False, True, dense) == pytest.approx(1 / (1 + np.exp(3)), abs=1e-7)
    assert calls == [("dense", dense), ("hidden", hidden), ("feed", False, 36),
                     ("run",), ("history", history)]
    assert brain.physical == 37

"""Only real result tokens advance the shared acoustic and text context."""
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
from gateway.native_duplex.dialog import Thinker


@pytest.mark.parametrize("size", [1, 13, 32, 43, 64, 65, 147])
def test_result_inserts_each_real_token_only_once_across_packed_batches(size):
    from gateway.native_duplex.device import bf16

    brain = object.__new__(Thinker)
    brain.tool_start = None
    brain.position, brain.offset = 136, 100
    brain.progress_slots = []
    brain.freq = np.ones(64, dtype="<f4")
    brain.embed = np.arange(size)
    brain.fusion = SimpleNamespace(i={"history": "window"})
    copies, inserted, masks = [], [], []

    def fuse(ids, history):
        assert history == "window" and len(ids) <= 64
        return np.pad(ids, (0, 64 - len(ids)), constant_values=-1)

    def transfer(source, offset, size):
        assert offset in (0, 32 * 5120) and size == 32 * 5120
        copies.append(source[offset // 5120:offset // 5120 + 32])

    def insert(delta, start, count):
        assert delta == "delta" and 1 <= count <= 32
        assert start == 136 + len(inserted)
        inputs = masks[-1]
        positions = np.arange(start + 100, start + 100 + count, dtype="<f4")
        assert np.array_equal(inputs["cos"][:count, 0, 0], bf16(np.cos(positions)))
        assert np.array_equal(inputs["sin"][:count, 0, 0], bf16(np.sin(positions)))
        mask = np.isfinite(inputs["mask"][0, 0, :count])
        assert mask[:, :start].all() and not mask[:, start:1536].any()
        assert np.array_equal(mask[:, 1536:], np.tri(count, 32, dtype=bool))
        inserted.extend(copies[-1][:count])

    brain.text = [SimpleNamespace(run=fuse)]
    brain.batch = SimpleNamespace(
        i={"x": SimpleNamespace(shape=(1, 32, 2560), copy=transfer)},
        o={"hidden": "hidden", "delta": "delta"},
        feed=lambda **kw: masks.append(kw), run=lambda: None,
    )
    brain.past = SimpleNamespace(insert=insert)
    brain._prefill(list(range(size)))
    assert brain.position == 136 + size
    assert len(copies) == len(masks) == (size + 31) // 32
    assert inserted == list(range(size))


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


def test_pending_slots_hide_from_answers_and_partial_or_foreign_controls():
    brain = object.__new__(Thinker)
    brain.offset, brain.keep, brain.position = 10, 5, 36
    brain.progress_slots = [(1, 12, 18), (2, 20, 23), (3, 27, 31)]
    for origin in (None, 1, 2, 3, 4):
        mask = np.zeros((1, 1, 2, 38), dtype="<f4")
        brain.control_origin = origin
        brain._mask_progress(mask)
        expected = np.zeros_like(mask)
        # The first event has slid partly out of the retained window.
        expected[..., 5:8] = -np.inf
        if origin != 2:
            expected[..., 10:13] = -np.inf
        if origin != 3:
            expected[..., 17:21] = -np.inf
        np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize("slide,withdrawn", [(0, 21), (13, 21), (32, 21), (0, 20), (0, 42)])
def test_withdrawn_input_is_hidden_only_while_decoding_tool_arguments(slide, withdrawn):
    brain = object.__new__(Thinker)
    brain.position, brain.offset, brain.keep = 18, 50, 10
    brain.tool_start = None
    brain.progress_slots = [(7, 112, 115)]
    brain.control_origin = None
    brain.freq = np.ones(64, dtype="<f4")
    brain.past = SimpleNamespace(insert=lambda *args: None)
    seen = []
    net = SimpleNamespace(
        i={"x": SimpleNamespace(shape=(1, 1, 2560), copy=lambda *args, **kwargs: None)},
        o={"hidden": None, "delta": None},
        feed=lambda **kw: seen.append(np.isfinite(kw["mask"][0, 0, 0, :90])), run=lambda: None,
    )
    brain.begin_utterance(0)
    for _ in range(2 if withdrawn == 42 else 1):
        brain.position += 21
        brain.begin_utterance(min(withdrawn, 21))
    brain.position, brain.offset = 90 - slide, 50 + slide
    brain._forward(net, None, 1)
    brain.tool_start = (141, False)
    brain._forward(net, None, 1)
    brain.tool_start = None
    brain._forward(net, None, 1)
    # New ordinary speech cannot inherit a previous tool's exclusion.
    brain.begin_utterance(0)
    brain.tool_start = (143, False)
    brain._forward(net, None, 1)
    for i, visible in enumerate(seen):
        expected = np.arange(90) < 90 - slide + i
        expected[62 - slide:65 - slide] = False
        if i == 1 and withdrawn != 20:
            expected[max(10, 18 - slide):max(10, 18 + withdrawn - slide)] = False
        assert np.array_equal(visible, expected)


def test_progress_keeps_the_physical_fusion_history_and_hides_task_text():
    class History:
        def __init__(self, value):
            self.value = value

        def copy(self, other):
            self.value = other.value

    brain = object.__new__(Thinker)
    brain.offset, brain.position = 30, 100
    brain.fusion = SimpleNamespace(i={"history": History("acoustic")})
    brain.tool_history = History(None)
    brain.progress_slots = []

    def insert(body):
        assert body == "progress\nsubmitted"
        brain.position += 6
        brain.fusion.i["history"].value = "status"

    brain._interaction_event = insert
    brain.interaction_progress(42)
    assert brain.fusion.i["history"].value == "acoustic"
    assert brain.progress_slots == [(42, 130, 136)]

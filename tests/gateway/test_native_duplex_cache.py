"""KV cache layout stays intact when cold acoustic history lives in pinned RAM."""
from itertools import pairwise
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
from gateway.native_duplex.device import Buffer


class Transfers:
    def __init__(self):
        self.calls = []
        self.stream = object()
        self.cuda = SimpleNamespace(cudaMemcpy2DAsync=self.copy)

    def copy(self, *args):
        self.calls.append(args)
        return 0


def buffer(device, address, time, host=False):
    result = object.__new__(Buffer)
    result.d, result.ptr = device, address
    result.shape = (72, 16, time, 64)
    result.number, result.dtype = 16, np.dtype("<u2")
    result.size = int(np.prod(result.shape)) * 2
    result.host = host
    return result


def test_cache_spill_preserves_every_head_and_only_copies_valid_positions():
    d = Transfers()
    gpu, new = buffer(d, 100, 640), buffer(d, 300, 5)
    ram = buffer(d, 200, 128, True)
    ram.insert(new, 0, 2, skip=3)
    gpu.insert(ram, 128, 2)
    assert d.calls == [
        (200, 16384, 300 + 384, 640, 256, 1152, 2, d.stream),
        (100 + 16384, 81920, 200, 16384, 256, 1152, 1, d.stream),
    ]
    with pytest.raises(IndexError):
        ram.insert(new, 126, 3)
    with pytest.raises(IndexError):
        gpu.insert(ram, 520, 128)


def test_gpu_only_caches_and_views_keep_their_original_transfer_kind():
    d = Transfers()
    src, dst = buffer(d, 400, 128), buffer(d, 800, 128)
    dst.insert(src.view(src.shape), count=10)
    assert d.calls[-1][-2] == 3


def test_fixed_bindings_reuse_aligned_slab_tails_without_aliases():
    from gateway.native_duplex.device import Device

    allocated = []

    def reserve(out, length):
        allocated.append(length)
        out._obj.value = len(allocated) << 30
        return 0

    dev = object.__new__(Device)
    dev.cuda = SimpleNamespace(cudaMalloc=reserve)
    dev._pools, dev._tails = [], []
    dev.slab_bytes = 40 << 20
    unit = 1 << 20
    requested = [14 * unit, 14 * unit, 13 * unit, 15 * unit, 64 * unit, 1, 4 * unit - 256, 4 * unit]
    pointers = [dev._reserve(n) for n in requested]
    assert all(p % 256 == 0 for p in pointers)
    spans = sorted(zip(pointers, requested))
    assert all(p + length <= next_p for (p, length), (next_p, _) in pairwise(spans))
    assert allocated == [40 * unit, 40 * unit, 64 * unit]
    assert pointers[5] == pointers[1] + 14 * unit

    # The complete wave stream fits inside a single four MiB block.
    dev.slab_bytes = 4 << 20
    dev._pools, dev._tails = [], []
    allocated.clear()
    for size in (256, 3 * unit, unit - 256, 5 * unit):
        dev._reserve(size)
    assert allocated == [4 * unit, 5 * unit]


def test_infrequent_prefill_graphs_do_not_reserve_replay_without_mutating_inventory():
    from gateway.native_duplex.model import _runtime_networks

    original = {key: {"ops": []} for key in ("batch", "initial", "llm", "step128", "step640")}
    original["first"] = {"ops": [], "capture": False}
    selected = _runtime_networks(original)
    assert set(selected) == set(original)
    assert {key for key, item in selected.items() if not item.get("capture", True)} == {
        "batch", "initial", "first"
    }
    assert original["batch"] == original["initial"] == {"ops": []}


def test_queued_copy_keeps_the_exact_input_snapshot_until_the_stream_fence():
    device = Transfers()
    device._held = []
    device.cuda.cudaMemcpyAsync = device.copy
    target = buffer(device, 120, 1)
    data = np.ones(target.shape, dtype=target.dtype)
    target.put(data)
    data.fill(123)
    assert device.calls[0][1] == device._held[0].ctypes.data
    assert (device._held[0] == 1).all()


def test_only_warm_fixed_gpu_graphs_can_defer_per_call_synchronization():
    from gateway.native_duplex.device import Graph

    for captured in (True, False):
        controls, observed = {}, []
        session = SimpleNamespace(
            io_binding=lambda: SimpleNamespace(bind_input=None, bind_output=None),
            get_inputs=lambda: (), get_outputs=lambda: (),
            run_with_iobinding=lambda io, opts: observed.append(controls.copy()),
        )
        owner = SimpleNamespace(
            networks={"voice": {"capture": captured}}, sync=lambda: None, mark=lambda *args: None,
            _session=lambda name: session,
            ort=SimpleNamespace(RunOptions=lambda: SimpleNamespace(add_run_config_entry=controls.__setitem__)),
        )
        graph = Graph(owner, "voice", None, None)
        graph.run()
        graph.run()
        assert observed == [{}, {"disable_synchronize_execution_providers": "1"} if captured else {}]


def test_reclaim_only_the_uncaptured_prefill_arenas():
    from gateway.native_duplex.device import Graph

    for name, capture, reclaim in (
        ("batch", False, True), ("initial", False, True),
        ("batch", True, False), ("initial", True, False),
        ("first", False, False), ("step128", True, False),
    ):
        controls = {}
        session = SimpleNamespace(
            io_binding=lambda: SimpleNamespace(bind_input=None, bind_output=None),
            get_inputs=lambda: (), get_outputs=lambda: (),
        )
        owner = SimpleNamespace(
            networks={name: {"capture": capture}}, sync=lambda: None,
            _session=lambda _: session,
            ort=SimpleNamespace(RunOptions=lambda: SimpleNamespace(add_run_config_entry=controls.__setitem__)),
        )
        Graph(owner, name, None, None)
        assert controls == ({"memory.enable_memory_arena_shrinkage": "gpu:0"} if reclaim else {})


def test_pinned_prefix_and_demand_paged_tail_returned_at_stop_and_drain():
    from collections import deque
    from gateway.native_duplex.synthesis import AcousticFlow, Talker

    idle = []
    cold = []
    def allocate(pool, shape):
        assert shape == [72, 16, 128, 64]
        pool.append(object())
        return pool[-1]

    dev = SimpleNamespace(
        pinned=lambda shape: allocate(cold, shape),
        free=lambda: 3 << 30,
        release_pinned=lambda pages: idle.append(list(pages)),
    )
    flow = object.__new__(AcousticFlow)
    flow.pages, flow.device = [], dev
    flow._extend()
    speaker = object.__new__(Talker)
    speaker.flow, speaker.queue = flow, deque()
    speaker.cancel()
    assert not idle and len(cold) == 10
    flow._extend()
    flow._extend()
    assert speaker.step() is None
    assert idle == [cold[10:]] and flow.pages == [cold[:10]]
    flow._extend()
    speaker.cancel()
    speaker.cancel()
    assert idle == [cold[10:30], cold[30:]] and flow.pages == [cold[:10]]


def test_release_pinned_fences_only_owned_staging_pages_and_wipes_them():
    import ctypes
    from gateway.native_duplex.device import Device

    events = []
    owner = object.__new__(Device)
    owner.sync = lambda: events.append("sync")
    def release(ptr):
        assert not any(ctypes.string_at(ptr, 64))
        events.append(ptr)
        return 0

    raw = [ctypes.create_string_buffer(b"x" * 63) for _ in range(2)]
    addresses = list(map(ctypes.addressof, raw))
    owner._pinned = [(ptr, 64) for ptr in addresses]
    owner.cuda = SimpleNamespace(cudaFreeHost=release)
    pages = [SimpleNamespace(d=owner, host=True, ptr=ptr, size=64) for ptr in addresses]
    with pytest.raises(ValueError):
        owner.release_pinned([pages[0], pages[0]])
    assert not events
    owner.release_pinned(pages)
    assert events == ["sync", *addresses]
    assert not owner._pinned
    with pytest.raises(ValueError):
        owner.release_pinned(pages)


def test_long_scene_preserves_prompt_and_recent_keys_across_eviction():
    from gateway.native_duplex.dialog import Thinker

    thinker = object.__new__(Thinker)
    thinker.keep, thinker.position, thinker.offset = 890, 1520, 3
    thinker.progress_slots = [(1, 905, 941), (2, 938, 946), (3, 980, 990)]
    read, write = [], []
    scratch = thinker.scratch = SimpleNamespace(
        insert=lambda source, start, count, *, skip: read.append((source, start, count, skip)))
    def view(shape, pos):
        assert shape == (2, 8, 1536, 128)
        def insert(source, start, count):
            assert source is scratch
            write.append((pos, start, count))

        return SimpleNamespace(insert=insert)

    thinker.past = SimpleNamespace(view=view)
    thinker._room(32)
    assert thinker.keep == 890 and thinker.position == 1472
    assert thinker.offset + thinker.position == 1523
    assert thinker.progress_slots == [(2, 938, 946), (3, 980, 990)]
    assert [entry[1:] for entry in read] == [(0, 582, 938)] * 36
    assert write == [(i * 2 * 8 * 1536 * 128 * 2, 890, 582) for i in range(36)]


def test_batch_visible_positions_match_step_attention():
    from gateway.native_duplex.dialog import Thinker

    thinker = object.__new__(Thinker)
    thinker.position, thinker.offset = 2, 40
    thinker.tool_start = None
    thinker.progress_slots = []
    thinker.freq = np.ones(64, "<f4")
    updates = []
    thinker.past = SimpleNamespace(insert=lambda *args: updates.append(args))
    copies, masks = [], []
    for width in (1, 32):
        step = SimpleNamespace(
            i={"x": SimpleNamespace(shape=(1, width, 2560),
                                    copy=lambda x, **kw: copies.append(kw))},
            o={"hidden": "values", "delta": "new"},
            feed=lambda **kw: masks.append(kw), run=lambda: None)
        thinker.position = 2
        assert thinker._forward(step, object(), 1, 0) == "values"
        assert thinker.position == 3
        valid = np.isfinite(masks[-1]["mask"][0, 0])
        assert valid.shape == (width, 1536 + width)
        assert valid[:, :2].all() and not valid[:, 2:1536].any()
        assert np.array_equal(valid[:, 1536:], np.tri(width, dtype=bool))
    assert copies == [{"offset": 0, "size": size} for size in (5120, 163840)]
    assert updates == [("new", 2, 1)] * 2
    assert np.array_equal(masks[0]["sin"][0], masks[1]["sin"][0])
    assert np.array_equal(masks[0]["cos"][0], masks[1]["cos"][0])


def test_allocation_evidence_separates_owned_pools_from_free_and_arena_limits():
    from gateway.native_duplex.device import Device
    from gateway.native_duplex.warmup_evidence import validate_stages

    unit = 1 << 20
    owner = object.__new__(Device)
    import time

    owner._start = time.monotonic()
    owner._events = []
    owner._pools = [(object(), 8 * unit)]
    owner._pinned = [(object(), 65)]
    owner._tails = [(unit, 123456789)]
    owner.free = lambda: 3145 * unit
    owner.networks = {"ear": {"arena": 1500 * unit}}
    owner.mark("session", "ear")
    owner._tails.clear()
    owner.mark("capture", "ear")
    stages = validate_stages({"listen": owner._events})
    start, end = stages["listen"]
    assert start["pool"] == 8 * unit and start["unused"] == unit and start["pinned"] == 65
    assert start["free"] == 3145 * unit and start["arena_limit"] == 1500 * unit
    assert end["unused"] == 0 and end["arena_limit"] == 0
    assert "123456789" not in str(stages)
    for change in ({"pool": -1}, {"free": True}, {"graph": "private"}, {"unused": 9 * unit},
                   {"other": "private"}, {"arena_limit": 1 << 62}):
        with pytest.raises(ValueError):
            validate_stages({"listen": [{**start, **change}]})
    with pytest.raises(ValueError):
        validate_stages({"listen": [start] * 64})
    with pytest.raises(ValueError):
        validate_stages({"untrusted": [start]})

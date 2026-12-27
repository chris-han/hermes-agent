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
    unit = 1 << 20
    requested = [14 * unit, 14 * unit, 13 * unit, 15 * unit, 64 * unit, 1, 4 * unit - 256, 4 * unit]
    pointers = [dev._reserve(n) for n in requested]
    assert all(p % 256 == 0 for p in pointers)
    spans = sorted(zip(pointers, requested))
    assert all(p + length <= next_p for (p, length), (next_p, _) in pairwise(spans))
    assert sum(allocated) == 128 * unit
    assert pointers[5] == pointers[1] + 14 * unit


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
            networks={"voice": {"capture": captured}}, sync=lambda: None,
            _session=lambda name: session,
            ort=SimpleNamespace(RunOptions=lambda: SimpleNamespace(add_run_config_entry=controls.__setitem__)),
        )
        graph = Graph(owner, "voice", None, None)
        graph.run()
        graph.run()
        assert observed == [{}, {"disable_synchronize_execution_providers": "1"} if captured else {}]

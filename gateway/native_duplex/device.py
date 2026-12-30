"""Fixed-address ONNX Runtime CUDA I/O. Loaded only by the isolated Windows voice process."""
from __future__ import annotations

import ctypes as ct
import json
import os
import sys
from bisect import bisect_left, insort
from pathlib import Path
from time import monotonic

import numpy as np

_TENSOR = {
    "bfloat16": (16, "<u2"), "float16": (10, "<f2"), "float": (1, "<f4"),
    "int64": (7, "<i8"), "int32": (6, "<i4"), "bool": (9, "?"), "uint8": (2, "u1"),
}
_PTR, _SIZE, _INT = ct.c_void_p, ct.c_size_t, ct.c_int


def _check(code):
    if code:
        raise RuntimeError(f"CUDA error {code}")


def bf16(values):
    """Round to nearest with ties to even. Buffers store the original BF16 bit pattern."""
    bits = np.asarray(values, dtype="<f4").view("<u4")
    return ((bits + np.uint32(32767) + ((bits >> 16) & 1)) >> 16).astype("<u2")


def floats(values):
    return (values.astype("<u4") << 16).view("<f4") if values.dtype == np.uint16 else values


class Device:
    """One verified runtime, one stream, no implicit provider changes."""

    def __init__(self, sdk: Path, files: dict[str, Path], networks: dict, *, start=None, wave=False):
        self._start = monotonic() if start is None else start
        self._events = []
        self.files = files
        self.networks = networks
        self._dll_dir = os.add_dll_directory(str(sdk))
        self._held = []
        # The vocoder binds about 3 MiB. Measurements of the two weight
        # banks favour 40 MiB blocks for their many smaller projections.
        self.slab_bytes = (4 if wave else 40) << 20
        self._pools = []
        self._pinned = []
        self._tails = []
        self._libs = {}
        self.cuda = ct.WinDLL(str(sdk / "cudart64_12.dll"), winmode=0x1100)
        self._functions()
        import onnxruntime as ort

        if (ort.__version__ != "1.23.2" or "a83fc4d58c" not in ort.get_build_info()
                or "torch" in sys.modules):
            raise RuntimeError("incompatible voice runtime")
        ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory=str(sdk))
        self.ort = ort
        self.stream = _PTR()
        _check(self.cuda.cudaStreamCreateWithFlags(ct.byref(self.stream), 1))
        self.mark("init")

    def mark(self, stage, graph=""):
        """Only cold, fixed checkpoints. No tensor contents or pointers cross the pipe."""
        if self._events is None:
            return
        self._events.append({
            "elapsed_ms": round((monotonic() - self._start) * 1000), "stage": stage, "graph": graph,
            "free": self.free(), "pool": sum(size for _, size in self._pools),
            "unused": sum(size for size, _ in self._tails), "pinned": sum(size for _, size in self._pinned),
            "arena_limit": self.networks[graph].get("arena", 1 << 30) if stage == "session" else 0,
        })

    def finish_boot(self):
        self.mark("ready")
        events, self._events = self._events, None
        return events

    def _functions(self):
        for op, args in {
            "cudaMalloc": [_PTR, _SIZE], "cudaFree": [_PTR],
            "cudaMallocHost": [_PTR, _SIZE], "cudaFreeHost": [_PTR],
            "cudaStreamCreateWithFlags": [_PTR, _INT], "cudaStreamSynchronize": [_PTR],
            "cudaStreamDestroy": [_PTR], "cudaMemGetInfo": [_PTR, _PTR],
            "cudaMemcpyAsync": [_PTR, _PTR, _SIZE, _INT, _PTR],
            "cudaMemcpy2DAsync": [_PTR, _SIZE, _PTR, _SIZE, _SIZE, _SIZE, _INT, _PTR],
            "cudaMemsetAsync": [_PTR, _INT, _SIZE, _PTR],
        }.items():
            fn = getattr(self.cuda, op)
            fn.argtypes, fn.restype = args, _INT

    def sync(self):
        _check(self.cuda.cudaStreamSynchronize(self.stream))
        self._held.clear()

    def free(self):
        avail, total = _SIZE(), _SIZE()
        _check(self.cuda.cudaMemGetInfo(ct.byref(avail), ct.byref(total)))
        return avail.value

    def close(self):
        self.sync()
        while self._pinned:
            address, length = self._pinned.pop()
            ct.memset(address, 0, length)
            _check(self.cuda.cudaFreeHost(address))
        self._tails.clear()
        while self._pools:
            _check(self.cuda.cudaFree(self._pools.pop()[0]))
        _check(self.cuda.cudaStreamDestroy(self.stream))
        self._dll_dir.close()

    def _reserve(self, size):
        """Bind tensors to stable, aligned device addresses for the worker lifetime."""
        aligned = (size + 255) & ~255
        if aligned <= 0:
            raise ValueError("empty device tensor")
        # Bind once and keep even small slab remainders available for later
        # tensors. Captured CUDA graphs never see a moved or reused address.
        index = bisect_left(self._tails, (aligned,))
        if index < len(self._tails):
            capacity, result = self._tails.pop(index)
        else:
            address = _PTR()
            capacity = aligned if aligned >= min(16 << 20, self.slab_bytes) else self.slab_bytes
            _check(self.cuda.cudaMalloc(ct.byref(address), capacity))
            self._pools.append((address, capacity))
            result = address.value
        if aligned < capacity:
            insort(self._tails, (capacity - aligned, result + aligned))
        return result

    def parameters(self, stem, layout=None):
        """Upload one inventoried bank. Prefill and frame graphs bind the same addresses."""
        if layout is None:
            layout = json.loads(self.files[stem + "_layout"].read_bytes())
        bank = {}
        with self.files[stem + "_weights"].open("rb") as stream:
            for key, entry in layout.items():
                kind = {1: "float", 2: "uint8", 16: "bfloat16"}[entry["type"]]
                tensor = self.allocate(entry["shape"], kind)
                if entry["size"] != tensor.size:
                    raise ValueError("invalid native parameter size")
                stream.seek(entry["start"])
                array = np.frombuffer(stream.read(tensor.size), tensor.dtype)
                tensor.put(array.reshape(tensor.shape))
                bank[key] = tensor
                if len(bank) % 8 == 0 or tensor.size >= 16 << 20:
                    self.sync()
        self.sync()
        self.mark("weights", stem)
        return bank

    def allocate(self, shape, kind="bfloat16"):
        return Buffer(self, shape, kind)

    def pinned(self, shape):
        """Pinned CPU pages for cold flow state, never exposed as ORT input tensors."""
        return Buffer(self, shape, "bfloat16", host=True)

    def release_pinned(self, pages):
        """Fence the owner's staging copies and wipe only whole, live host allocations."""
        pages = tuple(pages)
        spans = [(page.ptr, page.size) for page in pages]
        if (any(page.d is not self or not page.host for page in pages)
                or len(set(spans)) != len(spans) or not set(spans).issubset(self._pinned)):
            raise ValueError("invalid pinned staging pages")
        self.sync()
        for ptr, size in spans:
            ct.memset(ptr, 0, size)
            _check(self.cuda.cudaFreeHost(ptr))
            self._pinned.remove((ptr, size))

    def graph(self, name, bank=None, *, bounds=None):
        return Graph(self, name, bank, bounds)

    def _session(self, name):
        definition = self.networks[name]
        options = self.ort.SessionOptions()
        options.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        options.log_severity_level = 3
        for key in definition["ops"]:
            path = str(self.files[key])
            if key not in self._libs:
                self._libs[key] = ct.WinDLL(path, winmode=0x1100)
            options.register_custom_ops_library(path)
        backend = {
            "device_id": "0", "enable_cuda_graph": "1" if definition.get("capture", True) else "0", "use_tf32": "0",
            "user_compute_stream": str(self.stream.value),
            "gpu_mem_limit": str(definition.get("arena", 1 << 30)),
            "arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC",
        }
        provider = "CUDAExecutionProvider"
        session = self.ort.InferenceSession(
            str(self.files[name]), options, providers=[(provider, backend)], enable_fallback=0
        )
        current = session.get_provider_options().get(provider, {})
        if (session.get_providers()[0] != provider or session._enable_fallback
                or any(current.get(k) != backend[k] for k in (
                    "enable_cuda_graph", "use_tf32", "gpu_mem_limit", "user_compute_stream", "device_id"
                ))):
            raise RuntimeError("unqualified CUDA binding")
        self.mark("session", name)
        return session


class Buffer:
    def __init__(self, device, shape, kind, *, host=False):
        if not shape or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("static positive tensor dimensions required")
        number, dtype = _TENSOR[kind]
        self.d = device
        self.dtype, self.shape = np.dtype(dtype), tuple(shape)
        self.size = int(np.prod(self.shape)) * self.dtype.itemsize
        self.number = number
        self.host = host
        if host:
            ptr = _PTR()
            _check(device.cuda.cudaMallocHost(ct.byref(ptr), self.size))
            self.ptr = ptr.value
            device._pinned.append((self.ptr, self.size))
        else:
            self.ptr = device._reserve(self.size)
        self.zero()

    def view(self, shape, offset=0):
        """A bounded contiguous subrange. No allocation or cache ownership changes."""
        if not shape or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("invalid view")
        size = int(np.prod(shape)) * self.dtype.itemsize
        if offset < 0 or offset % self.dtype.itemsize or offset + size > self.size:
            raise IndexError("view exceeds allocation")
        buf = object.__new__(Buffer)
        buf.host = self.host
        buf.dtype, buf.d, buf.number = self.dtype, self.d, self.number
        buf.ptr, buf.size, buf.shape = self.ptr + offset, size, tuple(shape)
        return buf

    def zero(self):
        if self.host:
            self.d.sync()
            ct.memset(self.ptr, 0, self.size)
            return
        _check(self.d.cuda.cudaMemsetAsync(self.ptr, 0, self.size, self.d.stream))

    def put(self, array):
        source = np.ascontiguousarray(array)
        if source.dtype != self.dtype or source.shape != self.shape:
            raise ValueError(f"wrong input layout {source.shape} {source.dtype} for {self.shape} {self.dtype}")
        # Static CUDA graphs can still be consuming the previous mask or
        # input when the next token updates the producer's working array.
        if source.flags.writeable:
            source = source.copy()
        self.d._held.append(source)
        _check(self.d.cuda.cudaMemcpyAsync(self.ptr, source.ctypes.data, self.size, 1, self.d.stream))

    def get(self):
        array = np.empty(self.shape, self.dtype)
        _check(self.d.cuda.cudaMemcpyAsync(array.ctypes.data, self.ptr, self.size, 2, self.d.stream))
        self.d.sync()
        return array

    def _source(self, source):
        if self.d is not source.d or source.dtype != self.dtype or source.ptr == self.ptr:
            raise ValueError("invalid device transfer")

    def copy(self, source, dst=0, offset=0, size=None):
        self._source(source)
        length = source.size if size is None else size
        if min(length, dst, offset) < 0 or offset + length > source.size or dst + length > self.size:
            raise IndexError("transfer exceeds allocation")
        _check(self.d.cuda.cudaMemcpyAsync(
            self.ptr + dst, source.ptr + offset, length, 3, self.d.stream
        ))

    def insert(self, source, start=0, count=None, *, layer=None, skip=0):
        """Write a time window into the entire KV bank or a single K/V pair."""
        self._source(source)
        length = source.shape[-2] if count is None else count
        row = 0
        if layer is None:
            if self.shape[:-2] != source.shape[:-2]:
                raise ValueError("incompatible cache geometry")
        else:
            if (len(self.shape) != 4 or source.shape[:2] != (2, self.shape[1])
                    or not 0 <= layer < self.shape[0] // 2):
                raise ValueError("invalid cache layer")
            row = layer * 2 * self.shape[1]
        if (self.shape[-1] != source.shape[-1] or start < 0 or skip < 0 or length < 1
                or skip + length > source.shape[-2] or start + length > self.shape[-2]):
            raise IndexError("transfer exceeds time window")
        step = self.shape[-1] * self.dtype.itemsize
        incoming = step * source.shape[-2]
        outgoing = step * self.shape[-2]
        if self.host and source.host:
            raise ValueError("pinned memory is only a staging area")
        kind = 2 if self.host else 1 if source.host else 3
        _check(self.d.cuda.cudaMemcpy2DAsync(
            self.ptr + row * outgoing + start * step, outgoing,
            source.ptr + skip * step, incoming, length * step, source.size // incoming, kind, self.d.stream
        ))


class Graph:
    def __init__(self, device, name, bank, bounds):
        if bounds and device.networks[name].get("capture", True):
            raise ValueError("dynamic CUDA bindings cannot be replayed as a fixed graph")
        self.device, self.name = device, name
        self._dynamic = []
        self._bounds = bounds or {}
        self.session = session = device._session(name)
        self.io = session.io_binding()
        self.i = {}
        self.o = {}
        shared = bank or {}
        for channel, tensors, bind in (
            (self.i, session.get_inputs(), self.io.bind_input),
            (self.o, session.get_outputs(), self.io.bind_output),
        ):
            for item in tensors:
                kind = item.type.removeprefix("tensor(").removesuffix(")")
                buf = shared.get(item.name) if channel is self.i else None
                if any(type(x) is not int for x in item.shape):
                    shape = [self._bounds.get(d, d) for d in item.shape]
                    if buf is not None:
                        raise ValueError("shared weights must be static")
                    self._dynamic.append((channel, item, device.allocate(shape, kind), bind))
                    continue
                if buf is None:
                    buf = device.allocate(item.shape, kind)
                elif buf.shape != tuple(item.shape) or buf.dtype != np.dtype(_TENSOR[kind][1]):
                    raise ValueError("invalid shared tensor")
                channel[item.name] = buf
                bind(item.name, "cuda", 0, buf.number, list(buf.shape), buf.ptr)
        if not self.i.keys() >= shared.keys():
            raise ValueError("unused shared weight")
        self.options = device.ort.RunOptions()
        self.first_run = True
        self.capturing = device.networks[name].get("capture", True)
        if not self.capturing and name in ("batch", "initial"):
            # Prefill is synchronous. Return its temporary arena before the
            # streaming graphs run. Their captured addresses must stay fixed.
            self.options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
        device.sync()

    def resize(self, **axes):
        if axes.keys() != self._bounds.keys() or any(
                type(v) is not int or not 1 <= v <= self._bounds[k] for k, v in axes.items()):
            raise ValueError("native input outside the verified geometry")
        for target, item, base, bind in self._dynamic:
            shape = [axes.get(k, k) for k in item.shape]
            value = target[item.name] = base.view(shape)
            bind(item.name, "cuda", 0, value.number, shape, value.ptr)

    def feed(self, **arrays):
        for key, value in arrays.items():
            self.i[key].put(value)

    def run(self):
        self.session.run_with_iobinding(self.io, self.options)
        if self.capturing:
            # The first run must finish allocation, capture and replay.
            # Subsequent static calls share the same CUDA stream with their
            # copies. Fence at host reads and explicit lifecycle boundaries.
            self.options.add_run_config_entry("disable_synchronize_execution_providers", "1")
            self.capturing = False
            self.device.mark("capture", self.name)
        elif self.first_run:
            self.device.mark("first_run", self.name)
        self.first_run = False

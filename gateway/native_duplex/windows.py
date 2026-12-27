"""Read-only Windows and NVIDIA telemetry for the Gateway. No CUDA context or polling child."""
from __future__ import annotations

import ctypes as c
import shutil
from ctypes import wintypes as w
from pathlib import Path

import psutil

from .resources import Sample


class _Info(c.Structure):
    _fields_ = [("size", w.DWORD)] + [(k, c.c_size_t) for k in (
        "commit", "limit", "peak", "physical", "available", "cache", "kernel", "paged",
        "nonpaged", "page_size",
    )] + [(k, w.DWORD) for k in ("handles", "processes", "threads")]


class _Reading(c.Structure):
    _fields_ = [("status", w.DWORD), ("rate", c.c_double)]


class _Memory(c.Structure):
    _fields_ = [("version", c.c_uint)] + [(k, c.c_ulonglong) for k in (
        "total", "reserved", "free", "used",
    )]


def _check(status):
    if status:
        raise OSError("native voice telemetry unavailable", status)


class WindowsResources:
    """Use available device memory, not WDDM's incomplete per-process list.

    GPU sharing is allowed. Only the owned worker and its children are
    inspected. Global headroom and pressure include every other application.
    """

    def __init__(self, catalog):
        self.catalog = catalog
        self.pdh = c.WinDLL("pdh", winmode=0x800)
        self.query = w.HANDLE()
        self.nv = c.WinDLL(str(catalog.system / "nvml.dll"), winmode=0x800)
        self.initialized = False
        try:
            self._setup()
        except BaseException:
            self.close()
            raise

    def _setup(self):
        _check(self.pdh.PdhOpenQueryW(None, 0, c.byref(self.query)))
        self.counters = []
        for label in ("Page Reads/sec", "Pages Input/sec"):
            value = w.HANDLE()
            _check(self.pdh.PdhAddEnglishCounterW(
                self.query, "\\Memory\\" + label, 0, c.byref(value),
            ))
            self.counters.append(value)
        _check(self.pdh.PdhCollectQueryData(self.query))
        nv = self.nv
        _check(nv.nvmlInit_v2())
        self.initialized = True
        count = c.c_uint()
        _check(nv.nvmlDeviceGetCount_v2(c.byref(count)))
        if count.value != 1:
            raise ValueError("ambiguous CUDA device")
        self.device = w.HANDLE()
        _check(nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.device)))
        buf = c.create_string_buffer(128)
        _check(nv.nvmlDeviceGetUUID(self.device, buf, len(buf)))
        self.uuid = buf.value.decode("ascii")
        major, minor = c.c_int(), c.c_int()
        _check(nv.nvmlDeviceGetCudaComputeCapability(
            self.device, c.byref(major), c.byref(minor),
        ))
        if (major.value, minor.value) != (8, 9) or not self.uuid.startswith("GPU-"):
            raise ValueError("unqualified CUDA device")

    def close(self):
        if self.initialized:
            self.nv.nvmlShutdown()
            self.initialized = False
        if self.query:
            self.pdh.PdhCloseQuery(self.query)
            self.query = None

    def sample(self, worker=None):
        info = _Info()
        info.size = c.sizeof(info)
        if not c.windll.psapi.GetPerformanceInfo(c.byref(info), info.size):
            raise OSError("memory unavailable")
        _check(self.pdh.PdhCollectQueryData(self.query))
        rates = []
        for counter in self.counters:
            value = _Reading()
            _check(self.pdh.PdhGetFormattedCounterValue(counter, 0x200, None, c.byref(value)))
            if value.status not in (0, 1) or value.rate < 0:
                raise OSError("paging unavailable")
            rates.append(int(value.rate))
        gpu = _Memory(version=(2 << 24) | c.sizeof(_Memory))
        util = (w.DWORD * 2)()
        _check(self.nv.nvmlDeviceGetMemoryInfo_v2(self.device, c.byref(gpu)))
        _check(self.nv.nvmlDeviceGetUtilizationRates(self.device, util))
        if gpu.total < gpu.free or gpu.free <= 0 or util[0] > 100:
            raise OSError("invalid GPU metrics")
        rss = 0
        if worker is not None:
            p = psutil.Process(worker[0])
            if p.create_time() != worker[1] or Path(p.exe()) != self.catalog.python:
                raise OSError("native owner changed")
            rss = sum(child.memory_info().rss for child in (p, *p.children(recursive=True)))
        free = min(shutil.disk_usage(p).free for p in {self.catalog.root, self.catalog.system})
        return Sample(
            info.available * info.page_size >> 20,
            (info.limit - info.commit) * info.page_size >> 20,
            gpu.free >> 20, util[0], free >> 20, *rates,
            (rss + (1 << 20) - 1) >> 20,
        )

"""Best-effort, sampled stage process-tree metrics (no command lines or environment)."""
from __future__ import annotations

from dataclasses import dataclass
import os
import threading


@dataclass(frozen=True)
class Process:
    pid: int
    started: int
    rss: int
    private: int | None
    read: int
    written: int


def _windows_processes(root: int) -> list[Process]:
    import ctypes as c
    from ctypes import wintypes as w

    kernel = c.WinDLL("kernel32", use_last_error=True)
    psapi = c.WinDLL("psapi", use_last_error=True)

    class Entry(c.Structure):
        _fields_ = [("size", w.DWORD), ("usage", w.DWORD), ("pid", w.DWORD),
                    ("heap", c.c_size_t), ("module", w.DWORD), ("threads", w.DWORD),
                    ("parent", w.DWORD), ("priority", w.LONG), ("flags", w.DWORD),
                    ("exe", w.WCHAR * 260)]

    class Memory(c.Structure):
        _fields_ = [("size", w.DWORD), ("faults", w.DWORD)] + [
            (name, c.c_size_t) for name in ("peak", "rss", "peak_paged", "paged",
                 "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private")]

    class Io(c.Structure):
        _fields_ = [(name, c.c_ulonglong) for name in
                    ("reads", "writes", "other", "read_bytes", "write_bytes", "other_bytes")]

    kernel.CreateToolhelp32Snapshot.argtypes = [w.DWORD, w.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = w.HANDLE
    kernel.Process32FirstW.argtypes = [w.HANDLE, c.POINTER(Entry)]
    kernel.Process32NextW.argtypes = [w.HANDLE, c.POINTER(Entry)]
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    kernel.OpenProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    kernel.GetProcessTimes.argtypes = [w.HANDLE] + [c.POINTER(w.FILETIME)] * 4
    kernel.GetProcessIoCounters.argtypes = [w.HANDLE, c.POINTER(Io)]
    psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, c.POINTER(Memory), w.DWORD]

    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot == c.c_void_p(-1).value:
        raise OSError("process snapshot unavailable")
    parents = {}
    try:
        entry = Entry()
        entry.size = c.sizeof(entry)
        more = kernel.Process32FirstW(snapshot, c.byref(entry))
        while more:
            parents[entry.pid] = entry.parent
            more = kernel.Process32NextW(snapshot, c.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    descendants = {root}
    while True:
        added = {pid for pid, parent in parents.items() if parent in descendants} - descendants
        if not added:
            break
        descendants.update(added)
    result = []
    for pid in descendants:
        handle = kernel.OpenProcess(0x1000 | 0x0010, False, pid)
        if not handle:
            continue
        try:
            times = [w.FILETIME() for _ in range(4)]
            memory = Memory()
            memory.size = c.sizeof(memory)
            io = Io()
            if not (kernel.GetProcessTimes(handle, *(c.byref(t) for t in times))
                    and psapi.GetProcessMemoryInfo(handle, c.byref(memory), memory.size)
                    and kernel.GetProcessIoCounters(handle, c.byref(io))):
                continue
            started = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
            result.append(Process(pid, started, memory.rss, memory.private, io.read_bytes, io.write_bytes))
        finally:
            kernel.CloseHandle(handle)
    if not any(p.pid == root for p in result):
        raise OSError("stage root metrics unavailable")
    return result


def process_tree(root: int) -> list[Process]:
    if os.name == "nt":
        return _windows_processes(root)
    # Portable qualification is optional; Windows never depends on psutil.
    import psutil
    parent = psutil.Process(root)
    result = []
    for proc in [parent, *parent.children(recursive=True)]:
        try:
            with proc.oneshot():
                memory = proc.memory_info()
                io = proc.io_counters()
                result.append(Process(proc.pid, int(proc.create_time() * 1000), memory.rss,
                                      None, io.read_bytes, io.write_bytes))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if not any(p.pid == root for p in result):
        raise OSError("stage root metrics unavailable")
    return result


class StageResources:
    """Peaks are simultaneous sums; cumulative observed I/O is a sampled lower bound."""

    def __init__(self, sampler=process_tree, interval=1.0):
        self.sampler = sampler
        self.interval = interval
        self.stop = threading.Event()
        self.state_lock = threading.Lock()
        self.samples = self.failures = self.peak_rss = self.peak_processes = 0
        self.peak_private = None
        self.read = self.written = 0
        self.last = {}
        self.thread = None

    def sample(self):
        try:
            records = self.sampler(os.getpid())
        except Exception:  # health: allow BLE001 -- Optional native sampler failures are counted, never a build gate.
            records = None
        with self.state_lock:
            if not records:
                self.failures += 1
                return
            self.peak_rss = max(self.peak_rss, sum(record.rss for record in records))
            self.peak_processes = max(self.peak_processes, len(records))
            if all(record.private is not None for record in records):
                private = sum(record.private for record in records)
                self.peak_private = max(self.peak_private or 0, private)
            for item in records:
                identity = item.pid, item.started
                # First observation is conservatively the process baseline.
                previous = self.last.get(identity, (item.read, item.written))
                self.read += max(0, item.read - previous[0])
                self.written += max(0, item.written - previous[1])
                self.last[identity] = (item.read, item.written)
            self.samples += 1

    def _loop(self):
        self.sample()
        while not self.stop.wait(self.interval):
            self.sample()
        self.sample()

    def start(self):
        self.thread = threading.Thread(target=self._loop, name="desktop-build-resources", daemon=True)
        try:
            self.thread.start()
        except RuntimeError:
            self.thread = None
            with self.state_lock:
                self.failures += 1

    def finish(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2.0)
        timed_out = bool(self.thread and self.thread.is_alive())
        # The sampler never holds state_lock while calling native APIs.
        with self.state_lock:
            return {
                "resourceMethod": "sampled-process-tree-lower-bound",
                "resourceIoMethod": "process-io-counters-not-physical-disk",
                "sampleIntervalSeconds": self.interval,
                "resourceSamples": self.samples,
                "resourceSampleFailures": self.failures,
                "resourceObserverTimedOut": timed_out,
                "peakAggregateRssBytes": self.peak_rss if self.samples else None,
                "peakAggregatePrivateCommitBytes": self.peak_private,
                "peakObservedProcessCount": self.peak_processes if self.samples else None,
                "observedProcessReadBytes": self.read if self.samples else None,
                "observedProcessWriteBytes": self.written if self.samples else None,
            }

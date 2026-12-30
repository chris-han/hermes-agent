"""Hysteresis for the one device used by the signed native voice worker."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass


_RESOURCE_REASONS = frozenset({"memory", "commit", "vram", "disk", "pressure"})
_BACKOFF = (2, 5, 15, 30)
# Windows 4B, 11 starts: up to 2,506 MiB host loss before readiness,
# 2,624 MiB worker RSS including speech. The 3,584 MiB startup allowance
# includes margin and covers the earlier 0.6B host drop of 3,528 MiB.
MAX_SAMPLE_GAP = 2.5
LIVE_VRAM_MIB = 1536
COLD_VRAM_MIB = 10240
# Full 4B, WDDM and NVML. Keep the prior allowance on other hardware.
# 7904 MiB owned high water + 128 MiB repeat allowance + a live stop
# above twice the largest 520 MiB running loss within a sample gap.
_MEASURED_GPU = ("NVIDIA GeForce RTX 4080 Laptop GPU", "616.92", 12282)
_MEASURED_RESERVE = 1280
_MEASURED_START = 7904 + 128 + _MEASURED_RESERVE
_LIVE_MIB = 2048
_COLD_MIB = _LIVE_MIB + 3584


@dataclass(frozen=True, slots=True)
class Sample:
    # MiB, except GPU utilization (%) and actual paging rates per second.
    available: int
    commit: int
    vram: int
    gpu: int
    disk: int
    reads: int
    pages: int
    resident: int
    pages_out: int = 0

    @property
    def paging(self):
        return self.reads > 128 and self.pages > 4096


def resource_values(sample):
    if not isinstance(sample, Sample):
        return None
    values = asdict(sample)
    if any(type(v) is not int or v < 0 for v in values.values()) or values["gpu"] > 100:
        return None
    return values


class Guard:
    """Admit shared GPUs with sufficient headroom and guard against real pressure."""

    def __init__(self):
        self.window = deque(maxlen=3)
        self.measured_gpu = False
        self.last = None
        self.running_samples = 0
        self.live = False
        self.previous = "starting"
        self.healthy = 0
        self.retry_at = 0.
        self.failures = 0
        self.resource_retirements = 0
        self.latched = False

    def restart_observations(self, gpu_profile=None):
        """Reconnects cannot erase a backoff or reuse last session's healthy samples."""
        self.measured_gpu = gpu_profile == _MEASURED_GPU
        self.window.clear()
        self.last = None
        self.running_samples = 0
        self.live = False
        self.healthy = 0
        if not self.failures and not self.resource_retirements:
            self.previous = "starting"

    def failed(self, reason, now, *, retired_ready_job=False):
        self.window.clear()
        self.last = None
        self.previous = reason
        self.healthy = 0
        if reason in _RESOURCE_REASONS:
            # Only the service's confirmed, owned normal retirement is a
            # resource event. It must not spend the genuine fault budget.
            self.resource_retirements += 1
            self.retry_at = max(self.retry_at, now + _BACKOFF[min(self.resource_retirements - 1, 3)])
            return
        self.failures += 1
        self.retry_at = max(self.retry_at, now + _BACKOFF[min(self.failures - 1, 3)])
        # A witnessed loss of our own formerly ready Job and its confirmed exit
        # are changed health evidence. A failed boot is not such evidence.
        unproven = reason == "offline" and not retired_ready_job
        self.latched = unproven or reason in {"device", "unsupported"} or self.failures >= 4

    def _reason(self, sample, live):
        if sample.available < (_LIVE_MIB if live else _COLD_MIB) or sample.resident > 3072:
            return "memory"
        if sample.commit < 16384:
            return "commit"
        if self.measured_gpu:
            minimum = _MEASURED_RESERVE if live else _MEASURED_START
        else:
            minimum = LIVE_VRAM_MIB if live else COLD_VRAM_MIB
        if sample.vram < minimum:
            return "vram"
        if sample.disk < 35 * 1024:
            return "disk"
        if not live and sample.paging:
            return "pressure"
        if len(self.window) == 3:
            # Windows also counts mapped file reads as page input. With
            # zero output throughout, permit those reads during cold loading,
            # with full cold headroom, or when RAM is being replenished on
            # both intervals. Always retain a GiB above the live stop line.
            first, middle, last = self.window
            recovering = first.available < middle.available < last.available
            # Do not reclassify earlier load samples on the first ready
            # tick. Pressure with page output and GPU losses still spans
            # the transition. Three running samples end the load exception.
            loading = self.running_samples < self.window.maxlen
            floor = _LIVE_MIB + 1024 if loading or recovering else _COLD_MIB
            read_only = live and all(s.available >= floor and not s.pages_out for s in self.window)
            if not read_only and all(s.paging for s in self.window):
                return "pressure"
            if all(s.gpu >= 90 for s in self.window):
                loss = self.window[0].vram - sample.vram
                if (live and sample.vram <= 2048 and loss >= 256) or (not live and loss >= 512):
                    return "pressure"
        return ""

    def observe(self, sample: Sample, *, live: bool, now: float, warming: bool = False) -> str:
        if (resource_values(sample) is None or not math.isfinite(now)
                or self.last is not None and now < self.last):
            self.window.clear()
            self.last = None
            self.healthy = 0
            self.previous = "device"
            return self.previous
        if self.last is not None and now - self.last > MAX_SAMPLE_GAP:
            self.window.clear()
            self.healthy = 0
        self.last = now
        if self.live != live:
            self.window.clear()
            self.live = live
            self.healthy = 0
        self.window.append(sample)
        if warming or not live:
            self.running_samples = 0
        else:
            self.running_samples = min(self.running_samples + 1, len(self.window))
        reason = self._reason(sample, live)
        if reason:
            self.previous = reason
            self.healthy = 0
            if self.failures < 4:
                self.latched = False
            return reason
        if live:
            return ""
        self.healthy += 1
        if self.latched and self.failures >= 4:
            return "recoveryBlocked"
        if self.latched or now < self.retry_at or self.healthy < 3:
            return self.previous
        return ""

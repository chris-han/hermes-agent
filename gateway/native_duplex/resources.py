"""Hysteresis for the one device used by the signed native voice worker."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


_RESOURCE_REASONS = frozenset({"memory", "commit", "vram", "disk", "pressure"})
_BACKOFF = (2, 5, 15, 30)
# Windows 4B, 11 starts: up to 2,506 MiB host loss before readiness,
# 2,624 MiB worker RSS including speech. The 3,584 MiB startup allowance
# includes margin and covers the earlier 0.6B host drop of 3,528 MiB.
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


class Guard:
    """Admit shared GPUs with sufficient headroom and guard against real pressure."""

    def __init__(self):
        self.window = deque(maxlen=3)
        self.running_samples = 0
        self.live = False
        self.previous = "starting"
        self.healthy = 0
        self.retry_at = 0.
        self.failures = 0
        self.resource_retirements = 0
        self.latched = False

    def restart_observations(self):
        """Reconnects cannot erase a backoff or reuse last session's healthy samples."""
        self.window.clear()
        self.live = False
        self.healthy = 0
        if not self.failures and not self.resource_retirements:
            self.previous = "starting"

    def failed(self, reason, now, *, retired_ready_job=False):
        self.window.clear()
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
        # Peak process-owned dedicated memory was 8,608 MiB. Cover the
        # full live reserve as well, without assuming WDDM oversubscription.
        if sample.vram < (1536 if live else 10240):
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

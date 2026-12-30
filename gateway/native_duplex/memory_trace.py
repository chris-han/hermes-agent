"""Optional, profile-scoped numerical voice diagnostic. Never owns device admission."""
from __future__ import annotations

import logging
from collections import deque
from datetime import UTC, datetime
from time import monotonic

from utils import atomic_json_write

from .assets import MODEL_ID
from .resources import resource_values
from .warmup_evidence import _MAX_GAP_MS, update_extrema

_LIMIT = 600
_PHASES = frozenset({
    "inventory", "guard", "warming", "ready", "leased", "starting", "busy", "sampling_failed",
    "memory", "commit", "vram", "disk", "pressure", "device", "offline", "unsupported",
    "recoveryBlocked", "disabled", "cancelled", "timeout", "stopped", "retired", "lost",
})
log = logging.getLogger(__name__)


class FirstAudio:
    """Receive time of the final voiced frame to first PCM returned by the worker."""

    def __init__(self):
        self.inputs = deque(maxlen=16)
        self.last = self.pending = None

    def observe(self, reply, received, delivered):
        self.inputs.append((reply.get("frame"), received))
        if reply.get("onset") or reply.get("interrupted"):
            self.last = None
        complete = reply.get("complete")
        if isinstance(complete, list) and len(complete) == 3:
            self.last = dict(self.inputs).get(complete[1])
        if self.last is not None and reply.get("audio"):
            self.pending = max(0, round((delivered - self.last) * 1000))
            self.last = None

    def take(self):
        value, self.pending = self.pending, None
        return value


def _enabled():
    from hermes_cli.config import load_config_readonly

    voice = load_config_readonly().get("voice")
    return isinstance(voice, dict) and voice.get("local_duplex_memory_trace") is True


def _path():
    from hermes_constants import get_hermes_home

    home = get_hermes_home().resolve(strict=True)
    folder = home / "logs"
    folder.mkdir(exist_ok=True)
    target = folder / "native-voice-memory.json"
    if folder.resolve() != folder or target.resolve() != target:
        raise PermissionError("invalid diagnostic target")
    return target


class MemoryTrace:
    """Bounded snapshots, atomically readable even if boot terminates abruptly."""

    def __init__(self):
        self.enabled = self.warned = False
        self.events = deque(maxlen=_LIMIT)
        self.report = {}
        self.last = self.path = None

    def _begin(self, stamp):
        self.path = _path()
        self.events.clear()
        self.report = {
            "schema": 1, "model": MODEL_ID, "started_at": stamp, "ended_at": None,
            "units": {"memory": "MiB", "gpu": "utilization_percent",
                      "reads": "page_reads_per_second", "pages": "pages_input_per_second",
                      "pages_out": "pages_output_per_second",
                      "first_audio_ms": "last_voice_frame_received_to_first_worker_pcm_ms"},
            "sample_count": 0, "invalid_samples": 0, "missing_owned_gpu": 0,
            "dropped": 0, "gaps": 0, "max_gap_ms": 0, "extrema": {},
            "peak_owned_dedicated_mib": None, "write_failures": 0,
        }
        self.last = None
        self.enabled = True

    def _sample(self, row, sample, gpu, now):
        report = self.report
        if self.last is not None:
            gap = max(0, round((now - self.last) * 1000))
            report["max_gap_ms"] = max(gap, report["max_gap_ms"])
            report["gaps"] += int(gap > _MAX_GAP_MS)
        values = resource_values(sample)
        if values is None:
            report["invalid_samples"] += 1
            return
        self.last = now
        row.update(values, paging=sample.paging)
        update_extrema(report["extrema"], values)
        report["sample_count"] += 1
        if gpu is not None:
            try:
                owned = gpu()
            except (OSError, ValueError, OverflowError):
                owned = None
            if type(owned) is int and owned >= 0:
                report["peak_owned_dedicated_mib"] = max(owned, report["peak_owned_dedicated_mib"] or 0)
                row["owned_dedicated_mib"] = owned
            else:
                report["missing_owned_gpu"] += 1

    def _append(self, phase, sample, warmups, gpu, first_ms, final):
        stamp = datetime.now(UTC).isoformat(timespec="milliseconds")
        now = monotonic()
        if not self.enabled:
            self._begin(stamp)
        row = {"at": stamp, "phase": phase if phase in _PHASES else "unknown"}
        if sample is not None or phase == "sampling_failed":
            self._sample(row, sample, gpu, now)
        if type(first_ms) is int and first_ms >= 0:
            row["first_audio_ms"] = first_ms
        self.report["dropped"] += int(len(self.events) == self.events.maxlen)
        self.events.append(row)
        if final:
            self.report["ended_at"] = stamp
            self.enabled = False
        atomic_json_write(self.path, {**self.report, "cold_starts": warmups.snapshot(),
                                      "events": list(self.events)}, mode=0o600, allow_nan=False)

    def record(self, phase, sample, warmups, gpu=None, *, first_ms=None, final=False):
        try:
            if not _enabled():
                if not self.enabled:
                    return
                phase, sample, gpu, first_ms, final = "disabled", None, None, None, True
            self._append(phase, sample, warmups, gpu, first_ms, final)
            self.warned = False
        except Exception:  # health: allow BLE001 -- Optional evidence must never replace a worker error or expose paths.
            if self.report:
                self.report["write_failures"] += 1
            if not self.warned:
                log.warning("Native voice resource trace unavailable")
                self.warned = True
            if final:
                self.enabled = False

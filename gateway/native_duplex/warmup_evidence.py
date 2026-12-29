"""Bounded cold-start resource observations; never an admission authority."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict

from .resources import Sample

_MAX_GAP_MS = 2500
_MINIMUM = ("available", "commit", "vram", "disk")
_MAXIMUM = ("resident", "gpu", "reads", "pages", "pages_out")


def resource_values(sample):
    if not isinstance(sample, Sample):
        return None
    values = asdict(sample)
    if any(type(value) is not int or value < 0 for value in values.values()) or values["gpu"] > 100:
        return None
    return values


def update_extrema(extrema, values):
    if not extrema:
        extrema.update(values)
        return
    for key in _MINIMUM:
        extrema[key] = min(extrema[key], values[key])
    for key in _MAXIMUM:
        extrema[key] = max(extrema[key], values[key])


class WarmupEvidence:
    """Keep only aggregate host/owned-worker samples, no paths, IDs or payloads."""

    def __init__(self):
        self.history = deque(maxlen=8)
        self.current = None
        self._last = None
        self._start = None

    def begin(self, sample: Sample, now: float):
        self.finish("interrupted", now)
        self.current = {"baseline": None, "extrema": {}, "samples": 0,
                        "max_gap_ms": 0, "invalid_samples": 0}
        self._start = self._last = now if math.isfinite(now) else None
        self.observe(sample, now)

    def observe(self, sample: Sample, now: float):
        if self.current is None:
            return
        if self._last is None or not math.isfinite(now) or now < self._last:
            self.current["invalid_samples"] += 1
            return
        self.current["max_gap_ms"] = max(self.current["max_gap_ms"],
                                        round((now - self._last) * 1000))
        self._last = now
        values = resource_values(sample)
        if values is None:
            self.current["invalid_samples"] += 1
            return
        # An invalid baseline cannot be replaced with a later sample.
        if not self.current["samples"] and not self.current["invalid_samples"]:
            self.current["baseline"] = values
        update_extrema(self.current["extrema"], values)
        self.current["samples"] += 1

    def finish(self, outcome: str, now: float):
        row = self.current
        if row is None:
            return
        if self._last is not None and math.isfinite(now) and now >= self._last:
            row["max_gap_ms"] = max(row["max_gap_ms"], round((now - self._last) * 1000))
            row["duration_ms"] = round((now - self._start) * 1000)
        else:
            row["invalid_samples"] += 1
            row["duration_ms"] = None
        row["outcome"] = outcome
        row["sample_coverage"] = (
            outcome == "ready" and row["baseline"] is not None and row["samples"] >= 2
            and row["invalid_samples"] == 0 and row["max_gap_ms"] <= _MAX_GAP_MS
        )
        self.history.append(row)
        self.current = self._last = self._start = None
        return row

    def snapshot(self):
        # No threshold recommendations, identity, prompt text or per-sample history.
        return {"schema": 1, "interval_target_ms": 1000, "max_accepted_gap_ms": _MAX_GAP_MS,
                "completed": list(self.history)}

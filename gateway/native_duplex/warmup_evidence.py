"""Bounded cold-start resource observations; never an admission authority."""
from __future__ import annotations

import math
from collections import deque

from .resources import MAX_SAMPLE_GAP, Sample, resource_values

_MAX_GAP_MS = int(MAX_SAMPLE_GAP * 1000)
_MINIMUM = ("available", "commit", "vram", "disk")
_MAXIMUM = ("resident", "gpu", "reads", "pages", "pages_out")


_GRAPHS = frozenset({
    "auxiliary", "batch", "cond", "decode", "ear", "eos", "feedback", "first",
    "front", "fusion", "initial", "lexical", "llm", "message", "step128", "step640", "wave",
    "transformer", "projection", "talker", "flow", "",
})
_COUNTERS = ("pool", "unused", "pinned", "free", "arena_limit", "elapsed_ms")


def validate_stages(stages):
    """Keep fixed names and byte counters only. ORT limits are not usage measurements."""
    if not isinstance(stages, dict) or not stages or not stages.keys() <= {"listen", "talk", "wave"}:
        raise ValueError("unknown voice stream")
    for events in stages.values():
        if not isinstance(events, list) or not 1 <= len(events) <= 40:
            raise ValueError("invalid stage count")
        previous = 0
        for event in events:
            if (not isinstance(event, dict) or event.keys() != {"stage", "graph", *_COUNTERS}
                    or event["graph"] not in _GRAPHS
                    or event["stage"] not in {"init", "weights", "session", "capture", "first_run", "cache", "ready"}
                    or any(type(event[k]) is not int or not 0 <= event[k] < 2**48 for k in _COUNTERS)
                    or event["unused"] > event["pool"] or event["elapsed_ms"] < previous):
                raise ValueError("invalid stage counter")
            previous = event["elapsed_ms"]
    return stages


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
        self.stages = None
        self.current = None
        self._last = None
        self._start = None

    def begin(self, sample: Sample, now: float):
        self.finish("interrupted", now)
        self.stages = None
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
                "completed": list(self.history), **({"last_boot": self.stages} if self.stages else {})}

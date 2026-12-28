"""Observations cannot lower or bypass the native voice guard."""
from dataclasses import replace

from gateway.native_duplex.resources import Guard, Sample
from gateway.native_duplex.warmup_evidence import WarmupEvidence


BASE = Sample(11000, 40000, 10500, 0, 400000, 2, 4, 0)


def test_complete_observations_keep_only_baseline_and_extrema():
    evidence = WarmupEvidence()
    evidence.begin(BASE, 0)
    evidence.observe(replace(BASE, available=7200, resident=2800, commit=34000,
                             vram=1900, gpu=43, reads=150, pages=5000, pages_out=170), 1)
    evidence.observe(replace(BASE, available=8400, resident=2300, vram=2200), 2)
    evidence.finish("ready", 2.1)
    row, = evidence.snapshot()["completed"]
    assert row["baseline"]["available"] == 11000
    assert row["extrema"]["available"] == 7200
    assert row["extrema"]["resident"] == 2800
    assert row["extrema"]["commit"] == 34000
    assert row["extrema"]["vram"] == 1900
    assert row["extrema"]["gpu"] == 43
    assert row["extrema"]["reads"] == 150
    assert row["extrema"]["pages_out"] == 170
    assert row["extrema"]["pages"] == 5000
    assert row["samples"] == 3 and row["sample_coverage"]


def test_censored_attempts_and_sampling_gaps_do_not_count_as_covered():
    for outcome in ("memory", "device", "pressure", "cancelled"):
        evidence = WarmupEvidence()
        evidence.begin(BASE, 10)
        evidence.observe(BASE, 11)
        evidence.finish(outcome, 12)
        row, = evidence.snapshot()["completed"]
        assert row["outcome"] == outcome and not row["sample_coverage"]
    evidence = WarmupEvidence()
    evidence.begin(BASE, 10)
    evidence.observe(BASE, 13)
    evidence.finish("ready", 13.2)
    row, = evidence.snapshot()["completed"]
    assert row["max_gap_ms"] == 3000 and not row["sample_coverage"]


def test_invalid_baseline_time_and_sample_are_not_evidence():
    evidence = WarmupEvidence()
    evidence.begin(replace(BASE, available=-1), 10)
    evidence.observe(BASE, 11)
    evidence.observe(replace(BASE, gpu=101), 12)
    evidence.observe(BASE, 11)
    evidence.finish("ready", 12)
    row, = evidence.snapshot()["completed"]
    assert row["baseline"] is None and row["invalid_samples"] == 3
    assert not row["sample_coverage"]


def test_history_is_bounded_and_does_not_alter_admission():
    evidence = WarmupEvidence()
    for i in range(12):
        evidence.begin(BASE, i * 4)
        evidence.observe(BASE, i * 4 + 1)
        evidence.finish("ready", i * 4 + 2)
    assert len(evidence.snapshot()["completed"]) == 8
    assert Guard().observe(replace(BASE, available=6143), live=False, now=100) == "memory"
    assert Guard().observe(replace(BASE, available=2047), live=True, now=101) == "memory"


def test_nonfinite_clock_and_invalid_object_are_censored():
    evidence = WarmupEvidence()
    evidence.begin(BASE, float("nan"))
    evidence.observe(BASE, 0)
    evidence.finish("ready", 1)
    row, = evidence.snapshot()["completed"]
    assert not row["sample_coverage"] and row["duration_ms"] is None
    evidence.begin(BASE, 4)
    evidence.observe(None, 5)
    evidence.finish("ready", 6)
    assert not evidence.snapshot()["completed"][-1]["sample_coverage"]

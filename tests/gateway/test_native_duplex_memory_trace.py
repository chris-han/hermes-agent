"""Opt-in local resource evidence, deliberately independent of the admission guard."""
import json
from dataclasses import replace

import pytest

from gateway.native_duplex import memory_trace as trace
from gateway.native_duplex.resources import Sample
from gateway.native_duplex.warmup_evidence import WarmupEvidence


BASE = Sample(15400, 40000, 10800, 4, 50000, 2, 7, 0)
LIVE = replace(BASE, available=12900, vram=2465, resident=2311, reads=600, pages=5000)


@pytest.fixture()
def profile(monkeypatch, tmp_path):
    from hermes_cli import config
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["voice"]["local_duplex_memory_trace"] is False
    options = {}
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"voice": options})
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    return options, tmp_path / "logs" / "native-voice-memory.json"


def test_default_disabled_then_live_toggle_and_export(profile):
    options, path = profile
    probe = trace.MemoryTrace()
    called = []

    def gpu():
        called.append(1)
        return 8250

    warmups = WarmupEvidence()
    for value in (False, "true", 1, None):
        options["local_duplex_memory_trace"] = value
        probe.record("guard", BASE, warmups, gpu)
    assert not probe.enabled and not called and not path.exists()
    options["local_duplex_memory_trace"] = True
    warmups.begin(BASE, 1.)
    probe.record("warming", BASE, warmups)
    assert probe.enabled
    warmups.observe(LIVE, 2.)
    warmups.finish("ready", 2.1)
    probe.record("ready", LIVE, warmups, gpu)
    probe.record("leased", LIVE, warmups, gpu, first_ms=1234)
    options["local_duplex_memory_trace"] = False
    probe.record("leased", LIVE, warmups, gpu)
    report = json.loads(path.read_bytes())
    assert report["ended_at"] and report["started_at"].endswith("+00:00")
    assert report["events"][-1]["phase"] == "disabled"
    assert report["sample_count"] == 3 and report["cold_starts"]["completed"][0]["sample_coverage"]
    assert report["events"][-2]["first_audio_ms"] == 1234
    assert report["events"][-2]["owned_dedicated_mib"] == 8250
    assert report["events"][-2]["resident"] == LIVE.resident
    assert report["events"][-2]["vram"] == LIVE.vram
    assert report["events"][-2]["paging"] is True
    assert report["peak_owned_dedicated_mib"] == 8250
    assert report["extrema"]["resident"] == LIVE.resident
    assert len(called) == 2 and not probe.enabled
    probe.record("offline", BASE, warmups, gpu)
    assert json.loads(path.read_bytes()) == report and len(called) == 2


def test_censored_probes_bounded_rotation_and_failure_privacy(profile, monkeypatch):
    options, path = profile
    options["local_duplex_memory_trace"] = True
    monkeypatch.setattr(trace, "_LIMIT", 5)
    clock = iter((0., 1., 2., 6., 7., 8., 9., 10.))
    monkeypatch.setattr(trace, "monotonic", lambda: next(clock))
    probe = trace.MemoryTrace()
    attempts = WarmupEvidence()
    attempts.begin(BASE, 0.)
    attempts.finish("vram", 2.)

    def broken():
        raise OSError("private location")

    probe.record("inventory", None, attempts)
    probe.record("warming", BASE, attempts)
    probe.record("warming", LIVE, attempts, broken)
    probe.record("vram", LIVE, attempts, broken)
    probe.record("sampling_failed", None, attempts)
    probe.record("guard", replace(BASE, available=-1), attempts)
    probe.record("private text", None, attempts)
    probe.record("offline", None, attempts, final=True)
    payload = path.read_bytes()
    result = json.loads(payload)
    assert len(result["events"]) == 5 and result["dropped"] == 3
    assert result["missing_owned_gpu"] == 2 and result["invalid_samples"] == 2
    assert result["max_gap_ms"] >= 4000 and result["gaps"] >= 1
    assert result["cold_starts"]["completed"][0]["outcome"] == "vram"
    assert not result["cold_starts"]["completed"][0]["sample_coverage"]
    assert b"private" not in payload and str(path.parent).encode() not in payload
    assert result["ended_at"] is not None and not probe.enabled


def test_diagnostic_io_cannot_mask_original_error(profile, monkeypatch, caplog):
    options, path = profile
    options["local_duplex_memory_trace"] = True

    def unavailable(*args, **kwargs):
        raise OSError("private credential")

    monkeypatch.setattr(trace, "atomic_json_write", unavailable)
    probe = trace.MemoryTrace()
    with pytest.raises(TimeoutError, match="original"):
        try:
            raise TimeoutError("original")
        finally:
            probe.record("device", None, WarmupEvidence(), final=True)
    assert not path.exists() and "private" not in caplog.text


def test_first_audio_uses_actual_receive_times_and_discards_aborts():
    clock = trace.FirstAudio()
    for i in range(18):
        reply = {"frame": i}
        if i == 17:
            reply["complete"] = [0, 4, 17]
        clock.observe(reply, i * .09, i * .09 + .01)
    clock.observe({"frame": 18, "audio": [1, 0]}, 1.7, 1.88)
    assert clock.take() == 1520
    assert clock.take() is None
    clock.observe({"frame": 19, "complete": [0, 6, 19]}, 1.9, 2.)
    clock.observe({"frame": 20, "onset": True}, 2., 2.1)
    clock.observe({"frame": 21, "audio": [2, 0]}, 2.1, 2.2)
    assert clock.take() is None


def test_wddm_only_counts_distinct_owned_process_instances():
    from gateway.native_duplex.windows import owned_gpu_mib

    rows = [("pid_123_luid_01_phys_0", 0, 2 << 20),
            ("pid_1234_luid_01_phys_0", 0, 5 << 20),
            ("pid_456_luid_01_phys_0", 1, 4 << 20)]
    assert owned_gpu_mib(rows, {123, 456}) == 6
    assert owned_gpu_mib(rows, {12}) is None
    assert owned_gpu_mib(rows * 2, {123}) is None
    assert owned_gpu_mib([("pid_123_luid_01_phys_0", 2, 0)], {123}) is None

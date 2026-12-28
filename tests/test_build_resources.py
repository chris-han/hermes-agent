import json
import os
import threading
import time

import pytest

from scripts.bundles.build_resources import Process, StageResources
from scripts.bundles.runtime_cache import measure


def test_simultaneous_aggregate_and_pid_reuse():
    frames = iter([
        [Process(1, 1, 10, 8, 100, 50), Process(2, 1, 50, 20, 500, 25)],
        [Process(1, 1, 40, 20, 110, 55), Process(2, 1, 20, 9, 520, 35)],
        [Process(1, 1, 10, 8, 130, 60), Process(2, 2, 35, 30, 9999, 9999)],
    ])
    meter = StageResources(lambda _: next(frames))
    meter.sample()
    meter.sample()
    meter.sample()
    assert meter.peak_rss == 60
    assert meter.peak_private == 38
    assert meter.read == 50
    assert meter.written == 20
    assert meter.peak_processes == 2


def test_unavailable_does_not_invent_measurement():
    def fail(_):
        raise OSError("unavailable")
    meter = StageResources(fail, 60)
    meter.start()
    result = meter.finish()
    assert result["resourceSamples"] == 0
    assert result["resourceSampleFailures"] == 2
    assert result["peakAggregateRssBytes"] is None
    assert result["peakAggregatePrivateCommitBytes"] is None
    assert result["observedProcessReadBytes"] is None


def test_existing_measure_reports_failure_and_resource_fields(tmp_path):
    with pytest.raises(ValueError, match="original"):
        with measure(tmp_path, "test.stage"):
            raise ValueError("original")
    result = json.loads((tmp_path / "diagnostics/runtime.jsonl").read_text())
    assert result["result"] == "FAIL"
    assert result["stage"] == "test.stage"
    assert result["resourceSamples"] + result["resourceSampleFailures"] >= 2
    assert "peakAggregateRssBytes" in result


def test_live_process_metrics(tmp_path):
    with measure(tmp_path, "test.stage"):
        assert os.getpid() > 0
    result = json.loads((tmp_path / "diagnostics/runtime.jsonl").read_text())
    assert result["result"] == "PASS"
    assert result["elapsedSeconds"] >= 0
    assert result["resourceMethod"] == "sampled-process-tree-lower-bound"
    assert result["resourceIoMethod"] == "process-io-counters-not-physical-disk"


def test_hung_sampler_does_not_hang_build():
    release = threading.Event()
    entered = threading.Event()
    def hung(_):
        entered.set()
        release.wait(30)
        return []
    meter = StageResources(hung, 60)
    meter.start()
    assert entered.wait(1)
    try:
        started = time.monotonic()
        report = meter.finish()
        assert time.monotonic() - started < 3
        assert report["resourceObserverTimedOut"]
        assert report["peakAggregateRssBytes"] is None
    finally:
        release.set()
        meter.thread.join(timeout=1)


def test_diagnostic_failure_does_not_mask_original_build_error(tmp_path, monkeypatch):
    from scripts.bundles import runtime_cache
    def fail(*args, **kwargs):
        raise OSError("diagnostic ENOSPC")
    monkeypatch.setattr(runtime_cache, "diagnostic", fail)
    with pytest.raises(ValueError, match="original build error"):
        with measure(tmp_path, "test.stage"):
            raise ValueError("original build error")
    with measure(tmp_path, "test.success"):
        pass

"""Each Windows model lease uses only its measured admission and stop lines."""
from dataclasses import replace

import pytest

from gateway.native_duplex.resources import Guard, Sample

OK = Sample(13762, 40000, 10519, 38, 419123, 5, 11, 0)


@pytest.mark.parametrize(("change", "cause"), [
    ({"available": 5631}, "memory"), ({"commit": 16383}, "commit"),
    ({"vram": 8191}, "vram"), ({"disk": 35839}, "disk"),
    ({"reads": 129, "pages": 4097}, "pressure"),
])
def test_recovery_needs_three_consecutive_fresh_observations(change, cause):
    g = Guard()
    for index in range(2):
        assert g.observe(OK, live=False, now=index) == "starting"
    assert g.observe(replace(OK, **change), live=False, now=2) == cause
    assert g.observe(OK, live=False, now=3) == cause
    assert g.observe(OK, live=False, now=4) == cause
    assert not g.observe(OK, live=False, now=5)


def test_shared_gpu_at_high_utilization_is_eligible_only_with_stable_headroom():
    healthy = replace(OK, vram=10240, gpu=100)
    g = Guard()
    assert not g.observe(healthy, live=True, now=0)
    assert [g.observe(healthy, live=False, now=i) for i in (1, 2, 3)] == ["starting", "starting", ""]
    assert g.observe(replace(healthy, vram=10239), live=False, now=4) == "vram"


def test_stop_hysteresis_and_real_pressure_not_utilization_alone():
    g = Guard()
    ok = replace(OK, available=2048, vram=1536, gpu=100, resident=3072)
    for i in range(4):
        assert not g.observe(ok, live=True, now=i)
    for key, value, reason in [
        ("available", 2047, "memory"), ("commit", 16383, "commit"),
        ("vram", 1535, "vram"), ("disk", 35839, "disk"), ("resident", 3073, "memory"),
    ]:
        assert Guard().observe(replace(ok, **{key: value}), live=True, now=5) == reason
    severe = replace(ok, reads=140, pages=5000)
    assert [g.observe(severe, live=True, now=t) for t in (5, 6, 7)] == ["", "", "pressure"]
    for live, start in ((True, 2366), (False, 11000)):
        g = Guard()
        for t in range(3):
            reason = g.observe(replace(OK, vram=start - 300*t, gpu=92), live=live, now=t)
        assert reason == "pressure"


def test_crash_does_not_endlessly_reload_with_unchanged_evidence():
    g = Guard()
    g.failed("device", now=1)
    for t in (2, 4, 10, 1000):
        assert g.observe(OK, live=False, now=t) == "device"
    # A real resource loss and sustained recovery can clear a transient error.
    assert g.observe(replace(OK, available=5000), live=False, now=1001) == "memory"
    for t in (1002, 1003):
        assert g.observe(OK, live=False, now=t) == "memory"
    assert not g.observe(OK, live=False, now=1004)


def test_only_a_confirmed_exit_of_a_previously_ready_job_can_rearm_after_health_samples():
    g = Guard()
    g.failed("offline", now=10)
    for t in (11, 12, 15, 90):
        assert g.observe(OK, live=False, now=t) == "offline"
    for when, pause in ((100, 5), (110, 15)):
        g.failed("offline", now=when, retired_ready_job=True)
        assert g.observe(OK, live=False, now=when+1) == "offline"
        assert g.observe(OK, live=False, now=when+2) == "offline"
        assert g.observe(OK, live=False, now=when+3) == "offline"
        for second in range(4, pause):
            assert g.observe(OK, live=False, now=when + second) == "offline"
        assert not g.observe(OK, live=False, now=when+pause)
        assert not g.observe(OK, live=True, now=when+pause+1)
    g.failed("offline", now=130, retired_ready_job=True)
    for t in (132, 160, 180, 1024):
        assert g.observe(OK, live=False, now=t) == "recoveryBlocked"


def test_new_observer_batch_requires_fresh_resources_and_keeps_the_failure_budget():
    g = Guard()
    for t in range(3):
        g.observe(OK, live=False, now=t)
    g.restart_observations()
    for t in (3, 4):
        assert g.observe(OK, live=False, now=t)
    assert not g.observe(OK, live=False, now=5)
    g.failed("device", 5)
    g.restart_observations()
    for t in (30, 31, 35, 80):
        assert g.observe(OK, live=False, now=t) == "device"


def test_four_normal_resource_retirements_do_not_spend_crash_budget():
    guard = Guard()
    severe = replace(OK, reads=129, pages=4097, pages_out=1)
    for cycle in range(4):
        at = cycle * 100
        assert [guard.observe(severe, live=True, now=at + i) for i in range(3)] == ["", "", "pressure"]
        guard.failed("pressure", at + 2)
        assert [guard.observe(OK, live=False, now=at + 40 + i) for i in range(3)] == ["pressure", "pressure", ""]
    assert guard.resource_retirements == 4 and guard.failures == 0 and not guard.latched


def test_four_genuine_faults_do_not_rearm_on_reconnect():
    guard = Guard()
    for cycle in range(4):
        at = cycle * 100
        guard.failed("offline", at, retired_ready_job=True)
        result = [guard.observe(OK, live=False, now=at + 40 + i) for i in range(3)]
    assert result[-1] == "recoveryBlocked" and guard.failures == 4 and guard.latched
    guard.restart_observations()
    assert all(guard.observe(OK, live=False, now=t) == "recoveryBlocked" for t in (1000, 1001, 1002))


@pytest.mark.parametrize("ram_drop", [2506, 3528])
def test_observed_cold_peak_fits_below_revised_gates_and_preserves_reserve(ram_drop):
    # Bound the current 4B draw and the previous inventory's higher host loss.
    gate = Guard()
    start = replace(OK, available=5632)
    assert [gate.observe(start, live=False, now=i) for i in range(3)] == ["starting", "starting", ""]
    peak = replace(start, available=start.available - ram_drop, resident=2624, vram=10240 - 8608)
    assert not gate.observe(peak, live=True, now=4)
    assert gate.observe(replace(peak, available=2047), live=True, now=5) == "memory"
    gate.failed("memory", 5)
    assert [gate.observe(start, live=False, now=i) for i in range(6,9)] == ["memory", "memory", ""]


def test_other_windows_activity_can_still_spend_the_running_reserve():
    # Host-wide changes are not all worker allocations. Keep the running
    # stops even if a launch met all minimums and the worker fits its cap.
    observed = replace(OK, resident=2624)
    for name, remaining, cause in (
        ("available", 5632 - 4042, "memory"),
        ("vram", 10240 - 8817, "vram"),
        ("commit", 16384 - 12800, "commit"),
    ):
        low = replace(observed, **{name: remaining})
        assert Guard().observe(low, live=True, now=1) == cause


def test_boot_page_ins_require_pressure_evidence_and_never_mask_low_headroom():
    # The native trace showed >8 consecutive high page-in samples while
    # mapping the checkpoint, with zero pages output and adequate reserves.
    reads = replace(OK, reads=14078, pages=16107, available=4608, resident=443, pages_out=0)
    gate = Guard()
    for i in range(14):
        assert not gate.observe(reads, live=True, warming=True, now=i)
    assert gate.observe(replace(reads, pages_out=10), live=True, warming=True, now=14) == "pressure"
    assert not gate.observe(OK, live=True, warming=True, now=15)
    low = replace(reads, available=3071)
    assert [gate.observe(low, live=True, warming=True, now=i) for i in range(16, 19)] == ["", "", "pressure"]
    assert Guard().observe(replace(reads, available=6400), live=False, now=0) == "pressure"
    gate = Guard()
    assert [gate.observe(reads, live=True, now=i) for i in range(3)] == ["", "", "pressure"]
    for key, val, why in [("available", 2047, "memory"), ("commit", 16383, "commit"),
                          ("vram", 1535, "vram"), ("resident", 3073, "memory")]:
        assert Guard().observe(replace(reads, **{key: val}), live=True, warming=True, now=0) == why


def test_active_read_only_file_paging_needs_pressure_evidence_with_cold_headroom():
    # Windows 4B playback alongside a separate checkout on the same host.
    rows = [replace(OK, available=a, reads=r, pages=p, resident=1915, vram=2345)
            for a, r, p in ((14901, 773, 5873), (14751, 603, 19745), (14648, 615, 12689))]
    g = Guard()
    assert [g.observe(row, live=True, now=i) for i, row in enumerate(rows)] == ["", "", ""]
    assert g.observe(replace(rows[0], pages_out=1), live=True, now=4) == "pressure"
    for low in (0, 1, 2):
        g = Guard()
        for i, row in enumerate(rows):
            value = g.observe(replace(row, available=5631 if i == low else 5632), live=True, now=i)
        assert value == "pressure"


def test_file_reads_with_replenishing_memory_after_startup_do_not_expire_a_lease():
    # Windows cold lease while a separate managed package was being installed.
    rows = [replace(OK, available=a, reads=r, pages=p, resident=1910, vram=2391)
            for a, r, p in ((3485, 2108, 10283), (3779, 1466, 5285), (3953, 665, 5545))]
    g = Guard()
    assert [g.observe(row, live=True, now=i) for i, row in enumerate(rows)] == ["", "", ""]
    for unsafe in (rows[::-1], [replace(rows[0], available=3071), *rows[1:]],
                   [replace(rows[0], pages_out=1), *rows[1:]]):
        g = Guard()
        assert [g.observe(row, live=True, now=i) for i, row in enumerate(unsafe)] == ["", "", "pressure"]


def test_first_live_read_does_not_reclassify_the_two_checkpoint_load_samples():
    # First live tick after the measured 4B retry, with no page output.
    trace = [
        replace(OK, available=a, reads=r, pages=p, vram=v, resident=m, gpu=g)
        for a, r, p, v, m, g in (
            (6138, 2541, 26479, 2429, 1802, 24),
            (5857, 4234, 34292, 2102, 1898, 7),
            (5554, 3177, 27620, 2008, 1901, 25),
        )
    ]
    guard = Guard()
    for i, sample in enumerate(trace):
        assert guard.observe(sample, live=True, warming=i < 2, now=i) == ""
    # Three consecutive running samples still trip the usual paging rule.
    assert guard.observe(trace[-1], live=True, now=3) == ""
    assert guard.observe(trace[-1], live=True, now=4) == "pressure"
    for changed, reason in (
        ({"available": 3071}, "pressure"),
        ({"pages_out": 1}, "pressure"),
        ({"resident": 3073}, "memory"),
        ({"commit": 16383}, "commit"),
        ({"vram": 1535}, "vram"),
    ):
        guard = Guard()
        for i, sample in enumerate(trace[:2]):
            assert not guard.observe(sample, live=True, warming=True, now=i)
        assert guard.observe(replace(trace[-1], **changed), live=True, now=2) == reason

    guard = Guard()
    for i, sample in enumerate(trace):
        result = guard.observe(replace(sample, gpu=97), live=True, warming=i < 2, now=i)
    assert result == "pressure"


@pytest.mark.parametrize("field,invalid", [
    ("available", float("nan")), ("gpu", -1), ("gpu", 101), ("resident", True),
    ("vram", float("inf")), ("disk", "35840"), ("pages_out", -1),
])
def test_unusable_metrics_erase_readiness_even_after_a_previous_pass(field, invalid):
    guard = Guard()
    for at in range(3):
        guard.observe(OK, live=False, now=at)
    assert guard.observe(replace(OK, **{field: invalid}), live=False, now=3) == "device"
    assert not guard.window and not guard.healthy
    for at in (4, 5):
        assert guard.observe(OK, live=False, now=at)
    assert not guard.observe(OK, live=False, now=6)


def test_cold_health_window_cannot_bridge_a_sampling_gap():
    guard = Guard()
    for at in (0, 1, 5, 6):
        assert guard.observe(OK, live=False, now=at)
    assert not guard.observe(OK, live=False, now=7)
    assert guard.observe(OK, live=False, now=6) == "device"
    assert guard.observe(OK, live=True, now=float("nan")) == "device"


MEASURED_GPU = ("NVIDIA GeForce RTX 4080 Laptop GPU", "616.92", 12282)


@pytest.mark.parametrize("gpu", [
    None,
    ("another device", "616.92", 12282),
    (MEASURED_GPU[0], "another driver", 12282),
    (MEASURED_GPU[0], "616.92", 12281),
])
def test_unmeasured_hardware_cannot_reuse_smaller_allowance(gpu):
    g = Guard()
    g.restart_observations(MEASURED_GPU)
    g.restart_observations(gpu)
    assert g.observe(replace(OK, vram=10239), live=False, now=1) == "vram"
    assert g.observe(replace(OK, vram=1535), live=True, now=2) == "vram"


def test_current_profile_covers_measured_high_water_and_retires_on_external_pressure():
    g = Guard()
    g.restart_observations(MEASURED_GPU)
    cold = replace(OK, vram=9312)
    assert g.observe(replace(cold, vram=9311), live=False, now=0) == "vram"
    assert [g.observe(cold, live=False, now=i) for i in (1, 2, 3)] == ["vram", "vram", ""]
    for i, loss in enumerate((7635, 7904, 7773, 8032)):
        assert not g.observe(replace(cold, vram=cold.vram - loss), live=True, now=4+i, warming=i == 0)
    assert g.observe(replace(cold, vram=1279), live=True, now=8) == "vram"
    assert g.observe(replace(cold, vram=9337-8431), live=True, now=9) == "vram"
    g.failed("vram", now=9)
    g.restart_observations(MEASURED_GPU)
    assert [g.observe(cold, live=False, now=i) for i in (10, 11, 12)] == ["vram", "vram", ""]
    assert [g.observe(replace(OK, vram=v, gpu=100), live=True, now=13+i)
            for i, v in enumerate((1710, 1610, 1410))] == ["", "", "pressure"]

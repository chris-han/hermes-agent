"""The owner loop grants one epoch. Passive followers cannot interleave or resume it."""
import os
import time
from types import SimpleNamespace

import pytest

from gateway.native_duplex.process import worker_environment
from gateway.native_duplex.service import VoiceService


class Child:
    def __init__(self):
        self.calls = []
        self.identity = (4321, 2.0)
        self.alive = True

    def request(self, msg, block=b""):
        self.calls.append((msg, block))
        op = {"start": "started", "end": "ended"}.get(msg["op"], msg["op"])
        return {"op": op, "epoch": msg["epoch"]}, b""


def service(tmp_path):
    runner = SimpleNamespace(_running=True, _draining=False, _desktop_service=None)
    service = VoiceService(runner, tmp_path)
    service.worker = Child()
    from gateway.native_duplex.resources import Sample

    service.sample_at = time.monotonic()
    service.sample = Sample(11000, 40000, 10500, 0, 400000, 2, 4, 0)
    service.reason = "ready"
    service.model_availability = "available"
    return service


@pytest.mark.asyncio
async def test_watchers_share_readiness_but_not_capture_or_release_rights(tmp_path, monkeypatch):
    options = {}
    monkeypatch.setattr("tools.voice_live._voice_section", lambda: options)
    live = service(tmp_path)
    a, b = object(), object()
    live.watchers.update((a, b))
    assert live.status(a) == live.status(b) == "ready"
    assert live.worker.calls == []
    assert await live.start(a, "one", "zh", "一", backend="team/selected")
    assert live.worker.calls[0][0]["backend"] == "team/selected"
    assert live.worker.calls[0][0]["voice"] == "clara"
    assert live.worker.calls[0][0]["rate"] == 1.2
    assert live.status(b) == "busy"
    assert not await live.start(b, "two", "en", "")
    await live.end(b)
    assert live.status(b) == "busy"
    with pytest.raises(PermissionError):
        await live.call(b, "listen", bytes(2560), frame=0)
    await live.end(a)
    assert [m["op"] for m, _ in live.worker.calls] == ["start", "end"]
    assert live.status(b) == "ready"
    options["local_duplex_rate"] = 1.0
    assert await live.start(b, "two", "en", "", voice="adrian")
    assert live.worker.calls[-1][0]["voice"] == "adrian"
    assert live.worker.calls[-1][0]["rate"] == 1.0
    with pytest.raises(PermissionError):
        await live.call(a, "abort")
    assert live.worker.calls[-1][0]["epoch"] == "two"


@pytest.mark.asyncio
async def test_revocation_during_inflight_response_invalidates_the_answer(tmp_path):
    live = service(tmp_path)
    client = object()
    live.watchers.add(client)
    assert await live.start(client, "once", "zh", "")
    def lost(msg, block):
        live.worker = None
        live.reason = "memory"
        return {"op": "heard", "frame": 0, "epoch": "once"}, bytes(15360)
    live.worker.request = lost
    with pytest.raises(PermissionError):
        await live.call(client, "listen", bytes(2560), frame=0)
    assert live.status(client) == "memory"


def test_native_worker_inherits_no_identity_or_provider_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", "private")
    monkeypatch.setenv("SOME_TOKEN", "private")
    monkeypatch.setenv("PYTHONPATH", "private")
    monkeypatch.setenv("OPENAI_API_KEY", "private")
    env = worker_environment(SimpleNamespace(system=tmp_path / "System32", sdk=tmp_path / "sdk"))
    assert all("private" not in v for v in env.values())
    assert env["PATH"].split(os.pathsep) == [str(tmp_path / "sdk"), str(tmp_path / "System32")]


@pytest.mark.asyncio
async def test_resource_retirement_requires_confirmed_owned_exit_and_revokes_lease(tmp_path):
    from gateway.native_duplex.resources import Sample

    class RetiringChild(Child):
        def __init__(self, clean):
            super().__init__()
            self.clean = clean

        def close(self):
            self.alive = False
            return self.clean

    live = service(tmp_path)
    owner = object()
    live.watchers.add(owner)
    ok = Sample(13762, 40000, 10519, 38, 419123, 5, 11, 0)
    for cycle in range(4):
        child = RetiringChild(True)
        live.worker, live.reason = child, "ready"
        live.lease, live.epoch = owner, str(cycle)
        await live._retire_resource(child, "pressure", cycle * 100)
        assert not child.alive and live.worker is None and live.lease is None and live.epoch == ""
        assert live.status(owner) == "pressure"
        assert [live.policy.observe(ok, live=False, now=cycle * 100 + 40 + i) for i in range(3)] == ["pressure", "pressure", ""]
        with pytest.raises(PermissionError):
            await live.call(owner, "listen")
        assert not await live.start(owner, "new", "zh", "")
    assert live.policy.failures == 0 and live.policy.resource_retirements == 4
    child = RetiringChild(False)
    live.worker, live.reason = child, "ready"
    await live._retire_resource(child, "pressure", 500)
    assert live.reason == "device" and live.policy.failures == 1 and live.policy.resource_retirements == 4
    assert live.policy.latched


@pytest.mark.asyncio
async def test_profile_preflight_shares_single_worker_but_cannot_lease(monkeypatch, tmp_path):
    import asyncio
    from gateway.native_duplex import service as module

    live = service(tmp_path)
    tasks = []
    idle = asyncio.Event()

    async def run():
        tasks.append(True)
        await idle.wait()

    monkeypatch.setattr(module.sys, "platform", "win32")
    monkeypatch.setattr(live, "_run", run)
    preflight, chat = object(), object()
    live.watch(preflight, passive=True)
    boot = live.task
    live.watch(chat)
    assert live.task is boot
    await asyncio.sleep(0)
    assert tasks == [True]
    live.model_availability = "available"
    assert not await live.start(preflight, "no", "en", "")
    assert not live.worker.calls
    assert await live.start(chat, "yes", "en", "")
    await live.unwatch(chat)
    assert live.watchers == {preflight}
    assert live.task is boot
    await live.unwatch(preflight)
    assert not live.watchers and not live.passive
    idle.set()
    await boot


@pytest.mark.asyncio
async def test_warmup_observation_finishes_at_real_ready_and_retirement_boundaries(monkeypatch, tmp_path):
    import asyncio
    import json

    from gateway.native_duplex import service as module
    from gateway.native_duplex.resources import Sample

    live = service(tmp_path)
    sample = Sample(11000, 40000, 10500, 0, 400000, 2, 4, 0)
    rows = []
    monkeypatch.setattr(module.log, "info", lambda template, *args: rows.append((template, args)))
    monkeypatch.setattr(module.time, "monotonic", lambda: 2.0)
    live.reason = "starting"
    live.warmups.begin(sample, 0.0)
    live.warmups.observe(sample, 1.0)
    boot = asyncio.get_running_loop().create_future()
    boot.set_result(None)
    assert await live._check_boot(boot, 2.0, 60.0) is None
    assert live.reason == "ready" and live.lease is None
    row, = live.warmups.snapshot()["completed"]
    assert row["outcome"] == "ready" and row["sample_coverage"]
    assert any(json.loads(args[-1]) == row for template, args in rows if "cold-start evidence" in template)
    live.warmups.begin(sample, 1.0)
    live.worker = None
    await live._retire("pressure")
    assert live.warmups.snapshot()["completed"][-1]["outcome"] == "pressure"
    assert not live.warmups.snapshot()["completed"][-1]["sample_coverage"]


@pytest.mark.asyncio
async def test_trace_covers_guard_warmup_and_natural_worker_stop(monkeypatch, tmp_path):
    import json

    from gateway.native_duplex import service as module
    from gateway.native_duplex import windows
    from gateway.native_duplex.resources import Sample
    from hermes_cli import config

    monkeypatch.setattr(config, "load_config_readonly", lambda: {"voice": {"local_duplex_memory_trace": True}})
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(module.Catalog, "open", lambda path: object())
    monkeypatch.setattr(module.ModelLock, "acquire", lambda self: True)

    class Resource:
        gpu_profile = ("NVIDIA GeForce RTX 4080 Laptop GPU", "616.92", 12282)

        def sample(self, worker):
            return Sample(13000, 30000, 1400 if worker else 9337, 10, 50000, 3, 5, 2100 if worker else 0)

        def owned_dedicated(self):
            return 8050

        def close(self):
            pass

    class Worker(Child):
        def boot(self):
            pass

        def close(self):
            self.alive = False
            return True

    monkeypatch.setattr(windows, "WindowsResources", lambda catalog: Resource())
    monkeypatch.setattr(module, "NativeProcess", lambda catalog: Worker())
    live = VoiceService(SimpleNamespace(_running=True, _draining=False), tmp_path)
    live.watchers.add(object())
    cycles = []

    async def advance(_):
        import asyncio
        await asyncio.sleep(0)
        cycles.append(live.reason)
        if live.reason == "ready" or len(cycles) > 12:
            live.closed = True

    monkeypatch.setattr(live, "_pause", advance)
    await live._run()
    report = json.loads((tmp_path / "logs" / "native-voice-memory.json").read_bytes())
    phases = [row["phase"] for row in report["events"]]
    assert phases[0] == "inventory" and phases[-1] == "stopped"
    assert "warming" in phases and "ready" in phases
    assert report["peak_owned_dedicated_mib"] == 8050
    assert report["ended_at"] and report["cold_starts"]["completed"][0]["outcome"] == "ready"
    assert live.retired["graceful"] and not live.trace.enabled


@pytest.mark.asyncio
async def test_trace_censors_unsupported_inventory_without_leaking_error(monkeypatch, tmp_path):
    from gateway.native_duplex import service as module
    from hermes_cli import config

    def unavailable(path):
        raise ValueError("private path")

    monkeypatch.setattr(config, "load_config_readonly", lambda: {"voice": {"local_duplex_memory_trace": True}})
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(module.Catalog, "open", unavailable)
    monkeypatch.setattr(module.ModelLock, "acquire", lambda self: True)
    live = VoiceService(SimpleNamespace(_running=True, _draining=False), tmp_path)
    live.watchers.add(object())
    await live._run()
    report = (tmp_path / "logs" / "native-voice-memory.json").read_bytes()
    assert live.reason == "unsupported" and b"unsupported" in report and b"private path" not in report


@pytest.mark.asyncio
@pytest.mark.parametrize("warming,job_stop,recover", [(True, True, True), (True, False, False), (False, True, False)])
async def test_pressure_during_boot_only_rearms_confirmed_owned_job_stop(tmp_path, warming, job_stop, recover):
    from gateway.native_duplex.resources import Sample

    class Booting(Child):
        def close(self):
            self.alive = False
            self.job_stopped = job_stop
            return False

    live = service(tmp_path)
    sample = Sample(13000, 30000, 10700, 15, 50000, 0, 0, 0)
    if warming:
        live.warmups.begin(sample, 0.)
        live.reason = "starting"
    live.worker = Booting()
    await live._retire_resource(live.worker, "pressure", 2.)
    assert live.retired["exited"] and not live.retired["graceful"]
    assert live.policy.resource_retirements == int(recover)
    assert live.policy.failures == int(not recover)
    results = [live.policy.observe(sample, live=False, now=5+i) for i in range(3)]
    assert results == (["pressure", "pressure", ""] if recover else ["device"] * 3)


@pytest.mark.asyncio
async def test_slow_4b_warmup_has_a_finite_deadline_and_cannot_rearm_itself(tmp_path):
    import asyncio
    from gateway.native_duplex.service import BOOT_SECONDS

    live = service(tmp_path)
    pending = asyncio.get_running_loop().create_future()
    try:
        assert 75 <= BOOT_SECONDS <= 90
        assert await live._check_boot(pending, 61., BOOT_SECONDS) is pending
        with pytest.raises(TimeoutError):
            await live._check_boot(pending, BOOT_SECONDS, BOOT_SECONDS)
    finally:
        pending.cancel()


@pytest.mark.asyncio
async def test_stalled_sampler_cannot_grant_or_retain_a_ready_lease(monkeypatch, tmp_path):
    from gateway.native_duplex import service as module
    from gateway.native_duplex.resources import Sample

    live = service(tmp_path)
    client = object()
    live.watchers.add(client)
    sample = Sample(11000, 40000, 10500, 0, 400000, 2, 4, 0)
    live.sample = sample
    live.sample_at = module.time.monotonic() - 3
    assert live.status(client) != "ready"
    assert not await live.start(client, "stale", "zh", "")
    assert not live.worker.calls
    telemetry = SimpleNamespace(sample=lambda identity: sample, gpu_profile=None)
    assert await live._observe(telemetry, live.worker, module.time.monotonic() - 3) == "pressure"
    assert live.status(client) != "ready"
    assert await live._observe(telemetry, live.worker, module.time.monotonic()) == ""
    assert live.status(client) == "ready"
    live.sample_at = module.time.monotonic() + 1
    assert live.status(client) != "ready"

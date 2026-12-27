"""Closing Desktop releases a disposable gateway only when its native owner proves idle."""
import asyncio
import json
import os

import pytest

from gateway import run_idle_exit
from gateway.control_socket import GatewayControlServer
from gateway.status import get_process_start_time
from tests.gateway.test_unmanaged_idle_exit import _runner


@pytest.mark.asyncio
async def test_release_needs_same_live_owner_and_no_clients_or_work(tmp_path, monkeypatch):
    from gateway.run_desktop_service import bind_desktop_service

    runner, home, db, stops = _runner(tmp_path, monkeypatch)
    launch = "b" * 32
    runner.session_runtime_descriptor.update(instance_id=launch, authority_epoch=7, runtime_protocol=1)
    control = GatewayControlServer(home=home)
    monkeypatch.setattr("hermes_cli.gateway_runtime_cli.requested_desktop_instance", lambda: launch)
    monkeypatch.setattr("gateway.control_socket._detect_supervisor", lambda: "manual")
    identity = dict(pid=os.getpid(), start_time=get_process_start_time(os.getpid()),
                    instance_id=launch, authority_epoch=7)

    async def release(subject="authenticated", **changed):
        msg = json.dumps(dict(protocol=1, id=1, verb="desktop-release", params={**identity, **changed})).encode()
        return json.loads(await asyncio.to_thread(control.handle_request_line, msg, subject))

    try:
        bind_desktop_service(runner, control)
        assert not (await release(subject=None))["ok"]
        for changed in (dict(pid=2), dict(instance_id="a" * 32), dict(authority_epoch=8),
                        dict(start_time=identity["start_time"] + 1), dict(start_time=True)):
            assert not (await release(**changed))["ok"]
        with run_idle_exit.attached_client(runner):
            assert (await release())["result"]["disposition"] == "retained"
        runner._active_work_count = lambda: 1
        assert (await release())["result"]["disposition"] == "retained"
        runner._active_work_count = lambda: 0
        with monkeypatch.context() as patch:
            patch.setattr(run_idle_exit, "_store_gates_busy", lambda homes: 1 / 0)
            assert (await release())["result"]["disposition"] == "retained"
        assert not stops
        answer = (await release())["result"]
        assert answer == dict(**identity, disposition="draining")
        assert runner.session_runtime_descriptor["state"] == "draining"
        await runner._idle_exit_stop_task
        assert stops == [True]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_attaching_while_release_probes_stores_preserves_service(tmp_path, monkeypatch):
    from gateway.run_desktop_service import bind_desktop_service

    runner, home, db, stops = _runner(tmp_path, monkeypatch)
    control = GatewayControlServer(home=home)
    launch = "a" * 32
    descriptor = runner.session_runtime_descriptor
    descriptor.update(instance_id=launch, authority_epoch=10, runtime_protocol=1)
    monkeypatch.setattr("hermes_cli.gateway_runtime_cli.requested_desktop_instance", lambda: None)
    bind_desktop_service(runner, control)
    assert "desktop-release" not in control.private_handlers
    monkeypatch.setattr("hermes_cli.gateway_runtime_cli.requested_desktop_instance", lambda: launch)
    monkeypatch.setattr("gateway.control_socket._detect_supervisor", lambda: "external")
    bind_desktop_service(runner, control)
    assert "desktop-release" not in control.private_handlers
    monkeypatch.setattr("gateway.control_socket._detect_supervisor", lambda: "manual")
    bind_desktop_service(runner, control)
    request = dict(pid=os.getpid(), start_time=get_process_start_time(os.getpid()),
                   instance_id=launch, authority_epoch=10)
    original = run_idle_exit.busy_reason
    loop = asyncio.get_running_loop()
    arrived = asyncio.Event()

    def busy(*args, **kwargs):
        result = original(*args, **kwargs)
        if result is None:
            loop.call_soon_threadsafe(setattr, runner, "_idle_exit_clients", 1)
            loop.call_soon_threadsafe(arrived.set)
        return result

    monkeypatch.setattr(run_idle_exit, "busy_reason", busy)
    try:
        verdict = await asyncio.to_thread(control.private_handlers["desktop-release"], request, "authenticated")
        await asyncio.wait_for(arrived.wait(), 5)
        assert verdict["disposition"] == "retained"
        assert not runner._draining and not stops
    finally:
        db.close()


@pytest.mark.parametrize("identity_change", ["pid", "start_time"])
def test_status_lease_never_moves_to_a_new_process(tmp_path, monkeypatch, identity_change):
    from gateway import status

    path = tmp_path / "gateway_state.json"
    owner = dict(pid=314, start_time=17, kind="hermes-gateway", argv=["gateway"])
    monkeypatch.setattr(status, "_get_runtime_status_path", lambda: path)
    monkeypatch.setattr(status, "_build_pid_record", lambda: owner.copy())
    lease = dict(pid=owner["pid"], start_time=owner["start_time"], instance_id="a" * 32, state="ready")
    assert status.write_runtime_status(gateway_state="running", desktop_service=lease)
    assert status.write_runtime_status(active_agents=0, reload_existing=True)
    assert status.read_runtime_status(path)["desktop_service"] == lease

    assert status.write_runtime_status(gateway_state="stopped")
    assert status.read_runtime_status(path)["desktop_service"] == {**lease, "state": "stopped"}
    # A separate writer also owns fields in this file.
    path.write_text(json.dumps({**status.read_runtime_status(path), "desired_state": "running"}))
    owner[identity_change] += 1
    assert status.write_runtime_status(gateway_state="running", reload_existing=True)
    restarted = status.read_runtime_status(path)
    assert "desktop_service" not in restarted
    assert restarted["desired_state"] == "running"

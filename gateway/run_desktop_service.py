"""Lease and release of a Gateway created by the managed native Desktop.

The runtime's own authenticated control listener and idle checks remain the
authority. A disconnected Desktop cannot signal a daemon or override live work.
"""
from __future__ import annotations

import asyncio
import os
import socket
import sys
from pathlib import Path


def _owner_identity(descriptor: dict) -> dict:
    from gateway.status import get_process_start_time

    pid = os.getpid()
    birth = get_process_start_time(pid)
    if type(birth) is not int or birth <= 0:
        raise PermissionError("uncertain Gateway process identity")
    return dict(instance_id=descriptor["instance_id"], authority_epoch=descriptor["authority_epoch"],
                pid=pid, start_time=birth)


def _matches(request: dict, expected: dict) -> bool:
    return request.keys() == expected.keys() and all(
        type(request[key]) is type(value) and request[key] == value for key, value in expected.items()
    )


def record_desktop_state(runner, state: str) -> None:
    """Project the running owner's state into its existing durable status."""
    owner = getattr(runner, "_desktop_service", None)
    if not isinstance(owner, dict):
        return
    from gateway.status import publish_runtime_status

    descriptor = runner.session_runtime_descriptor
    publish_runtime_status(desktop_service={
        **owner,
        "api_origin": descriptor.get("api_origin"),
        "clients": getattr(runner, "_idle_exit_clients", 0),
        "state": state,
    })


async def _release(runner, identity: dict) -> dict:
    from gateway import run_idle_exit as idle

    descriptor = runner.session_runtime_descriptor
    if descriptor["state"] != "ready" or runner._draining or not runner._running:
        return dict(**identity, disposition="pending")
    reason = await asyncio.to_thread(idle.busy_reason, runner, window=0)
    # The control worker can race an API request, ticket grant or replacement.
    # Recheck on the admitting loop, without yielding again before withdrawal.
    if not _matches(identity, _owner_identity(descriptor)):
        raise PermissionError("Gateway owner changed")
    reason = reason or idle.busy_reason(runner, window=0)
    if reason:
        record_desktop_state(runner, "retained")
        return dict(**identity, disposition="retained", reason=reason)
    idle._begin_idle_exit(runner, 0)
    return dict(**identity, disposition="draining")


def bind_desktop_service(runner, control) -> None:
    """Only arm a disposable launch. Never adopt a manually opened or installed service."""
    from gateway.control_socket import _detect_supervisor
    from gateway.status import get_process_start_time
    from hermes_cli.gateway_runtime_cli import requested_desktop_instance

    launch = requested_desktop_instance()
    descriptor = runner.session_runtime_descriptor
    if not launch or launch != descriptor.get("instance_id") or _detect_supervisor() != "manual":
        return
    identity = _owner_identity(descriptor)
    loop = asyncio.get_running_loop()
    parent = os.getppid()
    runner._desktop_service = {
        **identity, "service": "gateway", "host": socket.gethostname(),
        "runtime_protocol": descriptor["runtime_protocol"], "image": str(Path(sys.executable).resolve()),
        "home": str(control._home), "parent_pid": parent, "parent_start_time": get_process_start_time(parent),
        "control": "native", "ownership": "desktop_launch", "retirement": "idle_only",
    }

    def release(params: dict, subject: str) -> dict:
        if not subject or not _matches(params, identity):
            raise PermissionError("Gateway release requires its exact live owner")
        future = asyncio.run_coroutine_threadsafe(_release(runner, identity), loop)
        try:
            return future.result(timeout=5)
        except TimeoutError:
            future.cancel()
            raise

    control.private_handlers["desktop-release"] = release
    record_desktop_state(runner, "starting")

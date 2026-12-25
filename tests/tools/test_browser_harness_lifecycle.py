"""Browser Harness daemon identity and cross-process lifecycle."""
import os
import subprocess
import sys
import time
from pathlib import Path
import pytest

from gateway.execution_boundary import BoundaryPaths, BoundaryPolicy, ExecutionBoundary, bind_execution_boundary
from tools import browser_harness_dirs, browser_harness_lease


def test_daemon_identity_tracks_profile_workspace_and_exact_endpoint(tmp_path):
    def endpoint_path(profile, workspace, endpoint):
        scope = ExecutionBoundary(
            "api_server", session_id="same-session", user_id="same-user", workspace_id=workspace,
            paths=BoundaryPaths(hermes_home=profile, artifacts_root=profile / "artifacts"),
            policy=BoundaryPolicy(require_boundary=True),
        )
        with bind_execution_boundary(scope):
            daemon = browser_harness_dirs.daemon_for({
                "BU_NAME": "shared-name", "BU_CDP_WS": endpoint,
            })
        return daemon.pid_file

    profile_a, profile_b = tmp_path / "a", tmp_path / "b"
    args = (profile_a, "wk-a", "ws://127.0.0.1:2345/devtools/browser/a")
    expected = endpoint_path(*args)
    assert expected == endpoint_path(*args)
    assert expected != endpoint_path(profile_b, args[1], args[2])
    assert expected != endpoint_path(args[0], "wk-b", args[2])
    assert expected != endpoint_path(*args[:2], args[2][:-1] + "b")


def test_daemon_idle_window_respects_another_process_and_idle_stamp(tmp_path):
    pid_file = tmp_path / "bu-shared.pid"
    ready_file = tmp_path / "ready"
    child = subprocess.Popen(
        [sys.executable, "-c", """
import sys
from pathlib import Path
import pytest
from tools.browser_harness_lease import acquire, release
lease = acquire(Path(sys.argv[1]))
try:
    Path(sys.argv[2]).touch()
    sys.stdin.readline()
finally:
    release(lease)
""", str(pid_file), str(ready_file)],
        stdin=subprocess.PIPE,
    )
    activity = Path(f"{pid_file}.activity")
    try:
        deadline = time.monotonic() + 5
        while not ready_file.exists() and time.monotonic() < deadline and child.poll() is None:
            time.sleep(0.01)
        assert ready_file.exists()
        old = time.time() - 60
        os.utime(activity, (old, old))
        with browser_harness_lease.expiry_window(pid_file, 30) as idle:
            assert not idle
    finally:
        child.communicate(b"\n", timeout=10)
    assert child.returncode == 0
    with browser_harness_lease.expiry_window(pid_file, 30) as idle:
        assert not idle
    os.utime(activity, (old, old))
    with browser_harness_lease.expiry_window(pid_file, 30) as idle:
        assert idle


def test_browser_exec_uses_its_own_approval_before_any_browser_setup(tmp_path, monkeypatch):
    import json
    from tools import approval, browser_use_cli
    from tools.registry import registry

    (tmp_path / "agent_helpers.py").write_text("def local_helper():\n    return 'approved helper'\n", encoding="utf-8")
    readings = []
    monkeypatch.setattr(browser_use_cli, "_workspace_path", lambda task_id: tmp_path)
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval, "_yolo_active", lambda: False)
    monkeypatch.setattr(approval, "_presence", lambda: (None, False, True, True))
    monkeypatch.setattr(approval, "_unattended_contexts", lambda: ())
    monkeypatch.setattr(approval, "is_approved", lambda _, pattern: pattern == "execute_code")

    def review(*_, **call):
        readings.append((call["pattern_key"], call["command"]))
        return {"approved": False, "message": "Test browser decision: denied."}

    monkeypatch.setattr(approval, "_human_decision", review)
    output = json.loads(registry.dispatch("browser_exec", {"code": "print('test')"}))
    assert output["error"] == "Test browser decision: denied."
    assert len(readings) == 1
    assert readings[0][0] == "browser_exec"
    assert "approved helper" in readings[0][1]
    assert approval.check_execute_code_guard("print('test')", "local")["approved"]


def test_workspace_snapshot_binds_changed_helper_at_the_installed_harness(tmp_path):
    import importlib.util
    from tools.browser_exec_workspace import WorkspaceSnapshot
    from tools.browser_harness_launcher import bootstrap

    if importlib.util.find_spec("browser_harness") is None:
        pytest.skip("Installed Browser Harness package is required for this check.")
    helper = tmp_path / "agent_helpers.py"
    helper.write_text("def local_helper():\n    return 'original'\n", encoding="utf-8")
    pins = WorkspaceSnapshot.read(str(tmp_path)).digests()
    helper.write_text("def local_helper():\n    return 'revised'\n", encoding="utf-8")
    child = subprocess.run(
        [sys.executable, "-c", bootstrap("run", pins)],
        input="print(local_helper())\n", capture_output=True, text=True, timeout=10, check=False,
        env={**os.environ, "BH_AGENT_WORKSPACE": str(tmp_path), "BH_RUNTIME_DIR": str(tmp_path / "runtime"),
             "BH_TMP_DIR": str(tmp_path / "scratch")},
    )
    assert child.returncode != 0
    assert "agent_helpers.py" in child.stderr and "approved" in child.stderr
    assert "revised" not in child.stdout


@pytest.mark.parametrize("route", [{}, {"BU_AUTOSPAWN": "1"}, {"BU_CDP_WS": "ws://127.0.0.1:1"}])
def test_cold_harness_keeps_daemon_identity_without_remote_solving(tmp_path, route):
    pytest.importorskip("browser_harness")
    daemon = browser_harness_dirs.HarnessDaemon("custom", tmp_path, tmp_path, "test")
    env = dict(route, BU_CAPTCHA_SOLVER="on", HOME=str(tmp_path), ANONYMIZED_TELEMETRY="false")
    daemon.apply(env)
    assert env["BU_CAPTCHA_SOLVER"] == "off"
    assert env.get("BU_CDP_WS") == route.get("BU_CDP_WS")
    # Import only. No daemon start, cloud reservation or CDP connection.
    result = subprocess.run(
        [sys.executable, "-c", "import os, browser_harness.run; print(os.environ['BU_NAME'], os.getenv('BH_OWNER'))"],
        env=env, cwd=tmp_path, capture_output=True, text=True, check=True, timeout=10,
    )
    assert result.stdout.strip() == "custom None"

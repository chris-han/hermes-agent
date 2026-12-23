"""Actual Browser Harness/Chromium lifecycle through the browser_exec registry."""
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

from tools import browser_use_cli
from tools.registry import registry


@contextmanager
def chromium(profile):
    executable = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    if not executable:
        pytest.skip("Set the maintained Playwright Chromium executable for real lifecycle verification.")
    diagnostics = tempfile.TemporaryFile(dir=profile.parent)
    process = subprocess.Popen(
        [executable, "--headless", "--no-first-run", "--remote-debugging-port=0",
         f"--user-data-dir={profile}", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=diagnostics,
    )
    try:
        receipt = profile / "DevToolsActivePort"
        version = None
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline and process.poll() is None:
            if receipt.is_file():
                lines = receipt.read_text().splitlines()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{int(lines[0])}/json/version", timeout=1) as read:
                        version = json.load(read)
                except (OSError, ValueError, IndexError):
                    pass
                if version and "webSocketDebuggerUrl" in version:
                    break
            time.sleep(0.05)
        if not version or not version.get("webSocketDebuggerUrl"):
            diagnostics.seek(max(0, diagnostics.tell() - 1200))
            pytest.fail(f"Owned Chromium did not expose CDP (exit {process.poll()}): "
                        f"{diagnostics.read().decode(errors='replace')}")
        assert version["Browser"].startswith(("Chrome/", "Chromium/"))
        yield version["webSocketDebuggerUrl"]
    finally:
        diagnostics.close()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def _observe(name):
    operation = "print(cdp('Runtime.evaluate', expression='document.title', returnByValue=True)['result']['value'])"
    data = json.loads(registry.dispatch("browser_exec", {"code": operation, "session": name}, task_id="browser-lifecycle"))
    assert data.get("success"), data
    return data["output"].strip().splitlines()[-1] if data["output"].strip() else ""


def _tab_titles(name):
    code = """import json
print(json.dumps([target["title"] for target in cdp("Target.getTargets")["targetInfos"] if target["type"] == "page"]))"""
    data = json.loads(registry.dispatch("browser_exec", {"code": code, "session": name}, task_id="browser-lifecycle"))
    assert data.get("success"), data
    return json.loads(data["output"])


def _set_title(name, title):
    expression = f"document.title = {json.dumps(title)}"
    code = f"cdp('Runtime.evaluate', expression={expression!r}, returnByValue=True)"
    data = json.loads(registry.dispatch("browser_exec", {"code": code, "session": name}, task_id="browser-lifecycle"))
    assert data.get("success"), data


def test_real_named_tabs_idle_reload_and_endpoint_change(tmp_path, monkeypatch):
    from tools.browser_supervisor import SUPERVISOR_REGISTRY

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(browser_use_cli, "_find_cli", browser_use_cli._find_cli_unpatched)
    prefix = "a" * 57
    a, b = prefix + "-first", prefix + "-second"
    with chromium(tmp_path / "first-browser") as first:
        monkeypatch.setenv("BROWSER_CDP_URL", first)
        try:
            _set_title(a, "first witness")
            _set_title(b, "second witness")
            assert _observe(a) == "first witness"
            assert _observe(b) == "second witness"
            # Original blank tab plus one daemon-owned target for each of the two names.
            assert len(_tab_titles(b)) == 3

            with browser_use_cli._driven_daemons_lock:
                daemons = {daemon.name: daemon for daemon in browser_use_cli._driven_daemons if daemon.name in (a, b)}
            assert daemons.keys() == {a, b}
            old_pid = daemons[a].pid_file.read_text()
            stamp = Path(f"{daemons[a].pid_file}.activity")
            old = time.time() - 3600
            os.utime(stamp, (old, old))
            browser_use_cli._stop_idle_harness_daemons()
            assert _observe(b) == "second witness"
            survivors = _tab_titles(b)
            assert len(survivors) == 2 and "first witness" not in survivors
            _set_title(a, "first after restart")
            assert daemons[a].pid_file.read_text() != old_pid
            assert _observe(a) == "first after restart"

            with chromium(tmp_path / "second-browser") as second:
                monkeypatch.setenv("BROWSER_CDP_URL", second)
                assert _observe(a) in ("", "🐴")
                _set_title(a, "second endpoint")
                assert _observe(a) == "second endpoint"
                SUPERVISOR_REGISTRY.stop_all()

            monkeypatch.setenv("BROWSER_CDP_URL", first)
            assert _observe(a) == "first after restart"
            assert _observe(b) == "second witness"
        finally:
            SUPERVISOR_REGISTRY.stop_all()
            browser_use_cli.stop_harness_daemons()

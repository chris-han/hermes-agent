"""Runtime identity of the Browser Harness daemon behind one authorized route.

The installed harness keys IPC by directory and name. Keep the same identity
for dispatch, leases and reload, with profile and signed scope in that key.
"""

import hashlib
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

from gateway.execution_boundary import DiskIOBoundaryGuard, current_execution_boundary
from hermes_constants import get_hermes_home, hermes_home_key, socket_safe_tmpdir


@dataclass(frozen=True)
class HarnessDaemon:
    name: str
    runtime: Path
    temporary: Path
    profile: str

    @property
    def pid_file(self) -> Path:
        return self.runtime / f"bu-{self.name}.pid"

    def apply(self, env: dict) -> None:
        # Keep the PID/lease name on cold local starts (0.1.16 otherwise
        # aliases it to an owner on "default"). Never opt into cloud solving.
        env.update(BH_NAMED_LOCAL_DAEMON="1", BU_CAPTCHA_SOLVER="off",
                   BU_NAME=self.name, BH_RUNTIME_DIR=str(self.runtime), BH_RUNTIME_DIR_SHARED="1",
                   BH_TMP_DIR=str(self.temporary), BH_TMP_DIR_SHARED="1")


def _private_socket_dir(path: Path) -> Path:
    """Claim an owner-only directory for socket and daemon coordination files."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt":
        status = path.lstat()
        if not stat.S_ISDIR(status.st_mode) or status.st_uid != os.getuid() or status.st_mode & 0o077:
            raise OSError("Browser Harness IPC directory is not private")
    return path


def daemon_for(env: dict, *, workspace_env_digest: str | None = None) -> HarnessDaemon:
    boundary = current_execution_boundary()
    profile = hermes_home_key(boundary.paths.hermes_home if boundary else None)
    base = Path(env.get("BH_TMP_DIR") or get_hermes_home() / "cache" / "browser-use")
    scope = ()
    if boundary is not None and boundary.policy.require_boundary:
        if not (boundary.user_id and boundary.workspace_id and boundary.session_id and boundary.paths.artifacts_root):
            raise OSError("Browser Harness requires a bound user, workspace and session artifact root")
        guard = DiskIOBoundaryGuard(boundary)
        base = guard.resolve_write_path(boundary.paths.artifacts_root / "browser-harness", purpose="browser_temp")
        scope = (boundary.user_id, boundary.workspace_id, boundary.session_id)
    # A new CDP endpoint never inherits a process still connected to the previous browser.
    route = env.get("BU_CDP_WS") or env.get("BU_CDP_URL") or env.get("BU_AUTOSPAWN", "")
    key = hashlib.sha256(repr((profile, scope, str(base.resolve()), route, workspace_env_digest)).encode()).hexdigest()[:16]
    temporary = base / key
    if scope:
        temporary = guard.resolve_write_path(temporary, purpose="browser_temp")
    runtime_base = env.get("BH_RUNTIME_DIR") if not scope else None
    runtime = (Path(runtime_base).expanduser() if runtime_base else temporary) / "ipc"
    if runtime_base:
        runtime = runtime / key
    # AF_UNIX includes "/bu-" + 64 ASCII name bytes + ".sock" and a NUL.
    if os.name != "nt":
        budget = (103 if sys.platform == "darwin" else 107) - 73
        if len(os.fsencode(runtime.resolve())) > budget:
            socket_key = hashlib.sha256(f"{os.getuid()}:{key}".encode()).hexdigest()[:12]
            leaf = f"hb-{socket_key}"
            roots = (os.environ.get("XDG_RUNTIME_DIR"), socket_safe_tmpdir(), "/tmp")
            for root in filter(None, roots):
                path = Path(root).resolve() / leaf
                if len(os.fsencode(path)) <= budget:
                    runtime = path
                    break
            else:
                raise OSError("Browser Harness has no private IPC location within the socket path limit")
    return HarnessDaemon(env.get("BU_NAME", "default"), _private_socket_dir(runtime), temporary, profile)

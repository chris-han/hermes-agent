"""Linux task process filesystem boundary; cwd/prompt rules are not containment.

Only explicit task capabilities are writable. A private PID namespace contains
CLI-started gateways and tools. Private hosted tool execution also uses its
own network namespace and a fixed child environment.
"""

from pathlib import Path
import os
import shutil


_credential_owner_pid = None
_runtime_database_credentials = {}


def runtime_database_credential(name, default=None):
    """Read an operator-owned credential without exporting the protected packet."""
    if _credential_owner_pid is None:
        return os.environ.get(name, default)
    if not scoped_runtime_credentials_protected():
        return default
    return _runtime_database_credentials.get(name, default)


def scoped_runtime_credentials_protected():
    """Require a successful handoff in this process and live Linux protection."""
    import ctypes

    return (_credential_owner_pid == os.getpid()
            and 0 not in os.getresuid()
            and ctypes.CDLL(None).prctl(3, 0, 0, 0, 0) == 0)


def protect_runtime_process():
    """Disable Linux dump and same-UID process inspection for the credential owner."""
    import ctypes
    import sys

    if sys.platform != "linux":
        raise RuntimeError("scoped SessionDB credential custody requires Linux")
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    pr_set_dumpable = 4
    pr_get_dumpable = 3
    if prctl(pr_set_dumpable, 0, 0, 0, 0) != 0 or prctl(pr_get_dumpable, 0, 0, 0, 0) != 0:
        raise RuntimeError("scoped SessionDB process custody unavailable")


def protect_scoped_runtime_process():
    """Require a non-root Runtime before receiving scoped credentials."""
    if not hasattr(os, "getresuid") or 0 in os.getresuid():
        raise RuntimeError("scoped Runtime credential custody requires a non-root process")
    protect_runtime_process()


def load_scoped_runtime_credentials(descriptor):
    """Read the scoped launcher's one-shot credential packet after protection."""
    import json
    import re
    import socket

    global _credential_owner_pid
    if _credential_owner_pid is not None:
        raise RuntimeError("scoped Runtime credential packet already received")

    def credential_name(name):
        return name in {
            "SEMANTIER_DATABASE_URL",
            "SEMANTIER_SESSIONDB_DEV_CREDENTIAL_MAP",
            "SEMANTIER_SESSIONDB_DEV_EXECUTION_CREDENTIAL_MAP",
        } or re.fullmatch(r"SEMANTIER_SESSIONDB_DEV_(?:EXECUTION_|MEETING_)?DSN_[A-Z0-9_]+", name)

    if any(credential_name(name.upper()) for name in os.environ):
        raise RuntimeError("scoped credential packet conflicts with the launch environment")

    protect_scoped_runtime_process()
    maximum_packet_size = 256 * 1024
    try:
        fd = int(descriptor)
        if fd < 3:
            raise ValueError
        with socket.socket(fileno=fd) as channel:
            if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_STREAM:
                raise ValueError
            channel.settimeout(15)
            channel.sendall(b"READY\n")
            with channel.makefile("rb") as packet:
                data = packet.read(maximum_packet_size + 1)
        if len(data) > maximum_packet_size:
            raise ValueError
        credentials = json.loads(data)
        if (not isinstance(credentials, dict)
                or not {"SEMANTIER_DATABASE_URL", "SEMANTIER_SESSIONDB_DEV_CREDENTIAL_MAP"} <= credentials.keys()
                or any(not credential_name(key) or not isinstance(value, str) or not value or "\0" in value
                       for key, value in credentials.items())):
            raise ValueError
    except (OSError, ValueError, RecursionError):
        raise RuntimeError("invalid scoped Runtime credential packet") from None
    _runtime_database_credentials.update(credentials)
    _credential_owner_pid = os.getpid()
    os.register_at_fork(after_in_child=_runtime_database_credentials.clear)


def isolated_command(command, *, writable, readonly, cwd, readonly_overlays=(),
                     isolated_uid=None, network="inherit", synced_files=None, private_env=None):
    if network not in {"inherit", "private"} or (private_env is not None and network != "private"):
        raise ValueError("invalid task network policy")
    binary = shutil.which("bwrap")
    if not binary:
        raise RuntimeError("task filesystem isolation requires bubblewrap")
    writable = tuple(Path(p).resolve(strict=True) for p in writable)
    readonly = tuple(Path(p).absolute() for p in readonly)
    interpreter = Path(command[0]).absolute()
    interpreter_roots = []
    while interpreter.is_symlink():
        target = interpreter.readlink()
        interpreter = target if target.is_absolute() else interpreter.parent / target
        interpreter_roots.append(interpreter.parent.parent)
    readonly += tuple(interpreter_roots)
    cwd = Path(cwd).resolve(strict=True)
    private_tmp = isolated_uid is not None and not writable and cwd == Path("/tmp")
    if not private_tmp and not any(cwd == p or cwd.is_relative_to(p) for p in writable):
        raise ValueError("task cwd must belong to an explicit writable capability")
    result = [
        binary,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    if network == "inherit":
        result += ["--share-net"]
    else:
        result += ["--clearenv", "--setenv", "PATH", os.defpath, "--setenv", "HOME", "/tmp"]
        for name, value in (private_env or {}).items():
            result += ["--setenv", name, value]
    if isolated_uid is not None:
        result += ["--uid", str(isolated_uid), "--gid", str(isolated_uid), "--cap-drop", "ALL"]
    for path in (
        "/usr",
        "/bin",
        "/lib",
        "/lib64",
        "/etc/ssl",
        "/etc/resolv.conf",
        "/etc/hosts",
        "/etc/nsswitch.conf",
        "/etc/passwd",
        "/etc/group",
    ):
        if Path(path).exists():
            result += ["--ro-bind", path, path]
    for path in readonly:
        result += ["--ro-bind", str(path), str(path)]
    for path in writable:
        # Reject broad capabilities even if supplied by a programming error.
        if str(path) in {"/", "/home", "/home/chris", "/tmp", "/usr", "/etc"}:
            raise ValueError("overbroad task capability")
        result += ["--bind", str(path), str(path)]
    if synced_files is not None:
        from services.filex_mount_control import EXPORTS, is_filex_mount

        source, target = synced_files
        session_root = (
            len(writable) == 1 and writable[0].name == "runs"
            and writable[0].parent.parent.name == "sessions"
            and target == writable[0].parents[2] / "synced-files"
        )
        work_root = Path(target).parent
        managed_root = (
            len(writable) == 2 and cwd in writable and cwd.name == "files"
            and cwd.parent.name.startswith("work-")
            and cwd.parent.parent == work_root / "tasks"
            and set(writable) == {cwd, cwd.parent / "executor"}
            and target == work_root / "synced-files"
        )
        if (network != "private" or source.parent != EXPORTS
                or not (session_root or managed_root) or not is_filex_mount(source)):
            raise PermissionError("Scoped Workspace FileX mount required")
        result += ["--bind", str(source), str(target),
                   "--setenv", "SEMANTIER_WORKSPACE_FILES_DIR", str(target)]
    for overlay in readonly_overlays:
        if Path(overlay).is_symlink():
            raise ValueError("read-only overlay cannot be a symlink")
        path = Path(overlay).resolve(strict=True)
        if not path.is_file() or not any(path.is_relative_to(root) for root in writable):
            raise ValueError("read-only overlay must be a file inside a writable capability")
        result += ["--ro-bind", str(path), str(path)]
    return result + ["--chdir", str(cwd), "--", *map(str, command)]

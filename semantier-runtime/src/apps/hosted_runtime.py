"""Launch the three trusted HTTP owners in the canonical hosted Runtime."""

from collections.abc import Callable, Mapping
import ctypes
import json
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener


ROLES = {
    "application": (24002, ("/usr/local/semantier-venv/bin/semantier-api",
                            "--host", "0.0.0.0", "--port", "8899")),
    "identity": (24004, (sys.executable, "-m", "uvicorn", "apps.identity:create_app",
                         "--factory", "--host", "0.0.0.0", "--port", "8190", "--no-access-log")),
    "inference": (24001, (sys.executable, "-m", "uvicorn", "apps.inference:create_app",
                          "--factory", "--host", "0.0.0.0", "--port", "8180", "--no-access-log")),
}
SUPERVISOR_UID = 24007
ROLE_ROOT = Path("/run/semantier-roles")
SIGNING_KEY = "SEMANTIER_SESSION_SIGNING_KEY"
VERIFY_KEY = "SEMANTIER_SESSION_VERIFY_KEY"
CREDENTIAL_SOCKET = "SEMANTIER_SESSIONDB_DEV_CREDENTIAL_SOCKET"
WINGMAN_EXECUTION = "SEMANTIER_WINGMAN_EXECUTION_ENABLED"
CHINA_LAW_SCHEDULE = "SEMANTIER_CHINA_LAW_SCHEDULE"
COMMON_KEYS = {
    "PATH", "LANG", "PYTHONPATH", "PYTHONUNBUFFERED", "PYTHONDONTWRITEBYTECODE",
    "LITELLM_LOCAL_MODEL_COST_MAP", "LITELLM_TELEMETRY_DISABLED", "DO_NOT_TRACK",
    "AWS_EC2_METADATA_DISABLED",
}
APPLICATION_FILEX_KEYS = {
    "SEMANTIER_FILEX_DIAGNOSTIC_STORAGE_BACKEND",
    "SEMANTIER_FILEX_DIAGNOSTIC_OSS_PREFIX_ROOT",
    "SEMANTIER_FILEX_OSS_BUCKET",
    "SEMANTIER_FILEX_OSS_REGION",
    "SEMANTIER_FILEX_OSS_ENDPOINT",
}
INFERENCE_ONLY = {
    "SEMANTIER_MODEL_GATEWAY_DATABASE_URL", "SEMANTIER_NATIVE_CREDENTIAL_KEY",
    "SEMANTIER_PLATFORM_MODEL_BOOTSTRAP_JSON", "SEMANTIER_MODEL_GATEWAY_API_KEY",
    "SEMANTIER_MODEL_GATEWAY_PROXY_KEY", "SEMANTIER_PRICING_SERVICE_TOKEN",
    "SEMANTIER_MODEL_GATEWAY_DATABASE_SECRET_REF", "SEMANTIER_MODEL_GATEWAY_PROXY_SECRET_REF",
    "SEMANTIER_NATIVE_CREDENTIAL_KEY_REF",
    "DASHSCOPE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY",
}
MAX_PACKET_BYTES = 1024 * 1024


def hosted_role_packet_metadata_allowed(info) -> bool:
    """Require root ownership and deny group writes/exec plus every other-user access."""
    return (
        stat.S_ISREG(info.st_mode)
        and info.st_uid == 0
        and info.st_mode & 0o037 == 0
        and 0 <= info.st_size <= MAX_PACKET_BYTES
    )


def role_environment(role: str, common: Mapping[str, str], packet: object) -> dict[str, str]:
    if role not in ROLES or not isinstance(packet, dict):
        raise ValueError("invalid hosted role packet")
    if any(not re.fullmatch(r"[A-Z_][A-Z0-9_]*", name)
           or not isinstance(value, str) or "\x00" in value
           or name in COMMON_KEYS or name in {"ENV", "BASH_ENV", "HOME"}
           or name.startswith(("LD_", "PYTHON"))
           for name, value in packet.items()):
        raise ValueError("invalid hosted role environment")
    if "SEMANTIER_SESSION_SECRET" in packet:
        raise ValueError("canonical Runtime requires asymmetric session verification")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", packet.get(VERIFY_KEY, "")):
        raise ValueError("canonical Runtime requires the public session verification key")
    if role != "identity" and SIGNING_KEY in packet:
        raise ValueError("the signing key belongs to Identity")
    if role != "inference" and (
        INFERENCE_ONLY.intersection(packet)
        or any(re.fullmatch(r"SEMANTIER_PROVIDER_[A-F0-9]{12}_.+", name) for name in packet)
    ):
        raise ValueError("supplier and Gateway credentials belong to Inference")
    if role == "application" and (
        packet.get(CREDENTIAL_SOCKET) != "1"
        or {"HERMES_DATABASE_URL", "SEMANTIER_DATABASE_URL"}.intersection(packet)
        or any(name.startswith("SEMANTIER_SESSIONDB_DEV_") and "_DSN_" in name for name in packet)
        or "SEMANTIER_SESSIONDB_DEV_CREDENTIAL_FD" in packet
    ):
        raise ValueError("Application requires the sealed credential socket")
    if role != "application" and CREDENTIAL_SOCKET in packet:
        raise ValueError("the scoped credential socket belongs to Application")
    environment = {"HOME": "/tmp", **{name: value for name, value in common.items() if name in COMMON_KEYS}, **packet}
    if role == "application":
        environment.update({name: value for name, value in common.items()
                            if name in APPLICATION_FILEX_KEYS})
        if WINGMAN_EXECUTION in common:
            environment[WINGMAN_EXECUTION] = common[WINGMAN_EXECUTION]
        if {"SEMANTIER_SESSIONDB_DEV_ISOLATED_HISTORY", "SEMANTIER_WINMAN_HISTORY_SOCKET"}.intersection(packet):
            raise ValueError("canonical Application requires direct native history")
        environment.update(
            SEMANTIER_SESSIONDB_DEV_DIRECT_HISTORY="1",
            SEMANTIER_HOSTED_CORE_EXECUTION="1",
            SEMANTIER_SESSIONDB_DEV_WORKSPACE_TURN="1",
            SEMANTIER_SESSIONDB_DEV_WINMAN_TURN="1",
            SEMANTIER_SESSIONDB_DEV_WINMAN_ISOLATED_INFERENCE="1",
            SEMANTIER_SESSIONDB_DEV_EXCLUSIVE_CREATE="1",
            SEMANTIER_TRUSTED_INFERENCE_SPLIT="1",
            SEMANTIER_MODEL_GATEWAY_ENABLED="0",
            SEMANTIER_WORKSPACE_INFERENCE_URL="http://127.0.0.1:8180",
            SEMANTIER_WORKSPACE_IDENTITY_URL="http://127.0.0.1:8190",
            SEMANTIER_WINMAN_WORKER_SOCKET="/run/winman/worker.sock",
        )
        environment.setdefault("SEMANTIER_CLOUD_PUBLIC_ORIGIN", "https://cloud.semantier.cn")
        if environment.get("SEMANTIER_ENVIRONMENT") == "development":
            environment.setdefault("SEMANTIER_MANAGED_DEVICE_POLICY", "development_account_first")
            if CHINA_LAW_SCHEDULE in common:
                environment[CHINA_LAW_SCHEDULE] = common[CHINA_LAW_SCHEDULE]
        environment["SEMANTIER_FILEX_HOSTED_VFS"] = common.get("SEMANTIER_FILEX_HOSTED_VFS", "0")
        environment.setdefault("SEMANTIER_SESSIONDB_DEV_PROJECTION_ROOT",
                               "/app/.semantier-home/sessiondb-projection")
    if role == "identity":
        environment.setdefault("SEMANTIER_WINMAN_WORKER_SOCKET", "/run/winman/worker.sock")
        if common.get("SEMANTIER_IDENTITY_WEIXIN_PC_QR") == "1":
            environment.setdefault("SEMANTIER_IDENTITY_WEIXIN_PC_QR", "1")
    return environment


def read_role_packet(role: str) -> dict:
    path = ROLE_ROOT / f"{role}.json"
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not hosted_role_packet_metadata_allowed(info):
            raise PermissionError("hosted role configuration requires a private root-owned file")
        data = stream.read(MAX_PACKET_BYTES + 1)
    if len(data) > MAX_PACKET_BYTES:
        raise ValueError("hosted role configuration is too large")
    return json.loads(data)


def restrict_supervisor() -> None:
    """Keep only signal authority in this container's PID namespace."""
    libc = ctypes.CDLL(None, use_errno=True)

    class CapabilityHeader(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint), ("pid", ctypes.c_int)]

    class CapabilityData(ctypes.Structure):
        _fields_ = [
            ("effective", ctypes.c_uint), ("permitted", ctypes.c_uint),
            ("inheritable", ctypes.c_uint),
        ]

    keep_capabilities = 8  # PR_SET_KEEPCAPS
    kill_capability = 1 << 5  # CAP_KILL
    if libc.prctl(keep_capabilities, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot retain supervisor signal capability")
    os.setgroups([])
    os.setresgid(SUPERVISOR_UID, SUPERVISOR_UID, SUPERVISOR_UID)
    os.setresuid(SUPERVISOR_UID, SUPERVISOR_UID, SUPERVISOR_UID)
    header = CapabilityHeader(0x20080522, 0)  # Linux capability version 3, this process
    capabilities = (CapabilityData * 2)(CapabilityData(kill_capability, kill_capability, 0))
    if libc.capset(ctypes.byref(header), ctypes.byref(capabilities)) != 0:
        raise OSError(ctypes.get_errno(), "cannot restrict supervisor capabilities")
    if libc.prctl(keep_capabilities, 0, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot clear supervisor capability retention")


def signal_children(children: Mapping[str, subprocess.Popen], signum: int) -> None:
    for child in children.values():
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass


def stop_children(children: Mapping[str, subprocess.Popen]) -> None:
    signal_children(children, signal.SIGTERM)
    deadline = time.monotonic() + 20
    while any(child.poll() is None for child in children.values()):
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    # A descendant can survive its direct parent; finish any remaining group.
    signal_children(children, signal.SIGKILL)
    for child in children.values():
        child.wait()


def supervise(children: Mapping[str, subprocess.Popen], stopping: Callable[[], bool]) -> int:
    try:
        while not stopping():
            for role, child in children.items():
                if (status := child.poll()) is not None:
                    print(f"Essential hosted role {role} exited ({status})", file=sys.stderr)
                    return 1
            time.sleep(0.1)
        return 0
    finally:
        stop_children(children)


def readiness() -> int:
    client = build_opener(ProxyHandler({}))
    for port, path, expected in (
        (8899, "/health", 200),
        (8190, "/auth/context", 200),
        (8180, "/v1/models", 401),
    ):
        try:
            with client.open(f"http://127.0.0.1:{port}{path}", timeout=2) as response:
                status = response.status
        except HTTPError as error:
            status = error.code
            error.close()
        except OSError:
            return 1
        if status != expected:
            return 1
    return 0


def checked_role_environments():
    """Load and validate every role packet before starting any role."""
    common = {name: os.environ[name] for name in COMMON_KEYS | APPLICATION_FILEX_KEYS
              if name in os.environ}
    for name in (WINGMAN_EXECUTION, CHINA_LAW_SCHEDULE):
        if name in os.environ:
            common[name] = os.environ[name]
    common["SEMANTIER_FILEX_HOSTED_VFS"] = os.environ.get("SEMANTIER_FILEX_HOSTED_VFS", "0")
    common["SEMANTIER_IDENTITY_WEIXIN_PC_QR"] = os.environ.get("SEMANTIER_IDENTITY_WEIXIN_PC_QR", "0")
    verify_key = os.environ.get(VERIFY_KEY, "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", verify_key):
        raise ValueError("canonical Compose verification key required")
    roles = {}
    for role in ROLES:
        environment = role_environment(role, common, read_role_packet(role))
        if environment[VERIFY_KEY].lower() != verify_key:
            raise ValueError("hosted role verification key mismatch")
        roles[role] = environment
    return roles


def bootstrap_development_owner() -> int:
    """Fixed private operator child under the existing Identity UID/role packet."""
    verify_key = os.environ.get(VERIFY_KEY, "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", verify_key):
        raise ValueError("canonical Compose verification key required")
    common = {name: os.environ[name] for name in COMMON_KEYS if name in os.environ}
    environment = role_environment("identity", common, read_role_packet("identity"))
    if environment[VERIFY_KEY].lower() != verify_key:
        raise ValueError("hosted role verification key mismatch")
    uid = ROLES["identity"][0]
    result = subprocess.run(
        (sys.executable, "-m", "agents.development_owner_bootstrap"),
        cwd="/app", env=environment, close_fds=True, user=uid, group=uid,
        extra_groups=[], umask=0o077, check=False,
    )
    return result.returncode


def main() -> int:
    # Avoid echoing configuration values in startup errors.
    shutdown = False

    def request_shutdown(_signum, _frame):
        nonlocal shutdown
        shutdown = True

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)
    children = {}
    try:
        pending = checked_role_environments()
        for role, (uid, command) in ROLES.items():
            if shutdown:
                break
            env = pending.pop(role)
            if role in {"application", "inference"}:
                # Resolve the sole TLS-terminating peer in the canonical Compose
                # network. Docker may assign it a new address across deployments.
                env["FORWARDED_ALLOW_IPS"] = socket.gethostbyname("caddy")
            children[role] = subprocess.Popen(
                command, cwd="/app", stdin=subprocess.DEVNULL, env=env, close_fds=True,
                user=uid, group=uid, extra_groups=[], umask=0o077, process_group=0,
            )
            del env
            if role == "application":
                from agents.sessiondb_dev_handoff import APPLICATION_PID_FILE

                fd = os.open(APPLICATION_PID_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o444)
                with os.fdopen(fd, "w", encoding="ascii") as stream:
                    stream.write(f"{children[role].pid}\n")
        restrict_supervisor()
    except (OSError, ValueError):
        print("Hosted Runtime role startup failed", file=sys.stderr)
        stop_children(children)
        return 1
    return supervise(children, lambda: shutdown)


if __name__ == "__main__":
    if sys.argv[1:] == ["--readiness"]:
        raise SystemExit(readiness())
    if sys.argv[1:] == ["--bootstrap-development-owner"]:
        try:
            raise SystemExit(bootstrap_development_owner())
        except (OSError, ValueError):
            raise SystemExit("Protected DEVELOPMENT owner launcher refused") from None
    if sys.argv[1:] == ["--check-role-packets"]:
        try:
            checked_role_environments()
        except (OSError, ValueError):
            raise SystemExit("Hosted Runtime role packet verification failed") from None
        raise SystemExit(0)
    if sys.argv[1:]:
        raise SystemExit("unknown hosted Runtime option")
    raise SystemExit(main())

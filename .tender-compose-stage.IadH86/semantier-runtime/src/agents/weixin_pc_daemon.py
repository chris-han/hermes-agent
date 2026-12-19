"""Trusted container-side startup through agent-wechat's native process owner."""

import hashlib
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import tomllib


def ensure_native_daemon(*, executable: Path, executable_sha256: str,
                         server_config: Path, data_dir: Path, listen: str) -> None:
    """Start or recover the managed daemon using operator-provisioned inputs."""
    if any(not path.is_absolute() for path in (executable, server_config, data_dir)):
        raise ValueError("Absolute provisioned Weixin daemon paths are required")
    address, separator, port = listen.rpartition(":")
    if (not separator or not ipaddress.ip_address(address.strip("[]")).is_loopback
            or not port.isdecimal() or not 1 <= int(port) <= 65535):
        raise ValueError("A private Weixin daemon listener is required")
    if "networkListen" in tomllib.loads(server_config.read_text()):
        raise ValueError("An additional Weixin daemon listener is forbidden")
    with executable.open("rb") as binary:
        if hashlib.file_digest(binary, "sha256").hexdigest() != executable_sha256:
            raise PermissionError("Weixin daemon executable differs from the pinned build")

    try:
        result = subprocess.run(
            [str(executable), "--json", "--server-config", str(server_config),
             "--data-dir", str(data_dir), "--listen", listen, "daemon", "start"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=data_dir, env={"PATH": os.defpath}, timeout=60, check=True,
        )
        identity = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise RuntimeError("Managed Weixin daemon startup could not be verified") from None
    if (not isinstance(identity, dict) or not isinstance(identity.get("pid"), int)
            or identity["pid"] <= 0 or not identity.get("ownershipGeneration")
            or identity.get("state") != "ready" or not identity.get("serverId")
            or identity.get("dataDir") != str(data_dir.resolve())):
        raise RuntimeError("Managed Weixin daemon ownership could not be verified")

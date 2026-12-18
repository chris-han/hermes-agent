"""One-shot local Compose transport for the protected DEVELOPMENT Runtime."""

import os
from pathlib import Path
import socket
import stat
import struct
import sys

from agents.task_process_boundary import load_scoped_runtime_credentials, protect_scoped_runtime_process


_SOCKET = Path(f"/tmp/semantier-sessiondb-handoff-{os.geteuid()}/operator.sock")
_PEER = struct.Struct("3i")
APPLICATION_PID_FILE = Path("/tmp/semantier-application.pid")


def receive_local_credentials():
    """Accept credentials from the same-UID container operator before startup."""
    protect_scoped_runtime_process()
    _SOCKET.parent.mkdir(mode=0o700)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(_SOCKET))
            try:
                _SOCKET.chmod(0o600)
                listener.listen(1)
                listener.settimeout(60)
                peer, _ = listener.accept()
            finally:
                _SOCKET.unlink()
        with peer:
            pid, uid, _ = _PEER.unpack(
                peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _PEER.size)
            )
            if pid <= 0 or uid != os.geteuid():
                raise PermissionError("scoped Runtime credential operator identity mismatch")
            load_scoped_runtime_credentials(peer.detach())
    finally:
        _SOCKET.parent.rmdir()


def send_local_credentials(*, runtime_pid=1, packet=None):
    """Forward the operator's bounded stdin packet without logging its contents."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(15)
        peer.connect(str(_SOCKET))
        pid, uid, _ = _PEER.unpack(
            peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _PEER.size)
        )
        if pid != runtime_pid or uid != os.geteuid():
            raise PermissionError("scoped Runtime credential receiver identity mismatch")
        with peer.makefile("rb") as channel:
            if channel.readline(7) != b"READY\n":
                raise RuntimeError("protected Runtime credential receiver unavailable")
        limit = 256 * 1024
        payload = sys.stdin.buffer.read(limit + 1) if packet is None else packet
        if not isinstance(payload, bytes) or not payload or len(payload) > limit:
            raise ValueError("invalid scoped Runtime credential packet size")
        peer.sendall(payload)
        peer.shutdown(socket.SHUT_WR)


def supervised_application_pid():
    """Read the immutable in-container PID binding written by the supervisor."""
    fd = os.open(APPLICATION_PID_FILE, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o222:
            raise PermissionError("protected Application PID binding is not supervisor-owned")
        value = stream.read(17)
    if len(value) > 16 or not value.endswith(b"\n") or not value[:-1].isdigit() or int(value) <= 1:
        raise PermissionError("protected Application PID binding is invalid")
    return int(value)


if __name__ == "__main__":
    if sys.argv[1:] == ["--supervised"]:
        send_local_credentials(runtime_pid=supervised_application_pid())
    elif len(sys.argv) == 1:
        send_local_credentials()
    else:
        raise SystemExit("unknown credential handoff option")

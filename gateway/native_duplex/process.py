"""One supervised voice child, anonymous pipes and an exclusive per-user model lock."""
from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

from .assets import MODEL_ID
from .channel import receive, send


def worker_environment(catalog):
    system = str(catalog.system.parent)
    return {
        "SystemRoot": system,
        "WINDIR": system,
        "PATH": os.pathsep.join((str(catalog.sdk), str(catalog.system))),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }


class ModelLock:
    """Use the Gateway's OS lock directory. Asset upgrades do not grant a second slot."""

    def __init__(self):
        from gateway import status

        self.handle = None
        self.status = status
        self.path = status._get_scope_lock_path("local-voice", "amphionlive")

    def acquire(self) -> bool:
        if self.handle is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+", encoding="ascii")
        if not self.status._try_acquire_file_lock(stream):
            stream.close()
            return False
        self.handle = stream
        return True

    def close(self):
        if self.handle is not None:
            self.status._release_file_lock(self.handle)
            self.handle.close()
            self.handle = None


class NativeProcess:
    """Serialize requests even if an awaiting coroutine is cancelled mid-read."""

    def __init__(self, catalog):
        import psutil

        from hermes_cli.local_runtime.processes import spawn_server

        self.lock = threading.Lock()
        self.job_stopped = False
        self.proc, self.job = spawn_server(
            [str(catalog.python), "-I", "-B", "-S", "-u",
             str(Path(__file__).with_name("worker.py").resolve()), str(catalog.root), str(catalog.sdk)],
            env=worker_environment(catalog), cwd=str(catalog.system), close_fds=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            if self.job is None:
                raise RuntimeError("native worker needs process containment")
            p = psutil.Process(self.proc.pid)
            self.identity = (p.pid, p.create_time())
            if Path(p.exe()) != catalog.python:
                raise ValueError("worker image changed")
        except BaseException:
            self.close()
            raise

    @property
    def alive(self):
        return self.proc.poll() is None

    def request(self, command, block=b""):
        with self.lock:
            if not self.alive:
                raise EOFError("worker exited")
            send(self.proc.stdin, command, block)
            return receive(self.proc.stdout)

    def boot(self):
        expected = {"pid": self.identity[0], "model": MODEL_ID}
        try:
            answer, block = self.request({"op": "boot", **expected})
        except (EOFError, OSError):
            import logging
            import re

            if self.proc.wait(timeout=3) != 0:
                # The isolated entry emits just the exception class and source location.
                for row in self.proc.stderr.read(4096).splitlines():
                    if re.fullmatch(rb"[A-Za-z]+ [A-Za-z0-9_.-]+\.py [0-9]+", row):
                        logging.getLogger(__name__).warning("Voice bootstrap failed in %s", row.decode())
            raise
        from .warmup_evidence import validate_stages

        stages = validate_stages(answer.pop("stages", None))
        if (block or answer != {"op": "ready", **expected} or set(stages) != {"listen", "talk", "wave"}
                or any(rows[-1]["stage"] != "ready" for rows in stages.values())):
            raise ValueError("incorrect voice runtime")
        return stages

    def close(self):
        """The Gateway never looks up a child by PID in order to stop it."""
        graceful = False
        try:
            if self.alive and self.lock.acquire(timeout=2):
                try:
                    send(self.proc.stdin, {"op": "shutdown"})
                    self.proc.wait(timeout=5)
                    graceful = self.proc.returncode == 0
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
                finally:
                    self.lock.release()
        finally:
            # Only the Job created for this disposable, suspended child.
            if self.job is not None:
                running = self.alive
                self.job.close()
                self.proc.wait(timeout=5)
                self.job_stopped = running and not self.alive
            else:
                self.proc.wait(timeout=5)
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                stream.close()
        return graceful

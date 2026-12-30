"""Bind the selected native home for the lifetime of a Runtime call."""
from contextlib import contextmanager
import os
from pathlib import Path
import threading
import time
from typing import Iterator


@contextmanager
def bind_profile_home(home: Path | str) -> Iterator[None]:
    """Context-local only. A home never supplies an actor or authorizes IO."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(home)
    try:
        yield
    finally:
        reset_hermes_home_override(token)


@contextmanager
def bind_workspace_profile(home: Path | str, *, session_id: str | None = None,
                           prepared: bool = False) -> Iterator[None]:
    """Use the governed workspace owner for validation and child-process paths."""
    from runtime_paths import bind_workspace_env, bind_workspace_session_env, workspace_session_segment

    target = Path(home).expanduser().resolve()
    if session_id is None:
        binding = bind_workspace_env(target, prepared=prepared)
    else:
        segment = workspace_session_segment(target.name, session_id)
        if ":" in segment:
            raise PermissionError("Session does not belong to the active Workspace")
        binding = bind_workspace_session_env(target, session_id, prepared=prepared)
    with bind_profile_home(target), binding:
        yield


_WORKSPACE_BOOTSTRAP_LOCKS: dict[Path, threading.RLock] = {}
_WORKSPACE_BOOTSTRAP_LOCKS_GUARD = threading.Lock()
_WORKSPACE_BOOTSTRAP_LOCAL = threading.local()


@contextmanager
def _workspace_bootstrap_lock(runtime_root: Path):
    """Serialize one workspace transaction, including same-thread reentry.

    POSIX uses flock; Windows uses a byte-range lock. Unsupported platforms
    fail closed rather than silently dropping cross-process serialization.
    The lock file stays in place so waiters always lock the same inode.
    """
    root = runtime_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with _WORKSPACE_BOOTSTRAP_LOCKS_GUARD:
        lock = _WORKSPACE_BOOTSTRAP_LOCKS.setdefault(root, threading.RLock())
    with lock:
        held = getattr(_WORKSPACE_BOOTSTRAP_LOCAL, 'held', None)
        if held is None:
            held = _WORKSPACE_BOOTSTRAP_LOCAL.held = set()
        if root in held:
            yield
            return
        lock_path = root / '.semantier-bootstrap.lock'
        if os.name == 'posix':
            flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
            opened = os.fdopen(os.open(lock_path, flags, 0o666), 'a+b')
        else:
            opened = lock_path.open('a+b')
        with opened as handle:
            if os.name == 'posix':
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                runtime_uid = os.environ.get('SEMANTIER_WORKSPACE_RUNTIME_UID')
                if runtime_uid and os.fstat(handle.fileno()).st_uid == os.geteuid() and int(runtime_uid) != os.geteuid():
                    from agents.workspace_permissions import grant_runtime_file_fd
                    grant_runtime_file_fd(handle.fileno(), int(runtime_uid))
                def release() -> None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            elif os.name == 'nt':
                import errno
                import msvcrt
                if os.fstat(handle.fileno()).st_size == 0:
                    handle.write(b'0')
                    handle.flush()
                handle.seek(0)
                while True:
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                            raise
                        time.sleep(0.05)
                def release() -> None:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                raise RuntimeError('workspace bootstrap requires a supported process lock')
            held.add(root)
            try:
                yield
            finally:
                held.remove(root)
                release()

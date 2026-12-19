"""Atomic filesystem publication for a previously authorized native profile.

The caller must establish the owner, persist the staged identity, and perform
activation separately. A successful rename alone grants no execution authority.
"""

import ctypes
import errno
import os
from pathlib import Path

from agents.core_file_scope import reject_links


def publish_staged_profile(source: Path, target: Path, *, expected_identity: tuple[int, int]) -> None:
    """Publish once without replacing an existing profile; fail closed if unsupported."""
    source, target = Path(source), Path(target)
    reject_links(source)
    reject_links(target)
    try:
        stat = source.stat()
    except FileNotFoundError:
        # Recovery after publication is safe only for the exact directory the
        # caller recorded before rename. Missing or substituted targets fail.
        published = target.stat()
        if not target.is_dir() or (published.st_dev, published.st_ino) != expected_identity:
            raise PermissionError("published profile identity mismatch") from None
        return
    if not source.is_dir() or (stat.st_dev, stat.st_ino) != expected_identity:
        raise PermissionError("staged profile identity mismatch")
    if not target.parent.is_dir() or target.parent.stat().st_dev != stat.st_dev:
        raise ValueError("profile publication requires a same-filesystem namespace")

    libc = ctypes.CDLL(None, use_errno=True)
    try:
        rename = libc.renameat2
    except AttributeError as exc:
        raise OSError(errno.ENOTSUP, "atomic no-replace profile publication unavailable") from exc
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))
    reject_links(target)
    published = target.stat()
    if (published.st_dev, published.st_ino) != expected_identity:
        raise PermissionError("published profile identity mismatch")

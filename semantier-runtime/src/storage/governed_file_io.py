"""File primitives for the governed immutable publishers, not a store/authority owner.

All participating writers use stable sidecar locks. Readers never lock immutable
committed paths. Errors propagate; synchronization is never silently skipped.
"""
from __future__ import annotations

import os
import re
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path

from storage.filesystem_primitives import lock_fd, long_root


@contextmanager
def exclusive_file_lock(path: Path, *, wait: bool = True):
    # No truncation/unlink: replacing a sidecar could split the lock identity.
    # Python's descriptors are non-inheritable; close releases the OS lock even
    # when the body/cleanup raises. Windows locks byte zero, including beyond EOF.
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
    acquired = False
    try:
        if not lock_fd(descriptor, wait=wait):
            raise BlockingIOError("governed storage lock is held")
        acquired = True
        yield
    finally:
        try:
            if acquired:
                if os.name == 'nt':
                    import msvcrt
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    # Preserve explicit POSIX scope release even if fork copied
                    # this open file description; close alone would not do so.
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def sync_directory(path: Path) -> None:
    """Request OS synchronization; never equate this with tested power-loss survival.

    Win32 requires a writable directory handle and BACKUP_SEMANTICS. A read-only
    handle fails FlushFileBuffers with access denied even when opening succeeds.
    Unsupported filesystem/access behavior is an error, not a weaker fallback.
    """
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                      ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.FlushFileBuffers.argtypes = [wintypes.HANDLE]
        kernel.FlushFileBuffers.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        # GENERIC_WRITE, FILE_SHARE_READ|WRITE|DELETE, OPEN_EXISTING,
        # FILE_FLAG_BACKUP_SEMANTICS. This is not a volume/admin flush.
        handle = kernel.CreateFileW(str(long_root(path.absolute())), 0x40000000, 7, None, 3, 0x02000000, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not kernel.FlushFileBuffers(handle):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            if not kernel.CloseHandle(handle):
                raise ctypes.WinError(ctypes.get_last_error())
    else:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def open_windows_entry(path: Path, *, directory: bool, allow_flush: bool = False) -> int:
    """Return a non-inheritable CRT descriptor for this exact local object."""
    import _winapi
    import ctypes
    import msvcrt
    import stat
    from ctypes import wintypes

    expected = os.fspath(long_root(path))
    # OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT and FILE_FLAG_BACKUP_SEMANTICS.
    # Never share deletion. Publication directories also need a writable
    # handle for sync_directory. Files themselves never share writes.
    share = 3 if directory and allow_flush else 1
    handle = _winapi.CreateFile(expected, _winapi.GENERIC_READ, share, 0, 3, 0x02200000, 0)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except OSError:
        _winapi.CloseHandle(handle)
        raise
    try:
        info = os.fstat(fd)
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise OSError("redirected workspace entry")
        required = stat.S_ISDIR if directory else stat.S_ISREG
        if not required(info.st_mode):
            raise OSError("unexpected workspace entry type")
        # The normalized name on the handle also rules out DOS short names.
        final_name = ctypes.WinDLL("kernel32", use_last_error=True).GetFinalPathNameByHandleW
        final_name.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
        final_name.restype = wintypes.DWORD
        result = ctypes.create_unicode_buffer(len(expected.encode("utf-16-le")) // 2 + 1)
        count = final_name(handle, result, len(result), 0)
        if not count or count >= len(result) or result.value != expected:
            raise OSError("workspace entry identity changed")
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def pinned_windows_directory(root: Path, parts, *, create=False, allow_flush=False):
    """Pin the local workspace and every child directory for one bounded operation."""
    if not root.is_absolute() or not re.fullmatch("[A-Za-z]:", root.drive) or root.parent == root:
        raise OSError("local workspace required")
    if any(not part or part in {".", ".."} or "/" in part or "\\" in part or ":" in part
           for part in parts):
        raise OSError("invalid workspace entry")
    with ExitStack() as stack:
        current = long_root(root)
        fd = open_windows_entry(current, directory=True, allow_flush=allow_flush)
        stack.callback(os.close, fd)
        for part in parts:
            child = current / part
            if create:
                try:
                    child.mkdir(mode=0o700)
                except FileExistsError:
                    pass
            fd = open_windows_entry(child, directory=True, allow_flush=allow_flush)
            stack.callback(os.close, fd)
            if create:
                sync_directory(current)
            current = child
        yield fd, current


def clean_publication_temps(target: Path) -> None:
    """Reap only this publisher's exact UUID staging names while its lock is held.

    A killed process may leave uncommitted bytes. Never promote them, follow a
    symlink, or touch the stable lock file/another publisher's staging names.
    """
    pattern = re.compile(re.escape("." + target.name + ".") + r"[0-9a-f]{32}\.tmp\Z")
    for entry in target.parent.iterdir():
        if not pattern.fullmatch(entry.name):
            continue
        if entry.is_symlink() or (os.name == 'nt' and entry.is_junction()):
            raise ValueError("governed publication temporary must not be a symlink")
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()

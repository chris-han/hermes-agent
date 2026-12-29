"""One bounded original Desktop process witness for the incumbent Gateway launch.

The launch marker is not authority. Only a real retained/query-only process
object in the same installed package, matching its declared Desktop entry
image, can be offered to native caller verification. A foreign/independent
Gateway launch remains unchanged and has no native protected authority.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
from threading import Lock
import xml.etree.ElementTree as ET

ORIGINAL_PROCESS_ENV = "HERMES_NATIVE_ORIGINAL_PROCESS_HANDLE"
_QUERY_WAIT = 0x1000 | 0x100000
_WAIT_TIMEOUT = 258
_MORE_DATA = 122


def _deny():
    raise PermissionError("NATIVE_ORIGINAL_LAUNCH_UNAVAILABLE")


# Official Electron fuse-wire V1 format:
# https://github.com/electron/fuses/blob/v2.1.3/src/constants.ts
# https://github.com/electron/fuses/blob/v2.1.3/src/config.ts
_FUSE_SENTINEL = b"dL7pKGdnNz796PbbjQWNKmHXBZaB9tsX"
_FUSE_CHUNK = 4 * 1024 * 1024


def _visible_desktop_entry(root, manifest):
    """Resolve the sole visible GUI entry; generated hidden CLI aliases remain."""
    document = ET.parse(manifest).getroot()
    entries = []
    for app in document.iter():
        if app.tag.rsplit("}", 1)[-1] != "Application" or app.get("EntryPoint") != "Windows.FullTrustApplication":
            continue
        path = app.get("Executable")
        visual = [child for child in app if child.tag.rsplit("}", 1)[-1] == "VisualElements"]
        if not path or len(visual) != 1 or visual[0].get("AppListEntry", "").lower() not in ("", "default"):
            continue
        # Appx paths use Windows separators. Reject aliases or path traversal
        # rather than trying to resolve a different module or package.
        parts = path.replace("\\", "/").split("/")
        if any(part in ("", ".", "..") or ":" in part for part in parts):
            _deny()
        target = root.joinpath(*parts).resolve(strict=True)
        if not target.is_relative_to(root) or not target.is_file():
            _deny()
        entries.append(target)
    if len(entries) != 1:
        _deny()
    return entries[0]


def _require_native_main_fuses(image):
    """Fail closed only for the optional protected native capability.

    Fuses must already be qualified and code-signed by the normal package owner.
    Do not flip a fuse, change the application's startup or require every
    ordinary GUI/CLI user to pass this optional native authority boundary.
    """
    offsets = set()
    with image.open("rb") as handle:
        size = image.stat().st_size
        overlap = len(_FUSE_SENTINEL) - 1
        for offset in range(0, size, _FUSE_CHUNK):
            handle.seek(offset)
            data = handle.read(_FUSE_CHUNK + overlap)
            p = data.find(_FUSE_SENTINEL)
            while p >= 0:
                offsets.add(offset + p)
                if len(offsets) > 1:
                    _deny()
                p = data.find(_FUSE_SENTINEL, p + 1)
        if len(offsets) != 1:
            _deny()
        handle.seek(next(iter(offsets)) + len(_FUSE_SENTINEL))
        header = handle.read(2)
        if len(header) != 2 or header[0] != 1 or not 6 <= header[1] <= 9:
            _deny()
        wire = handle.read(header[1])
        if len(wire) != header[1] or any(value not in b"01r" for value in wire):
            _deny()
    # No arbitrary Node startup or inspector code; integrity validated app
    # source only. The host owner must qualify compatibility before packaging.
    if any(wire[i] not in b"0r" for i in (0, 2, 3)) or any(wire[i] != ord("1") for i in (4, 5)):
        raise PermissionError("NATIVE_ORIGINAL_PACKAGE_FUSES_UNQUALIFIED")


@dataclass(frozen=True)
class _InstalledOriginalImage:
    package: str
    executable: Path
    file_identity: tuple[int, int, int, int, int]


class _Windows:
    def __init__(self):
        if os.name != "nt":
            _deny()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.current = kernel.GetCurrentProcess
        self.current.restype = wintypes.HANDLE
        self.open = kernel.OpenProcess
        self.open.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.open.restype = wintypes.HANDLE
        self.pid = kernel.GetProcessId
        self.pid.argtypes = [wintypes.HANDLE]
        self.pid.restype = wintypes.DWORD
        self.wait = kernel.WaitForSingleObject
        self.wait.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self.wait.restype = wintypes.DWORD
        self.close = kernel.CloseHandle
        self.close.argtypes = [wintypes.HANDLE]
        self.close.restype = wintypes.BOOL
        self.duplicate = kernel.DuplicateHandle
        self.duplicate.argtypes = [wintypes.HANDLE, wintypes.HANDLE, wintypes.HANDLE,
                                   ctypes.POINTER(wintypes.HANDLE), wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.duplicate.restype = wintypes.BOOL
        self.image = kernel.QueryFullProcessImageNameW
        self.image.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        self.image.restype = wintypes.BOOL
        self.package = kernel.GetPackageFullName
        self.package.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR]
        self.package.restype = wintypes.LONG
        self.package_path = kernel.GetPackagePathByFullName
        self.package_path.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR]
        self.package_path.restype = wintypes.LONG

    @staticmethod
    def sized_text(function, first):
        length = wintypes.DWORD(0)
        if function(first, ctypes.byref(length), None) != _MORE_DATA or not 1 < length.value <= 32768:
            _deny()
        out = ctypes.create_unicode_buffer(length.value)
        if function(first, ctypes.byref(length), out) != 0 or not out.value:
            _deny()
        return out.value

    def installed_image(self, handle):
        if not handle or not self.pid(handle) or self.wait(handle, 0) != _WAIT_TIMEOUT:
            _deny()
        package = self.sized_text(self.package, handle)
        current = self.sized_text(self.package, self.current())
        if package != current:
            _deny()
        root = Path(self.sized_text(self.package_path, package)).resolve(strict=True)
        manifest = root / "AppxManifest.xml"
        if manifest.is_symlink() or not manifest.is_file():
            _deny()
        executable = _visible_desktop_entry(root, manifest)
        size = wintypes.DWORD(32768)
        out = ctypes.create_unicode_buffer(size.value)
        if not self.image(handle, 0, out, ctypes.byref(size)):
            _deny()
        if Path(out.value).resolve(strict=True) != executable or self.wait(handle, 0) != _WAIT_TIMEOUT:
            _deny()
        stat = executable.stat()
        return _InstalledOriginalImage(package, executable,
            (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))

    def private_duplicate(self, handle):
        own = self.current()
        duplicate = wintypes.HANDLE()
        if not self.duplicate(own, handle, own, ctypes.byref(duplicate), _QUERY_WAIT, False, 0):
            _deny()
        return duplicate.value


class OriginalLaunchHandle:
    """Actual Windows HANDLE retained from the independently observed launcher."""
    def __init__(self, windows, handle):
        self._windows = windows
        self._handle = windows.private_duplicate(handle)
        self._lock = Lock()
        try:
            self._image = windows.installed_image(self._handle)
            _require_native_main_fuses(self._image.executable)
            if windows.installed_image(self._handle) != self._image:
                _deny()
        except BaseException:
            self.close()
            raise

    @property
    def package(self):
        return self._image.package

    def current_handle(self):
        with self._lock:
            if not self._handle or self._windows.installed_image(self._handle) != self._image:
                _deny()
            return self._handle

    @contextmanager
    def inherit_for_gateway(self):
        """Explicit one HANDLE; no inherited turn/credential/stdio context."""
        with self._lock:
            handle = self._handle
            if not handle or self._windows.installed_image(handle) != self._image:
                _deny()
            os.set_handle_inheritable(handle, True)
            try:
                startup = subprocess.STARTUPINFO()
                startup.lpAttributeList = {"handle_list": [handle]}
                yield handle, startup
            finally:
                os.set_handle_inheritable(handle, False)

    def close(self):
        with self._lock:
            handle, self._handle = self._handle, None
            if handle:
                self._windows.close(handle)


def capture_original_desktop_parent():
    """CLI ensure's actual OS parent, not a requested PID/SID/pipe opener."""
    try:
        win = _Windows()
        pid = os.getppid()
        handle = win.open(_QUERY_WAIT, False, pid)
        if not handle:
            return None
        try:
            if win.pid(handle) != pid or win.wait(handle, 0) != _WAIT_TIMEOUT:
                return None
            return OriginalLaunchHandle(win, handle)
        finally:
            win.close(handle)
    except (AttributeError, OSError, ValueError, PermissionError, ET.ParseError):
        return None


def accept_inherited_original(value):
    """Gateway run consumes the actual inherited handle before dotenv loading.

    The numeric marker alone is never a grant; an invalid process or package
    fails closed, and even a valid witness still requires active RPC caller,
    independently observed window and cryptographic registration.
    """
    if type(value) is not str or not value.isdecimal() or len(value) > 20:
        return None
    handle = int(value)
    if handle <= 0:
        return None
    try:
        win = _Windows()
        win.installed_image(handle)
        result = OriginalLaunchHandle(win, handle)
        win.close(handle)  # Only after verifying the actual intended process object.
        return result
    except (AttributeError, OSError, ValueError, PermissionError, ET.ParseError):
        return None

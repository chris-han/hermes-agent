"""In-process local transport for one existing Gateway owner.

This is not a dispatcher of model or plugin requests. The incumbent owner
supplies its bounded control-message handler only after signed-actor and
original-window setup are available. Missing setup leaves no endpoint.
"""
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import secrets
from threading import Lock

from gateway.native_original_launch import OriginalLaunchHandle

_LIMIT = 65536
_ERROR_ACCESS_DENIED = 5
_ERROR_INVALID_PARAMETER = 87
_ERROR_INSUFFICIENT_BUFFER = 122


class NativeRpcTransport:
    """Keep the DLL callback alive until the exact auto-listen interface stops."""

    def __init__(self, *, original, dll, trusted_dispatch, cancel_pending):
        if (os.name != "nt" or type(original) is not OriginalLaunchHandle
                or not callable(trusted_dispatch) or not callable(cancel_pending)):
            raise PermissionError("NATIVE_RPC_TRANSPORT_UNAVAILABLE")
        path = Path(dll)
        if (not path.is_absolute() or path.is_symlink() or not path.is_file()
                or path.name != "native_protected_rpc_server.dll"):
            raise PermissionError("NATIVE_RPC_TRANSPORT_UNAVAILABLE")
        # DLL path must be chosen by the trusted packaged startup owner, never
        # a request, config profile, user-installed plugin, or search path.
        self._dll = ctypes.WinDLL(str(path), winmode=0x00000100 | 0x00000800)
        self._cancel = cancel_pending
        self._lock = Lock()
        self._open = False
        self._endpoint = "st-protected-" + secrets.token_hex(16)
        dispatch_type = ctypes.WINFUNCTYPE(wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                          ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))

        def dispatch(request, length, response, capacity, size):
            if (not request or not response or not size or not 0 < length <= _LIMIT
                    or not 0 < capacity <= _LIMIT):
                return _ERROR_INVALID_PARAMETER
            size[0] = 0
            try:
                with self._lock:
                    if not self._open:
                        return _ERROR_ACCESS_DENIED
                original.current_handle()
                output = trusted_dispatch(ctypes.string_at(request, length))
                original.current_handle()
                if type(output) is not bytes or len(output) > capacity:
                    return _ERROR_INSUFFICIENT_BUFFER
                if output:
                    ctypes.memmove(response, output, len(output))
                size[0] = len(output)
                return 0
            except Exception:
                # Generic bounded transport error: never expose input, approval,
                # credential values, or plugin/provider exceptions via RPC.
                return _ERROR_ACCESS_DENIED

        self._callback = dispatch_type(dispatch)
        start = self._dll.native_rpc_start
        start.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, dispatch_type]
        start.restype = wintypes.DWORD
        self._stop = self._dll.native_rpc_stop
        self._stop.argtypes = []
        self._stop.restype = wintypes.DWORD
        with self._lock:
            self._open = True
        if start(original.current_handle(), self._endpoint, self._callback) != 0:
            with self._lock:
                self._open = False
            raise PermissionError("NATIVE_RPC_TRANSPORT_UNAVAILABLE")

    @property
    def endpoint(self):
        with self._lock:
            if not self._open:
                raise PermissionError("NATIVE_RPC_TRANSPORT_UNAVAILABLE")
            return self._endpoint

    def close(self):
        with self._lock:
            if not self._open:
                return
            self._open = False
        # Cancellation originates in the actual incumbent operation owner.
        # Unregister waits for active interface calls; no callback can survive
        # a successful close, and failed close retains the DLL/callback.
        try:
            self._cancel()
        finally:
            if self._stop() != 0:
                raise RuntimeError("NATIVE_RPC_TRANSPORT_STOP_UNCONFIRMED")

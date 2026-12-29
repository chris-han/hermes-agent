"""One signed native dialog approval, bound to the exact existing registration.

No route, model tool, session cookie, desktop device proof or pipe opener can
sign this challenge. Trusted startup must supply the independent original-main
registration and current installed/source selection provider.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import secrets
from threading import Lock
import time
from weakref import WeakKeyDictionary

from agents.governed_tool_context import resolve_authenticated_tool_context
from agents.native_main_identity import NativeMainIdentityAuthority
from agents.native_protected_operation import NativeOperationSelection


def _deny():
    raise PermissionError("NATIVE_PROTECTED_GESTURE_UNAVAILABLE")


@dataclass(frozen=True, repr=False)
class _Challenge:
    context: object
    selection: NativeOperationSelection
    message: bytes
    expiry: float


class NativeGestureProofAuthority:
    """Registered main's cryptographic gesture receipt; one challenge/consume."""

    def __init__(self, identity, current_selection, current_native_window):
        if (type(identity) is not NativeMainIdentityAuthority or not callable(current_selection)
                or not callable(current_native_window)):
            _deny()
        self._identity = identity
        self._selection = current_selection
        self._window = current_native_window
        self._pending = WeakKeyDictionary()
        self._approved = WeakKeyDictionary()
        self._lock = Lock()

    def _current(self, handle, context, selection):
        if (context is None or resolve_authenticated_tool_context() is not context
                or type(selection) is not NativeOperationSelection or not selection.valid()
                or selection.subject() != (context.user_id, context.workspace_id, context.organization_id)):
            _deny()
        self._identity.require_current(handle, context, selection.session_id)
        observed = self._selection(context, selection.session_id, selection.plugin_id, selection.operation)
        if type(observed) is not NativeOperationSelection or observed != selection:
            _deny()
        window = self._window(handle, context, selection)
        if type(window) is not NativeOperationSelection or window != selection:
            _deny()
        self._identity.require_current(handle, context, selection.session_id)
        return observed

    def prepare(self, handle, selection):
        context = resolve_authenticated_tool_context()
        self._current(handle, context, selection)
        expires = datetime.now(timezone.utc) + timedelta(seconds=30)
        message = b"semantier.native-main.gesture.v1\x00" + json.dumps({
            "action": "allow_once", "session": selection.session_id, "operation": selection.operation,
            "selection": selection.digest(), "expires": expires.isoformat(), "nonce": secrets.token_hex(32),
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        with self._lock:
            if handle in self._pending or handle in self._approved:
                _deny()
            self._pending[handle] = _Challenge(context, selection, message, time.monotonic() + 30)
        return message

    def admit(self, handle, signature):
        with self._lock:
            challenge = self._pending.pop(handle, None)
        if challenge is None or time.monotonic() >= challenge.expiry:
            _deny()
        self._current(handle, challenge.context, challenge.selection)
        self._identity.verify_bound_gesture(handle, challenge.context, challenge.selection.session_id,
                                            challenge.message, signature)
        self._current(handle, challenge.context, challenge.selection)
        with self._lock:
            if time.monotonic() >= challenge.expiry or handle in self._approved:
                _deny()
            self._approved[handle] = challenge

    def consume_once(self, handle, run):
        with self._lock:
            challenge = self._approved.pop(handle, None)
        if challenge is None or time.monotonic() >= challenge.expiry or not callable(run):
            _deny()

        def observed():
            return self._current(handle, challenge.context, challenge.selection)

        observed()
        return run(handle, observed)

    def cancel(self, handle):
        with self._lock:
            self._pending.pop(handle, None)
            self._approved.pop(handle, None)

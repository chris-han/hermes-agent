"""Short, two-phase proof of the original native window at the actual send.

The original active Work permit stays with its one existing registrar. A second
authenticated native call can supply only a fresh signature over this exact
pending challenge; it cannot dispatch, change source, or create another Work.
No static RPC callback, additional queue, credential or durable authority.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import re
import secrets
from threading import Event, Lock
import time
from weakref import WeakKeyDictionary

from agents.governed_tool_context import resolve_authenticated_tool_context
from agents.native_main_identity import NativeMainIdentityAuthority
from agents.native_protected_operation import NativeOperationSelection


def _deny():
    raise PermissionError("NATIVE_LAST_SEND_PROOF_UNAVAILABLE")


@dataclass(repr=False)
class _Pending:
    context: object
    selection: NativeOperationSelection
    permit: str
    challenge: bytes
    deadline: float
    event: Event = field(default_factory=Event)
    admitted: bool = False


class NativeLastSendProofAuthority:
    """Only trusted startup's registered original-native transport can poll/sign."""

    def __init__(self, identity, *, current_selection, current_native_window, timeout_seconds=5):
        if (type(identity) is not NativeMainIdentityAuthority or not callable(current_selection)
                or not callable(current_native_window) or type(timeout_seconds) is not int
                or not 1 <= timeout_seconds <= 10):
            _deny()
        self._identity = identity
        self._selection = current_selection
        self._window = current_native_window
        self._timeout = timeout_seconds
        self._pending = WeakKeyDictionary()
        self._lock = Lock()

    def _current(self, handle, context, selection):
        if (context is None or resolve_authenticated_tool_context() is not context
                or type(selection) is not NativeOperationSelection or not selection.valid()
                or selection.subject() != (context.user_id, context.workspace_id, context.organization_id)):
            _deny()
        self._identity.require_current(handle, context, selection.session_id)
        observed = self._selection(context, selection.session_id, selection.plugin_id, selection.operation)
        window = self._window(handle, context, selection)
        if (type(observed) is not NativeOperationSelection or observed != selection
                or type(window) is not NativeOperationSelection or window != selection):
            _deny()
        self._identity.require_current(handle, context, selection.session_id)

    def authorize(self, handle, context, selection, permit):
        """Called by the original handler exactly before consuming its durable permit."""
        if type(permit) is not str or not re.fullmatch(r"[a-f0-9]{64}", permit):
            _deny()
        self._current(handle, context, selection)
        expires = datetime.now(timezone.utc) + timedelta(seconds=self._timeout)
        challenge = b"semantier.native-main.gesture.v1\x00" + json.dumps({
            "action": "last_send", "session": selection.session_id,
            "operation": selection.operation, "selection": selection.digest(),
            "permit": permit, "nonce": secrets.token_hex(32), "expires": expires.isoformat(),
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        record = _Pending(context, selection, permit, challenge, time.monotonic() + self._timeout)
        with self._lock:
            if handle in self._pending:
                _deny()
            self._pending[handle] = record
        try:
            if not record.event.wait(max(0, record.deadline - time.monotonic())):
                _deny()
            with self._lock:
                if self._pending.get(handle) is not record or not record.admitted or time.monotonic() >= record.deadline:
                    _deny()
            self._current(handle, context, selection)
            return record.deadline
        finally:
            with self._lock:
                if self._pending.get(handle) is record:
                    self._pending.pop(handle, None)

    def pending_challenge(self, handle, context):
        """Trusted original-main native transport only, never a renderer/model tool."""
        with self._lock:
            record = self._pending.get(handle)
            if record is None:
                return None
            if record.admitted or time.monotonic() >= record.deadline:
                _deny()
        self._current(handle, context, record.selection)
        if context.session_token_hash != record.context.session_token_hash:
            _deny()
        return record.challenge

    def submit(self, handle, context, signature):
        with self._lock:
            record = self._pending.get(handle)
            if record is None or record.admitted or time.monotonic() >= record.deadline:
                _deny()
        try:
            self._current(handle, context, record.selection)
            if context.session_token_hash != record.context.session_token_hash:
                _deny()
            self._identity.verify_bound_gesture(handle, context, record.selection.session_id,
                                                record.challenge, signature)
            self._current(handle, context, record.selection)
            with self._lock:
                if self._pending.get(handle) is not record or record.admitted or time.monotonic() >= record.deadline:
                    _deny()
                record.admitted = True
                record.event.set()
        except Exception:
            self.cancel(handle)
            raise

    def cancel(self, handle):
        """Original-window owner cancellation/revocation; never dispatches."""
        with self._lock:
            record = self._pending.pop(handle, None)
            if record is not None:
                record.event.set()

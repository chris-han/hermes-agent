"""One selected native operation over an already authenticated local exchange.

The incumbent startup owner resolves the actual original-window registration,
signed actor, installed release and observed selection. This object is not a
route, registry, credential source, or registration mechanism. The transport
must authenticate the immediate original native process before every call.
"""
from base64 import b64decode, b64encode
import json
from threading import Lock

from agents.auth_session import RequestContext
from agents.governed_tool_context import bind_authenticated_tool_context
from agents.native_gesture_proof import NativeGestureProofAuthority
from agents.native_last_send_proof import NativeLastSendProofAuthority
from agents.native_main_identity import NativeMainIdentityAuthority
from agents.native_protected_operation import NativeOperationSelection, NativeProtectedOperations


def _deny():
    raise PermissionError("NATIVE_PROTECTED_SESSION_UNAVAILABLE")


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        _deny()
    return result


def _signature(value):
    if type(value) is not str or not 12 <= len(value) <= 108:
        _deny()
    try:
        result = b64decode(value, validate=True)
    except ValueError:
        _deny()
    if not 8 <= len(result) <= 80:
        _deny()
    return result


def _encode(value):
    data = json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    if len(data) > 65536:
        _deny()
    return data


class NativeProtectedSession:
    """One actual occurrence, selected by trusted startup; no arbitrary IDs or args."""

    def __init__(self, *, context, selection, identity, gestures, final_proof, compose):
        if (type(context) is not RequestContext or not context.authenticated
                or type(selection) is not NativeOperationSelection or not selection.valid()
                or selection.subject() != (context.user_id, context.workspace_id, context.organization_id)
                or type(identity) is not NativeMainIdentityAuthority
                or type(gestures) is not NativeGestureProofAuthority
                or type(final_proof) is not NativeLastSendProofAuthority or not callable(compose)):
            _deny()
        self._context = context
        self._selection = selection
        self._identity = identity
        self._gestures = gestures
        self._proof = final_proof
        self._compose = compose
        self._lock = Lock()
        self._state = "new"
        self._pending = None
        self._handle = None

    def close(self):
        with self._lock:
            self._state = "closed"
            pending, live = self._pending, self._handle
            self._pending = self._handle = None
        if pending is not None:
            self._identity.close(pending)
        if live is not None:
            self._proof.cancel(live)
            self._gestures.cancel(live)
            self._identity.close(live)

    def exchange(self, request):
        if type(request) is not bytes or not 1 <= len(request) <= 65536:
            _deny()
        try:
            data = json.loads(request, object_pairs_hook=_unique)
        except (ValueError, UnicodeError):
            _deny()
        if type(data) is not dict or type(data.get("step")) is not str:
            _deny()
        step = data["step"]
        fields = {"step", "signature"} if step in ("identity", "invoke", "last_send") else {"step"}
        if set(data) != fields:
            _deny()
        with bind_authenticated_tool_context(self._context):
            if step == "cancel":
                self.close()
                return _encode({"status": "CLOSED"})
            if step == "begin":
                with self._lock:
                    if self._state != "new":
                        _deny()
                    self._pending, challenge = self._identity.begin(self._context, self._selection.session_id)
                    self._state = "pending"
                return _encode({"challenge": b64encode(challenge).decode("ascii")})
            if step == "identity":
                signature = _signature(data["signature"])
                with self._lock:
                    if self._state != "pending":
                        _deny()
                    self._handle = self._identity.admit(self._pending, signature, self._context,
                                                       self._selection.session_id)
                    self._pending = None
                    self._state = "authenticated"
                return _encode({"status": "AUTHENTICATED"})
            if step == "prepare":
                with self._lock:
                    if self._state != "authenticated":
                        _deny()
                    challenge = self._gestures.prepare(self._handle, self._selection)
                    self._state = "prepared"
                return _encode({"challenge": b64encode(challenge).decode("ascii")})
            if step == "invoke":
                signature = _signature(data["signature"])
                with self._lock:
                    if self._state != "prepared":
                        _deny()
                    handle = self._handle
                    # One attempt. A wrong signature, cancellation or unknown
                    # result can never re-enter the handler on this occurrence.
                    self._state = "invoking"
                try:
                    self._gestures.admit(handle, signature)
                    owner = self._compose()
                    if type(owner) is not NativeProtectedOperations:
                        _deny()
                    result = owner.invoke_once(handle=handle, selection=self._selection)
                    # The plugin result is only returned to this trusted native
                    # consumer, never a model/preload/renderer. Failure to encode
                    # remains unresolved; it cannot authorize a repeat.
                    return _encode({"status": "RETURNED", "result": result})
                finally:
                    self.close()
            if step in ("poll_last_send", "last_send"):
                with self._lock:
                    # Concurrent transport threads may deliver the first poll
                    # before the already queued original invoke. Reading an
                    # empty challenge cannot grant permission or start Work.
                    if step == "poll_last_send" and self._state == "prepared":
                        return _encode({"challenge": None})
                    if self._state != "invoking":
                        _deny()
                    handle = self._handle
                if step == "poll_last_send":
                    challenge = self._proof.pending_challenge(handle, self._context)
                    return _encode({"challenge": b64encode(challenge).decode("ascii") if challenge else None})
                self._proof.submit(handle, self._context, _signature(data["signature"]))
                return _encode({"status": "ACCEPTED"})
        _deny()

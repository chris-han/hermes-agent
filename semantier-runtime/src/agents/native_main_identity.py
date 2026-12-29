"""Authenticate a previously provisioned Desktop main instance, independently of an action.

The server composes the read-only registration lookup. It must resolve exactly one
original window/launch for the signed turn, enforce revocation, and issue a new
registration ID upon readmission. No client field selects a key. Private keys and
durable registration stay with the external provisioning owner. No lookup is
installed by default. Handles are process-local and cannot approve an effect.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import re
import secrets
from threading import Lock
import time
from weakref import WeakKeyDictionary

from agents import auth_db, auth_session
from agents.governed_tool_context import resolve_authenticated_tool_context
from agents.model_gateway.managed_device_proof import _verify_message


def _deny():
    raise PermissionError("NATIVE_MAIN_IDENTITY_UNAVAILABLE")


@dataclass(frozen=True, slots=True, repr=False)
class NativeMainRegistration:
    issuer: str
    principal_kind: str
    registration_id: str
    device_id: str
    launch_id: str
    window_binding: str
    user_id: str
    workspace_id: str
    organization_id: str
    public_key_pem: str
    key_fingerprint: str
    valid_until: datetime


class _Handle:
    """Opaque identity inside the original Runtime process."""
    __slots__ = ("__weakref__",)


@dataclass(frozen=True, slots=True, repr=False)
class _Binding:
    registration: NativeMainRegistration
    session_id: str
    token_hash: str


@dataclass(frozen=True, slots=True, repr=False)
class _Challenge:
    binding: _Binding
    message: bytes
    expires_at: datetime
    deadline: float


class NativeMainIdentityAuthority:
    def __init__(self, current_registration=None):
        # Trusted startup dependency. It must distinguish the original Desktop main
        # from other processes of the same user, device, publisher and package.
        self._lookup = current_registration
        self._pending = WeakKeyDictionary()
        self._live = WeakKeyDictionary()
        self._lock = Lock()

    def _current(self, context, session_id):
        if (self._lookup is None or type(context) is not auth_session.RequestContext
                or not context.authenticated or resolve_authenticated_tool_context() is not context
                or not context.session_token_hash or type(context.session_issued_at) is not int
                or not 0 <= auth_session.session_issue_time() - context.session_issued_at < auth_session.session_cookie_max_age()
                or auth_db.is_session_revoked(context.session_token_hash)
                or not isinstance(session_id, str) or not 0 < len(session_id) <= 200):
            _deny()
        item = self._lookup(context, session_id)
        if (type(item) is not NativeMainRegistration or item.principal_kind != "windows-desktop-main"
                or (item.user_id, item.workspace_id, item.organization_id) !=
                   (context.user_id, context.workspace_id, context.organization_id)
                or not all(type(s) is str and 0 < len(s) <= 256 for s in (
                    item.issuer, item.registration_id, item.device_id, item.launch_id, item.window_binding,
                    item.user_id, item.workspace_id, item.organization_id))
                or type(item.public_key_pem) is not str or not 0 < len(item.public_key_pem) <= 2048
                or type(item.key_fingerprint) is not str or not re.fullmatch("[0-9a-f]{64}", item.key_fingerprint)
                or type(item.valid_until) is not datetime or item.valid_until.utcoffset() != timedelta(0)
                or item.valid_until <= datetime.now(timezone.utc)):
            _deny()
        return _Binding(item, session_id, context.session_token_hash)

    def begin(self, context, session_id):
        current = self._current(context, session_id)
        item = current.registration
        expiry = min(item.valid_until, datetime.now(timezone.utc) + timedelta(seconds=30))
        message = b"semantier.native-main.identity.v1\x00" + json.dumps({
            "issuer": item.issuer, "registration": item.registration_id,
            "device": item.device_id, "launch": item.launch_id, "window": item.window_binding,
            "user": item.user_id, "organization": item.organization_id, "workspace": item.workspace_id,
            "session": session_id, "fingerprint": item.key_fingerprint, "expires": expiry.isoformat(),
            "nonce": secrets.token_hex(32),
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        handle = _Handle()
        with self._lock:
            self._pending[handle] = _Challenge(current, message, expiry, time.monotonic() + 30)
        return handle, message

    @staticmethod
    def _same_session(binding, context, session_id):
        original = binding.registration
        if (type(context) is not auth_session.RequestContext or resolve_authenticated_tool_context() is not context
                or session_id != binding.session_id or context.session_token_hash != binding.token_hash
                or (context.user_id, context.workspace_id, context.organization_id) !=
                   (original.user_id, original.workspace_id, original.organization_id)):
            _deny()

    def admit(self, pending, signature, context, session_id):
        with self._lock:
            challenge = self._pending.get(pending) if type(pending) is _Handle else None
        if challenge is None:
            _deny()
        self._same_session(challenge.binding, context, session_id)
        item = challenge.binding.registration
        try:
            fingerprint = _verify_message(item.public_key_pem, signature, challenge.message)
        except (TypeError, ValueError):
            raise PermissionError("NATIVE_MAIN_IDENTITY_UNAVAILABLE") from None
        if fingerprint != item.key_fingerprint:
            _deny()
        try:
            current = self._current(context, session_id)
        except Exception:
            self.close(pending)
            raise
        with self._lock:
            if self._pending.pop(pending, None) is not challenge:
                _deny()
            if (current != challenge.binding or datetime.now(timezone.utc) >= challenge.expires_at
                    or time.monotonic() >= challenge.deadline):
                _deny()
            handle = _Handle()
            self._live[handle] = current
            return handle

    def require_current(self, handle, context, session_id):
        with self._lock:
            binding = self._live.get(handle) if type(handle) is _Handle else None
        if binding is None:
            _deny()
        self._same_session(binding, context, session_id)
        try:
            current = self._current(context, session_id)
        except Exception:
            self.close(handle)
            raise
        with self._lock:
            if self._live.get(handle) is not binding:
                _deny()
            if current != binding:
                self._live.pop(handle, None)
                _deny()

    def verify_bound_gesture(self, handle, context, session_id, message, signature):
        """Verify the original registered launch, never a caller-selected key."""
        self.require_current(handle, context, session_id)
        if (type(message) is not bytes or not message.startswith(b"semantier.native-main.gesture.v1\x00")
                or len(message) > 4096):
            _deny()
        with self._lock:
            binding = self._live.get(handle)
        if binding is None:
            _deny()
        registered = binding.registration
        try:
            actual = _verify_message(registered.public_key_pem, signature, message)
        except (ValueError, TypeError):
            _deny()
        if actual != registered.key_fingerprint:
            _deny()
        self.require_current(handle, context, session_id)

    def close(self, handle):
        if type(handle) is _Handle:
            with self._lock:
                self._pending.pop(handle, None)
                self._live.pop(handle, None)

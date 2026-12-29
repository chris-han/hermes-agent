"""Generic in-process protected native operation edge.

A verified plugin registration and an authenticated native-main handle are
necessary but not approval. The independently provisioned original-window
provider must supply a live, exact selection and consume the actual operator
choice once. This module cannot register a window, issue a gesture, grant a
plugin an operation, or perform an external effect by itself.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
from threading import Lock, get_ident
import time
from types import MappingProxyType

from agents import auth_db, auth_session
from agents.governed_tool_context import resolve_authenticated_tool_context
from agents.native_main_identity import NativeMainIdentityAuthority
from agents.temporal_resolution import parse_aware_utc


_ID = re.compile(r"[A-Za-z0-9_.:/-]{1,256}")
_SHA = re.compile(r"[0-9a-f]{64}")
_REF = re.compile(r"[0-9a-f]{40,64}")
_WORK = re.compile(r"[A-Za-z0-9_-]{1,100}")
_current_invocation = ContextVar("native_protected_operation", default=None)
_current_hosted_receipt = ContextVar("native_hosted_work_receipt", default=None)


def _deny():
    raise PermissionError("NATIVE_PROTECTED_OPERATION_UNAVAILABLE")


def _match(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def _valid_generation(value):
    """Keep opaque registration IDs and the install lock's exact UTC generation."""
    if _match(_ID, value):
        return True
    if type(value) is not str or len(value) not in (25, 32) or not value.endswith("+00:00"):
        return False
    instant = parse_aware_utc(value)
    return instant is not None and instant.isoformat() == value


def require_signed_native_actor(context, expected_subject):
    if (
        type(context) is not auth_session.RequestContext
        or not context.authenticated
        or context.membership_status != "active"
        or not context.session_token_hash
        or type(context.session_issued_at) is not int
        or not 0 <= auth_session.session_issue_time() - context.session_issued_at < auth_session.session_cookie_max_age()
        or resolve_authenticated_tool_context() is not context
        or auth_db.is_session_revoked(context.session_token_hash)
        or expected_subject != (context.user_id, context.workspace_id, context.organization_id)
    ):
        _deny()
    # Each fence needs a fresh account and its current membership from the
    # same read. The full organization view would reload the user and derive
    # unrelated catalog and presentation data several times per proof.
    from agents.gateway_identity import _resolve_current_membership, get_user_record

    user = get_user_record(context.user_id)
    if not user:
        _deny()
    member = _resolve_current_membership(user)
    if (
        user.get("disabled")
        or user.get("status", "active") != "active"
        or user.get("workspace_id") != context.workspace_id
        or user.get("workspace_slug") != context.workspace_slug
        or member.get("organization_id") != context.organization_id
        or member.get("membership_status") != "active"
        or not context.member_role
        or member.get("member_role") != context.member_role
    ):
        _deny()


@dataclass(frozen=True, slots=True, repr=False)
class NativeOperationSelection:
    """Opaque exact operation metadata; no content, credentials or authority."""

    user_id: str
    workspace_id: str
    organization_id: str
    session_id: str
    plugin_id: str
    release_version: str
    package_ref: str
    content_hash: str
    generation: str
    operation: str
    work_ref: str
    selection_hash: str
    request_hash: str

    def valid(self):
        return (
            all(_match(_ID, value) for value in (
                self.user_id, self.workspace_id, self.organization_id, self.session_id,
                self.plugin_id, self.release_version, self.operation,
            ))
            and _valid_generation(self.generation)
            and _match(_WORK, self.work_ref)
            and _match(_REF, self.package_ref)
            and all(_match(_SHA, value) for value in (
                self.content_hash, self.selection_hash, self.request_hash,
            ))
        )

    def registration_key(self):
        return (self.plugin_id, self.release_version, self.package_ref, self.content_hash, self.operation)

    def subject(self):
        return (self.user_id, self.workspace_id, self.organization_id)

    def digest(self):
        if not self.valid():
            _deny()
        return sha256(json.dumps([
            self.subject(), self.session_id, self.registration_key(), self.generation,
            self.work_ref, self.selection_hash, self.request_hash,
        ], ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True, repr=False)
class NativeReceiptContract:
    """Installed-package-owned deterministic transition; host retains persistence."""

    namespace: str
    starts: object
    transition: object
    terminal: object
    lease_seconds: int = 180

    def valid(self):
        return (_match(_ID, self.namespace) and type(self.lease_seconds) is int
                and 30 <= self.lease_seconds <= 720) and all(
            callable(value) for value in (self.starts, self.transition, self.terminal)
        )


@dataclass(frozen=True, slots=True, repr=False)
class RegisteredNativeOperation:
    handler: object
    receipt: NativeReceiptContract | None = None
    credentials: object = None

    def valid(self):
        return callable(self.handler) and (
            self.receipt is None or type(self.receipt) is NativeReceiptContract and self.receipt.valid()
        )


class ActiveNativeOperation:
    """Opaque process-local handle; constructing a lookalike conveys no authority."""

    __slots__ = ()


class NativeProtectedOperations:
    """Compose only at trusted startup; there is no default provider or grant.

    ``current_selection`` resolves the current signed actor's installed release,
    declared native operation and exact source through incumbent owners; it must
    not echo proposed request fields. ``gestures`` independently observes the
    original native window and invokes its callback only on one actual choice.
    The handler mapping is populated from independently verified installed
    release descriptors, not a request or model-supplied callback.
    """

    def __init__(self, identity, *, current_selection=None, gestures=None, handlers=None, last_send_proof=None,
                 hosted_handoff=None):
        if type(identity) is not NativeMainIdentityAuthority:
            raise TypeError("trusted native identity owner required")
        self._identity = identity
        self._current_selection = current_selection
        self._gestures = gestures
        self._last_send_proof = last_send_proof
        if last_send_proof is not None:
            from agents.native_last_send_proof import NativeLastSendProofAuthority
            if type(last_send_proof) is not NativeLastSendProofAuthority:
                _deny()
        if hosted_handoff is not None:
            from agents.native_hosted_handoff import HostedNativeWorkHandoff
            if type(hosted_handoff) is not HostedNativeWorkHandoff or last_send_proof is None:
                _deny()
        self._hosted_handoff = hosted_handoff
        self._handlers = MappingProxyType(dict(handlers or {}))
        self._active = {}
        self._lock = Lock()

    def require_active(self, operation):
        """Every protected Work/dispatch edge checks this actual registrar instance."""
        with self._lock:
            record = self._active.get(operation) if type(operation) is ActiveNativeOperation else None
        if record is None:
            _deny()
        selection, guard, _ = record
        guard()
        with self._lock:
            if self._active.get(operation) is not record:
                _deny()
        return selection

    def reserve_dispatch(self, operation, digest):
        # A durable reservation is not a permission. Do not enter Identity
        # while the Work row is locked; actual send revalidates all owners.
        if not _match(_SHA, digest):
            _deny()
        with self._lock:
            record = self._active.get(operation)
            if record is None or record[2]["thread"] != get_ident() or record[2]["reserved"] is not None:
                _deny()
            record[2]["reserved"] = digest

    def consume_dispatch(self, operation, digest):
        self.require_active(operation)
        if not _match(_SHA, digest):
            _deny()
        with self._lock:
            record = self._active.get(operation)
            if (record is None or record[2]["reserved"] != digest or record[2]["sent"]
                    or record[2]["proof_started"]):
                _deny()
            # Retain exactly one attempt even if native proof fails/times out.
            record[2]["proof_started"] = True
        handoff = self._hosted_handoff
        if handoff is not None:
            handoff.require_reserved(record[0], digest)
        proof_deadline = None
        if self._last_send_proof is not None:
            proof_deadline = self._last_send_proof.authorize(
                record[2]["original"], record[2]["context"], record[0], digest)
        self.require_active(operation)
        if handoff is not None:
            # User's original-window proof is fresh. Consume the same remote
            # Work handoff exactly once, never on uncertain/replayed response.
            handoff.consume(record[0], digest)
            self.require_active(operation)
        # Network/Hosted receipt confirmation must not extend the original
        # window's bounded final-send proof. A consumed but expired handoff
        # remains uncertain/reconcile-only; never dispatch or reauthorize it.
        if proof_deadline is not None and time.monotonic() >= proof_deadline:
            _deny()
        with self._lock:
            if self._active.get(operation) is not record or record[2]["sent"]:
                _deny()
            record[2]["sent"] = True

    def receipt_contract(self, operation):
        selection = self.require_active(operation)
        item = self._handlers.get(selection.registration_key())
        if type(item) is not RegisteredNativeOperation or not item.valid() or item.receipt is None:
            _deny()
        return item.receipt

    def credential_issuer(self, operation):
        selection = self.require_active(operation)
        item = self._handlers.get(selection.registration_key())
        if type(item) is not RegisteredNativeOperation or not item.valid() or item.credentials is None:
            _deny()
        return item.credentials

    def _actor(self, context, selection):
        require_signed_native_actor(context, selection.subject())

    def invoke_once(self, *, handle, selection):
        if (
            type(selection) is not NativeOperationSelection
            or not selection.valid()
            or not callable(self._current_selection)
            or self._gestures is None
            or _current_invocation.get() is not None
            or _current_hosted_receipt.get() is not None
        ):
            _deny()
        registration = self._handlers.get(selection.registration_key())
        if type(registration) is not RegisteredNativeOperation or not registration.valid():
            _deny()
        actor = resolve_authenticated_tool_context()
        thread = get_ident()
        open_for_call, used, completed, result = True, False, False, None

        def current():
            if not open_for_call or get_ident() != thread:
                _deny()
            self._actor(actor, selection)
            self._identity.require_current(handle, actor, selection.session_id)
            actual = self._current_selection(actor, selection.session_id, selection.plugin_id, selection.operation)
            if type(actual) is not NativeOperationSelection or actual != selection:
                _deny()
            self._identity.require_current(handle, actor, selection.session_id)
            self._actor(actor, selection)

        current()

        def consume(original, observe):
            nonlocal used, completed, result
            if original is not handle or not open_for_call or used or get_ident() != thread or not callable(observe):
                _deny()
            used = True

            def guard():
                current()
                actual = observe()
                if type(actual) is not NativeOperationSelection or actual != selection:
                    _deny()
                current()

            guard()
            # No caller-owned executor or observation is admitted here. Only
            # the trusted verified-release handler receives this live capability.
            active = ActiveNativeOperation()
            with self._lock:
                self._active[active] = (selection, guard, {"reserved": None, "sent": False, "thread": get_ident(),
                                                       "proof_started": False, "original": handle, "context": actor})
            token = _current_invocation.set((self, active))
            try:
                if self._hosted_handoff is not None:
                    handoff = self._hosted_handoff
                    handoff.require_reserved(selection, handoff.permit_digest)
                    self.reserve_dispatch(active, handoff.permit_digest)
                result = registration.handler(active)
                self.require_active(active)
                if self._hosted_handoff is not None:
                    with self._lock:
                        record = self._active.get(active)
                        if record is None or not record[2]["sent"]:
                            _deny()
                # Readback/reconciliation without a write permit has no
                # dispatch. Still require the original-window proof at return.
                if self._last_send_proof is not None:
                    with self._lock:
                        record = self._active.get(active)
                        read_only_completion = record is not None and record[2]["reserved"] is None
                    if read_only_completion:
                        readback = sha256(("native-readback:" + selection.digest()).encode("ascii")).hexdigest()
                        self._last_send_proof.authorize(handle, actor, selection, readback)
                        self.require_active(active)
                completed = True
            finally:
                _current_invocation.reset(token)
                with self._lock:
                    self._active.pop(active, None)

        try:
            self._gestures.consume_once(handle, consume)
        finally:
            open_for_call = False
        if not completed:
            _deny()
        return result


def require_current_native_operation(active=None):
    """The incumbent Work owner consumes only the original registrar's active handle."""
    bound = _current_invocation.get()
    if bound is None or (active is not None and bound[1] is not active):
        _deny()
    registrar, handle = bound
    return registrar.require_active(handle)


@dataclass(repr=False)
class _HostedReceiptOccurrence:
    selection: NativeOperationSelection
    turn: object
    receipt: NativeReceiptContract
    context: object
    owner_thread: int
    retained_digest: str | None = None


def _hosted_receipt(active=None):
    record = _current_hosted_receipt.get()
    if (type(record) is not _HostedReceiptOccurrence
            or (active is not None and active is not record) or record.owner_thread != get_ident()
            or resolve_authenticated_tool_context() is not record.context):
        _deny()
    return record


@contextmanager
def bind_hosted_native_work_receipt(*, context, selected, turn, current_turn, current_selection,
                                    authoritative_observer):
    """Existing signed Hosted owner may retain a *Work reservation only*.

    This narrow scope cannot issue credentials, admit a native main, consume a
    dispatch or execute a package handler. The installed plugin's existing
    deterministic receipt contract is selected through the current host;
    physical effects still need the separately proven original native window.
    """
    from agents.native_hosted_turn import HostedNativeTurnAnchor
    from agents.native_installed_registration import bind_installed_native_registration

    if (_current_invocation.get() is not None or _current_hosted_receipt.get() is not None
            or type(selected) is not NativeOperationSelection or not selected.valid()
            or type(turn) is not HostedNativeTurnAnchor or selected.session_id != turn.canonical_session_id
            or not all(callable(fn) for fn in (current_turn, current_selection, authoritative_observer))):
        _deny()
    def current():
        require_signed_native_actor(context, selected.subject())
        if current_turn() != turn or current_selection(context, selected.session_id,
                                                       selected.plugin_id, selected.operation) != selected:
            _deny()
        require_signed_native_actor(context, selected.subject())

    current()
    registration = bind_installed_native_registration(selected, authoritative_observer, None)
    receipt = registration.registration.receipt
    if type(receipt) is not NativeReceiptContract or not receipt.valid():
        _deny()

    # One synchronous signed Hosted command. The factory independently verifies
    # the installed selection; nested Work helpers only check occurrence
    # identity, never re-enter unrelated storage while a Work row is locked.
    # A successful acknowledgment is fenced by a fresh read of every owner.
    record = _HostedReceiptOccurrence(selected, turn, receipt, context, get_ident())
    token = _current_hosted_receipt.set(record)
    try:
        yield record
        _hosted_receipt(record)
        registration.require_current()
        current()
    finally:
        _current_hosted_receipt.reset(token)


def current_native_receipt_contract(active=None):
    bound = _current_invocation.get()
    if bound is not None:
        if active is not None and bound[1] is not active:
            _deny()
        return bound[0].receipt_contract(bound[1])
    return _hosted_receipt(active).receipt


def native_work_receipt_only(active=None):
    if _current_hosted_receipt.get() is None:
        return False
    _hosted_receipt(active)
    return True


def hosted_work_binding(active):
    record = _hosted_receipt(active)
    raw = json.dumps(asdict(record.turn), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return record.selection.digest(), sha256(raw).hexdigest()


def retain_native_work_reservation(active, digest):
    """Reserve persisted receipt state without conferring physical permission."""
    if _current_hosted_receipt.get() is None:
        return reserve_current_native_dispatch(active, digest)
    # Called inside the incumbent Work row transaction. The surrounding
    # retain checks full hosted scope before/after that transaction. Do not
    # resolve Identity, SessionDB or installed-release locks while holding it.
    record = _current_hosted_receipt.get()
    if (type(record) is not _HostedReceiptOccurrence or record is not active
            or record.owner_thread != get_ident() or not _match(_SHA, digest)
            or record.retained_digest is not None):
        _deny()
    record.retained_digest = digest


PROTECTED_NATIVE_WORK_KIND = "protected_native_operation.v1"


def require_protected_native_work(context, work_id, title, work_input, *, active=None):
    """Bind the existing Work identity to the currently admitted exact request."""
    selection = (_hosted_receipt(active).selection if _current_hosted_receipt.get() is not None
                 else require_current_native_operation(active))
    if (
        resolve_authenticated_tool_context() is not context
        or selection.subject() != (context.user_id, context.workspace_id, context.organization_id)
        or selection.work_ref != work_id
        or type(work_input) is not dict
        or work_input.get("kind") != PROTECTED_NATIVE_WORK_KIND
        or work_input.get("plugin_id") != selection.plugin_id
        or type(title) is not str
    ):
        _deny()
    try:
        raw = json.dumps({"title": title, "input": work_input}, sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError):
        _deny()
    if len(raw) > 32768 or sha256(raw).hexdigest() != selection.request_hash:
        _deny()
    return selection


def reserve_current_native_dispatch(active, digest):
    bound = _current_invocation.get()
    if bound is None or bound[1] is not active:
        _deny()
    bound[0].reserve_dispatch(active, digest)


def consume_current_native_dispatch(active, digest):
    bound = _current_invocation.get()
    if bound is None or bound[1] is not active:
        _deny()
    bound[0].consume_dispatch(active, digest)


def current_native_credential_issuer(active):
    bound = _current_invocation.get()
    if bound is None or bound[1] is not active:
        _deny()
    return bound[0].credential_issuer(active)

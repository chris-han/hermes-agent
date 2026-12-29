"""Narrow existing Work reservation bridge; no user token or effect authority.

Only the trusted original native startup owner may compose this object with
the current actual NativeProtectedOperations occurrence. The transport
callbacks must use the incumbent signed Hosted Work owner. A remote receipt
never substitutes for the local original-window final-send proof.
"""
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import re

from agents.native_hosted_turn import HostedNativeTurnAnchor
from agents.native_protected_operation import NativeOperationSelection


def _deny():
    raise PermissionError("NATIVE_HOSTED_HANDOFF_UNAVAILABLE")


@dataclass(frozen=True, repr=False)
class HostedNativeWorkHandoff:
    selection: NativeOperationSelection
    turn: HostedNativeTurnAnchor
    permit_digest: str
    observe_reserved: object = field(repr=False)
    consume_reserved: object = field(repr=False)

    def __post_init__(self):
        if (type(self.selection) is not NativeOperationSelection or not self.selection.valid()
                or type(self.turn) is not HostedNativeTurnAnchor
                or self.selection.session_id != self.turn.canonical_session_id
                or type(self.permit_digest) is not str or not re.fullmatch(r"[a-f0-9]{64}", self.permit_digest)
                or not callable(self.observe_reserved) or not callable(self.consume_reserved)):
            _deny()

    def _expected(self, state):
        value = json.dumps(asdict(self.turn), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        return {"state":state, "permit_digest":self.permit_digest,
                "selection":self.selection.digest(), "turn":sha256(value).hexdigest()}

    def require_reserved(self, selection, digest):
        if (selection != self.selection or digest != self.permit_digest
                or self.observe_reserved() != self._expected("reserved")):
            _deny()

    def consume(self, selection, digest):
        if selection != self.selection or digest != self.permit_digest:
            _deny()
        # The signed Hosted consumer performs the exact reserved-state compare
        # and consume atomically, so a second non-atomic observe is redundant.
        # This one request must never be retried after an unclear outcome.
        # The existing Hosted Work row remembers the single handoff.
        result = self.consume_reserved(digest)
        if result != {"status":"HANDOFF_CONSUMED","dispatch":False,
                      "hosted_handoff":self._expected("consumed")}:
            _deny()

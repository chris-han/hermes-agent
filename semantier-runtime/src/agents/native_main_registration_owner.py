"""Read-only registration projection of the incumbent trusted launch owner.

A launch observer is an explicit startup dependency. It must hold the original
launch object and obtain its public key through the launcher-owned private
bootstrap before any request path is admitted. This is not a key-registration
RPC, a device ticket, a pipe-opener observation, or an additional durable store.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from agents.native_main_identity import NativeMainIdentityAuthority, NativeMainRegistration


@dataclass(frozen=True, repr=False)
class TrustedLaunchObservation:
    original_launch: object
    registration_id: str
    issuer: str
    device_id: str
    launch_id: str
    window_binding: str
    subject: tuple[str, str, str]
    session_id: str
    public_key_pem: str
    valid_until: datetime


class NativeMainRegistrationOwner:
    """Use the one real launcher observation; no public register/mutate API."""

    def __init__(self, *, original_launch, observe_current):
        if original_launch is None or not callable(observe_current):
            raise ValueError("TRUSTED_ORIGINAL_LAUNCH_REQUIRED")
        self._launch = original_launch
        self._observe = observe_current
        self._identity = NativeMainIdentityAuthority(self.current)

    def current(self, context, session_id):
        try:
            actual = self._observe(self._launch, context, session_id)
            if (type(actual) is not TrustedLaunchObservation or actual.original_launch is not self._launch
                    or actual.subject != (context.user_id, context.workspace_id, context.organization_id)
                    or actual.session_id != session_id or type(actual.valid_until) is not datetime
                    or actual.valid_until.utcoffset() != timedelta(0)
                    or actual.valid_until <= datetime.now(timezone.utc)
                    or not all(type(x) is str and 0 < len(x) <= 256 and x.isprintable() for x in (
                        actual.registration_id, actual.issuer, actual.device_id, actual.launch_id,
                        actual.window_binding, actual.session_id, *actual.subject))
                    or type(actual.public_key_pem) is not str or len(actual.public_key_pem) > 2048):
                return None
            public = serialization.load_pem_public_key(actual.public_key_pem.encode("ascii"))
            if not isinstance(public, ec.EllipticCurvePublicKey) or not isinstance(public.curve, ec.SECP256R1):
                return None
            der = public.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
            return NativeMainRegistration(
                issuer=actual.issuer, principal_kind="windows-desktop-main",
                registration_id=actual.registration_id, device_id=actual.device_id, launch_id=actual.launch_id,
                window_binding=actual.window_binding, user_id=actual.subject[0],
                workspace_id=actual.subject[1], organization_id=actual.subject[2],
                public_key_pem=actual.public_key_pem, key_fingerprint=sha256(der).hexdigest(),
                valid_until=actual.valid_until,
            )
        except (TypeError, ValueError, AttributeError, OSError, UnicodeError):
            return None

    def identity(self):
        """The existing challenge/admission authority, not another registry."""
        return self._identity

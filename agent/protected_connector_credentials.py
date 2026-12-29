"""Generic protected connector credentials in the existing encrypted Vault.

Operation registrations supply approved provider-specific validators/issuers.
The actual original-window operation, current exact account binding and provider
registration are resolved by the incumbent trusted host. No generic secret
getter, secondary store, user-supplied transport or live fallback exists here.
"""
from copy import deepcopy
from dataclasses import dataclass
import re
from threading import get_ident
import uuid

from agent.vault_store import VAULT_KINDS, VaultStore


_KIND = "protected_native_connector_pair"
_REV = re.compile(r"native_pair_[a-f0-9]{32}")


def _deny():
    raise PermissionError("PROTECTED_CONNECTOR_CREDENTIAL_UNAVAILABLE")


@dataclass(frozen=True, repr=False)
class NativeCredentialObservation:
    partition: dict
    revision: str | None
    provider_context: object


@dataclass(frozen=True, repr=False)
class NativeCredentialEdit:
    action: str
    pair: dict | None = None


@dataclass(frozen=True, repr=False)
class RegisteredConnectorIssuer:
    validate_pair: object
    issue: object
    settings_operation: str | None = None

    def valid(self):
        return (callable(self.validate_pair) and callable(self.issue)
                and (self.settings_operation is None or
                     type(self.settings_operation) is str and bool(self.settings_operation)))


class ProtectedConnectorCredentials:
    """Startup-owned adapter; reuse Vault's encrypted records, locks and atomic write."""

    def __init__(self, vault, *, current_binding, settings_observation=None):
        if type(vault) is not VaultStore or _KIND in VAULT_KINDS or not callable(current_binding):
            raise TypeError("Protected connector's incumbent Vault owner required")
        self._vault = vault
        self._current_binding = current_binding
        self._settings_observation = settings_observation

    @staticmethod
    def _issuer(active):
        from agents.native_protected_operation import current_native_credential_issuer

        issuer = current_native_credential_issuer(active)
        if type(issuer) is not RegisteredConnectorIssuer or not issuer.valid():
            _deny()
        return issuer

    def _binding(self, active):
        from agents.native_protected_operation import require_current_native_operation

        selection = require_current_native_operation(active)
        actual = self._current_binding(active)
        if type(actual) is not NativeCredentialObservation or type(actual.partition) is not dict:
            _deny()
        p = actual.partition
        if (p.get("actor"), p.get("workspace"), p.get("organization")) != selection.subject():
            _deny()
        if (p.get("adapter"), p.get("version"), p.get("package_ref"), p.get("tree"), p.get("generation")) != (
            selection.plugin_id, selection.release_version, selection.package_ref, selection.content_hash, selection.generation,
        ):
            _deny()
        if (p.get("profile") != "default" or not p.get("connection")
                or not isinstance(p.get("entry"), str) or not re.fullmatch("[a-f0-9]{64}", p["entry"])
                or any(type(k) is not str or type(v) is not str or not 0 < len(v) <= 512
                       or not v.isprintable() for k, v in p.items())
                or len(p) > 32 or (actual.revision is not None and
                       (type(actual.revision) is not str or not _REV.fullmatch(actual.revision)))):
            _deny()
        require_current_native_operation(active)
        return selection, NativeCredentialObservation(deepcopy(p), actual.revision, actual.provider_context)

    @staticmethod
    def _matches(records, partition):
        return [row for row in records if row.get("kind") == _KIND and row.get("scope") == partition]

    def current_pair(self, active, partition, revision, *, issue=False):
        """Only the exact active provider can request a token; never return raw fields."""
        try:
            selection, original = self._binding(active)
            issuer = self._issuer(active)
            thread = get_ident()
            if partition != original.partition or revision != original.revision or not revision or type(issue) is not bool:
                _deny()

            def binding_current():
                if get_ident() != thread or self._binding(active) != (selection, original) or self._issuer(active) is not issuer:
                    _deny()

            def read_pair():
                with self._vault._official_locked(original.partition):
                    rows = self._matches(self._vault._read_all(), original.partition)
                    if len(rows) != 1 or rows[0].get("id") != revision or type(rows[0].get("pair")) is not dict:
                        _deny()
                    pair = deepcopy(rows[0]["pair"])
                if issuer.validate_pair(pair, original.provider_context) is not True:
                    _deny()
                return pair

            pair = read_pair()
            binding_current()
            if not issue:
                return None

            def last_send():
                binding_current()
                if read_pair() != pair:
                    _deny()
                binding_current()

            last_send()
            result = issuer.issue(pair, original.provider_context, last_send)
            last_send()
            return result
        except Exception:
            # Credential/transport failures must not leak underlying secret data.
            # The registered domain issuer may return a reduced diagnostic as data.
            raise PermissionError("PROTECTED_CONNECTOR_CREDENTIAL_UNAVAILABLE") from None

    def edit_current(self, active):
        """One genuine native Settings interaction; not a caller-supplied credential."""
        try:
            selection, original = self._binding(active)
            issuer = self._issuer(active)
            if self._settings_observation is None or selection.operation != issuer.settings_operation:
                _deny()
            edit = self._settings_observation(active)
            if type(edit) is not NativeCredentialEdit or edit.action not in ("set", "clear"):
                _deny()
            if (edit.action == "set" and (type(edit.pair) is not dict or
                    issuer.validate_pair(edit.pair, original.provider_context) is not True)) or (
                    edit.action == "clear" and edit.pair is not None):
                _deny()
            partition = original.partition
            with self._vault._official_locked(partition):
                records = self._vault._read_all()
                prior = self._matches(records, partition)
                if len(prior) > 1 or bool(prior) != bool(original.revision) or (
                        prior and prior[0].get("id") != original.revision):
                    _deny()
            if self._binding(active) != (selection, original) or self._issuer(active) is not issuer:
                _deny()
            # Do not hold the encrypted store lock while the live native owner
            # rechecks, or while a real settings interaction can cancel.
            with self._vault._official_locked(partition):
                if records != self._vault._read_all():
                    _deny()
                if prior:
                    records.remove(prior[0])
                if edit.action == "clear":
                    if prior:
                        self._vault._write_official(records, partition["profile"])
                    result = {"status": "unset", "revision": None}
                else:
                    revision = "native_pair_" + uuid.uuid4().hex
                    records.append({"kind": _KIND, "id": revision, "scope": partition, "pair": deepcopy(edit.pair)})
                    self._vault._write_official(records, partition["profile"])
                    result = {"status": "set", "revision": revision}
            # If native context changes after the durable edit, do not expose
            # a stale success. Existing encrypted evidence is not rolled back.
            live, observed = self._binding(active)
            if live != selection or observed.partition != partition or self._issuer(active) is not issuer:
                _deny()
            return result
        except Exception:
            raise PermissionError("PROTECTED_CONNECTOR_CREDENTIAL_UNAVAILABLE") from None

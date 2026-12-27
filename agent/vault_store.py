"""Local encrypted vault for browser autofill secrets.

Profile-scoped, model-blind credential store. Metadata (kind, label, origin,
timestamps) lives alongside an encrypted secret payload; the payload is
encrypted at rest with a locally generated Fernet key. The model only ever
sees opaque handles + metadata — secret values are resolved server-side by
the browser fill path and never enter tool results, logs, or the session DB.

Design notes:
- Follows the repo's "default frictionless, 0600 files OK" policy: the key
  file and vault file are created 0600 under ``<HERMES_HOME>/vault/``.
- Ported design (opaque-handle vault fill) from Merit-Systems/OpenInstinct
  (MIT): lib/manager/server/secret-store.ts + vault services.
- Three item kinds: ``login`` (password-only secret), ``payment`` (card fields) and
  ``address``; ``PAYMENT_FIELDS`` / ``ADDRESS_FIELDS`` are the canonical payload names.
"""

from __future__ import annotations

import json
import os
import re
import stat
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from hermes_constants import get_hermes_home
from utils import atomic_write_bytes

VAULT_KINDS = ("login", "payment", "address")

LOGIN_IDENTIFIER_TYPES = ("email", "phone", "username")

# Canonical secret-payload fields per non-login kind. Each maps to the WHATWG autocomplete token the
# browser fill targets (agent/vault_login_classifier.py); the Desktop Add dialog and `hermes vault add`
# both write these names, so the fill never has to guess a user's ad-hoc field naming.
PAYMENT_FIELDS = {
    "card_number": "cc-number", "cardholder_name": "cc-name", "exp_month": "cc-exp-month",
    "exp_year": "cc-exp-year", "cvc": "cc-csc", "billing_postal_code": "postal-code",
}
ADDRESS_FIELDS = {
    "address_line1": "address-line1", "address_line2": "address-line2", "city": "address-level2",
    "state": "address-level1", "postal_code": "postal-code", "country": "country-name",
}
REQUIRED_FIELDS = {"payment": ("card_number", "exp_month", "exp_year", "cvc"),
                   "address": ("address_line1", "city", "postal_code", "country")}

_DEFAULT_PORTS = {"http": 80, "https": 443}

_LOCK = threading.Lock()

# fcntl is Unix-only; Windows locks a byte range with msvcrt (same shape as tools/skill_usage.py).
msvcrt = None
try:
    import fcntl
except ImportError:  # pragma: no cover - platform-specific fallback
    fcntl = None
    with suppress(ImportError):
        import msvcrt


class VaultError(Exception):
    """Vault failure that is safe to surface (never contains secret values)."""


_OTP_ALGOS = {"SHA1": "sha1", "SHA256": "sha256", "SHA512": "sha512"}


def normalize_otp_secret(value: str) -> str:
    """Accept a raw base32 seed or an ``otpauth://totp/...`` URI. Returns the canonical stored form:
    the bare uppercase base32 seed, followed by ``|digits|period|algo`` ONLY when the URI departs from
    the RFC 6238 defaults (6 / 30 / SHA1), so a plain seed stays a plain seed. Non-default parameters
    are honoured, not dropped: an 8-digit or 60-second authenticator would otherwise get wrong codes."""
    value = (value or "").strip()
    if not value:
        return ""
    digits, period, algo = 6, 30, "SHA1"
    if value.lower().startswith("otpauth://"):
        from urllib.parse import parse_qs, urlparse
        parsed = urlparse(value)
        if parsed.netloc.lower() != "totp":
            raise VaultError("only otpauth://totp links are supported (counter-based HOTP is not)")
        qs = {k.lower(): v[0] for k, v in parse_qs(parsed.query).items()}
        value = qs.get("secret", "")
        try:
            digits = int(qs.get("digits", digits))
            period = int(qs.get("period", period))
        except ValueError:
            raise VaultError("otpauth:// digits/period must be integers")
        algo = qs.get("algorithm", algo).upper().replace("-", "")
        if digits not in (6, 7, 8) or period <= 0 or algo not in _OTP_ALGOS:
            raise VaultError("unsupported otpauth:// parameters (digits 6-8, period > 0, SHA1/SHA256/SHA512)")
    seed = re.sub(r"[\s-]", "", value).upper().rstrip("=")
    if not seed or re.search(r"[^A-Z2-7]", seed):
        raise VaultError("authenticator key must be a base32 secret or an otpauth:// URI")
    if (digits, period, algo) == (6, 30, "SHA1"):
        return seed
    return f"{seed}|{digits}|{period}|{algo}"


def totp_now(seed: str, *, digits: int = 6, period: int = 30, at: Optional[float] = None) -> str:
    """RFC 6238 TOTP for a stored seed (see normalize_otp_secret for the ``seed|digits|period|algo``
    form). Stdlib only."""
    import base64
    import hashlib
    import hmac
    import struct
    import time as _time

    algo = "sha1"
    if "|" in seed:
        seed, d, p, a = seed.split("|", 3)
        digits, period, algo = int(d), int(p), _OTP_ALGOS.get(a.upper(), "sha1")
    key = base64.b32decode(seed + "=" * (-len(seed) % 8), casefold=True)
    counter = int((at if at is not None else _time.time()) // period)
    digest = hmac.new(key, struct.pack(">Q", counter), getattr(hashlib, algo)).digest()
    offset = digest[-1] & 0x0F
    code = (struct.unpack(">I", digest[offset:offset + 4])[0] & 0x7FFFFFFF) % (10 ** digits)
    return str(code).zfill(digits)


def normalize_origin(url_or_origin: str) -> str:
    """Normalize a URL or origin to ``scheme://host[:port]``.

    Default ports (80 for http, 443 for https) are stripped so that
    ``https://example.com`` and ``https://example.com:443`` compare equal.
    Raises :class:`VaultError` for values without a scheme + host.
    """
    value = (url_or_origin or "").strip()
    if not value:
        raise VaultError("origin is required")
    if "://" not in value:
        raise VaultError(f"origin must include a scheme (got {value!r})")
    parts = urlsplit(value)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if not scheme or not host:
        raise VaultError(f"could not parse origin from {value!r}")
    try:
        port = parts.port
    except ValueError as exc:
        raise VaultError(f"invalid port in origin {value!r}") from exc
    if port is None or port == _DEFAULT_PORTS.get(scheme):
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


@dataclass(frozen=True)
class VaultItemMeta:
    """Metadata-only view of a vault item. Never contains secret values.

    For ``kind='login'`` the identifier (email/username/phone) is metadata,
    not a secret: the agent may see it and type it itself. Only the password
    is vault-secret.
    """

    id: str
    kind: str
    label: str
    origin: Optional[str]
    created_at: str
    identifier_type: Optional[str] = None
    identifier: Optional[str] = None
    has_otp: bool = False  # a TOTP seed is stored: 2FA codes can be minted without asking the user
    # Every origin the password manager bound to this item (manager backends only;
    # ``origin`` is the first/primary one). Fill matching stays exact-origin against
    # this list — no wildcard or subdomain inference is ever derived from it.
    allowed_origins: tuple = ()

    def to_dict(self) -> dict[str, Any]:
        out = {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "origin": self.origin,
            "created_at": self.created_at,
        }
        if self.identifier is not None:
            out["identifier"] = self.identifier
            out["identifier_type"] = self.identifier_type
        if self.has_otp:
            out["has_otp"] = True
        if len(self.allowed_origins) > 1:
            out["allowed_origins"] = list(self.allowed_origins)
        return out


@dataclass(frozen=True, repr=False)
class PublishingScope:
    """Storage partition only. Never deserialize from a renderer or treat as a grant.

    The authenticated local owner must resolve the current signed scope and exact
    installed adapter before every use. No public RPC is registered for this type.
    """
    connection: str
    profile: str
    actor: str
    organization: str
    workspace: str
    platform: str
    adapter: str
    version: str
    tree: str
    generation: str

    def valid(self) -> bool:
        return (
            all(type(value) is str and value.strip() == value and 0 < len(value) <= 256
                and value.isprintable() for value in vars(self).values())
            and self.platform == "wechat-official"
            and re.fullmatch("[0-9a-f]{64}", self.tree) is not None
        )


def _valid_publishing_pair(pair: Any) -> bool:
    # Conservative local shape only. No claim about issuance or account access.
    return (
        type(pair) is dict and set(pair) == {"app_id", "app_secret"}
        and all(type(value) is str for value in pair.values())
        and re.fullmatch(r"wx[A-Za-z0-9]{16}", pair["app_id"]) is not None
        and re.fullmatch(r"[A-Za-z0-9]{32}", pair["app_secret"]) is not None
    )


def _private_acl(user: str, owner: str, privileged: set[str], grants: list[tuple[str, int]]) -> bool:
    """Closed policy for the canonical Desktop owner, SYSTEM and administrators."""
    return (
        bool(user) and owner == user
        and any(sid == user and mask for sid, mask in grants)
        and all(sid == user or sid in privileged for sid, _ in grants)
    )


def _private_inheritance(user, flags):
    # New encrypted files must inherit the owner's allow entry, not a default DACL.
    return any(sid == user and bits & 15 == 3 for sid, bits in flags)


def _windows_vault_files(home: Path, base: Path, files: tuple[Path, ...], *, retain=None) -> bool:
    """Inspect existing local handles only. Do not read, create or repair keys."""
    from contextlib import ExitStack
    import win32api
    import win32con
    import win32file
    import win32security as security

    if not re.fullmatch(r"[A-Za-z]:", home.drive) or not home.is_absolute():
        return False
    if win32file.GetDriveType(home.anchor) != 3:  # DRIVE_FIXED
        return False
    if retain is not None and win32api.GetVolumeInformation(home.anchor)[4].upper() != "NTFS":
        return False
    # Same process token and trustees as config_home.create_desktop_owned_directory.
    sid = security.ConvertSidToStringSid
    with ExitStack() as stack:
        token = security.OpenProcessToken(win32api.GetCurrentProcess(), win32con.TOKEN_QUERY)
        stack.callback(token.Close)
        user = sid(security.GetTokenInformation(token, security.TokenUser)[0])
        for path in (home, base, *files):
            handle = win32file.CreateFile(
                str(path), win32con.READ_CONTROL | 0x80,  # FILE_READ_ATTRIBUTES
                win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE,
                None, win32con.OPEN_EXISTING,
                win32con.FILE_FLAG_BACKUP_SEMANTICS | 0x00200000,  # OPEN_REPARSE_POINT
                None,
            )
            # Do not permit replacement of the profile, vault directory, key or
            # lock during a write. Only the encrypted data file is replaceable.
            holder = retain if retain is not None and path != base / "vault.json.enc" else stack
            holder.callback(handle.Close)
            info = win32file.GetFileInformationByHandle(handle)
            final = win32file.GetFinalPathNameByHandle(handle, 0).removeprefix("\\\\?\\")
            directory = path in (home, base)
            if (os.path.normcase(final) != os.path.normcase(str(path))
                    or info[0] & 0x400  # FILE_ATTRIBUTE_REPARSE_POINT
                    or bool(info[0] & 0x10) != directory
                    or (not directory and info[7] != 1)):
                return False
            descriptor = security.GetSecurityInfo(
                handle, security.SE_FILE_OBJECT,
                security.OWNER_SECURITY_INFORMATION | security.DACL_SECURITY_INFORMATION,
            )
            acl = descriptor.GetSecurityDescriptorDacl()
            if acl is None:
                return False
            grants = []
            flags = []
            for i in range(acl.GetAceCount()):
                ace = acl.GetAce(i)
                # Only ordinary effective allow entries from the private directory policy.
                if ace[0][0] != security.ACCESS_ALLOWED_ACE_TYPE or ace[0][1] & 0x08:
                    return False
                grants.append((sid(ace[-1]), ace[1]))
                flags.append((sid(ace[-1]), ace[0][1]))
            if retain is not None and path == base and not _private_inheritance(user, flags):
                return False
            if not _private_acl(user, sid(descriptor.GetSecurityDescriptorOwner()),
                                {"S-1-5-18", "S-1-5-32-544"}, grants):
                return False
        return True


class _PublishingFailure(Exception):
    """Internal only. The caller must consume the failure without logging its cause."""


@contextmanager
def _publishing_boundary():
    """Normalize errors from observers, storage and OS providers without exposing their data."""
    try:
        yield
    except Exception as error:
        # A provider may include private values. Only the fixed status leaves this boundary.
        raise _PublishingFailure from error


class _ManualWechatEdit:
    """Private local Settings lifetime, never serialized or registered as RPC.

    observe is owned by the managed Desktop partition. It performs a fresh signed
    read with only the nonce and project binding. No caller snapshots or pairs.
    No production bridge is admitted until the local Windows owner qualifies.
    """

    def __init__(self, store, observe, action):
        self._store = store
        self._observe = observe
        self._action = action
        self._nonce = os.urandom(32).hex()
        self._deadline = time.monotonic() + 90
        self._guard = threading.Lock()
        self._closed = False
        self._cancelled = False
        self.status = "unavailable"
        if action not in ("set", "clear", "status"):
            self.cancel()
            return
        try:
            with _publishing_boundary():
                self._binding = self._resolve()
                scope = self._binding[0]
                status = store._publishing(scope, "status", opening=self)
                if status in ("set", "unset", "invalid") and self._current():
                    self.status = status
                    return
        except _PublishingFailure:
            self.cancel()
            return
        self.cancel()

    def _resolve(self):
        store = self._store
        if not store._private_publishing_files() or time.monotonic() >= self._deadline:
            raise PermissionError
        connection, profile, facts = self._observe(self._nonce)
        if (type(facts) is not dict or set(facts) != {
                "purpose", "actor", "organization", "workspace", "platform", "adapter",
                "version", "tree", "generation", "package_ref", "entry", "nonce",
                "continuity", "project", "revision"
            } or any(type(v) is not str for k, v in facts.items() if k != "revision")
            or facts["purpose"] != "publishing.wechat_official.setup"
            or facts["adapter"] != "chris-han/semantier-skills/plugins/wechat_article_generation"
            or facts["version"] != "0.6.1" or facts["nonce"] != self._nonce
            or type(facts["revision"]) is not int or not 0 < facts["revision"] < 2**53
            or not re.fullmatch("p_[0-9a-f]{8}", facts["project"])
            or not re.fullmatch("[0-9a-f]{40}", facts["package_ref"])
            or not all(re.fullmatch("[0-9a-f]{64}", facts[k]) for k in ("entry", "continuity"))):
            raise PermissionError
        scope = PublishingScope(connection, profile, *(facts[k] for k in (
            "actor", "organization", "workspace", "platform", "adapter", "version", "tree", "generation"
        )))
        if not scope.valid() or not store._private_publishing_files() or time.monotonic() >= self._deadline:
            raise PermissionError
        return scope, tuple(sorted(facts.items())), store._base.resolve(strict=False)

    def _target(self):
        store = self._store
        snapshot = []
        for path in (store._base, store._key_path, store._vault_path, store._base / ".vault.lock"):
            try:
                info = path.lstat()
                snapshot.append((info.st_dev, info.st_ino, info.st_mode,
                                 None if path == store._base else info.st_ctime_ns))
            except FileNotFoundError:
                snapshot.append(None)
        return tuple(snapshot)

    def cancel(self):
        with self._guard:
            self._closed = self._cancelled = True

    def _current(self):
        return (not self._cancelled and self._files == self._target()
                and time.monotonic() < self._deadline)

    def save(self, app_id: str, app_secret: str) -> str:
        return self._finish("set", {"app_id": app_id, "app_secret": app_secret})

    def clear(self) -> str:
        return self._finish("clear")

    def _finish(self, action, pair=None) -> str:
        with self._guard:
            if self._closed:
                return "unavailable"
            self._closed = True
        if action != self._action:
            return "unavailable"
        return self._store._publishing(self._binding[0], action, pair, edit=self)

    def _matches(self, store, scope, action) -> bool:
        return (self._store is store and self._action == action and self._binding[0] == scope
                and self._resolve() == self._binding and self._current())


class VaultStore:
    """Encrypted, profile-scoped vault under ``<HERMES_HOME>/vault/``."""

    def __init__(self, base_dir: Optional[Path] = None):
        self._base = Path(base_dir) if base_dir is not None else (
            Path(get_hermes_home()) / "vault"
        )
        self._vault_path = self._base / "vault.json.enc"
        self._key_path = self._base / "vault.key"

    # -- key / crypto ------------------------------------------------------

    def _ensure_dir(self) -> None:
        self._base.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Route through the canonical securer (honors managed/NixOS
        # group-share mode and HERMES_UID/GID ownership) rather than a
        # bespoke chmod — same requirement as the browser-profile snapshot
        # dir (f1d05c review).
        try:
            from hermes_cli.config import _secure_dir

            _secure_dir(self._base)
        except Exception:
            try:
                os.chmod(self._base, 0o700)
            except OSError:
                pass

    @contextmanager
    def _locked(self):
        """Serialize read-modify-write cycles across threads AND processes: the Desktop gateway, a CLI
        `hermes vault add` and a TUI slash worker all write the same ``vault.json.enc``; two unlocked
        writers would drop each other's items."""
        with _LOCK:
            self._ensure_dir()
            lock_path = self._base / ".vault.lock"
            if msvcrt and (not lock_path.exists() or lock_path.stat().st_size == 0):
                lock_path.write_text(" ", encoding="utf-8")  # msvcrt needs a non-empty byte range to lock
            with open(lock_path, "r+" if msvcrt else "a+", encoding="utf-8") as fd:
                if fcntl:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                elif msvcrt:
                    fd.seek(0)
                    msvcrt.locking(fd.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    with suppress(OSError):
                        if fcntl:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        elif msvcrt:
                            fd.seek(0)
                            msvcrt.locking(fd.fileno(), msvcrt.LK_UNLCK, 1)

    def _fernet(self):
        from cryptography.fernet import Fernet

        self._ensure_dir()
        if not self._key_path.exists():
            key = Fernet.generate_key()
            fd = os.open(
                self._key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            try:
                os.write(fd, key)
            finally:
                os.close(fd)
        else:
            key = self._key_path.read_bytes().strip()
        try:
            # Reapplying the same mode on POSIX changes ctime during a read,
            # invalidating the editor's file-identity check on a healthy vault.
            if os.name != "posix" or stat.S_IMODE(self._key_path.stat().st_mode) != 0o600:
                os.chmod(self._key_path, 0o600)
        except OSError:
            pass
        return Fernet(key)

    # -- persistence -------------------------------------------------------

    def _read_all(self) -> list[dict[str, Any]]:
        if not self._vault_path.exists():
            return []
        blob = self._vault_path.read_bytes()
        if not blob:
            return []
        from cryptography.fernet import InvalidToken

        try:
            raw = self._fernet().decrypt(blob)
        except InvalidToken as exc:
            raise VaultError(
                "vault file could not be decrypted (key mismatch or corruption)"
            ) from exc
        try:
            data = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise VaultError(
                "vault file is corrupted (invalid JSON)"
            ) from exc
        if not isinstance(data, dict):
            raise VaultError("vault file is corrupted (unexpected shape)")
        items = data.get("items", [])
        return items if isinstance(items, list) else []

    def _write_all(self, items: list[dict[str, Any]]) -> None:
        self._ensure_dir()
        payload = json.dumps({"version": 1, "items": items}).encode("utf-8")
        blob = self._fernet().encrypt(payload)
        # fsync_dir: the directory entry must be durable too (power loss between rename and next sync).
        atomic_write_bytes(self._vault_path, blob, mode=0o600, fsync_dir=True)

    # -- public API ----------------------------------------------------------

    def add_item(
        self,
        kind: str,
        label: str,
        secret: dict[str, Any],
        origin: Optional[str] = None,
    ) -> VaultItemMeta:
        """Add an item. ``secret`` is the sensitive payload (encrypted at rest).

        For ``kind='login'``, ``origin`` is required and the payload must
        contain ``identifier_type``, ``identifier`` and ``password``. The
        identifier fields are NOT secret — they are moved into item metadata
        (the agent may see and type the identifier itself); only
        ``password`` stays in the encrypted secret payload. ``payment`` and
        ``address`` payloads remain fully secret.
        """
        if kind not in VAULT_KINDS:
            raise VaultError(f"unknown vault kind {kind!r} (expected one of {VAULT_KINDS})")
        label = (label or "").strip()
        if not label:
            raise VaultError("label is required")
        norm_origin: Optional[str] = None
        identifier: Optional[str] = None
        identifier_type: Optional[str] = None
        secret = dict(secret)
        if kind == "login":
            if not origin:
                raise VaultError("origin is required for login items")
            norm_origin = normalize_origin(origin)
            id_type = secret.pop("identifier_type", None)
            if id_type not in LOGIN_IDENTIFIER_TYPES:
                raise VaultError(
                    f"identifier_type must be one of {LOGIN_IDENTIFIER_TYPES}"
                )
            identifier = str(secret.pop("identifier", "") or "").strip()
            if not identifier or not secret.get("password"):
                raise VaultError("login items require identifier and password")
            identifier_type = str(id_type)
            # Login secret payload is password (+ optional TOTP seed); identifier lives in
            # metadata and any stray origin echo is dropped.
            otp_secret = normalize_otp_secret(str(secret.get("otp_secret") or ""))
            secret = {"password": secret["password"], **({"otp_secret": otp_secret} if otp_secret else {})}
        else:
            allowed = PAYMENT_FIELDS if kind == "payment" else ADDRESS_FIELDS
            secret = {k: str(v) for k, v in secret.items() if k in allowed and str(v or "").strip()}
            missing = [f for f in REQUIRED_FIELDS[kind] if f not in secret]
            if missing:
                raise VaultError(f"{kind} items require {', '.join(missing)}")
            if origin:
                norm_origin = normalize_origin(origin)

        item_id = f"vault_{uuid.uuid4().hex[:12]}"
        record = {
            "id": item_id,
            "kind": kind,
            "label": label,
            "origin": norm_origin,
            "created_at": datetime.now(UTC).isoformat(),
            "identifier_type": identifier_type,
            "identifier": identifier,
            "secret": dict(secret),
        }
        with self._locked():
            items = self._read_all()
            items.append(record)
            self._write_all(items)
        return self._meta(record)

    # This private kind is intentionally absent from VAULT_KINDS. Neither field
    # belongs in autofill, item metadata, generic secret resolution or .env.
    def _manual_wechat_settings(self, observe, *, action="set"):
        return _ManualWechatEdit(self, observe, action)

    def _manual_wechat_status(self, observe) -> str:
        """Reconcile an unknown outcome without reopening a writable interaction."""
        return _ManualWechatEdit(self, observe, "status")._finish("status")

    def publishing_status(self, scope: PublishingScope) -> str:
        return self._publishing(scope, "status")

    def set_publishing_pair(self, scope: PublishingScope, app_id: str, app_secret: str) -> str:
        return self._publishing(scope, "set", {"app_id": app_id, "app_secret": app_secret})

    def clear_publishing_pair(self, scope: PublishingScope) -> str:
        return self._publishing(scope, "clear")

    def windows_publishing_preflight(self, profile: str) -> bool:
        """Read-only diagnostic for this exact active profile. Never authorizes I/O."""
        from hermes_cli.config_home import uses_desktop_owned_directories
        from hermes_constants import assert_named_profile_home_live, profile_name_for_home

        if not uses_desktop_owned_directories() or not profile:
            return False
        try:
            with _publishing_boundary():
                home = get_hermes_home()
                if self._base != home / "vault" or profile_name_for_home(home) != profile:
                    return False
                assert_named_profile_home_live(home)
                return _windows_vault_files(
                    home, self._base, (self._key_path, self._vault_path, self._base / ".vault.lock")
                )
        except _PublishingFailure:
            # A missing object, dependency or inaccessible security descriptor is not proof.
            return False

    def _private_publishing_files(self) -> bool:
        # The existing POSIX vault owner can establish these properties locally.
        # No Windows ACL equivalence is assumed or enabled by this component.
        effective_uid = getattr(os, "geteuid", None)
        if os.name != "posix" or fcntl is None or not callable(effective_uid):
            return False
        owner = effective_uid()
        for path in (self._base, self._key_path, self._vault_path, self._base / ".vault.lock"):
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if info.st_uid != owner:
                return False
            if path == self._base:
                if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077:
                    return False
            elif (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or (path in (self._key_path, self._vault_path) and info.st_mode & 0o077)
            ):
                return False
        return not self._vault_path.exists() or self._key_path.exists()

    @contextmanager
    def _official_locked(self, partition):
        """Existing initialized managed Vault only. Legacy Windows paths remain closed."""
        from contextlib import ExitStack
        profile = partition["profile"]
        with ExitStack() as handles:
            if os.name == "nt":
                files = (self._key_path, self._vault_path, self._base / ".vault.lock")
                if (profile != "default" or not msvcrt or not self.windows_publishing_preflight(profile)
                        or not _windows_vault_files(get_hermes_home(), self._base, files, retain=handles)
                        or any(not f.stat().st_size for f in files)):
                    raise PermissionError
            elif not self._private_publishing_files():
                raise PermissionError
            with self._locked():
                if os.name == "nt":
                    if not self.windows_publishing_preflight(profile):
                        raise PermissionError
                elif not self._private_publishing_files():
                    raise PermissionError
                yield

    def _write_official(self, records, profile):
        if os.name != "nt":
            self._write_all(records)
            return
        # No in-place fallback on a sharing violation. Keep the old ciphertext
        # until an ACL-checked, flushed file can replace it on the same volume.
        import tempfile
        if not self.windows_publishing_preflight(profile):
            raise PermissionError
        payload = json.dumps({"version": 1, "items": records}).encode("utf-8")
        ciphertext = self._fernet().encrypt(payload)
        fd, name = tempfile.mkstemp(dir=self._base, prefix=".publishing-")
        staged = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                if not _windows_vault_files(get_hermes_home(), self._base, (staged,)):
                    raise PermissionError
                stream.write(ciphertext)
                stream.flush()
                os.fsync(stream.fileno())
            if not self.windows_publishing_preflight(profile):
                raise PermissionError
            os.replace(staged, self._vault_path)
            if not self.windows_publishing_preflight(profile) or self._read_all() != records:
                raise PermissionError
        finally:
            staged.unlink(missing_ok=True)

    def _bind_official_pair(self, partition, pair, recheck, *, clear_revision=None):
        """The private editor verifies the signed account. Do not overwrite a concurrent edit."""
        if clear_revision is None and not _valid_publishing_pair(pair):
            return None
        with self._official_locked(partition):
            records = self._read_all()
            prior = [r for r in records if r.get("kind") == "publishing_pair"
                     and r.get("scope") == partition]
            if len(prior) > 1:
                return None
        recheck()
        with self._official_locked(partition):
            if records != self._read_all():
                return None
            if prior:
                records.remove(prior[0])
            if clear_revision is not None:
                if not prior or prior[0]["id"] != clear_revision or pair is not None:
                    return None
                self._write_official(records, partition["profile"])
                return True
            revision = "pair_" + uuid.uuid4().hex
            records.append(dict(kind="publishing_pair", id=revision, scope=partition, pair=pair))
            self._write_official(records, partition["profile"])
            return revision

    def _official_pair_current(self, partition, revision, *, issue=False):
        """Bound records only. No raw credential getter or caller-supplied transport."""
        from hashlib import sha256
        from agent.wechat_official import Route, _post

        with self._official_locked(partition):
            row, = [r for r in self._read_all() if r.get("kind") == "publishing_pair"
                    and r.get("scope") == partition]
            pair = row["pair"]
            if (not _valid_publishing_pair(pair) or row["id"] != revision
                    or sha256(pair["app_id"].encode()).hexdigest() != partition["app_digest"]):
                raise PermissionError
        if issue:
            return _post(Route.TOKEN, dict(grant_type="client_credential", appid=pair["app_id"],
                                           secret=pair["app_secret"], force_refresh=False))
        return None

    def _commit_manual(self, edit: _ManualWechatEdit, records: list[dict[str, Any]] | None) -> str:
        # Read fresh signed authority after decryption. Only the nonce goes to
        # the observer. Hold neither local lock while it can block or cancel.
        if edit._resolve() != edit._binding or not edit._current():
            return "unavailable"
        with self._locked(), edit._guard:
            # A concurrent writer invalidates the snapshot. Never merge or retry.
            if not self._private_publishing_files() or not edit._current():
                return "unavailable"
            if records is not None:
                self._write_all(records)
            return "set" if edit._action == "set" else "unset"

    def _publishing(
        self, scope: PublishingScope, action: str, pair=None, *, edit=None,
        opening: _ManualWechatEdit | None = None,
    ) -> str:
        if type(scope) is not PublishingScope or not scope.valid():
            return "unavailable"
        try:
            with _publishing_boundary():
                # Keep observation errors inside the same non-disclosing boundary
                # as decryption and uncertain writes. The edit is already spent.
                if edit is not None:
                    if not edit._matches(self, scope, action):
                        return "unavailable"
                    if action == "status":
                        return edit.status
                if action == "set" and not _valid_publishing_pair(pair):
                    return "invalid"
                if not self._private_publishing_files():
                    return "unavailable"
                with self._locked():
                    if not self._private_publishing_files() or (edit is not None and not edit._current()):
                        return "unavailable"
                    if opening is not None:
                        # Bind the read to this file generation before another writer can replace it.
                        opening._files = opening._target()
                    records = self._read_all()
                    matches = [row for row in records if row.get("kind") == "publishing_pair"
                               and row.get("scope") == vars(scope)]
                    if len(matches) > 1:
                        return "unavailable"
                    if action == "status":
                        if not matches:
                            return "unset"
                        return "set" if _valid_publishing_pair(matches[0].get("pair")) else "invalid"
                    if action not in ("set", "clear"):
                        return "unavailable"
                    if matches:
                        records.remove(matches[0])
                    if action == "set":
                        records.append(dict(kind="publishing_pair", id="pair_" + uuid.uuid4().hex,
                                            scope=vars(scope).copy(), pair=pair))
                    if edit is None:
                        if matches or action == "set":
                            self._write_all(records)
                        return "set" if action == "set" else "unset"
                # A missing pair is already clear. Still revalidate, but never create
                # a vault key or rewrite unrelated ciphertext just to report "unset".
                return self._commit_manual(edit, records if matches or action == "set" else None)
        except _PublishingFailure:
            # Storage failures may contain sensitive text. Return only closed status.
            return "unavailable"

    def list_items(self) -> list[VaultItemMeta]:
        """Metadata-only listing. Secret payloads are never included."""
        with self._locked():
            return [self._meta(rec) for rec in self._read_all() if rec.get("kind") in VAULT_KINDS]

    def has_items(self) -> bool:
        try:
            with self._locked():
                return any(rec.get("kind") in VAULT_KINDS for rec in self._read_all())
        except Exception:
            return False

    def remove_item(self, item_id: str) -> bool:
        with self._locked():
            items = self._read_all()
            remaining = [rec for rec in items if rec.get("kind") not in VAULT_KINDS or rec.get("id") != item_id]
            if len(remaining) == len(items):
                return False
            self._write_all(remaining)
            return True

    def get_meta(self, item_id: str) -> Optional[VaultItemMeta]:
        with self._locked():
            for rec in self._read_all():
                if rec.get("kind") in VAULT_KINDS and rec.get("id") == item_id:
                    return self._meta(rec)
        return None

    def resolve_secret(self, item_id: str) -> dict[str, Any]:
        """Resolve the decrypted secret payload for server-side use ONLY.

        Callers must never place the returned values into tool results,
        logs, exceptions, or any string that reaches the session DB.
        """
        with self._locked():
            for rec in self._read_all():
                if rec.get("kind") in VAULT_KINDS and rec.get("id") == item_id:
                    return dict(rec.get("secret") or {})
        raise VaultError(f"no vault item with id {item_id!r}")

    @staticmethod
    def _meta(rec: dict[str, Any]) -> VaultItemMeta:
        identifier = rec.get("identifier")
        return VaultItemMeta(
            id=str(rec.get("id", "")),
            kind=str(rec.get("kind", "")),
            label=str(rec.get("label", "")),
            origin=rec.get("origin"),
            created_at=str(rec.get("created_at", "")),
            identifier_type=rec.get("identifier_type") if identifier else None,
            identifier=identifier or None,
            has_otp=bool((rec.get("secret") or {}).get("otp_secret")),
        )


def get_vault_store() -> VaultStore:
    """Default profile-scoped vault store."""
    return VaultStore()


def scrub_secret_from_text(text: str, secret: dict[str, Any]) -> str:
    """Defensively strip any secret values from a string (e.g. an exception
    message) before it can be surfaced. Case-sensitive exact substring scrub."""
    scrubbed = text
    for value in secret.values():
        if isinstance(value, str) and len(value) >= 3 and value in scrubbed:
            scrubbed = scrubbed.replace(value, "[REDACTED]")
    # Also collapse anything that looks like a leaked password-ish token in
    # common key=value echoes.
    scrubbed = re.sub(r"(password['\"]?\s*[:=]\s*)\S+", r"\1[REDACTED]", scrubbed)
    return scrubbed

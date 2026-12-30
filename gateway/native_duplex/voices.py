"""Signed Live voice inventory and selected, verified offline asset transfer.

The signed Windows payload binds model, names, contents and previews. No
client can supply a filename, directory, host, URL, prefix or hash.
"""
from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from .assets import MODEL_ID, _linked
from .voice_catalog import VOICES

DEFAULT = "clara"
TENSOR_BYTES = 10 * 110 * 1024 * 2
BUNDLED = Path(__file__).resolve().parents[2] / "semantier-runtime" / "assets" / "live-voices"


def depot(root: Path) -> Path:
    """Operator-provisioned distribution, separate from installed voices."""
    return root.parent / "live-voice-packs" / MODEL_ID


def installed(root: Path) -> Path:
    return root / "voices"


def _voice(name):
    if not isinstance(name, str) or name not in VOICES:
        raise ValueError("unrecognized Live voice")
    return VOICES[name]


def _directory(folder):
    if not folder.is_absolute() or folder.resolve() != folder:
        raise ValueError("invalid voice asset directory")
    if not folder.is_dir() or _linked(folder):
        raise ValueError("missing voice asset directory")
    return folder


def _file(path, size):
    _directory(path.parent)
    if _linked(path):
        raise ValueError("linked voice asset")
    source = path.open("rb")
    try:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
            raise ValueError("wrong voice asset type or length")
        return source
    except BaseException:
        source.close()
        raise


def _verified(path, size, digest):
    try:
        with _file(path, size) as source:
            data = source.read(size + 1)
    except OSError as exc:
        raise ValueError("missing voice asset") from exc
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("voice asset integrity failure")
    return data


def preview(name, language):
    item = _voice(name)
    if language not in ("en", "zh"):
        raise ValueError("no preview for this language")
    size, digest = item.en if language == "en" else item.zh
    if not 0 < size <= 8 * 48000 * 2 or size % 2:
        raise ValueError("invalid clip")
    return _verified(BUNDLED / f"{name}-{language}.pcm", size, digest)


def _target(root, name):
    item = _voice(name)
    folder = BUNDLED if name == DEFAULT else installed(root)
    return folder / (item.digest + ".bf16")


def condition(root, name):
    """Called again inside the isolated worker immediately before use."""
    return _verified(_target(root, name), TENSOR_BYTES, _voice(name).digest)


def state(root, name):
    item = _voice(name)
    try:
        if name == DEFAULT:
            condition(root, name)
            return "bundled"
        target = _target(root, name)
        if target.parent.resolve() != target.parent:
            return "unavailable"
        if os.path.lexists(target):
            condition(root, name)
            return "installed"
        _verified(depot(root) / target.name, TENSOR_BYTES, item.digest)
        return "available"
    except (OSError, ValueError):
        return "unavailable"


@dataclass(frozen=True)
class _Pending:
    root: Path
    name: str
    digest: str
    path: Path
    stop: Event

    def commit(self):
        """Run only after rechecking the same profile and serving generation."""
        if _voice(self.name).digest != self.digest:
            raise ValueError("retired voice release")
        _verified(self.path, TENSOR_BYTES, self.digest)
        target = _target(self.root, self.name)
        if self.stop.is_set():
            raise InterruptedError("voice transfer cancelled")
        if os.path.lexists(target):
            # A parallel installation is only reusable after a fresh readback.
            condition(self.root, self.name)
            return
        self.path.rename(target)
        condition(self.root, self.name)


@contextmanager
def stage(root, name, progress, stop):
    """Copy one approved tensor and atomically expose it after verification."""
    if name == DEFAULT:
        raise ValueError("bundled voice needs no transfer")
    target = _target(root, name)
    item = _voice(name)
    _directory(root)
    target.parent.mkdir(exist_ok=True)
    folder = _directory(target.parent)
    staged = None
    try:
        try:
            src = _file(depot(root) / target.name, TENSOR_BYTES)
        except OSError as exc:
            raise ValueError("missing voice pack") from exc
        with src:
            fd, path = tempfile.mkstemp(dir=folder, prefix=f".{item.digest}.", suffix=".partial")
            staged = Path(path)
            with os.fdopen(fd, "wb") as dst:
                while dst.tell() < TENSOR_BYTES:
                    if stop.is_set():
                        raise InterruptedError("voice transfer cancelled")
                    chunk = src.read(min(256 * 1024, TENSOR_BYTES - dst.tell()))
                    if not chunk:
                        raise ValueError("truncated voice pack")
                    dst.write(chunk)
                    progress(dst.tell())
                if src.read(1):
                    raise ValueError("oversize voice pack")
                dst.flush()
                os.fsync(dst.fileno())
        _verified(staged, TENSOR_BYTES, item.digest)
        yield _Pending(root, name, item.digest, staged, stop)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)

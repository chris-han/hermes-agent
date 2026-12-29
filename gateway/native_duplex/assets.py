"""Resolve qualified offline assets once under the active platform owner."""
from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path

# This Windows qualification is pinned by the signed Agent payload. The offline
# file inventory contains no model data or credentials and has no network source.
MODEL_UPSTREAM_NAME = "AmphionLive 4B"
MODEL_LABEL = "SemantierLive 4B"
MODEL_ID = "5ddb1997cb6bd430a380294487fcb0b8154d92f280e6e500df7393d5c976e179"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _linked(path):
    attrs = getattr(path.lstat(), "st_file_attributes", 0)
    return path.is_symlink() or bool(attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def model_root() -> Path:
    from gateway.execution_boundary import current_execution_boundary
    from hermes_constants import get_default_hermes_root

    if current_execution_boundary() is None:
        platform = get_default_hermes_root().resolve()
    else:
        base = os.environ.get("SEMANTIER_LOCAL_STATE_DIR")
        if not base or not Path(base).is_absolute():
            raise ValueError("no managed model root")
        platform = Path(base).resolve()
    root = platform / "models" / "amphionlive-ort-4b"
    if root.resolve() != root:
        raise ValueError("invalid platform model path")
    return root


def _read(path, expected):
    try:
        if _linked(path) or path.stat().st_size > 256 * 1024:
            raise ValueError("invalid voice inventory")
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError("missing voice inventory") from exc
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("voice inventory mismatch")
    return json.loads(raw)


def read_catalog(root):
    return _read(root / "inventory.json", MODEL_ID)


def _check_file(path: Path, pin):
    size, expected = pin
    if (not path.is_file() or _linked(path) or path.stat().st_size != size
            or digest(path) != expected):
        raise ValueError("voice asset mismatch")


def verify_tree(root: Path, inventory):
    seen = set()
    for folder in ("model", "runtime"):
        directory = root / folder
        if _linked(directory):
            raise ValueError("invalid runtime root")
        for path in directory.rglob("*"):
            if _linked(path):
                raise ValueError("linked voice asset")
            if path.is_dir():
                continue
            key = path.relative_to(root).as_posix()
            if key not in inventory:
                raise ValueError("unregistered module or voice asset")
            _check_file(path, inventory[key])
            seen.add(key)
    if seen != inventory.keys():
        raise ValueError("incomplete voice inventory")


@dataclass(frozen=True)
class Catalog:
    root: Path
    python: Path
    sdk: Path
    system: Path

    @classmethod
    def open(cls, root: Path):
        listing = read_catalog(root)
        base = Path(os.environ["LOCALAPPDATA"]) / "Programs/Python/Python311"
        sdk = Path(os.environ["ProgramFiles"]) / "NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin"
        system = Path(os.environ["SystemRoot"]) / "System32"
        bases = {"python": base, "sdk": sdk, "system": system}
        for key, pin in listing["external"].items():
            folder, name = key.split("/")
            _check_file(bases[folder] / name, pin)
        verify_tree(root, listing["inventory"])
        return cls(root, base / "python.exe", sdk, system)

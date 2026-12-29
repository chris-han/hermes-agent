"""Provenance for native-only packages loaded by the incumbent Hermes manager.

This does not grant an operation or install a package. It binds exact verified
source bytes to the existing module load and refuses stale bytecode, including
relative imports. No alternate plugin registry or isolation fallback.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.abc import MetaPathFinder
from importlib.machinery import SourceFileLoader
from importlib.util import spec_from_file_location
from pathlib import Path
import re
import sys

import hermes_yaml


@dataclass(frozen=True, repr=False)
class NativeReleaseLoad:
    root: Path
    content_hash: str
    entry_sha256: str
    sources: tuple[tuple[str, str], ...]

    def source_digest(self, path):
        relative = Path(path).relative_to(self.root).as_posix()
        return dict(self.sources).get(relative)


def capture_native_release_load(root):
    root = Path(root)
    manifest_path = root / "plugin.yaml"
    if root.is_symlink() or manifest_path.is_symlink() or not manifest_path.is_file():
        return None
    manifest = hermes_yaml.safe_load(manifest_path.read_bytes())
    if (not isinstance(manifest, dict) or manifest.get("kind") != "standalone"
            or manifest.get("exact_market_release") is not True or "device_operations" not in manifest
            or any(key in manifest for key in ("renderer_module", "operations", "local_setup"))):
        return None
    ops = manifest["device_operations"]
    if (type(ops) is not list or not ops or len(set(ops)) != len(ops)
            or any(type(op) is not str or not re.fullmatch(r"[a-z][a-z0-9_.-]*", op) for op in ops)):
        raise ValueError("Invalid native-only source declarations")
    root = root.resolve()
    tree = sha256()
    sources, entry = [], None
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).parts):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise ValueError("Native-only source contains symbolic link")
        if not path.is_file() or "__pycache__" in relative.parts:
            continue
        data = path.read_bytes()
        tree.update(relative.as_posix().encode() + b"\0" + data + b"\0")
        if path.suffix == ".py":
            raw = sha256(data).hexdigest()
            sources.append((relative.as_posix(), raw))
            if relative.as_posix() == "__init__.py":
                entry = raw
    if entry is None:
        raise ValueError("Native-only package entry unavailable")
    return NativeReleaseLoad(root, "sha256:" + tree.hexdigest(), entry, tuple(sources))


class _VerifiedSource(SourceFileLoader):
    def __init__(self, fullname, path, witness):
        super().__init__(fullname, str(path))
        self._witness = witness

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        raw = self.get_data(path)
        if sha256(raw).hexdigest() != self._witness.source_digest(path):
            raise ImportError("Native-only source changed before import")
        # Compile the independently pinned source, never a previous .pyc.
        return self.source_to_code(raw, path)


class _NativeSourceFinder(MetaPathFinder):
    def __init__(self, module_name, witness):
        self._prefix = module_name + "."
        self._witness = witness

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(self._prefix):
            return None
        parts = fullname[len(self._prefix):].split(".")
        base = self._witness.root.joinpath(*parts)
        for source, package in ((base / "__init__.py", True), (base.with_suffix(".py"), False)):
            if self._witness.source_digest(source):
                if source.is_symlink() or not source.is_file():
                    raise ImportError("Native-only source unavailable")
                return spec_from_file_location(fullname, source,
                    loader=_VerifiedSource(fullname, source, self._witness),
                    submodule_search_locations=[str(base)] if package else None)
        raise ModuleNotFoundError("Native-only package submodule absent from verified source")


def native_entry_loader(module_name, witness):
    return _VerifiedSource(module_name, witness.root / "__init__.py", witness)


@contextmanager
def native_source_scope(module_name, witness):
    if witness is None:
        yield
        return
    finder = _NativeSourceFinder(module_name, witness)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)

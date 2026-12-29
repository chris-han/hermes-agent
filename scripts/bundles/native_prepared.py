"""Job-local native preparation admission; never a portable environment cache."""
from __future__ import annotations

from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
import re
import stat
import tomllib
from pathlib import Path

from pm.store import current_target, tree_digest
from scripts.build.inputs import AgentInputs, RESOURCE_ENV


def prepared_path(out: Path) -> Path:
    return out.with_name(out.name + ".prepared.json")


@contextmanager
def preparation_lock(out: Path):
    from hermes_cli.runtime_state import _lock
    from pm.filesystem import is_junction

    if out != out.resolve():
        raise ValueError("symlinked native output")
    for name in ("hermes-agent", "tools", "venv", "pm-runtime", "uv-cache", "bin",
                 "enabled-features.json", "manifest.json"):
        path = out / name
        if path.is_symlink() or (path.exists() and is_junction(path)):
            raise ValueError(f"symlinked native output: {path}")
    with out.with_name(out.name + ".prepare.lock").open("a+b") as lock:
        if not _lock(lock.fileno(), wait=False):
            raise ValueError("native output is already in use")
        yield


def _digest(path: Path) -> str:
    if path.is_dir():
        return tree_digest(path, include_bytecode=True)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_digest(code: Path) -> str:
    """Ignore only assembly-owned products, leaving admitted source immutable."""
    project = tomllib.loads((code / "pyproject.toml").read_text(encoding="utf-8-sig"))["project"]
    dist = re.sub(r"[-_.]+", "_", project["name"])
    generated = {"install-stamp.json", "hermes_cli/tui_dist", "hermes_cli/web_dist",
                 f"{dist}-{project['version']}.dist-info"}
    files = {}
    for directory, dirs, names in os.walk(code):
        dirs[:] = [name for name in dirs
                   if (Path(directory) / name).relative_to(code).as_posix() not in generated]
        for name in dirs:
            path = Path(directory) / name
            if path.is_symlink():
                files[path.relative_to(code).as_posix()] = os.readlink(path)
        for name in names:
            path = Path(directory) / name
            relative = path.relative_to(code).as_posix()
            if relative not in generated:
                files[relative] = os.readlink(path) if path.is_symlink() else _digest(path)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _owned(path: Path, out: Path) -> None:
    if not path.is_absolute() or not path.exists() or not path.resolve().is_relative_to(out):
        raise ValueError(f"missing or escaped prepared path: {path}")


def _check_entry(entry: Path, out: Path) -> None:
    info = entry.lstat()
    if (stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        _owned(entry, out)
        if os.name == "nt":
            raise ValueError(f"linked prepared path: {entry}")
    elif stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
        raise ValueError(f"mutable hard link in prepared payload: {entry}")


def _check_links(path: Path, out: Path) -> None:
    _check_entry(path, out)
    for directory, dirs, files in os.walk(path):
        for name in dirs + files:
            _check_entry(Path(directory) / name, out)


def _verified_digest(path: Path, out: Path) -> str:
    """Include every executable byte, even unchecked hash-based Python caches."""
    _check_entry(path, out)
    if path.is_dir():
        return tree_digest(path, validate_entry=lambda entry: _check_entry(entry, out), include_bytecode=True)
    return _digest(path)


def _input_paths(inputs: AgentInputs, out: Path) -> list[Path]:
    expected = {"code": out / "hermes-agent", "project": out / "hermes-agent/pyproject.toml",
                "tools": out / "tools", "environment": out / "venv", "pm_runtime": out / "pm-runtime",
                "features": out / "enabled-features.json"}
    if (any(getattr(inputs, key) != path for key, path in expected.items())
            or inputs.placement != "contained" or inputs.repo != "hermes-agent"
            or inputs.frontends or inputs.stamp or inputs.command_dir or inputs.env
            or inputs.resources != {name: inputs.code / name for name in RESOURCE_ENV}
            or not inputs.site_packages.is_relative_to(inputs.environment)):
        raise ValueError("native prepared input layout changed")
    paths = [inputs.code, inputs.tools, inputs.environment, inputs.pm_runtime,
             inputs.python, inputs.features, out / "uv-cache"]
    for path in [inputs.project, inputs.site_packages, *inputs.resources.values(), *paths]:
        _owned(path, out)
    return paths


def publish_prepared(out: Path, source: Path, revision: str, inputs: AgentInputs) -> Path:
    from hermes_cli.runtime_state import _atomic_bytes
    from pm.paths import lockfile_path

    inputs.validate(out)
    paths = _input_paths(inputs, out)
    def seal_component(path):
        _owned(path, out)
        if path == inputs.code:
            _check_links(path, out)
            digest = _source_digest(path)
        else:
            digest = _verified_digest(path, out)
        return path.relative_to(out).as_posix(), digest
    # Independent read-only components retain the exact digest/link contract.
    # Four bounded readers overlap Windows filesystem latency without holding
    # whole file contents in memory. Publish only after every check succeeds.
    with ThreadPoolExecutor(max_workers=4) as readers:
        digests = dict(readers.map(seal_component, paths))
    data = {"schema": 1, "out": str(out), "source": str(source), "revision": revision,
            "lock": _digest(lockfile_path()), "inputs": asdict(inputs), "digests": digests}
    prepared = prepared_path(out)
    _atomic_bytes(prepared, (json.dumps(data, default=str, indent=2) + "\n").encode())
    return prepared


def load_prepared(prepared: Path) -> AgentInputs:
    from pm.paths import lockfile_path

    try:
        data = json.loads(prepared.read_text(encoding="utf-8-sig"))
        out = Path(data["out"])
        if (prepared.is_symlink() or out != out.resolve() or data["schema"] != 1
                or prepared != prepared_path(out) or data["lock"] != _digest(lockfile_path())
                or not re.fullmatch(r"[a-f0-9]{40}", data["revision"])):
            raise ValueError("native preparation identity changed")
        inputs = AgentInputs.from_dict(data["inputs"])
        if inputs.target != current_target() or not inputs.ref:
            raise ValueError("native preparation target/ref changed")
        inputs.validate(out)
        required = {path.relative_to(out).as_posix() for path in _input_paths(inputs, out)}
        if set(data["digests"]) != required:
            raise ValueError("native preparation inventory changed")
        def validate_component(item):
            index, (name, digest) = item
            progress = f"payload verification [{index}/{len(data['digests'])}]: {name}"
            print(f"{progress} — verifying current paths, links and bytes", flush=True)
            path = out / name
            _owned(path, out)
            if path == inputs.code:
                _check_links(path, out)
                actual = _source_digest(path)
            else:
                actual = _verified_digest(path, out)
            if actual != digest:
                raise ValueError(f"prepared bytes changed: {name}")
        with ThreadPoolExecutor(max_workers=4) as readers:
            list(readers.map(validate_component, enumerate(data["digests"].items(), start=1)))
        print("payload verification complete", flush=True)
        return inputs
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # Only revoke our retention ownership marker. The failed bytes stay
        # available for diagnosis; the next clean retry restores/rebuilds them.
        if prepared.name.endswith('.prepared.json'):
            from scripts.bundles.runtime_cache import revoke_retention
            revoke_retention(prepared.with_name(prepared.name.removesuffix('.prepared.json')))
        raise ValueError(f"invalid native preparation; run preparation again: {exc}") from exc

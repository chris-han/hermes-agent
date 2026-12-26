"""Compare immutable Git snapshots. No serialized debt or user-supplied allowances."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import runpy
import subprocess
from collections import Counter
from pathlib import Path

from . import gitio, worker_debt
from .ruff_runner import resolve_ruff

CHECKS = frozenset({"ruff", "footguns", "no-tmp"})
_CONFIG = {"pyproject.toml", "ruff.toml", ".ruff.toml", ".ignore", ".gitignore", ".gitattributes"}
# Existing non-preview Ruff configuration emits these informational notices.
_PREVIEW = {"FURB192", "PLE0304", "PLR1708", "RUF063", "RUF068"}


def remaining(names):
    return set(names) - CHECKS


def require_tip(expected, tip):
    if not re.fullmatch("[0-9a-f]{40}", expected) or expected != tip or not expected.strip("0"):
        raise RuntimeError("missing or stale main baseline")


def trusted_base(repo, head, staged, requested):
    """CI uses the exact PR merge parent. Hooks require a fresh tracking ref."""
    if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("GITHUB_EVENT_NAME") == "push":
        require_tip(head, os.environ["GITHUB_SHA"])
        base = os.environ["PYTHON_GATE_BASE"]
        require_tip(base, gitio.resolve_rev(repo, base))
        if os.environ["GITHUB_REF"] != "refs/heads/main" or base == head:
            raise RuntimeError("expected main push with distinct before SHA")
    else:
        base = gitio.resolve_rev(repo, "refs/remotes/origin/main")
    if requested:
        require_tip(base, gitio.resolve_rev(repo, requested))
    if os.environ.get("GITHUB_ACTIONS") == "true":
        require_tip(head, os.environ["GITHUB_SHA"])
        require_tip(base, os.environ["PYTHON_GATE_BASE"])
        if os.environ.get("GITHUB_EVENT_NAME") != "push":
            require_tip(base, gitio.resolve_rev(repo, head + "^1"))
    else:
        remote = gitio.git(repo, "remote", "get-url", "origin").strip()
        if remote.removesuffix(".git") not in {
            "https://github.com/chris-han/hermes-agent", "git@github.com:chris-han/hermes-agent"
        }:
            raise RuntimeError("untrusted main remote")
        tip = gitio.git(repo, "ls-remote", "--exit-code", "origin", "refs/heads/main")
        require_tip(base, tip.split("\t")[0])
    gitio.git(repo, "merge-base", "--is-ancestor", base, "HEAD" if staged else head)
    if gitio.git(repo, "replace", "-l").strip():
        raise RuntimeError("replacement objects cannot establish historical provenance")
    for path, expected in ((worker_debt.WORKER, worker_debt.BLOB), (worker_debt.PIN, worker_debt.WITNESS)):
        if gitio.git(repo, "rev-parse", "--verify", base + ":" + path).strip() != expected:
            raise RuntimeError("historical SDK baseline changed")
    return base


def manifest(repo, tree):
    entries = {}
    for entry in gitio.git(repo, "ls-tree", "-rz", tree).split("\0"):
        if not entry:
            continue
        meta, name = entry.split("\t", 1)
        mode, kind, oid = meta.split()
        if mode not in {"100644", "100755"} or kind != "blob" or "\ufffd" in name or "\\" in name:
            raise RuntimeError(f"unsupported Git entry: {name}")
        entries[name] = oid
    if not entries:
        raise RuntimeError("empty snapshot")
    return entries


def disk_files(directory):
    with os.scandir(directory) as items:
        for entry in items:
            path = Path(entry.path)
            if entry.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
                raise RuntimeError(f"linked snapshot entry: {path}")
            if entry.is_dir(follow_symlinks=False):
                yield from disk_files(path)
            elif entry.is_file(follow_symlinks=False):
                yield path
            else:
                raise RuntimeError(f"special snapshot entry: {path}")


def verify(root, entries):
    canonical = root.resolve(strict=True)
    if root.is_symlink() or (hasattr(root, "is_junction") and root.is_junction()):
        raise RuntimeError("linked snapshot root")
    if {p.relative_to(root).as_posix() for p in disk_files(root)} != entries.keys():
        raise RuntimeError("snapshot inventory mismatch")
    for name, oid in entries.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(canonical):
            raise RuntimeError(f"missing or unsafe snapshot file: {name}")
        data = path.read_bytes()
        if path.suffix == ".ps1":
            data = data.replace(b"\r\n", b"\n")  # tracked PowerShell checkout conversion
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
        if actual != oid:
            raise RuntimeError(f"snapshot content mismatch: {name}")


def policy_path(name):
    return (name.startswith(("scripts/__init__", "scripts/check", "scripts/code_health/", "scripts/ci/", ".github/",
                             "tests/ci/", "tests/scripts/test_check", "tests/scripts/test_footgun",
                             "tests/scripts/test_code_health", "scripts/run_tests"))
            or Path(name).name in _CONFIG)


def policy_changed(before, after):
    return any(before.get(name) != after.get(name)
               for name in before.keys() | after.keys() if policy_path(name))


def renames(before, after):
    """Only an unambiguous whole-blob move can carry debt across files."""
    old, new = Counter(before.values()), Counter(after.values())
    removed = {before[n]: n for n in before.keys() - after.keys()}
    return {removed[after[n]]: n for n in after.keys() - before.keys()
            if after[n] in removed and old[after[n]] == new[after[n]] == 1}


def compare(before, after, moves):
    inherited = Counter()
    for (name, *key), count in before.items():
        inherited[(moves.get(name, name), *key)] += count
    return after - inherited, inherited - after


def ruff_rows(proc):
    notices = {f"warning: Selection `{rule}` has no effect because preview is not enabled."
               for rule in _PREVIEW}
    if proc.returncode not in (0, 1) or set(proc.stderr.splitlines()) - notices:
        raise RuntimeError(f"Ruff analysis failed ({proc.returncode}): {proc.stderr}")
    rows = json.loads(proc.stdout)
    if not isinstance(rows, list) or bool(rows) != bool(proc.returncode):
        raise RuntimeError("inconsistent Ruff report")
    return rows


def ruff_hits(root, command):
    proc = subprocess.run([*command, "check", ".", "--no-cache", "--output-format=json"],
                          cwd=root, capture_output=True, text=True, encoding="utf-8",
                          timeout=300, check=False)
    for item in ruff_rows(proc):
        rule = item["code"]
        if not re.fullmatch("[A-Z]+[0-9]+", rule) or rule.startswith("E9"):
            raise RuntimeError(f"absolute diagnostic: {rule} {item['filename']}:{item['location']}")
        loc = item["location"]
        yield Path(item["filename"]), loc["row"], rule, loc["column"], item["message"]


def sources(root, checks, command):
    if "ruff" in checks:
        yield from ruff_hits(root, command)
    if "footguns" in checks:
        win = runpy.run_path(str(root / "scripts/check-windows-footguns.py"))
        for path in win["iter_files"](win["scan_roots"]()):
            for row, _, rule in win["scan_file"](path, win["FOOTGUNS"], strict=True):
                yield path, row, "windows:" + rule.name, 0, ""
    if "no-tmp" in checks:
        tmp = runpy.run_path(str(root / "scripts/check_no_tmp_literals.py"))
        for name, hits in tmp["scan"](root=root, strict=True).items():
            for row, _ in hits:
                yield root / name, row, "no-tmp", 0, ""


def scopes(path, text):
    if path.suffix not in {".py", ".pyi", ".pyw"}:
        return {}
    result = {}
    for node in ast.walk(ast.parse(text, filename=str(path))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for row in range(node.lineno, node.end_lineno + 1):
                result[row] = result.get(row, ()) + (node.name,)
    return result


def collect(root, entries, checks, command):
    verify(root, entries)
    files = {}
    hits = Counter()
    for path, row, rule, column, message in sources(root, checks, command):
        name = path.relative_to(root).as_posix()
        if name not in entries or row < 1:
            raise RuntimeError(f"invalid diagnostic: {name}:{row}")
        if name not in files:
            text = path.read_text(encoding="utf-8-sig")
            files[name] = text.split("\n"), scopes(path, text)
        lines, context = files[name]
        scope = context.get(row, ())
        if rule == "TID251":
            scope = (row, *scope)
        hits[name, rule, scope, lines[row - 1].strip(), column, message] += 1
    return hits


def judge(repo, base, head, root, snapshot, checks):
    if gitio.git(repo, "replace", "-l").strip():
        raise RuntimeError("replacement objects cannot establish baseline provenance")
    before, after = manifest(repo, base), manifest(repo, head)
    if policy_changed(before, after):
        return None  # full absolute jobs; a policy change cannot ratify itself
    command = resolve_ruff(root) if "ruff" in checks else []
    with snapshot(base) as (old, _):
        baseline = collect(old, before, checks, command)
    current = collect(root, after, checks, command)
    # Retain historical counts even for the separately verified SDK occurrence.
    new, fixed = compare(baseline, current, renames(before, after))
    absolute = Counter({key: n for key, n in current.items() if re.match(r"(TID|S)\d", key[1])})
    witness = []
    if "ruff" in checks and {worker_debt.WORKER, worker_debt.PIN}.intersection(before.keys() | after.keys()):
        worker_debt.prove(repo, base)
        worker_debt.blockers(before, baseline)
        absolute = worker_debt.blockers(after, current)
        witness.append(f"retained TID251 x1 {worker_debt.WORKER}:36:13 upstream={worker_debt.UPSTREAM}")
    summary = [*witness, f"base={base} head={head} checks={sorted(checks)} tool={command}",
               f"baseline={baseline.total()} current={current.total()} "
               f"removed={fixed.total()} introduced={new.total()} absolute={absolute.total()}"]
    for (name, rule, scope, line, col, message), count in sorted((new | absolute).items()):
        summary.append(f"{name} {scope} {rule} x{count} col {col} {message} | {line}")
    return int(bool(new or absolute)), "\n".join(summary)

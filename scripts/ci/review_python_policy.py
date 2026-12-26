"""Run with -I -B from an independently trusted copy against two event-pinned Git trees.

The caller must bind both object IDs and require this verdict independently of the PR.
No imports, workflows, configuration or scripts from the proposed tree are executed.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.code_health import python_gate as gate


def review(base, head):
    repo = Path.cwd()
    if not all(re.fullmatch("[0-9a-f]{40}", oid) for oid in (base, head)):
        raise RuntimeError("expected full immutable Git IDs")
    if gate.gitio.git(repo, "replace", "-l").strip():
        raise RuntimeError("replacement objects are not trusted")
    for oid in (base, head):
        gate.manifest(repo, oid)  # refuse unsupported file kinds and invalid names
    paths = gate.gitio.git(repo, "diff-tree", "--no-commit-id", "--no-renames", "-r",
                            "--name-only", "-z", base, head)
    changes = sorted(name for name in paths.split("\0") if gate.policy_path(name))
    print(f"policy review {base}..{head}: {changes!r}")
    return int(bool(changes))


if __name__ == "__main__":
    raise SystemExit(review(*sys.argv[1:]))

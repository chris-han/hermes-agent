"""Behavioral tests for the immutable Python comparison."""
import subprocess
from collections import Counter

import pytest

from scripts.code_health import python_gate as gate


def finding(path="a.py", rule="F841", line="x = 1", scope="f"):
    return path, rule, scope, line, 5, "unused"


@pytest.mark.parametrize("head, introduced, removed", [
    ([], 0, 1),
    ([finding()], 0, 0),
    ([finding(), finding()], 1, 0),
    ([finding(rule="F401")], 1, 1),
    ([finding(line="x = 2")], 1, 1),
    ([finding(scope="other")], 1, 1),
    ([finding(path="b.py")], 1, 1),
])
def test_occurrences(head, introduced, removed):
    new, fixed = gate.compare(Counter([finding()]), Counter(head), {})
    assert (new.total(), fixed.total()) == (introduced, removed)


def test_moves_require_unique_deleted_blob_and_new_destination():
    base = {"a.py": "id"}
    moved = {"b.py": "id"}
    assert gate.renames(base, moved) == {"a.py": "b.py"}
    assert gate.compare(Counter([finding()]), Counter([finding("b.py")]),
                        gate.renames(base, moved)) == (Counter(), Counter())
    assert not gate.renames(base, base | moved)
    assert not gate.renames(base, moved | {"c.py": "id"})
    assert not gate.renames(base, {"b.py": "edited"})
    assert not gate.renames(base | {"b.py": "old"}, moved)


@pytest.mark.parametrize("rc,data", [(0, "null"), (0, "[{}]"), (1, "[]"), (2, "[]"), (0, "")])
def test_analysis_errors_block(rc, data):
    with pytest.raises((RuntimeError, ValueError)):
        gate.ruff_rows(subprocess.CompletedProcess([], rc, data, ""))


def test_tampered_snapshot(tmp_path):
    path = tmp_path / "a.py"
    path.write_bytes(b"hello\n")
    manifest = {"a.py": "ce013625030ba8dba906f756967f9e9ca394464a"}
    gate.verify(tmp_path, manifest)
    path.write_bytes(b"world\n")
    with pytest.raises(RuntimeError):
        gate.verify(tmp_path, manifest)
    path.unlink()
    with pytest.raises(RuntimeError):
        gate.verify(tmp_path, manifest)


@pytest.mark.parametrize("path", ["ruff.toml", "pkg/pyproject.toml", "scripts/check",
                                 "scripts/ci/new.py", ".github/workflows/lint.yml", ".gitignore"])
def test_policy_cannot_grant_itself_credit(path):
    assert gate.policy_changed({path: "old"}, {path: "new"})


def test_mixed_changes_keep_mandatory_jobs():
    jobs = {"health", "profile-archives", "os-marker-fakes", "blob-size", "config-writers",
            "case-collisions", "lazy-deps", "agents-md", "shebangs"}
    assert gate.remaining(jobs | gate.CHECKS) == jobs
    assert gate.remaining(jobs | {"new-security-check"}) == jobs | {"new-security-check"}
    assert not gate.policy_changed({}, {"pkg/a.py": "id", "web/a.ts": "id2"})


@pytest.mark.parametrize("expected,tip", [("", "a"*40), ("a"*40, ""), ("a"*40, "b"*40)])
def test_missing_or_stale(expected, tip):
    with pytest.raises(RuntimeError):
        gate.require_tip(expected, tip)


def test_actual_scanners_preserve_line_shift_and_detect_copy(tmp_path):
    from pathlib import Path
    from shutil import copyfile
    root = Path(__file__).resolve().parents[2]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("check-windows-footguns.py", "check_no_tmp_literals.py"):
        copyfile(root / "scripts" / name, scripts / name)
    agent = tmp_path / "agent"
    agent.mkdir()
    path = agent / "sample.py"
    source = 'def f():\n    x = open("/' + 'tmp/example")\n'
    command = gate.resolve_ruff(root)
    (tmp_path / "ruff.toml").write_text('[lint]\nselect=["F841"]\n', encoding="utf-8")

    def scan(source):
        path.write_text(source, encoding="utf-8")
        return Counter((p.relative_to(tmp_path).as_posix(), rule, col, msg)
                       for p, _, rule, col, msg in gate.sources(tmp_path, gate.CHECKS, command)
                       if p == path)

    before = scan(source)
    assert {"no-tmp", "F841"} <= {key[1] for key in before}
    assert any(key[1].startswith("windows:") for key in before)
    assert before == scan("\n" + source)
    assert (scan(source + source.replace("f()", "g()")) - before) == before


def test_mixed_jobs_run_actual_health_and_guard_commands():
    import runpy
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    runner = runpy.run_path(str(root / "scripts/check"))
    jobs = runner["_jobs"](gate.remaining(runner["_CHECKS"]), "base", "head")
    assert jobs["health"].argv[1:] == ["-m", "scripts.code_health", "--base", "base", "--head", "head"]
    assert "scripts/ci/check_os_marker_fakes.py" in jobs["os-marker-fakes"].argv
    assert "scripts/ci/check_profile_archive_boundary.py" in jobs["profile-archives"].argv


def test_unexpected_warning_is_not_a_clean_report():
    with pytest.raises(RuntimeError):
        gate.ruff_rows(subprocess.CompletedProcess([], 0, "[]", "warning: unreadable path"))


def test_git_tree_comparison_with_real_ruff(tmp_path):
    from contextlib import contextmanager
    from pathlib import Path
    from shutil import copyfile, copytree, ignore_patterns

    repo = tmp_path / "repo"
    repo.mkdir()
    gate.gitio.git(repo, "init", "-q")
    copyfile(Path(__file__).resolve().parents[2] / "pyproject.toml", repo / "pyproject.toml")
    config = repo / "ruff.toml"
    config.write_text('[lint]\nselect=["F841"]\n', encoding="utf-8")
    path = repo / "one.py"
    path.write_text("def example():\n    debt = 42\n", encoding="utf-8")

    def tree():
        gate.gitio.git(repo, "add", "--all")
        return gate.gitio.git(repo, "write-tree").strip()

    old = tree()
    saved = tmp_path / "saved"
    copytree(repo, saved, ignore=ignore_patterns(".git"))

    @contextmanager
    def snapshot(base):
        assert base == old
        yield saved, {}

    def check():
        head = tree()
        checkout = tmp_path / head
        copytree(repo, checkout, ignore=ignore_patterns(".git"), dirs_exist_ok=True)
        return gate.judge(repo, old, head, checkout, snapshot, {"ruff"})

    assert check()[0] == 0
    path.rename(repo / "two.py")
    assert check()[0] == 0
    copyfile(repo / "two.py", path)
    rc, details = check()
    assert rc == 1 and "introduced=1" in details
    path.unlink()
    (repo / "two.py").write_text("def example():\n    return 42\n", encoding="utf-8")
    rc, details = check()
    assert rc == 0 and "removed=1" in details
    config.write_text('[lint]\nselect=[]\n', encoding="utf-8")
    assert check() is None  # forces full checks instead of allowing a comparison


@pytest.mark.parametrize("extra", ["pkg/ruff.toml", "pkg/.ignore", ".gitignore", "extra.py"])
def test_unlisted_file_fails(tmp_path, extra):
    path = tmp_path / extra
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"")
    with pytest.raises(RuntimeError):
        gate.verify(tmp_path, {})


@pytest.mark.parametrize("check", ["footguns", "no-tmp"])
def test_invalid_utf8_blocks_strict_scan(tmp_path, check):
    from pathlib import Path
    from shutil import copyfile
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("check-windows-footguns.py", "check_no_tmp_literals.py"):
        copyfile(Path(__file__).resolve().parents[2] / "scripts" / name, scripts / name)
    (scripts / "sample.py").write_bytes(b"# invalid: \xff")
    with pytest.raises(UnicodeDecodeError):
        list(gate.sources(tmp_path, {check}, []))


def test_external_reviewer_does_not_depend_on_candidate_invocation(tmp_path):
    import sys
    from pathlib import Path
    reviewer = Path(__file__).resolve().parents[2] / "scripts/ci/review_python_policy.py"
    gate.gitio.git(tmp_path, "init", "-q")
    policy = tmp_path / ".github/workflows/lint.yml"
    policy.parent.mkdir(parents=True)
    policy.write_text("run: python scripts/check\n", encoding="utf-8")
    gate.gitio.git(tmp_path, "add", ".")
    base = gate.gitio.git(tmp_path, "write-tree").strip()

    def review():
        gate.gitio.git(tmp_path, "add", "-A")
        candidate = gate.gitio.git(tmp_path, "write-tree").strip()
        return subprocess.run([sys.executable, "-I", "-B", str(reviewer), base, candidate],
                              cwd=tmp_path, capture_output=True, timeout=15, check=False)

    (tmp_path / "ordinary.py").write_bytes(b"")
    assert review().returncode == 0
    policy.unlink()
    rejected = review()
    assert rejected.returncode == 1 and b"lint.yml" in rejected.stdout


def test_snapshot_rejects_linked_directory(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "nested").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(RuntimeError, match="linked"):
        gate.verify(root, {})


@pytest.mark.parametrize("check", ["footguns", "no-tmp"])
def test_unreadable_input_blocks_strict_scan(tmp_path, monkeypatch, check):
    from pathlib import Path
    from shutil import copyfile
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("check-windows-footguns.py", "check_no_tmp_literals.py"):
        copyfile(Path(__file__).resolve().parents[2] / "scripts" / name, scripts / name)
    path = scripts / "sample.py"
    path.write_bytes(b"")
    original = Path.read_text

    def read(self, *args, **kwargs):
        if self == path:
            raise PermissionError("unreadable")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(PermissionError, match="unreadable"):
        list(gate.sources(tmp_path, {check}, []))


def test_worker_debt_is_exact_and_never_transfers():
    from scripts.code_health import worker_debt as debt

    files = {debt.WORKER: debt.BLOB, debt.PIN: debt.WITNESS}
    one = Counter({debt.HIT: 1})
    assert not debt.blockers(files, one)
    assert one == Counter({debt.HIT: 1})
    for path in files:
        for replacement in (None, "changed"):
            bad = files.copy()
            if replacement:
                bad[path] = replacement
            else:
                del bad[path]
            with pytest.raises(RuntimeError):
                debt.blockers(bad, one)
    for path in ("copy.py", "renamed.py"):
        with pytest.raises(RuntimeError):
            debt.blockers({**files, path: debt.BLOB}, one)
    for index, value in enumerate(("elsewhere.py", "TID252", (37, "main", "dispatch"),
                                   "other source", 14, "different message")):
        altered = list(debt.HIT)
        altered[index] = value
        with pytest.raises(RuntimeError):
            debt.blockers(files, Counter({tuple(altered): 1}))
    for changed in (Counter(), one + one):
        with pytest.raises(RuntimeError):
            debt.blockers(files, changed)
    for rule in ("TID251", "TID252", "S101"):
        other = finding(rule=rule)
        assert debt.blockers(files, one + Counter([other])) == Counter([other])


def test_external_pin_and_anchor_are_required(monkeypatch, tmp_path):
    from scripts.code_health import worker_debt as debt

    for fail in range(11):
        calls = []

        def lookup(repo, *args):
            calls.append(args)
            if len(calls) == fail + 1:
                raise RuntimeError("missing evidence")
            if args[:2] == ("cat-file", "-e"):
                return ""
            return expected[args]

        expected = debt_test_objects(debt)
        monkeypatch.setattr(debt.gitio, "git", lookup)
        with pytest.raises(RuntimeError, match="missing evidence"):
            debt.prove(tmp_path, "base")


    for ref in expected:
        if ref[0] == "rev-parse":
            with monkeypatch.context() as patch:
                def mismatch(repo, *args, changed=ref):
                    return "altered" if args == changed else expected.get(args, "")

                patch.setattr(debt.gitio, "git", mismatch)
                with pytest.raises(RuntimeError, match="mismatch"):
                    debt.prove(tmp_path, "base")

def debt_test_objects(debt):
    return {
        ("merge-base", "--is-ancestor", debt.ANCHOR, "base"): "",
        ("rev-parse", "--verify", debt.ANCHOR + "^{tree}"): debt.ANCHOR_TREE,
        ("rev-parse", "--verify", debt.UPSTREAM + "^{tree}"): debt.UPSTREAM_TREE,
        ("rev-parse", "--verify", debt.UPSTREAM + ":pm/__init__.py"): debt.FACADE,
        ("rev-parse", "--verify", debt.UPSTREAM + ":pm/operations.py"): debt.OPERATIONS,
        ("rev-parse", "--verify", debt.UPSTREAM + ":pm/_uv.py"): debt.PRIVATE,
    }

def test_actual_worker_identity_and_retirement(tmp_path):
    from pathlib import Path
    from shutil import copyfile
    from scripts.code_health import worker_debt as debt

    root = Path(__file__).resolve().parents[2]
    entries = {}
    for name in (debt.WORKER, debt.PIN, "ruff.toml", "semantier-runtime/pyproject.toml"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        copyfile(root / name, tmp_path / name)
        entries[name] = gate.gitio.git(tmp_path, "hash-object", name).strip()
    command = gate.resolve_ruff(root)
    actual = gate.collect(tmp_path, entries, {"ruff"}, command)
    assert actual[debt.HIT] == 1
    assert not debt.blockers(entries, actual)
    worker = tmp_path / debt.WORKER
    worker.write_text("from pm import python_toolchain_ready\n", encoding="utf-8")
    entries[debt.WORKER] = gate.gitio.git(tmp_path, "hash-object", debt.WORKER).strip()
    clean = gate.collect(tmp_path, entries, {"ruff"}, command)
    assert not clean[debt.HIT]
    with pytest.raises(RuntimeError, match="retire"):
        debt.blockers(entries, clean)

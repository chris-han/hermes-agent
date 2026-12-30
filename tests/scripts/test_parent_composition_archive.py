"""Real Git archive checks for the Windows product composition before PM starts."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest

from scripts.bundles.desktop_toolchain import bootstrap_environment, run_preparation
from scripts.bundles.parent_composition import verify
from scripts.bundles.payload import INERT_SNAPSHOT_DIRS, snapshot


_NOTICE = b"Model license notice\nExact bytes required\n"
_REPO = Path(__file__).resolve().parents[2]
_PROFILE = b"""
[project.optional-dependencies]
fixture = []
[tool.hermes.windows-cpu-distribution]
extras = ["fixture"]
"""


def _git(repository, *arguments, env=None):
    return subprocess.check_output(
        ["git", *arguments], cwd=repository, env=env, stderr=subprocess.PIPE,
    )


def _source(tmp_path, *, digest):
    source = tmp_path / "source"
    parent = source / "semantier-runtime"
    parent.mkdir(parents=True)
    (source / "pyproject.toml").write_bytes(_PROFILE)
    helpers = source / "ui-tui/scripts"
    helpers.mkdir(parents=True)
    for name in ("gateway_bootstrap.py", "clipboard_image.py"):
        (helpers / name).write_bytes(b"#!/usr/bin/env python3\n# Linux helper\n")
    (parent / "MODEL-NOTICE.txt").write_bytes(_NOTICE)
    (parent / "composition.json").write_text(json.dumps({
        "files": [{"path": "MODEL-NOTICE.txt", "sha256": digest}],
    }), encoding="utf-8")
    return source


def _commit(source):
    _git(source, "init", "-q")
    _git(source, "add", ".")
    _git(source, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "-qm", "pinned Windows composition")
    return _git(source, "rev-parse", "HEAD").decode().strip()


@pytest.fixture
def isolated_git_defaults(tmp_path, monkeypatch):
    # This is a process-scoped test system file, not the host's Git config.
    system = tmp_path / "gitconfig-system"
    system.write_text("[core]\n  autocrlf = true\n  eol = crlf\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(system))
    for key in ("GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_COUNT",
                "GIT_CONFIG_PARAMETERS", "SEMANTIER_WSL_GIT_DISTRO"):
        monkeypatch.delenv(key, raising=False)
    home = tmp_path / "ambient-home"
    home.mkdir()
    user = home / ".gitconfig"
    user.write_text("[core]\n  autocrlf = false\n  eol = lf\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    import os
    return dict(os.environ)


def test_snapshot_preserves_manifest_bytes_when_worker_loses_user_git_defaults(
    tmp_path, monkeypatch, isolated_git_defaults,
):
    digest = hashlib.sha256(_NOTICE).hexdigest()
    source = _source(tmp_path, digest=digest)
    revision = _commit(source)
    environment = bootstrap_environment(
        source, tmp_path / "work", tmp_path / "cache", isolated_git_defaults,
    )
    Path(environment["HOME"]).mkdir(parents=True)
    for name in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, environment[name])
    assert _git(source, "config", "--show-scope", "--get", "core.autocrlf").strip() == b"system\ttrue"
    unguarded = _git(source, "archive", revision, "--", "semantier-runtime")
    with tarfile.open(fileobj=io.BytesIO(unguarded)) as archive:
        assert archive.extractfile("semantier-runtime/MODEL-NOTICE.txt").read() == _NOTICE.replace(
            b"\n", b"\r\n",
        )
    staged = tmp_path / "payload"
    snapshot(source, revision, staged, exclude=INERT_SNAPSHOT_DIRS)
    assert verify(staged / "semantier-runtime")["files"][0]["sha256"] == digest
    assert (staged / "semantier-runtime/MODEL-NOTICE.txt").read_bytes() == _NOTICE
    assert (staged / "ui-tui/scripts/gateway_bootstrap.py").read_bytes() == b"#!/usr/bin/env python3\n# Linux helper\n"
    assert _git(source, "config", "--show-scope", "--get", "core.autocrlf").strip() == b"system\ttrue"


def test_bad_composition_stops_the_isolated_launcher_before_pm_bootstrap(
    tmp_path, isolated_git_defaults, capfd,
):
    source = _source(tmp_path, digest="0" * 64)
    modules = ("scripts/bundles/payload.py", "scripts/bundles/git_command.py",
               "scripts/bundles/parent_composition.py", "pm/features.py")
    for name in modules:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_REPO / name, target)
    (source / "pm/__init__.py").write_text(
        "def current_target(): return 'win32-x64'\n", encoding="utf-8",
    )
    (source / "pm/runtime.py").write_text(
        "raise AssertionError('PM must not run on a rejected snapshot')\n", encoding="utf-8",
    )
    revision = _commit(source)
    request = tmp_path / "request.json"
    request.write_text("{}", encoding="utf-8")
    assert run_preparation(source, tmp_path / "work", tmp_path / "cache", request,
                           revision=revision) != 0
    error = capfd.readouterr().err
    assert "parent composition integrity mismatch: MODEL-NOTICE.txt" in error
    assert "PM must not run" not in error


@pytest.mark.parametrize("provider", [b"ASSETS = {}\n", b"\xef\xbb\xbfASSETS = {}\n"], ids=["plain", "utf8-bom"])
def test_native_source_composition_preserves_committed_resource_paths_and_bytes(tmp_path, isolated_git_defaults, provider):
    from scripts.build_hermes_windows import stage_parent_composition
    from scripts.bundles.parent_composition import DESKTOP_SOURCES, verify_desktop_sources

    source = tmp_path / "Runtime source"
    agent = tmp_path / "Agent source"
    agent.mkdir()
    _git(agent, "init", "-q")
    licenses = "docs/operational/evidence/windows-cpu-sensevoice-package-v1/"
    registry = {
        "bootstrap/__init__.py", "bootstrap/industry_simulator/__init__.py",
        "bootstrap/industry_simulator/registry.py",
    }
    for key in [
        *registry, *DESKTOP_SOURCES, "bootstrap/industry_simulator/excluded/plugin.py",
        "bootstrap/industry_simulator/excluded/dataset_manifest.json",
        "src/plugins/tender_journey/__init__.py", "src/agents/webapi/session_routes.py",
        "src/plugins/unrelated_new_domain/__init__.py", "src/agents/launcher.py",
        "src/prompts/chat/unrelated-domain.json", "src/services/tender_delivery.py",
        "bootstrap/common_knowledge/a", "docs/workshop/materials/b", "pyproject.toml",
        *(licenses + name for name in ("FunASR-MODEL-LICENSE.txt", "export-LICENSE.txt",
                                       "SenseVoice-model-card.md", "license-provenance.json")),
    ]:
        target = source / key
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(provider if key.endswith(".py") else "声音\n".encode())
    revision = _commit(source)
    destination = stage_parent_composition(source, agent)
    metadata = verify(destination)
    assert metadata["parent_commit"] == revision
    sources = {entry["path"] for entry in metadata["files"] if entry["path"].startswith("src/")}
    assert sources == DESKTOP_SOURCES
    assert {
        "src/plugins/sensevoice_stt/provider.py", "src/prompts/chat/native-duplex-voice.json",
        "src/agents/native_installed_registration.py", "src/services/deterministic_rule_evaluator.py",
        "src/agents/operations/collection-definition-v2.json",
        "src/agents/operations/metric-definition-v1.json", "src/agents/operations/metric-definition-v2.json",
    } <= sources
    assert "src/agents/sessiondb_dev_fs.py" not in sources
    assert not (destination / "src/plugins/tender_journey").exists()
    assert not (destination / "src/agents/webapi/session_routes.py").exists()
    assert {entry["path"] for entry in metadata["files"]
            if entry["path"].startswith("bootstrap/")} == registry | {"bootstrap/common_knowledge/a"}
    assert not (destination / "composition.json").read_bytes().count(b"\r")
    # Compare exact bytes in two Git calls, independent of the Git object format.
    def assert_tree(repo, prefix, names):
        with io.BytesIO(subprocess.check_output(
            ["git", "cat-file", "--batch"], cwd=repo,
            input=b"".join((prefix + name + "\n").encode() for name in names),
        )) as blobs:
            for name in names:
                _, kind, size = blobs.readline().split()
                assert kind == b"blob"
                assert blobs.read(int(size)) == (destination / name).read_bytes()
                assert blobs.read(1) == b"\n"
            assert not blobs.read()

    names = [entry["path"] for entry in metadata["files"]]
    assert all("\\" not in name for name in names)
    assert_tree(agent, ":semantier-runtime/", names)
    assert_tree(source, revision + ":", [name for name in names if name != "MODEL-NOTICE.txt"])
    rogue = destination / "src/plugins/unrelated_new_domain/__init__.py"
    rogue.parent.mkdir()
    rogue.write_bytes(provider)
    with pytest.raises(ValueError, match="inventory mismatch"):
        verify_desktop_sources(destination, metadata)

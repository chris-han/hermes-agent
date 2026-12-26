"""Native profile import uses only the selected profile owner's private namespace."""
import io
import os
from pathlib import Path
import tarfile
import tempfile

import pytest

import hermes_constants as homes
from hermes_cli import profiles


@pytest.fixture
def owner(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "synthetic.tar.gz"
    with tarfile.open(path, "w:gz") as out:
        for name, data in (("config.yaml", b"model: offline\n"), ("memories/note", b"exact\x00bytes"),
                           ("cache", b"foreign"), ("installs/old/pm", b"foreign")):
            entry = tarfile.TarInfo("portable/" + name)
            entry.size = len(data)
            out.addfile(entry, io.BytesIO(data))
    return path


def test_real_import_with_unusable_ambient_temp_and_active_sibling(owner, archive, tmp_path, monkeypatch):
    active = owner / "profiles" / "sibling"
    active.mkdir(parents=True)
    (active / "config.yaml").write_bytes(b"keep")
    monkeypatch.setenv("HERMES_HOME", str(active))
    blocked = tmp_path / "blocked"
    blocked.touch()
    monkeypatch.setattr(tempfile, "tempdir", str(blocked))
    token = homes.set_profile_owner_root_override(owner)
    try:
        published = profiles.import_profile(str(archive), "restored")
        assert profiles.get_profile_dir("restored") == published == active.parent / "restored"
        assert profiles.profile_exists("restored")
        assert (published / "config.yaml").read_bytes() == b"model: offline\n"
        assert (published / "memories/note").read_bytes() == b"exact\x00bytes"
        assert not (published / "cache").exists()
        assert not (published / "installs").exists()
        assert (active / "config.yaml").read_bytes() == b"keep"
        assert not (active / "profiles").exists()
        assert tempfile.tempdir == str(blocked)
    finally:
        homes.reset_profile_owner_root_override(token)


@pytest.mark.platforms("posix")
def test_internal_namespace_alias_does_not_create_peer_lock_or_profile(owner, archive):
    peer = owner / "peer"
    peer.mkdir()
    (owner / "profiles").symlink_to(peer, target_is_directory=True)
    with pytest.raises(ValueError, match="namespace"):
        profiles.import_profile(str(archive))
    assert not list(peer.iterdir())


def test_late_duplicate_never_becomes_an_implicit_subdirectory(owner, archive, monkeypatch):
    target = owner / "profiles" / "restored"
    read = tarfile.TarFile.extractfile

    def concurrent_target(reader, member):
        if not target.exists():
            target.mkdir()
            (target / "existing").write_bytes(b"keep")
        return read(reader, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", concurrent_target)
    with pytest.raises(FileExistsError):
        profiles.import_profile(str(archive), "restored")
    assert [p.name for p in target.iterdir()] == ["existing"]
    assert (target / "existing").read_bytes() == b"keep"
    assert set(target.parent.iterdir()) == {target, target.parent / ".lifecycle.lock"}


def test_cli_stages_in_hidden_owner_directory_while_locked(owner, archive, monkeypatch, capsys):
    from argparse import Namespace
    from hermes_cli import profile_cmd
    from pm.filesystem import lock_fd

    namespace = owner / "profiles"
    extracted = []
    read = tarfile.TarFile.extractfile

    def observe(reader, member):
        lock = namespace / ".lifecycle.lock"
        stage, = [p for p in namespace.iterdir() if p != lock]
        assert stage.name.startswith(".") and stage.is_dir() and not stage.is_symlink()
        assert profiles.list_profile_names() == ["default"]
        if os.name == "posix":
            assert not stage.stat().st_mode & 0o077
            with lock.open("r+b") as probe:
                assert not lock_fd(probe.fileno(), wait=False)
        extracted.append(stage)
        return read(reader, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", observe)
    monkeypatch.setattr(profiles, "check_alias_collision", lambda name: "no shell changes in tests")
    args = Namespace(profile_action="import", archive=str(archive), import_name=None)
    profile_cmd.cmd_profile(args)
    assert "Imported profile 'portable'" in capsys.readouterr().out
    assert len(set(extracted)) == 1 and not extracted[0].exists()
    assert (namespace / "portable" / "memories/note").read_bytes() == b"exact\x00bytes"
    with pytest.raises(SystemExit) as failed:
        profile_cmd.cmd_profile(args)
    assert failed.value.code == 1 and "already exists" in capsys.readouterr().out
    assert set(namespace.iterdir()) == {namespace / "portable", namespace / ".lifecycle.lock"}


@pytest.mark.parametrize("case", ["traversal", "multiroot", "symlink", "hardlink", "default"])
def test_invalid_archive_never_publishes_or_leaves_staging(owner, tmp_path, case):
    path = tmp_path / "invalid.tar.gz"
    outside = tmp_path / "outside"
    outside.write_bytes(b"keep")
    with tarfile.open(path, "w:gz") as out:
        out.addfile(tarfile.TarInfo("portable/config.yaml"), io.BytesIO())
        if case != "default":
            name = {"traversal": "portable/../../outside", "multiroot": "second/extra"}.get(case, "portable/link")
            entry = tarfile.TarInfo(name)
            if case in ("symlink", "hardlink"):
                entry.type = tarfile.SYMTYPE if case == "symlink" else tarfile.LNKTYPE
                entry.linkname = str(outside)
            out.addfile(entry, io.BytesIO())
    with pytest.raises(ValueError):
        profiles.import_profile(str(path), "default" if case == "default" else "selected")
    assert outside.read_bytes() == b"keep"
    assert [p.name for p in (owner / "profiles").iterdir()] == [".lifecycle.lock"]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("case", ["broken", "link", "empty", "file", "tombstone"])
def test_no_existing_target_is_reused(owner, archive, tmp_path, case):
    target = owner / "profiles" / "portable"
    target.parent.mkdir()
    peer = tmp_path / "other"
    if case in ("broken", "link"):
        if case == "link":
            peer.mkdir()
        target.symlink_to(peer, target_is_directory=True)
    elif case == "file":
        target.write_bytes(b"keep")
    elif case == "tombstone":
        homes.mark_named_profile_deleted(target)
    else:
        target.mkdir()
    with pytest.raises(FileExistsError):
        profiles.import_profile(str(archive))
    if case == "tombstone":
        assert not target.exists() and homes.named_profile_is_deleted(target)
    elif case in ("broken", "link"):
        assert target.is_symlink() and target.readlink() == peer
        assert not list(peer.glob("*"))
    elif case == "file":
        assert target.read_bytes() == b"keep"
    else:
        assert not list(target.iterdir())


@pytest.mark.parametrize("case", ["host", "scoped", "conflict", "missing", "unbound"])
def test_protected_import_never_guesses_an_owner(owner, archive, tmp_path, case):
    from gateway import execution_boundary as eb
    intended = tmp_path / "workspace"
    peer = tmp_path / "peer"
    original = eb.get_execution_boundary_provider()
    token = homes.set_profile_owner_root_override(intended) if case in ("scoped", "conflict") else None
    bound = {"host": intended, "conflict": peer}.get(case)
    scope = eb.ExecutionBoundary("fixture", paths=eb.BoundaryPaths(profile_owner_root=bound),
                                 policy=eb.BoundaryPolicy(require_boundary=True))
    try:
        eb.replace_execution_boundary_provider(object())
        with eb.bind_execution_boundary(None if case in ("scoped", "unbound") else scope):
            if case in ("host", "scoped"):
                target = profiles.import_profile(str(archive))
                assert target == intended / "profiles" / "portable"
                assert (target / "memories/note").read_bytes() == b"exact\x00bytes"
            else:
                with pytest.raises((RuntimeError, ValueError), match="owner"):
                    profiles.import_profile(str(archive))
                assert not intended.exists()
        assert not peer.exists() and not list(owner.iterdir())
    finally:
        eb.replace_execution_boundary_provider(original)
        if token is not None:
            homes.reset_profile_owner_root_override(token)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("case", ["owner-link", "external-link", "writable", "lock-link", "foreign-uid"])
def test_unsafe_namespace_refused_before_extraction(owner, archive, tmp_path, monkeypatch, case):
    namespace = owner / "profiles"
    peer = tmp_path / "peer"
    peer.mkdir()
    if case == "owner-link":
        link = tmp_path / "owner-link"
        link.symlink_to(peer, target_is_directory=True)
        monkeypatch.setenv("HERMES_HOME", str(link))
    elif case == "external-link":
        namespace.symlink_to(peer, target_is_directory=True)
    else:
        namespace.mkdir()
        if case == "writable":
            namespace.chmod(0o777)
        elif case == "lock-link":
            (namespace / ".lifecycle.lock").symlink_to(peer / "not-a-lock")
        else:
            # Exercise the UID comparison only. The test process keeps its real identity.
            foreign_uid = namespace.stat().st_uid + 1
            monkeypatch.setattr(os, "getuid", lambda: foreign_uid)
    with pytest.raises(ValueError):
        profiles.import_profile(str(archive))
    assert not list(peer.iterdir())
    assert not (namespace / "portable").exists()
    if case == "writable":
        assert not list(namespace.iterdir())


def test_failure_to_strip_foreign_runtime_cleans_the_whole_batch(owner, archive, monkeypatch):
    import shutil
    remove = shutil.rmtree

    def locked_runtime(path, *args, **kwargs):
        if Path(path).name == "installs":
            raise PermissionError("test locked runtime")
        return remove(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", locked_runtime)
    with pytest.raises(PermissionError, match="locked runtime"):
        profiles.import_profile(str(archive))
    assert [p.name for p in (owner / "profiles").iterdir()] == [".lifecycle.lock"]


def test_concurrent_import_has_one_publication_and_cold_desktop_readback(owner, archive):
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    import sys

    def restore():
        try:
            return profiles.import_profile(str(archive), "retained")
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(restore) for _ in range(2)]
    target = owner / "profiles" / "retained"
    assert {future.result() for future in results} == {target, None}
    assert set(target.parent.iterdir()) == {target, target.parent / ".lifecycle.lock"}
    code = """
from pathlib import Path
import sys
from hermes_cli.profiles import get_profile_dir
from hermes_cli.profiles_desktop import _validate_profile
root = Path(sys.argv[1])
assert _validate_profile(root, 'retained')
assert get_profile_dir('retained') == root / 'profiles' / 'retained'
assert (get_profile_dir('retained') / 'memories/note').read_bytes() == b'exact\\x00bytes'
"""
    subprocess.run([sys.executable, "-c", code, str(owner)], check=True, timeout=30)


@pytest.mark.parametrize("case", ["owner", "target-link"])
@pytest.mark.platforms("posix")
def test_changed_binding_or_late_link_aborts_publication(owner, archive, tmp_path, monkeypatch, case):
    from hermes_cli import archive_safe

    peer = tmp_path / "other"
    peer.mkdir()
    target = owner / "profiles" / "portable"
    extract = archive_safe.safe_extract_targz
    changed = []

    def changed_after_unpack(*args):
        extract(*args)
        if case == "owner":
            changed.append(homes.set_profile_owner_root_override(peer))
        else:
            target.symlink_to(peer, target_is_directory=True)

    monkeypatch.setattr(archive_safe, "safe_extract_targz", changed_after_unpack)
    try:
        with pytest.raises((ValueError, FileExistsError)):
            profiles.import_profile(str(archive))
    finally:
        if changed:
            homes.reset_profile_owner_root_override(changed[0])
    assert not list(peer.iterdir())
    assert not list(target.parent.glob(".import-*"))
    if case == "owner":
        assert not target.exists()
    else:
        assert target.is_symlink() and target.readlink() == peer


@pytest.mark.platforms("windows")
def test_native_windows_desktop_applies_protected_acl_to_import(owner, archive, monkeypatch):
    security = pytest.importorskip("win32security")
    from hermes_cli import config_home
    monkeypatch.setenv("SEMANTIER_MANAGED_RUNTIME", "1")
    assert config_home.uses_desktop_owned_directories()
    published = profiles.import_profile(str(archive), "restored")
    descriptor = security.GetFileSecurity(str(published), security.DACL_SECURITY_INFORMATION)
    control, _ = descriptor.GetSecurityDescriptorControl()
    assert control & security.SE_DACL_PROTECTED
    assert (published / "config.yaml").read_bytes() == b"model: offline\n"


@pytest.mark.platforms("windows")
def test_native_windows_rejects_namespace_junction(owner, archive, tmp_path):
    import _winapi

    peer = tmp_path / "other"
    peer.mkdir()
    _winapi.CreateJunction(str(peer), str(owner / "profiles"))
    with pytest.raises(ValueError, match="namespace"):
        profiles.import_profile(str(archive))
    assert not list(peer.iterdir())


def test_inaccessible_target_is_not_treated_as_absent(owner, archive, monkeypatch):
    target = owner / "profiles" / "portable"
    original = os.lstat

    def unavailable(path, *args, **kwargs):
        if os.fspath(path) == str(target):
            raise PermissionError("target status unavailable")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", unavailable)
    with pytest.raises(PermissionError, match="target status unavailable"):
        profiles.import_profile(str(archive))
    assert [item.name for item in target.parent.iterdir()] == [".lifecycle.lock"]

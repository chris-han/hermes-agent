"""Windows first-use permissions for the signed Desktop launch path."""

import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows directory ACL")


def test_fresh_directory_uses_the_native_owner_without_inherited_writers(tmp_path):
    import win32security as security
    from hermes_cli.windows_desktop_directory import create, verify

    directory = tmp_path / "首次使用 ' & [1]"
    create(directory)
    assert directory.is_dir()
    verify(directory)
    descriptor = security.GetFileSecurity(str(directory), security.DACL_SECURITY_INFORMATION)
    assert descriptor.GetSecurityDescriptorControl()[0] & security.SE_DACL_PROTECTED
    assert descriptor.GetSecurityDescriptorDacl().GetAceCount() == 3
    with pytest.raises(FileExistsError):
        create(directory)


def test_refuses_existing_or_missing_parents_without_modification(tmp_path):
    from hermes_cli.windows_desktop_directory import create, verify

    existing = tmp_path / "old"
    existing.mkdir()
    marker = existing / "marker"
    marker.write_bytes(b"retain")
    with pytest.raises(FileExistsError):
        create(existing)
    with pytest.raises(OSError):
        verify(existing)
    with pytest.raises(OSError):
        create(tmp_path / "absent" / "child")
    with pytest.raises(OSError):
        create(marker / "child")
    with pytest.raises(ValueError):
        create(Path("relative"))
    assert marker.read_bytes() == b"retain"
    assert not (tmp_path / "absent").exists()


def test_refuses_reparse_parents_and_existing_files(tmp_path):
    import _winapi
    from hermes_cli.windows_desktop_directory import create

    real = tmp_path / "real"
    real.mkdir()
    junction = tmp_path / "link"
    _winapi.CreateJunction(str(real), str(junction))
    try:
        with pytest.raises(OSError):
            create(junction / "child")
        assert not (real / "child").exists()
    finally:
        os.rmdir(junction)

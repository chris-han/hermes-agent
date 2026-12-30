"""Initialize one new managed Desktop root before Electron writes its profile."""

import stat
import sys
from pathlib import Path


def _check_directory(directory: Path) -> None:
    for part in (directory, *directory.parents):
        info = part.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise OSError("A local directory without reparse points is required")


def verify(directory: Path) -> None:
    """Require the exact protected descriptor assigned by the Desktop owner."""
    import ntsecuritycon as rights
    import win32api
    import win32con
    import win32security as security

    _check_directory(directory)
    token = security.OpenProcessToken(win32api.GetCurrentProcess(), win32con.TOKEN_QUERY)
    try:
        user = security.GetTokenInformation(token, security.TokenUser)[0]
    finally:
        token.Close()
    sd = security.GetFileSecurity(
        str(directory), security.OWNER_SECURITY_INFORMATION | security.DACL_SECURITY_INFORMATION
    )
    dacl = sd.GetSecurityDescriptorDacl()
    if (sd.GetSecurityDescriptorOwner() != user or dacl is None
            or not sd.GetSecurityDescriptorControl()[0] & security.SE_DACL_PROTECTED):
        raise OSError("Desktop directory owner or protection mismatch")
    expected = {security.ConvertSidToStringSid(user), "S-1-5-18", "S-1-5-32-544"}
    flags = rights.OBJECT_INHERIT_ACE | rights.CONTAINER_INHERIT_ACE
    for index in range(dacl.GetAceCount()):
        header, access, principal = dacl.GetAce(index)
        sid = security.ConvertSidToStringSid(principal)
        if (header != (security.ACCESS_ALLOWED_ACE_TYPE, flags)
                or access != rights.FILE_ALL_ACCESS or sid not in expected):
            raise OSError("Unexpected Desktop directory permission")
        expected.remove(sid)
    if expected:
        raise OSError("Missing Desktop directory permission")


def create(directory: Path) -> None:
    from hermes_cli.config_home import create_desktop_owned_directory

    if not directory.is_absolute() or len(directory.drive) != 2 or ".." in directory.parts:
        raise ValueError("Desktop directory must be an absolute local path")
    _check_directory(directory.parent)
    try:
        directory.lstat()
    except FileNotFoundError:
        create_desktop_owned_directory(directory)
    else:
        raise FileExistsError("Desktop directory already exists")
    verify(directory)


if __name__ == "__main__":
    # The installer stamp supplies the dependency root. Only its signed .pth
    # entries may initialize pywin32, with ambient Python paths disabled.
    import site

    if sys.platform != "win32" or not (sys.flags.isolated and sys.flags.no_site):
        raise SystemExit("An isolated Windows payload is required")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    site.addsitedir(sys.argv[1])
    create(Path(sys.argv[2]))

"""Initial profile files, written on the staging tree before publication."""
import contextlib
from pathlib import Path
from typing import Optional


def finish_profile_layout(profile_dir: Path, *, no_skills: bool, clone_all: bool,
                           description: Optional[str], soul: Optional[str] = None) -> None:
    """Seed files a fresh profile owns from day one; runs on the staging tree before publish."""
    from hermes_cli.profiles import (
        _seed_file_if_missing, _PLACEHOLDER_ENV, NO_BUNDLED_SKILLS_MARKER,
        _migrate_profile_config_if_outdated, write_profile_meta,
    )
    if soul is not None:
        (profile_dir / "SOUL.md").write_text(soul, encoding="utf-8")

    # Seed an empty .env so the profile owns a credentials file from day one. Without it,
    # profile-scoped env writes (dashboard Channels/Keys pages, `hermes -p <name> auth add`)
    # had no file until first write and the profile silently inherited shell API keys —
    # read by users as "the new profile reads the root .env". Skipped when a clone copied one.
    _seed_file_if_missing(profile_dir / ".env", _PLACEHOLDER_ENV, 0o600)

    # Default SOUL.md to customize immediately (skipped when a clone already provided one).
    with contextlib.suppress(Exception):  # best-effort — don't fail profile creation over this
        from hermes_cli.default_soul import managed_soul_template
        _seed_file_if_missing(profile_dir / "SOUL.md", managed_soul_template())

    # Opt-out marker read by seed_profile_skills() and `hermes update`'s all-profile sync
    # (the feature still works via the empty skills/ dir if this fails).
    if no_skills:
        _seed_file_if_missing(
            profile_dir / NO_BUNDLED_SKILLS_MARKER,
            "This profile opted out of bundled-skill seeding (`hermes profile create --no-skills`).\n"
            "Delete this file to re-enable sync on the next `hermes update`.\n",
        )

    # Migrate config-only clones now so desktop/status don't warn that a just-created
    # profile is v0/outdated; --clone-all snapshots stay byte-for-byte apart from the
    # explicit runtime/history stripping above.
    if not clone_all:
        _migrate_profile_config_if_outdated(profile_dir)

    # Description last, so a partial-create failure doesn't strand a description file.
    if description and description.strip():
        with contextlib.suppress(Exception):  # non-fatal — `hermes profile describe` works later
            write_profile_meta(profile_dir, description=description.strip(), description_auto=False)


def _check_import_namespace(owner: Path, *, before_lock: bool = False) -> None:
    """Reject redirected or unowned import roots before the lifecycle lock writes its file."""
    import os
    import stat
    from gateway.execution_boundary import current_execution_boundary, get_execution_boundary_provider
    from hermes_constants import _PROFILE_OWNER_ROOT
    from pm.filesystem import is_junction

    # A signed host may supply the owner directly, before any execution session exists.
    # Never substitute the launch profile for an absent or conflicting host selection.
    scoped = _PROFILE_OWNER_ROOT.get()
    boundary = current_execution_boundary()
    bound = boundary.paths.profile_owner_root if boundary is not None else None
    if any(root is not None and root != owner for root in (scoped, bound)):
        raise ValueError("Profile owner conflicts with governed host binding")
    if bound is None and scoped is None and get_execution_boundary_provider() is not None:
        raise ValueError("Host-bound profile owner root required")

    getuid = getattr(os, "getuid", None)
    for directory in (owner, owner / "profiles"):
        try:
            info = directory.lstat()
        except FileNotFoundError:
            if before_lock:
                continue  # The ordinary lifecycle lock creates the namespace.
            raise
        if not stat.S_ISDIR(info.st_mode) or is_junction(directory):
            raise ValueError("Profile namespace must be a direct directory under its owner")
        if getuid is not None and (info.st_uid != getuid() or info.st_mode & 0o022):
            raise ValueError("Profile namespace must be owned and writable only by the current user")


def _stage_profile_import(archive: Path, archive_root: str, scratch: Path) -> Path:
    """Prepare one unpublished tree inside the locked owner's private import directory."""
    import shutil
    from hermes_cli.archive_safe import safe_extract_targz
    from hermes_cli.config_home import create_desktop_owned_directory, uses_desktop_owned_directories
    from hermes_cli.home_data_layout import PM_RUNTIME_ROOT_DIRS
    from pm.filesystem import is_junction

    desktop = uses_desktop_owned_directories()
    unpack = scratch / "incoming" if desktop else scratch
    if desktop:
        create_desktop_owned_directory(unpack)
    safe_extract_targz(archive, unpack)
    extracted = unpack / archive_root
    if extracted.is_symlink() or is_junction(extracted) or not extracted.is_dir():
        raise ValueError(f"Profile archive root is missing or invalid: {archive_root}")
    # A failed strip must not publish the previous machine's PM selection.
    for child in extracted.iterdir():
        if child.name in PM_RUNTIME_ROOT_DIRS:
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    if not desktop:
        return extracted
    # Preserve the explicit Desktop DACL on the directory ultimately renamed
    # into place. Only this import owns the hidden, random scratch directory.
    staged = scratch / "profile"
    create_desktop_owned_directory(staged)
    shutil.copytree(extracted, staged, symlinks=True, dirs_exist_ok=True)
    return staged

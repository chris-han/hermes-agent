"""Bind the selected native home for the lifetime of a Runtime call."""
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


@contextmanager
def bind_profile_home(home: Path | str) -> Iterator[None]:
    """Context-local only. A home never supplies an actor or authorizes IO."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(home)
    try:
        yield
    finally:
        reset_hermes_home_override(token)


@contextmanager
def bind_workspace_profile(home: Path | str, *, session_id: str | None = None,
                           prepared: bool = False) -> Iterator[None]:
    """Use the governed workspace owner for validation and child-process paths."""
    from runtime_paths import bind_workspace_env, bind_workspace_session_env, workspace_session_segment

    target = Path(home).expanduser().resolve()
    if session_id is None:
        binding = bind_workspace_env(target, prepared=prepared)
    else:
        segment = workspace_session_segment(target.name, session_id)
        if ":" in segment:
            raise PermissionError("Session does not belong to the active Workspace")
        binding = bind_workspace_session_env(target, session_id, prepared=prepared)
    with bind_profile_home(target), binding:
        yield

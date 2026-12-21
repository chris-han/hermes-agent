"""Read the configured Workspace session mode before loading host code or credentials."""
from enum import Enum, auto
import os


class SessionMode(Enum):
    LOCAL = auto()
    POSTGRES_HISTORY = auto()
    POSTGRES_EXCLUSIVE = auto()


def workspace_session_mode() -> SessionMode:
    """Select the execution path. A configured path alone grants no store access."""
    backend = os.environ.get("HERMES_STATE_BACKEND", "sqlite").strip().lower()
    if backend == "sqlite":
        return SessionMode.LOCAL
    if backend != "postgresql":
        raise ValueError("Unsupported HERMES_STATE_BACKEND")
    if os.environ.get("SEMANTIER_SESSIONDB_DEV_EXCLUSIVE_CREATE") == "1":
        return SessionMode.POSTGRES_EXCLUSIVE
    return SessionMode.POSTGRES_HISTORY

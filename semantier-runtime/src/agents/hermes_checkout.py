"""Resolve the pinned Hermes tree without importing the hosted launcher."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def _packaged_hermes_root() -> Path | None:
    from pm.features import runtime_distribution_extras
    if runtime_distribution_extras() is None:
        return None
    from pm.paths import repo_root
    root = repo_root().resolve()
    if Path(__file__).resolve().parents[2] != root / "semantier-runtime":
        raise RuntimeError("packaged Semantier source is outside its bound composition")
    if not (root / "semantier-runtime/composition.json").is_file():
        raise RuntimeError("packaged Semantier composition manifest is missing")
    return root


def _repo_hermes_agent_root() -> Path:
    return _packaged_hermes_root() or Path(__file__).resolve().parents[2] / "hermes-agent"


def _repo_source_root() -> Path:
    return Path(__file__).resolve().parents[2] / "src"


def ensure_repo_hermes_agent_on_path() -> None:
    prefer_hermes_checkout(_repo_hermes_agent_root(), _repo_source_root())


def prefer_hermes_checkout(hermes_agent_root: Path, source_root: Path) -> None:
    """Prefer the repository Hermes Agent checkout for Semantier runs.

    ``uv`` installs path dependencies as wheels unless they are explicitly
    editable. The Semantier repo carries local Hermes Agent changes, so the
    runtime wrapper must place the checkout ahead of site-packages before
    importing ``hermes_cli`` or ``gateway.run``. Keep repo source paths ahead
    of the checkout because Semantier owns top-level packages such as
    ``plugins`` that would otherwise be shadowed by Hermes Agent packages.
    """
    if not hermes_agent_root.exists():
        return
    resolved = hermes_agent_root.resolve()
    existing_checkout_indexes = []
    for index, existing in enumerate(sys.path):
        try:
            if Path(existing).resolve() == resolved:
                existing_checkout_indexes.append(index)
        except (OSError, RuntimeError):
            continue
    for index in reversed(existing_checkout_indexes):
        del sys.path[index]
    repo_roots = {
        Path(__file__).resolve().parents[2].resolve(),
        source_root.resolve(),
    }
    insert_at = 0
    for index, existing in enumerate(sys.path):
        try:
            if Path(existing or ".").resolve() in repo_roots:
                insert_at = index + 1
        except (OSError, RuntimeError):
            continue
    sys.path.insert(insert_at, str(hermes_agent_root))
    # Freeze platform-owned reference names before native profile dotenv/config
    # can change process environment. Only names are retained, never values.
    from tools.environments.local_env_policy import protect_platform_secret_names
    protect_platform_secret_names(os.environ)

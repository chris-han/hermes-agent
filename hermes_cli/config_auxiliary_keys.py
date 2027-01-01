"""Recognize explicit provider/model keys for dynamically registered auxiliary tasks."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def is_registered_auxiliary_key(segments: list[str], defaults: dict[str, Any]) -> bool:
    if (segments[0] != "auxiliary" or len(segments) != 3
            or segments[1] in defaults.get("auxiliary", {})
            or segments[2] not in {"provider", "model"}):
        return False
    try:
        from hermes_cli.plugins import get_plugin_auxiliary_tasks

        return any(entry.get("key") == segments[1] for entry in get_plugin_auxiliary_tasks())
    except Exception:
        logger.debug("Plugin auxiliary task discovery failed", exc_info=True)
        return False

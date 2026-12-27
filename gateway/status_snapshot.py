"""Ownership and profile boundaries for a gateway status snapshot."""
from __future__ import annotations

from typing import Any


def prepare_owner_snapshot(
    payload: dict[str, Any],
    current_record: dict[str, Any],
    *,
    clear_profile_platforms: bool,
    drop_profile_platforms: str | None,
) -> None:
    """Keep applicable platform history, but never inherit another process's Desktop lease."""
    payload.setdefault("platforms", {})
    if not isinstance(payload["platforms"], dict):
        payload["platforms"] = {}
    if clear_profile_platforms or drop_profile_platforms:
        drop_prefix = f"{drop_profile_platforms}:" if drop_profile_platforms else None
        payload["platforms"] = {
            k: v for k, v in payload["platforms"].items()
            if not isinstance(k, str) or ":" not in k
            or (drop_prefix is not None and not k.startswith(drop_prefix))
        }
    if any(payload.get(k) != current_record[k] for k in ("pid", "start_time")):
        payload.pop("desktop_service", None)
    payload.update({key: current_record[key] for key in ("kind", "pid", "argv", "start_time")})


def merge_status_snapshot(existing: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Keep independent writers' fields. Only the live gateway can publish its Desktop lease."""
    if not isinstance(existing, dict):
        return payload
    merged = {**existing, **payload}
    if "desktop_service" not in payload:
        merged.pop("desktop_service", None)
    return merged

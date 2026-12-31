"""Display identity and replay projection of a stored conversation row."""
from __future__ import annotations

import re

from hermes_state_identity import _restore_identity_columns


def native_playback_progress(playback) -> bool:
    """A voice progress cursor is display evidence, never an answer to replay."""
    return (isinstance(playback, dict) and playback.get("kind") == "progress"
            and isinstance(playback.get("epoch"), str) and re.fullmatch(r"[0-9a-f]{32}", playback["epoch"]) is not None
            and type(playback.get("origin")) is int and playback["origin"] >= 0
            and type(playback.get("generation")) is int and playback["generation"] > 0)


def project_conversation_row(row, msg, metadata, *, repair_alternation, include_row_ids, include_summary_markers):
    """Retain progress in addressed history without merging it into the real task result."""
    if metadata is not None:
        if (repair_alternation and row["role"] == "assistant" and not row["tool_calls"] and not row["display_kind"]
                and native_playback_progress(metadata.get("native_playback"))):
            return False
    if include_row_ids and row["id"] is not None:
        msg["_row_id"] = row["id"]
    # Durable identity is part of every projection, independent of the local row handle.
    _restore_identity_columns(row, msg)
    msg.update((col, row[col]) for col in ("api_content", "display_kind") if row[col])
    if metadata is not None:
        msg["display_metadata"] = metadata
    if include_summary_markers and row["_compressed_summary"]:
        msg["_compressed_summary"] = True
    return True

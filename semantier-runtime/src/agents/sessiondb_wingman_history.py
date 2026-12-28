"""Native Wingman history projection used by the signed read transaction."""

from pathlib import Path


def project_wingman_history(db, owner, requested, *, roster=False):
    """Project only the qualified canonical Bot Chat and its compression lineage."""
    from gateway.session_controls import display_projection
    from gateway.session_group_controls import profile_session_summary, readable_canonical_bot_chat
    from gateway.session_identity import authenticated_subject

    if not owner or db.scope.source_store_id != "winman-native-" + owner:
        raise PermissionError("Wingman history owner mismatch")
    subject = authenticated_subject({"provider": "semantier", "user_id": owner})
    if roster and requested != db.CANONICAL_BOT_CHAT_TITLE:
        return None
    root = readable_canonical_bot_chat(db, subject)
    if root is None:
        return {"canonical_session": None, "lineage": []} if roster else None
    lineage = db.get_compression_chain(root["id"])
    tip = lineage[-1]
    if not roster and requested not in (root["id"], tip):
        return None
    if db._resume_lineage_ids(tip) != lineage:
        return None
    for session_id in lineage:
        row = db.get_session(session_id)
        if (row is None or row.get("user_id") != subject or row.get("archived")
                or not str(row.get("chat_id") or "").startswith("local-")
                or db.development_session_creation_pending(session_id)):
            return None
    if roster:
        return {"canonical_session": profile_session_summary(db, root, tip=tip), "lineage": lineage}
    db.assert_resume_safe(tip)
    _, history = db.get_resume_conversations(tip)
    return {
        "session_id": tip,
        "stored_session_id": tip,
        "canonical_session": {"id": root["id"], "resolved_id": tip},
        "lineage": lineage,
        "messages": history,
        "display_messages": display_projection(history, Path("/tmp") / db.scope.workspace_id),
        "message_count": len(history),
    }


async def read_wingman_history(context, selected, session_id=None):
    """Read within the caller's signed PostgreSQL selection instead of a listener."""
    from .sessiondb_direct_history import read_with_continuation

    roster = session_id is None
    requested = selected.CANONICAL_BOT_CHAT_TITLE if roster else session_id

    def read():
        payload = project_wingman_history(selected, selected._bound_user, requested, roster=roster)
        if payload is None:
            return None, ()
        lineage = payload.pop("lineage")
        result = {
            "bot_id": "bot_" + selected.home.name.removeprefix("winman-"),
            "native_profile_id": str(selected.home),
        }
        if roster:
            result["profile"] = {
                "name": selected.home.name, "path": str(selected.home),
                "canonical_session": payload["canonical_session"],
            }
            result["bot_mode_protocol"] = False
        else:
            result.update(payload)
        return result, lineage

    return read_with_continuation(context, selected, read)

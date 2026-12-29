"""Read-only committed turn anchor from the incumbent signed Workspace store.

No new admission, credential, actor principal, device permission, registry or
Work is created. An anchor can be re-read at an already protected operation's
boundary; possession of its fields is never an effect authorization.
"""
from dataclasses import dataclass
import re

from agents.native_protected_operation import require_signed_native_actor

_ID = re.compile(r"[A-Za-z0-9_.:-]{1,200}")
_REQ = re.compile(r"[A-Za-z0-9_-]{1,128}")
_SHA = re.compile(r"[a-f0-9]{64}")


def _deny():
    raise PermissionError("SIGNED_HOSTED_NATIVE_TURN_UNAVAILABLE")


def _match(regex, value):
    return type(value) is str and regex.fullmatch(value) is not None


def _scope(context):
    subject = tuple(getattr(context, key, None) for key in ("user_id", "workspace_id", "organization_id"))
    require_signed_native_actor(context, subject)
    if not all(_match(_ID, value) for value in subject) or ":" in context.workspace_id:
        _deny()
    return subject


def _canonical(context, rendered):
    if not _match(_ID, rendered):
        _deny()
    prefix = context.workspace_id + ":"
    if ":" in rendered:
        if not rendered.startswith(prefix) or rendered == prefix:
            _deny()
        return rendered
    return prefix + rendered


@dataclass(frozen=True, slots=True)
class HostedNativeTurnAnchor:
    """Non-authorizing references; never a local RequestContext or bearer."""
    canonical_session_id: str
    rendered_session_id: str
    request_id: str
    request_hash: str
    user_message_id: str
    assistant_message_id: str


def _project_rows(context, rendered_session_id, request_id, request_hash, rows):
    canonical = _canonical(context, rendered_session_id)
    if (not _match(_REQ, request_id) or not _match(_SHA, request_hash)
            or type(rows) is not list or len(rows) > 500
            or any(type(row) is not dict for row in rows)):
        _deny()
    matches = [
        index for index, row in enumerate(rows)
        if row.get("role") == "user" and type(row.get("display_metadata")) is dict
        and row["display_metadata"].get("durable_request_id") == request_id
    ]
    if len(matches) != 1:
        _deny()
    user = rows[matches[0]]
    if user["display_metadata"].get("durable_request_hash") != request_hash:
        _deny()
    tail = rows[matches[0]+1:]
    if any(row.get("role") == "user" for row in tail):
        _deny()
    responses = [row for row in tail if row.get("role") == "assistant"
                 and type(row.get("content")) is str and row["content"].strip()]
    if not responses:
        _deny()
    assistant = responses[-1]
    if (type(user.get("id")) is not int or user["id"] < 1
            or type(assistant.get("id")) is not int or assistant["id"] <= user["id"]):
        _deny()
    return HostedNativeTurnAnchor(canonical, rendered_session_id, request_id, request_hash,
                                  str(user["id"]), str(assistant["id"]))


def _project(context, rendered_session_id, request_id, request_hash, rows):
    _scope(context)
    anchor = _project_rows(context, rendered_session_id, request_id, request_hash, rows)
    _scope(context)
    return anchor


def read_hosted_native_turn(context, rendered_session_id, request_id, request_hash):
    """Only current signed actor + the selected verified hosted SessionDB reader."""
    from agents.sessiondb_dev_selector import open_workspace_session_db

    _scope(context)
    canonical = _canonical(context, rendered_session_id)
    if not _match(_REQ, request_id) or not _match(_SHA, request_hash):
        _deny()
    # The existing owner opens the Principal-scoped read-only store; no
    # fallback to a local unqualified database, worker env, or device ticket.
    with open_workspace_session_db(context, read_only=True) as db:
        with db.workspace_read_batch():
            if db.development_session_creation_pending(canonical) or db.get_session(canonical) is None:
                _deny()
            rows = db.get_messages(canonical, limit=500, latest=True, include_ancestors=False)
            anchor = _project_rows(context, rendered_session_id, request_id, request_hash, rows)
    _scope(context)
    return anchor

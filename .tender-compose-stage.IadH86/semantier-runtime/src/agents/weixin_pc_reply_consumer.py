"""Checkpoint native event pages under the existing durable inbox owner."""

from hashlib import sha256
import json
import re

from agents.durable_event_arbitration import WorkflowVersion


def consume_weixin_reply_page(native, *, journal, work_id, binding_generation,
                              start_after, authorize, retain_reply):
    """Retain each matching reply in the inbox transaction before acknowledging."""
    scope = (native.account_id, native.peer_id, work_id, binding_generation)
    identity = sha256(json.dumps(scope, separators=(",", ":")).encode()).hexdigest()
    inbox = {"workflow_type": "weixin.pc.reply.v1", "workflow_id": identity}
    consumer = "semantier-weixin-" + identity[:24]

    def check_scope():
        if not authorize(*scope):
            raise PermissionError("Current Weixin peer work binding required")

    def cursor_number(cursor):
        if not isinstance(cursor, str) or not re.fullmatch(r"0|[1-9][0-9]{0,19}", cursor):
            raise ValueError("Invalid native Weixin event cursor")
        return int(cursor)

    check_scope()
    checkpoint = journal.latest_event(**inbox)
    cursor = checkpoint.event_id if checkpoint else start_after
    cursor_number(cursor)
    if checkpoint:
        native.acknowledge(consumer, cursor)
    for event in native.events(after=cursor)["items"]:
        next_cursor = event["cursor"]
        if cursor_number(next_cursor) <= cursor_number(cursor):
            raise ValueError("Native Weixin event cursors must increase")
        check_scope()
        reply = native.incoming_text(event)

        def load_state(connection):
            last = journal.latest_event(**inbox, connection=connection)
            return WorkflowVersion(last.accepted_sequence if last else 0)

        def transition(connection, current):
            check_scope()
            if reply is not None:
                retain_reply(connection, reply)
            return current, None

        accepted = journal.accept(
            **inbox, event_id=next_cursor,
            event_type="peer_reply" if reply is not None else "cursor_advanced",
            dedupe_key=next_cursor, expected_state_version=checkpoint.accepted_sequence if checkpoint else 0,
            load_state=load_state, transition=transition,
        )
        checkpoint = accepted.event
        cursor = checkpoint.event_id
        check_scope()
        native.acknowledge(consumer, cursor)
    return cursor

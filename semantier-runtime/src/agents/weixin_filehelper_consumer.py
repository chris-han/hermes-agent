"""One bounded replay pass using the existing durable event owner."""

from functools import partial

from agents.durable_event_arbitration import DurableEventInbox, WorkflowVersion
from agents.effect_outbox import AtomicEffectOutbox
from agents.weixin_filehelper_export import filehelper_binding_id, is_filehelper_export_echo

WORKFLOW_TYPE = "weixin.filehelper.consumer.v1"


def consume_filehelper_page(
    native, *, journal: DurableEventInbox, filex, inbox: str, workspace_id: str,
    binding_generation: str, start_after: str, authorize, outbox: AtomicEffectOutbox,
) -> list:
    workflow_id = filehelper_binding_id(native.account_id, workspace_id, binding_generation)
    if not authorize(native.account_id, workspace_id, binding_generation):
        raise PermissionError("The owner has not enabled this File Transfer binding")
    is_export_echo = partial(
        is_filehelper_export_echo, outbox, workflow_id=workflow_id, account_id=native.account_id,
        workspace_id=workspace_id, lookup=native.lookup,
    )
    scope = {"workflow_type": WORKFLOW_TYPE, "workflow_id": workflow_id}
    consumer = "semantier-filex-" + workflow_id[:24]
    checkpoint = journal.latest_event(**scope)
    cursor = checkpoint.event_id if checkpoint else start_after
    _validate_cursor(cursor)
    if checkpoint:
        native.acknowledge(consumer, cursor)

    results = []
    for event in native.events(after=cursor):
        next_cursor = event["cursor"]
        _validate_cursor(next_cursor)
        if int(next_cursor) <= int(cursor):
            raise ValueError("Native File Transfer cursor did not increase")
        if not authorize(native.account_id, workspace_id, binding_generation):
            raise PermissionError("File Transfer binding changed during replay")
        expected = checkpoint.accepted_sequence if checkpoint else 0

        def load_state(conn):
            last = journal.latest_event(**scope, connection=conn)
            return WorkflowVersion(last.accepted_sequence if last else 0)

        def remember(verified_cursor):
            if verified_cursor != next_cursor:
                raise RuntimeError("Native consumer advanced beyond the processed event")
            return journal.accept(
                **scope, event_id=verified_cursor, event_type="filehelper_cursor_verified",
                dedupe_key=verified_cursor, expected_state_version=expected, load_state=load_state,
                transition=lambda conn, current: (current, None),
            )

        result = native.import_event(
            event, filex=filex, inbox=inbox, consumer=consumer,
            is_export_echo=lambda message_id: is_export_echo(server_message_id=message_id),
            before_ack=remember,
        )
        checkpoint = journal.latest_event(**scope)
        if checkpoint is None or checkpoint.event_id != next_cursor:
            raise RuntimeError("File Transfer consumer checkpoint changed concurrently")
        cursor = next_cursor
        if result is not None:
            results.append(result)
    return results


def _validate_cursor(cursor):
    if (not isinstance(cursor, str) or not cursor.isascii() or not cursor.isdecimal()
            or len(cursor) > 19):
        raise ValueError("Expected an exact native event cursor")

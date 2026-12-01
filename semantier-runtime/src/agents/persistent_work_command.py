"""Explicit Main chat fallback for the protected DEV work plugin."""
from dataclasses import replace
import json

from agents.persistent_work_plugin import MANAGE, READ, TOOLSET, bind_main_request, protected_tools

ARM_COMMAND = "arm"


def is_arm_command(message):
    return message.split(maxsplit=2)[:2] == ["/followup", ARM_COMMAND]


def parse_command(message):
    words = message.split()
    if words[:1] != ["/followup"]:
        return None
    if words[1:2] == [ARM_COMMAND]:
        parts = message.split(maxsplit=5)
        if len(parts) != 6 or parts[4] != "CNY0.01":
            raise ValueError("Use /followup arm SOURCE_SHA256 TIME CNY0.01 EVENT")
        return ARM_COMMAND, {"source_ref": parts[2], "scheduled_at": parts[3], "event": parts[5]}
    if len(words) == 3 and words[1] == "read":
        return READ, {"work_id": words[2]}
    if len(words) == 4 and words[1] == "create":
        return MANAGE, {"action": "create", "source_ref": words[2], "scheduled_at": words[3]}
    if len(words) == 5 and words[1] == "reschedule":
        return MANAGE, {"action": "reschedule", "work_id": words[2],
                        "expected_version": int(words[3]), "scheduled_at": words[4]}
    raise ValueError("Use /followup create SOURCE TIME, read ID, or reschedule ID VERSION TIME")


def dispatch_main_command(context, boundary, request_id, name, args):
    from gateway.execution_boundary import bind_execution_boundary
    from hermes_cli.plugins_discovery import suppress_plugin_discovery
    from model_tools import handle_function_call

    tools = protected_tools(wingman=False)
    if name not in tools:
        raise PermissionError("Persistent work execution unavailable")
    boundary = replace(
        boundary, policy=replace(boundary.policy, allowed_tool_names=tools),
        audit_metadata={**boundary.audit_metadata, "durable_request_id": request_id},
    )
    with (suppress_plugin_discovery(), bind_execution_boundary(boundary),
          bind_main_request(boundary, context)):
        return json.loads(handle_function_call(
            name, args, session_id=boundary.session_id, enabled_tools=list(tools), enabled_toolsets=[TOOLSET],
        ))


async def dispatch_wingman_read(context, selected, session_id, work_id):
    """Execute the shared read tool through the request-owned Native profile."""
    import asyncio

    from agents.hermes_boundary_provider import SemantierExecutionBoundaryProvider
    from agents.wingman_chat_context import _scoped_canonical_chat, read_original
    from agents.wingman_delegation import scoped_wingman_authority, require_scoped_wingman_request_owner
    from gateway.execution_boundary import ExecutionBoundaryRequest, bind_execution_boundary
    from hermes_cli.plugins_discovery import suppress_plugin_discovery
    from model_tools import handle_function_call

    tools = protected_tools(wingman=True)
    if tools != (READ,):
        raise PermissionError("Persistent work execution unavailable")
    async with scoped_wingman_authority(context, selected) as authority:
        require_scoped_wingman_request_owner(authority, context)

        def read():
            canonical = _scoped_canonical_chat(context, authority.db, session_id)
            bound = read_original(authority, context, canonical["id"])
            if bound is None:
                raise PermissionError("Open the Wingman conversation from its original Main chat")
            profile = selected.home.name
            boundary = SemantierExecutionBoundaryProvider().resolve(ExecutionBoundaryRequest(
                source="gateway_runner", session_id=session_id, user_id=context.user_id,
                workspace_id=context.workspace_id, metadata={"transport": "scoped_winman_work_read"},
            ))
            if boundary is None:
                raise PermissionError("Current Wingman execution boundary required")
            boundary = replace(
                boundary, policy=replace(boundary.policy, allowed_tool_names=tools),
                audit_metadata={
                    **boundary.audit_metadata, "winman_explicit_read": True,
                    "winman_bot_id": "bot_" + profile.removeprefix("winman-"),
                    "original_conversation_id": bound["original_conversation"]["session_id"],
                },
            )
            with suppress_plugin_discovery(), bind_execution_boundary(boundary):
                return json.loads(handle_function_call(
                    READ, {"work_id": work_id}, session_id=session_id,
                    enabled_tools=list(tools), enabled_toolsets=[TOOLSET],
                ))

        result = await asyncio.to_thread(read)
        if result.get("error"):
            raise PermissionError("Current delegated follow-up required")
        return result

"""One Hermes tool contract over the Runtime task owner for Main and Wingman."""

from contextlib import contextmanager
import json
from pathlib import Path

FACT = "fact_revalidate"
READ = "persistent_work_read"
MANAGE = "persistent_work_manage"
TOOLSET = "persistent_work"
_active_main_requests = {}

_SCHEMAS = {
    FACT: {
        "name": FACT,
        "description": ("Recheck a current fact about an exact Work ID in this authenticated Workspace. "
                        "For activity ask execution.active. A recorded lifecycle or lease is not liveness. "
                        "Report UNKNOWN with the reason and dated evidence when verification fails."),
        "parameters": {
            "type": "object",
            "properties": {
                "subject": {"type": "string", "enum": ["work"]},
                "work_id": {"type": "string", "pattern": "^[A-Za-z0-9_.:-]{1,128}$"},
                "predicate": {"type": "string", "enum": ["work.recorded_lifecycle", "execution.active",
                                                         "execution.lease_valid"]},
                "policy": {"type": "string", "enum": ["current"]},
            },
            "required": ["subject", "work_id", "predicate", "policy"], "additionalProperties": False,
        },
    },
    READ: {
        "name": READ,
        "description": "Read the current schedule and reminder receipt for an exact persistent work ID.",
        "parameters": {
            "type": "object", "properties": {"work_id": {"type": "string"}},
            "required": ["work_id"], "additionalProperties": False,
        },
    },
    MANAGE: {
        "name": MANAGE,
        "description": (
            "Main only. Create the owner's confirmed source-linked follow-up or reschedule an "
            "existing work item. Use selected for the active confirmed source and the current version for reschedule."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["create", "reschedule"]},
                "source_ref": {"type": "string"},
                "work_id": {"type": "string"},
                "expected_version": {"type": "integer"},
                "scheduled_at": {"type": "string", "description": "ISO 8601 timestamp with offset"},
            },
            "required": ["action", "scheduled_at"], "additionalProperties": False,
        },
    },
}


def allowed_tools(*, wingman):
    return (READ,) if wingman else (READ, MANAGE, FACT)


def register_tools(register_tool):
    from agents.plugin_capability_contract import validate_registered_tools

    manifest = Path(__file__).resolve().parents[2] / "plugins/persistent_work/plugin.yaml"
    validate_registered_tools(
        manifest, _SCHEMAS, capability_to_tools={"read_work": {READ, FACT}, "manage_work": {MANAGE}},
    )
    for name, schema in _SCHEMAS.items():
        # Main's native API resolves the existing Core receipt toolset. Its
        # finite allowlist and live request binding still gate every read.
        register_tool(
            name=name, toolset="cronjob" if name == FACT else TOOLSET, schema=schema,
            handler=lambda args, _name=name, **_: json.dumps(invoke(_name, args), ensure_ascii=False),
            is_async=False,
        )


@contextmanager
def bind_main_request(boundary, context):
    """Keep the real request session private across the Hermes worker thread."""
    key = id(boundary)
    _active_main_requests[key] = (boundary, context)
    try:
        yield
    finally:
        _active_main_requests.pop(key, None)


def protected_tools(*, wingman):
    """Registration bridge for isolated native turns with profile discovery suppressed."""
    import os

    if os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") != "1":
        return ()
    from agents.wingman_reminder_projection import _require_protected_runtime
    from tools.registry import registry

    _require_protected_runtime()
    register_tools(registry.register)
    return allowed_tools(wingman=wingman)


def require_delegated_binding(context, binding, bot_id, origin, desired):
    if (not binding or not bot_id or not origin
            or any(binding.get(key) != getattr(context, key)
                   for key in ("user_id", "workspace_id", "organization_id"))
            or (binding.get("bot_id"), binding.get("session_id")) != (bot_id, origin)
            or not desired["enabled"] or desired["revision"] != binding.get("preference_revision")):
        raise PermissionError("Current delegated follow-up required")


def _current_owner():
    from agents.auth_session import background_identity_context
    from agents.gateway_identity import get_user_record, get_user_organization_context
    from agents.task_api import validate_task_context
    from agents.task_process_boundary import scoped_runtime_credentials_protected
    from gateway.execution_boundary import current_execution_boundary

    boundary = current_execution_boundary()
    if (boundary is None or not boundary.user_id or not boundary.workspace_id or not boundary.session_id
            or boundary.audit_metadata.get("authority_source") != "semantier_authenticated_context"):
        raise PermissionError("Current authenticated Hermes turn required")
    account = get_user_record(boundary.user_id) or {}
    organization = get_user_organization_context(boundary.user_id) or {}
    context = background_identity_context(
        user_id=boundary.user_id, workspace_id=boundary.workspace_id,
        workspace_slug=account.get("workspace_slug"), organization_id=organization.get("organization_id"),
    )
    context = validate_task_context(context, hosted=scoped_runtime_credentials_protected())
    if boundary.paths.hermes_home is None or boundary.paths.hermes_home.resolve() != context.hermes_home.resolve():
        raise PermissionError("Current workspace execution boundary required")
    return context, boundary


def invoke(name, args):
    from agents.corework_execution import persistent_work_storage

    context, boundary = _current_owner()
    if name == FACT:
        from agents.corework_execution import persistent_work_workspace, scheduler_storage
        from services.core_work_service import CoreWorkService
        from services.fact_revalidation import query, unavailable
        from storage.hosted_postgres import HostedStorageUnavailable
        if not persistent_work_workspace(context):
            raise PermissionError("Selected Workspace required")
        current = _active_main_requests.get(id(boundary))
        if (current is None or current[0] is not boundary or boundary.audit_metadata.get("winman_bot_id")
                or FACT not in (boundary.policy.allowed_tool_names or ())
                or any(getattr(context, key) != getattr(current[1], key)
                       for key in ("user_id", "organization_id", "workspace_id"))):
            raise PermissionError("Current authenticated Main request required")
        try:
            with scheduler_storage(context, workspace=True):
                return query(CoreWorkService(), context, args)
        except HostedStorageUnavailable:
            return unavailable(args)
    with persistent_work_storage(context):
        return _invoke(name, args, context, boundary)


def _invoke(name, args, context, boundary):
    from services.core_scheduled_work_service import CoreScheduledWorkService

    metadata = boundary.audit_metadata
    bot_id = metadata.get("winman_bot_id")
    wingman = bool(bot_id)
    if name not in allowed_tools(wingman=wingman):
        raise PermissionError("This Hermes agent cannot perform the requested work action")
    if not isinstance(args, dict):
        raise ValueError("An exact work action is required")

    service = CoreScheduledWorkService(None)
    if name == READ and set(args) == {"work_id"} and isinstance(args["work_id"], str):
        if wingman:
            from agents.gateway_identity import read_wingman_desired_state
            from agents.wingman_reminder_projection import reminder_writer_authority

            if not (metadata.get("native_admission_id") or metadata.get("winman_explicit_read")):
                raise PermissionError("Current Wingman execution admission required")
            row, _, _ = service._load(context, args["work_id"])
            binding = row.get("schedule", {}).get("winman_reminder")
            require_delegated_binding(
                context, binding, bot_id,
                metadata.get("original_conversation_id"), read_wingman_desired_state(context),
            )
            with reminder_writer_authority(context, binding):
                return service.get(context, args["work_id"])
        return service.get(context, args["work_id"])

    request_id = metadata.get("durable_request_id")
    if name != MANAGE or not isinstance(request_id, str) or not request_id:
        raise PermissionError("Main work changes require a durable user turn")
    action = args.get("action")
    if action == "reschedule" and set(args) == {"action", "work_id", "expected_version", "scheduled_at"}:
        return service.action(context, args["work_id"], {
            "action": action, "request_id": request_id, "expected_version": args["expected_version"],
            "scheduled_at": args["scheduled_at"],
        })
    if action == "create" and set(args) == {"action", "source_ref", "scheduled_at"}:
        from agents.persistent_work_selection import admit_confirmed_selection

        current = _active_main_requests.get(id(boundary))
        if current is None or current[0] is not boundary:
            raise PermissionError("Current authenticated Main request required")
        return admit_confirmed_selection(current[1], boundary.session_id, args["source_ref"], args["scheduled_at"])
    raise ValueError("An exact work action is required")

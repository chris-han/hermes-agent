"""Selected Tender turn: application-owned state and one worker-local Hermes tool."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import Any

TOOL = "tender_selected_journey"
_callback: ContextVar = ContextVar("protected_tender_callback", default=None)
_registry_lock = Lock()


def _available():
    from gateway.execution_boundary import current_execution_boundary

    boundary = current_execution_boundary()
    return (
        _callback.get() is not None and boundary is not None
        and boundary.policy.require_boundary and boundary.policy.allowed_tool_names == (TOOL,)
        and boundary.audit_metadata.get("authority_source") == "semantier_authenticated_context"
    )


def _handle(args, **_kwargs):
    if not _available():
        return json.dumps({"error": "SELECTED_TENDER_TOOL_UNAVAILABLE"})
    return json.dumps(_callback.get()(args), ensure_ascii=False)


@contextmanager
def bind_tool(callback):
    """Expose the same handler across worker runs; authority exists only in a bound turn."""
    from tools.registry import registry

    with _registry_lock:
        if registry.get_toolset_for_tool(TOOL) is None:
            registry.register(
                name=TOOL, toolset=TOOL, handler=_handle, check_fn=_available,
                schema={
                    "name": TOOL,
                    "description": (
                        "Query or work on the Tender journey already selected for this turn. "
                        "Call with no action to read its current cases, outcome and available actions. "
                        "Use its action schema; revision and command IDs are bound by the service. "
                        "To correct existing cases, provide a correction, never request fresh generation. "
                        "Reopen the exact outcome with action \"reopen\" and report any missing evidence."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {"action": {"type": "string"}, "arguments": {"type": "object"}},
                        "additionalProperties": False,
                    },
                },
            )
    scope = _callback.set(callback)
    try:
        yield
    finally:
        _callback.reset(scope)


class SelectedTenderTurn:
    """Created after signed Application admission; no identity or journey supplied by the model."""

    def __init__(self, api, *, journey_id: str, revision: int, request_id: str):
        self.api = api
        self.journey_id = journey_id
        self.revision = revision
        self.request_id = request_id
        self.writes = 0

    async def invoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict) or set(arguments) - {"action", "arguments"}:
            return {"error": "INVALID_SELECTED_TENDER_ACTION"}
        action = arguments.get("action")
        args = arguments.get("arguments", {})
        if ("action" in arguments and not isinstance(action, str)) or not isinstance(args, dict):
            return {"error": "INVALID_SELECTED_TENDER_ACTION"}
        if action == "reopen":
            action = None
        if {"expected_revision", "command_id", "idempotency_key"} & args.keys():
            return {"error": "SERVER_OWNED_JOURNEY_FIELDS"}
        if action is not None:
            raw = json.dumps([self.request_id, self.journey_id, self.revision, action, args],
                             ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
            stable_id = "protected-tender:" + hashlib.sha256(raw).hexdigest()
            args = {**args, "command_id": stable_id, "idempotency_key": stable_id}
        try:
            result = await self.api.invoke_selected(
                journey_id=self.journey_id, expected_revision=self.revision, action=action, arguments=args,
            )
        except PermissionError:
            return {"error": "SELECTED_TENDER_ACTION_REFUSED"}
        except KeyError:
            return {"error": "SELECTED_TENDER_JOURNEY_NOT_FOUND"}
        except ValueError as exc:
            return {"error": "STALE_JOURNEY_REVISION" if str(exc) == "STALE_JOURNEY_REVISION"
                    else "INVALID_SELECTED_TENDER_ACTION"}
        journey = result.get("journey")
        revision = journey.get("revision") if isinstance(journey, dict) else None
        if (not isinstance(journey, dict) or journey.get("journey_id") != self.journey_id
                or type(revision) is not int or revision < self.revision
                or (action is None and revision != self.revision)):
            raise RuntimeError("Selected Tender owner returned unexpected journey state")
        if revision > self.revision:
            self.writes += 1
        self.revision = revision
        # Keep audit records in the owner and pass only decision-relevant material to the Agent.
        keys = (
            "journey", "validation_case_proposal", "validation_review_status",
            "source_validation_status", "source_validation_execution", "quality_evaluation",
            "action_schemas", "workbench_url",
        )
        actor_result = {key: result[key] for key in keys if key in result}
        if "artifact_bindings" in journey:
            actor_result["journey"] = {
                **journey,
                "artifact_bindings": [
                    binding for binding in journey["artifact_bindings"]
                    if binding["role"] != "validation_case_review"
                ],
            }
        execution = actor_result.get("source_validation_execution")
        if isinstance(execution, dict):
            actor_result["source_validation_execution"] = {
                key: value for key, value in execution.items() if key != "review_pin"
            }
        return actor_result

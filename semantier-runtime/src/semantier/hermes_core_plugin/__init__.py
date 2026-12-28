"""Opt-in Hermes CLI and Agent-tool adapters, not enabled by managed Runtime."""

import json
from pathlib import Path


_OPERATIONS = (
    "knowledge.artifact", "decision.show", "decision.record", "operations.plan",
    "learning.record-workflow", "learning.verify-workflow",
)


def register(ctx):
    from storage.hosted_postgres import enabled as hosted_storage

    if ctx.get_config("standalone_local", False) is not True or hosted_storage():
        return
    from agents.core_cli import setup_native_core_command

    ctx.register_cli_command(
        "core", "Semantier Core deterministic knowledge, decision, operations and learning",
        setup_native_core_command,
    )
    if ctx.get_config("cli_only", False) is True:
        return  # A shell-only profile must not expose an Agent tool.

    from services.core_local_application import _repo_root

    repo = _repo_root(Path(ctx.get_config("repository_root")).resolve(strict=True))
    workspace_root = Path(ctx.get_config("workspace_root")).resolve(strict=True)
    org = ctx.get_config("organization")
    workspace = ctx.get_config("workspace")
    actor = ctx.get_config("local_actor")
    if not workspace_root.is_dir() or not all(isinstance(v, str) and v.strip() for v in (org, workspace, actor)):
        raise ValueError("CORE_LOCAL_PROFILE_SCOPE_REQUIRED")

    def handler(args, **_ignored_host_metadata):
        from contracts.ontology_building import ArtifactPinV1
        from services.core_local_application import project_plan_operation, read_local_decision, record_local_decision
        from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path

        if hosted_storage():
            return json.dumps({"error": "CORE_STANDALONE_REQUIRES_LOCAL_STORE"})
        try:
            if set(args) - {"operation", "input"}:
                raise ValueError("CORE_LOCAL_PROFILE_SCOPE_IS_NOT_TOOL_INPUT")
            op = args.get("operation")
            data = args.get("input") or {}
            if op not in _OPERATIONS or not isinstance(data, dict):
                raise ValueError("CORE_OPERATION_NOT_SUPPORTED")
            if op == "operations.plan":
                status, result = project_plan_operation(
                    repo_root=repo, operation=data["operation"], plan_ref=data["plan"],
                    before_ref=data.get("before"), package=data.get("package"),
                )
                return json.dumps({"status": status, "result": result}, ensure_ascii=False)
            store = OntologyBuildStore(ontology_build_store_path(workspace_root))
            scope = {"store": store, "organization_id": org, "workspace_id": workspace}
            try:
                if op == "knowledge.artifact":
                    from services.core_knowledge_application import read_knowledge_artifact
                    result = read_knowledge_artifact(**scope, pin=ArtifactPinV1.model_validate(data["pin"]))
                elif op == "decision.show":
                    result = read_local_decision(**scope, pin=ArtifactPinV1.model_validate(data["pin"]))
                elif op == "decision.record":
                    from contracts.semantic_kernel import DecisionRecord
                    result = record_local_decision(**scope, value=DecisionRecord.model_validate(data["decision"]))
                elif op == "learning.record-workflow":
                    from contracts.workflow_learning import WorkflowLearningCandidateRequest
                    from services.workflow_learning_application import record_workflow_learning
                    previous = data.get("consume")
                    result = record_workflow_learning(
                        **scope, actor_ref=actor,
                        payload=WorkflowLearningCandidateRequest.model_validate(data["request"]),
                        consume=ArtifactPinV1.model_validate(previous["successor_input"]) if previous else None,
                        consume_assessment=ArtifactPinV1.model_validate(previous["assessment"]) if previous else None,
                    )
                else:
                    from services.workflow_learning_application import verify_workflow_successor
                    result = verify_workflow_successor(**scope,
                        assessment=ArtifactPinV1.model_validate(data["assessment"]),
                        successor=ArtifactPinV1.model_validate(data["successor"]),
                    )
                from pydantic_core import to_jsonable_python
                return json.dumps({"result": to_jsonable_python(result)}, ensure_ascii=False)
            finally:
                store.close()
        except (KeyError, TypeError, ValueError, OSError) as error:
            return json.dumps({"error": str(error)}, ensure_ascii=False)

    ctx.register_tool(
        name="semantier_core_local", toolset="semantier_core_local", handler=handler,
        schema={
            "name": "semantier_core_local",
            "description": "Call Semantier Core in this explicitly configured local profile. Exact pins are required. Learning output is not institutional authority.",
            "parameters": {
                "type": "object", "additionalProperties": False, "required": ["operation", "input"],
                "properties": {
                    "operation": {"type": "string", "enum": list(_OPERATIONS)},
                    "input": {"type": "object", "description": (
                        "artifact/show: pin; decision.record: decision; operations.plan: operation, plan, optional before/package; "
                        "learning.record-workflow: request, optional consume; learning.verify-workflow: assessment, successor."
                    )},
                },
            },
        },
    )

"""Signed host adapter. Installation, DEVELOPMENT access and model authority are distinct."""

from __future__ import annotations

from contextlib import closing
import os
from pathlib import Path

from agents.auth_session import RequestContext
from agents.runtime_inventory import list_plugins_inventory
from contracts.knowledge_classification import RuntimeContextDTO
from runtime_paths import platform_runtime_root
from services.ma_due_diligence.evidence import load_pack
from services.ma_due_diligence.journey import Diligence
from services.runtime_context_transition_service import RuntimeAuthorityResolver
from services.runtime_errors import RuntimeContextError
from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path


def _installed() -> Path:
    name = "ma_due_diligence"
    plugin = next(
        (
            row
            for row in list_plugins_inventory(workspace_hermes_home=None)["plugins"]
            if row["id"] == name and row["sourceTier"] == "application" and row["enabled"]
        ),
        None,
    )
    directory = platform_runtime_root() / "plugins" / name
    if (
        plugin is None
        or plugin["version"] != "0.1.0"
        or directory.is_symlink()
        or directory.resolve() != directory
        or plugin["sourcePath"] != str(directory)
        or (directory / "knowledge").is_symlink()
    ):
        raise PermissionError("APPLICATION_PLUGIN_REQUIRED")
    return directory / "knowledge"


def run_request(context: RequestContext, payload: dict) -> dict:
    if (
        not isinstance(context, RequestContext)
        or not context.authenticated
        or not context.organization_id
        or not context.workspace_id
        or not context.user_id
        or context.membership_status != "active"
        or os.environ.get("SEMANTIER_ENVIRONMENT") != "development"
    ):
        raise PermissionError("AUTHENTICATED_WORKSPACE_REQUIRED")
    scope = dict(organization_id=context.organization_id, workspace_id=context.workspace_id)

    actor = RuntimeContextDTO(**scope, actor_id=context.user_id)

    def verify():
        try:
            RuntimeAuthorityResolver.require_current_actor(actor_context=actor)
        except RuntimeContextError as exc:
            raise PermissionError("AUTHENTICATED_WORKSPACE_REQUIRED") from exc

    verify()
    root = _installed()
    with closing(OntologyBuildStore(ontology_build_store_path(context.workspace_root))) as store:
        return Diligence(
            **scope, actor_ref=context.user_id, store=store, verify=verify, load=lambda: load_pack(root)
        ).run(payload)


def compare_in_chat(context: RequestContext, args: dict) -> dict:
    """The model can read and compare. Writing a judgment requires the application action."""
    if not isinstance(args, dict) or args.keys() - {"terms", "pin"} or len(args) > 1:
        raise ValueError("READ_ONLY_TOOL")
    command = "reopen" if "pin" in args else "evaluate" if "terms" in args else "open"
    data = run_request(context, {"action": command, **args})
    results = []
    for target in data["targets"]:
        # Include the cited clauses and exceptions without distributing the
        # rest of the room or superseded drafts to the model.
        finding = next(
            (row for row in data.get("memo", {}).get("findings", []) if row["entity"] == target["id"]), None
        )
        sources = []
        for source in target["sources"]:
            entry = {
                key: source[key] for key in ("id", "entity", "title", "locator", "url", "pin", "version")
            }
            if finding:
                spans = [s for s in source["spans"] if s["evidence_ref"] in finding["support"]]
                if spans:
                    entry["spans"] = spans
            sources.append(entry)
        results.append(
            {
                key: target[key]
                for key in ("id", "name", "identity", "period", "facts", "screen", "questions", "coverage")
            }
            | dict(
                consideration=target["finance"]["consideration"],
                consent=target["contract"]["status"],
                sources=sources,
            )
        )
    return dict(
        application="/ma-due-diligence",
        admission=data["admission"],
        terms=data["terms"],
        limits=data["limits"],
        assumptions=data["assumptions"],
        controls=data["controls"],
        targets=results,
        comparison=(
            {k: data["comparison"][k] for k in ("from_pin", "changed", "terms")}
            if "comparison" in data
            else None
        ),
        memo=data.get("memo"),
        pin=data.get("pin"),
        pack=data["pack"],
    )

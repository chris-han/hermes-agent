"""Semantier Core CLI over existing owner-backed capabilities."""

from __future__ import annotations

import argparse
from functools import partial
from importlib.metadata import PackageNotFoundError, version
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from services.core_local_application import (
    _allowed_documents,
    _path_for,
    _registry,
    _repo_root,
    project_plan_operation,
    read_local_decision,
    record_local_decision,
)


def _alignment(root: Path):
    path = root / "scripts/check_doc_semantic_alignment.py"
    if not path.is_file():
        raise ValueError("DOCUMENT_ALIGNMENT_OWNER_UNAVAILABLE")
    spec = importlib.util.spec_from_file_location("semantier_doc_alignment", path)
    if spec is None or spec.loader is None:
        raise ValueError("DOCUMENT_ALIGNMENT_OWNER_UNAVAILABLE")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _json(value: Any) -> None:
    print(json.dumps(_json_ready(value), ensure_ascii=False, sort_keys=True, indent=2))


def _json_ready(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def command_list(args: argparse.Namespace) -> int:
    root = _repo_root(args.root)
    registry = _registry(root)
    rows = [
        {"ref": ref, "path": path, "authority": registry["documents"].get(ref, {}).get("authority", "canonical")}
        for ref, path in _allowed_documents(root).items()
    ]
    _json({"items": rows[: args.limit], "total": len(rows), "truncated": len(rows) > args.limit})
    return 0


def command_search(args: argparse.Namespace) -> int:
    root = _repo_root(args.root)
    terms = [part.casefold() for part in re.findall(r"[^\W_]+", args.query, flags=re.UNICODE)]
    if not terms:
        raise ValueError("SEARCH_QUERY_REQUIRED")
    matches = []
    for ref, rel in _allowed_documents(root).items():
        path = _path_for(root, ref)
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            folded = line.casefold()
            if all(term in folded for term in terms):
                matches.append({"ref": ref, "path": rel, "line": line_no, "text": line.strip()[:240]})
                if len(matches) >= args.limit:
                    break
        if len(matches) >= args.limit:
            break
    _json({"query": args.query, "matches": matches, "truncated": len(matches) >= args.limit})
    return 0


def command_concept(args: argparse.Namespace) -> int:
    root = _repo_root(args.root)
    terms = [part.casefold() for part in re.findall(r"[^\W_]+", args.query, flags=re.UNICODE)]
    if not terms:
        raise ValueError("CONCEPT_QUERY_REQUIRED")
    refs = ("canonical-semantic-categories", "knowledge-relation-taxonomy")
    matches = []
    for ref in refs:
        rel = _allowed_documents(root)[ref]
        path = _path_for(root, ref)
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if all(term in line.casefold() for term in terms):
                matches.append({"ref": ref, "path": rel, "line": line_no, "text": line.strip()[:240]})
                if len(matches) >= args.limit:
                    break
        if len(matches) >= args.limit:
            break
    _json({
        "query": args.query,
        "epistemic_status": "candidate_context",
        "matches": matches,
        "truncated": len(matches) >= args.limit,
        "note": "Lexical source matches are not an authoritative semantic classification.",
    })
    return 0


def command_show(args: argparse.Namespace) -> int:
    root = _repo_root(args.root)
    path = _path_for(root, args.ref)
    text = path.read_text(encoding="utf-8")
    if args.lines > 0:
        text = "\n".join(text.splitlines()[: args.lines])
    _json({"ref": args.ref, "path": path.relative_to(root).as_posix(), "content": text})
    return 0


def command_taxonomy(args: argparse.Namespace) -> int:
    root = _repo_root(args.root)
    path = _path_for(root, "knowledge-relation-taxonomy")
    taxonomy = json.loads(path.read_text(encoding="utf-8"))
    if args.relation_type:
        matches = [item for item in taxonomy.get("relationTypes", []) if item.get("relationTypeId") == args.relation_type]
        if not matches:
            raise ValueError("RELATION_TYPE_NOT_FOUND")
        taxonomy = {**taxonomy, "relationTypes": matches}
    elif args.families_only:
        taxonomy = {key: value for key, value in taxonomy.items() if key != "relationTypes"}
    _json(taxonomy)
    return 0


def command_impacted(args: argparse.Namespace) -> int:
    root = _repo_root(args.root)
    alignment = _alignment(root)
    _json({"changed": args.paths, "impacted": alignment.impacted(root, Path("docs/document-governance.yaml"), args.paths)})
    return 0


def command_validate(args: argparse.Namespace) -> int:
    root = _repo_root(args.root)
    alignment = _alignment(root)
    findings = alignment.check(root, Path("docs/document-governance.yaml"), Path("docs/.semantic-bindings.json"))
    blocking = [item for item in findings if item.severity == "blocking"]
    _json({"valid": not blocking, "findings": [item.__dict__ for item in findings]})
    return 0 if not blocking else 1


def command_correction(args: argparse.Namespace) -> int:
    root = _repo_root(args.root)
    path = _path_for(root, args.ref)
    alignment = _alignment(root)
    impacted = alignment.impacted(root, Path("docs/document-governance.yaml"), [path.relative_to(root).as_posix()])
    _json({
        "status": "owner_edit_required",
        "ref": args.ref,
        "path": path.relative_to(root).as_posix(),
        "write_owner": "the referenced authoritative document",
        "impacted_documents": impacted,
        "after_edit": [
            "semantier-cli core knowledge impacted " + path.relative_to(root).as_posix(),
            "semantier-cli core knowledge validate",
        ],
        "note": "This CLI does not rewrite governed knowledge or acknowledge review bindings.",
    })
    return 0


def command_capabilities(args: argparse.Namespace) -> int:
    _json({
        "available": args.available,
        "unsupported": [{
            "operation": "persist source-grounded formation candidate",
            "reason": "The existing KnowledgeFormationToolAPI requires authenticated session and governed upload refs.",
            "owner": "agents.knowledge_formation_tool_api.KnowledgeFormationToolAPI",
        }],
        "storage": "Knowledge discovery reads governed repository files. Artifact reads and decision and learning operations use the scoped SQLite kernel store. Standalone database commands refuse to select hosted PostgreSQL. Operations delegate read-only dependency projections to the installed Livingware operator.",
    })
    return 0


def command_operations(args: argparse.Namespace) -> int:
    status, result = project_plan_operation(
        repo_root=_repo_root(args.root), operation=args.operation, plan_ref=args.plan,
        before_ref=args.before, package=args.package, operator_path=args.operator,
    )
    if result is not None:
        _json(result)
    return status


def _kernel_store(args: argparse.Namespace):
    from storage.hosted_postgres import enabled
    if enabled():
        raise ValueError("STANDALONE_KERNEL_REQUIRES_SQLITE_HOSTED_POSTGRES_ENABLED")
    from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path
    if not args.organization or not args.workspace:
        raise ValueError("ORGANIZATION_AND_WORKSPACE_REQUIRED")
    path = ontology_build_store_path(args.workspace_root)
    endpoint = getattr(args, "sqlite_rpc_endpoint", None)
    if endpoint is not None:
        return OntologyBuildStore(
            path, local_rpc_endpoint=endpoint,
            local_rpc_credential=os.environ.get("SEMANTIER_SQLITE_RPC_AUTH"),
        ), endpoint
    return OntologyBuildStore(path), path


def command_knowledge_artifact(args: argparse.Namespace) -> int:
    from contracts.ontology_building import ArtifactPinV1
    from services.core_knowledge_application import read_knowledge_artifact

    pin = ArtifactPinV1.model_validate_json(args.pin.read_text(encoding="utf-8"))
    store, _ = _kernel_store(args)
    try:
        _json(read_knowledge_artifact(
            store=store, organization_id=args.organization, workspace_id=args.workspace, pin=pin,
        ))
        return 0
    finally:
        store.close()


def command_decision(args: argparse.Namespace) -> int:
    from contracts.ontology_building import ArtifactPinV1
    from contracts.semantic_kernel import DecisionRecord

    store, path = _kernel_store(args)
    try:
        scope = {"store": store, "organization_id": args.organization, "workspace_id": args.workspace}
        if args.operation == "record":
            value = DecisionRecord.model_validate_json(Path(args.input).read_text(encoding="utf-8"))
            pin = record_local_decision(**scope, value=value)
            _json({"stored": True, "pin": pin, "store": str(path), "purpose": value.purpose})
        else:
            pin = ArtifactPinV1.model_validate_json(Path(args.pin).read_text(encoding="utf-8"))
            _json(read_local_decision(**scope, pin=pin))
        return 0
    finally:
        store.close()


def command_learning(args: argparse.Namespace) -> int:
    from contracts.ontology_building import ArtifactPinV1
    from contracts.semantic_kernel import ChangeCandidate
    store, path = _kernel_store(args)
    try:
        if args.operation == "record-workflow":
            from contracts.workflow_learning import WorkflowLearningCandidateRequest
            from services.workflow_learning_application import record_workflow_learning
            payload = WorkflowLearningCandidateRequest.model_validate_json(
                Path(args.input).read_text(encoding="utf-8"))
            consumption = json.loads(Path(args.consume).read_text(encoding="utf-8")) if args.consume else None
            consumed = (ArtifactPinV1.model_validate(consumption["successor_input"])
                        if consumption else None)
            consumed_assessment = (ArtifactPinV1.model_validate(consumption["assessment"])
                                   if consumption else None)
            result = record_workflow_learning(store=store, organization_id=args.organization,
                workspace_id=args.workspace, actor_ref=args.actor, payload=payload, consume=consumed,
                consume_assessment=consumed_assessment)
            _json({"result": result, "store": str(path),
                "scope": {"organization_id": args.organization, "workspace_id": args.workspace},
                "authority": "local attribution only; no managed or institutional authority"})
        elif args.operation == "verify-workflow":
            from services.workflow_learning_application import verify_workflow_successor
            assessment = ArtifactPinV1.model_validate_json(Path(args.pin).read_text(encoding="utf-8"))
            successor = ArtifactPinV1.model_validate_json(Path(args.successor).read_text(encoding="utf-8"))
            result = verify_workflow_successor(store=store, organization_id=args.organization,
                workspace_id=args.workspace, assessment=assessment, successor=successor)
            _json({"result": result, "store": str(path),
                "authority": "local qualification only; no managed or institutional admission"})
        elif args.operation == "list":
            pins = store.list_artifact_pins(organization_id=args.organization,
                workspace_id=args.workspace, schema_version="semantier.change_candidate.v1")
            items = []
            for pin in pins:
                candidate = store.get(organization_id=args.organization, workspace_id=args.workspace,
                    artifact_ref=pin.artifact_ref, contract_type=ChangeCandidate)
                if candidate is not None and candidate.pin() == pin:
                    items.append({"pin": pin.model_dump(mode="json"), "stage": candidate.stage,
                                  "target": candidate.target,
                                  "assessment": candidate.assessment.model_dump(mode="json") if candidate.assessment else None,
                                  "successor_inputs": [item.model_dump(mode="json") for item in candidate.successor_inputs],
                                  "qualification": "requires owner-specific successor qualification and exact later consumption"})
            _json({"items": items, "store": str(path), "total": len(items)})
        else:
            pin = ArtifactPinV1.model_validate_json(Path(args.pin).read_text(encoding="utf-8"))
            if pin.artifact_kind != "change_candidate":
                raise ValueError("CHANGE_CANDIDATE_PIN_REQUIRED")
            candidate = store.get(organization_id=args.organization, workspace_id=args.workspace,
                artifact_ref=pin.artifact_ref, contract_type=ChangeCandidate)
            if candidate is None or candidate.pin() != pin:
                raise ValueError("CHANGE_CANDIDATE_NOT_FOUND_OR_HASH_MISMATCH")
            _json({"candidate": candidate.model_dump(mode="json"),
                   "qualification": "stored assessment is not by itself proof of qualified successor consumption"})
        return 0
    finally:
        store.close()


def configure_core_parser(parser: argparse.ArgumentParser) -> None:
    """Mount the one deterministic Core command tree under a console host."""
    try:
        installed_version = version("semantier")
    except PackageNotFoundError:
        installed_version = "unknown"
    parser.add_argument("--version", action="version", version=f"Semantier Core CLI {installed_version}")
    parser.add_argument("--root", help="Semantier repository root; defaults to the current directory")
    capabilities = parser.add_subparsers(dest="capability", required=True)
    knowledge = capabilities.add_parser("knowledge", help="Knowledge Engineering capabilities")
    commands = knowledge.add_subparsers(dest="core_knowledge_command", required=True)

    listing = commands.add_parser("list", help="List governed repository knowledge references")
    listing.add_argument("--limit", type=int, default=100)
    listing.set_defaults(run=command_list)

    search = commands.add_parser("search", help="Search governed knowledge documents")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=20)
    search.set_defaults(run=command_search)

    concept = commands.add_parser("concept", help="Find candidate concept evidence in canonical semantic sources")
    concept.add_argument("query")
    concept.add_argument("--limit", type=int, default=20)
    concept.set_defaults(run=command_concept)

    show = commands.add_parser("show", help="Read an exact governed knowledge reference")
    show.add_argument("ref")
    show.add_argument("--lines", type=int, default=120)
    show.set_defaults(run=command_show)

    artifact = commands.add_parser("artifact", help="Read an exact scoped Core knowledge artifact")
    artifact.add_argument("--organization", required=True)
    artifact.add_argument("--workspace", required=True)
    artifact.add_argument("--workspace-root", required=True, type=Path)
    artifact.add_argument("--pin", required=True, type=Path)
    artifact.add_argument("--sqlite-rpc-endpoint", help="Explicit local-only SQLite RPC Store endpoint")
    artifact.set_defaults(run=command_knowledge_artifact)

    taxonomy = commands.add_parser("taxonomy", help="Inspect the authoritative relation taxonomy")
    taxonomy.add_argument("--families-only", action="store_true")
    taxonomy.add_argument("--relation-type")
    taxonomy.set_defaults(run=command_taxonomy)

    impacted = commands.add_parser("impacted", help="Compute transitive document dependency impact")
    impacted.add_argument("paths", nargs="+")
    impacted.set_defaults(run=command_impacted)

    validate = commands.add_parser("validate", help="Run the existing document alignment owner")
    validate.set_defaults(run=command_validate)

    correction = commands.add_parser("correction", help="Route a correction to its authoritative owner")
    correction.add_argument("ref")
    correction.set_defaults(run=command_correction)

    capability_list = commands.add_parser("capabilities", help="Report registered Core commands and owner-bound operations")
    capability_list.set_defaults(run=command_capabilities)

    decision = capabilities.add_parser("decision", help="Inspect or retain a non-authoritative kernel DecisionRecord")
    decision_commands = decision.add_subparsers(dest="operation", required=True)
    for name in ("record", "show"):
        item = decision_commands.add_parser(name)
        item.add_argument("--organization", required=True)
        item.add_argument("--workspace", required=True)
        item.add_argument("--workspace-root", required=True, type=Path)
        item.add_argument("--input" if name == "record" else "--pin", required=True)
        item.set_defaults(run=command_decision)

    operations = capabilities.add_parser("operations", help="Compute plan dependencies and selective reassessment")
    operation = operations.add_argument("operation", choices=("derive", "validate", "ready", "next", "impact", "explain", "resume"))
    operations.add_argument("plan", help="Governed repository-relative plan reference")
    operations.add_argument("--before", help="Prior plan snapshot for selective impact")
    operations.add_argument("--package", help="Limit projection to one package")
    operations.add_argument("--operator", help="Installed Livingware dependency_operator.py (discovered when omitted)")
    operations.set_defaults(run=command_operations)

    learning = capabilities.add_parser("learning", help="Inspect candidates and record or verify scoped workflow learning")
    learning_commands = learning.add_subparsers(dest="operation", required=True)
    for name in ("list", "show", "record-workflow", "verify-workflow"):
        item = learning_commands.add_parser(name)
        item.add_argument("--organization", required=True)
        item.add_argument("--workspace", required=True)
        item.add_argument("--workspace-root", required=True, type=Path)
        if name in {"show", "verify-workflow"}:
            item.add_argument("--pin", required=True)
        if name == "verify-workflow":
            item.add_argument("--successor", required=True)
        if name == "record-workflow":
            item.add_argument("--input", required=True, help="WorkflowLearningCandidateRequest JSON")
            item.add_argument("--actor", required=True, help="Local attribution only, not authentication")
            item.add_argument("--consume", help="JSON object with exact prior assessment and successor_input pins")
        item.set_defaults(run=command_learning)

    # Derive discovery from the same registrations used for parsing and help.
    capability_list.set_defaults(available=[
        f"{namespace}.{verb}"
        for namespace, verbs in (
            ("knowledge", commands.choices),
            ("decision", decision_commands.choices),
            ("operations", operation.choices),
            ("learning", learning_commands.choices),
        )
        for verb in verbs
    ])


def _dispatch(args: argparse.Namespace, *, parser: argparse.ArgumentParser) -> int:
    if getattr(args, "limit", 1) < 1 or getattr(args, "lines", 1) < 1:
        parser.error("limits and line counts must be positive")
    try:
        return args.run(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        _json({"error": str(exc)})
        return 2
    except Exception as exc:
        if getattr(args, "sqlite_rpc_endpoint", None) is not None:
            from sqlite_rpc.errors import SqliteRpcError
            if isinstance(exc, SqliteRpcError):
                _json({"error": type(exc).__name__, "detail": str(exc)})
                return 2
        raise


def setup_native_core_command(parser: argparse.ArgumentParser) -> None:
    configure_core_parser(parser)
    parser.set_defaults(func=partial(_dispatch, parser=parser))


def build_parser() -> argparse.ArgumentParser:
    """Build the same command tree without a native host for adapter tests."""
    parser = argparse.ArgumentParser(prog="semantier-cli core", description=__doc__)
    configure_core_parser(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    return _dispatch(parser.parse_args(argv), parser=parser)

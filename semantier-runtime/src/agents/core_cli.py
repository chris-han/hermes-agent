"""Semantier Core CLI over existing owner-backed capabilities."""

from __future__ import annotations

import argparse
import glob
from importlib.metadata import PackageNotFoundError, version
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def _repo_root(value: str | None) -> Path:
    root = Path(value).resolve() if value else Path.cwd().resolve()
    if not (root / "docs/document-governance.yaml").is_file():
        raise ValueError("SEMANTIER_REPOSITORY_REQUIRED")
    return root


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


def _registry(root: Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load((root / "docs/document-governance.yaml").read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("documents"), dict):
        raise ValueError("DOCUMENT_GOVERNANCE_REGISTRY_INVALID")
    return value


def _allowed_documents(root: Path) -> dict[str, str]:
    documents = {key: str(spec["path"]) for key, spec in _registry(root)["documents"].items()}
    documents["canonical-semantic-categories"] = "canonical/00-semantic-categories.md"
    documents["knowledge-relation-taxonomy"] = "src/catalogs/knowledge_relation_taxonomy.v1.json"
    return documents


def _path_for(root: Path, ref: str) -> Path:
    docs = _allowed_documents(root)
    if ref in docs:
        rel = docs[ref]
    elif ref == "AGENTS.md" or (
        ref.startswith("docs/plans/")
        and ref.endswith(".md")
        and ".." not in Path(ref).parts
    ):
        rel = ref
    else:
        raise ValueError("GOVERNED_KNOWLEDGE_REFERENCE_NOT_FOUND")
    path = (root / rel).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError("GOVERNED_KNOWLEDGE_REFERENCE_NOT_FOUND")
    return path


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
            "semantier-core knowledge impacted " + path.relative_to(root).as_posix(),
            "semantier-core knowledge validate",
        ],
        "note": "This CLI does not rewrite governed knowledge or acknowledge review bindings.",
    })
    return 0


def command_capabilities(_: argparse.Namespace) -> int:
    _json({
        "available": [
            "knowledge.list",
            "knowledge.search",
            "knowledge.concept",
            "knowledge.show",
            "knowledge.taxonomy",
            "knowledge.impacted",
            "knowledge.validate",
            "knowledge.correction",
            "knowledge.capabilities",
            "decision.record",
            "decision.show",
            "operations.validate",
            "operations.ready",
            "operations.impact",
            "operations.explain",
            "learning.list",
            "learning.show",
        ],
        "unsupported": [{
            "operation": "persist source-grounded formation candidate",
            "reason": "The existing KnowledgeFormationToolAPI requires authenticated session and governed upload refs.",
            "owner": "agents.knowledge_formation_tool_api.KnowledgeFormationToolAPI",
        }],
        "storage": "Knowledge reads governed repository files. Decision and learning reads use the existing scoped SQLite kernel store. Standalone database commands refuse to select hosted PostgreSQL. Operations delegate read-only dependency projections to the installed Livingware operator.",
    })
    return 0


def _livingware_operator(explicit: str | None) -> Path:
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if candidate.is_file() and candidate.name == "dependency_operator.py":
            return candidate
        raise ValueError("LIVINGWARE_DEPENDENCY_OPERATOR_NOT_FOUND")
    codex_home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    pattern = str(codex_home / "plugins/cache/livingware-engineer/livingware-engineer/*/skills/writing-plans/scripts/dependency_operator.py")
    candidates = [Path(item) for item in glob.glob(pattern) if Path(item).is_file()]
    if not candidates:
        raise ValueError("LIVINGWARE_DEPENDENCY_OPERATOR_NOT_FOUND")
    # Installed cache versions sort lexically poorly; compare numeric release
    # components while accepting future compatible installed versions.
    def version(path: Path) -> tuple[int, ...]:
        release = path.parents[3].name
        numbers = re.match(r"^(\d+(?:\.\d+)*)", release)
        return tuple(int(part) for part in numbers.group(1).split(".")) if numbers else (0,)
    return max(candidates, key=version)


def command_operations(args: argparse.Namespace) -> int:
    root = _repo_root(args.root)
    plan = _path_for(root, args.plan)
    operator = _livingware_operator(args.operator)
    command = [sys.executable, str(operator), args.operation, str(plan)]
    if args.before:
        before = _path_for(root, args.before)
        command.extend(["--before", str(before)])
    if args.package:
        command.extend(["--package", args.package])
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.stdout.strip():
        try:
            print(json.dumps(json.loads(completed.stdout), ensure_ascii=False, sort_keys=True, indent=2))
        except json.JSONDecodeError:
            _json({"error": "LIVINGWARE_OPERATOR_INVALID_OUTPUT", "detail": completed.stdout[-1000:]})
            return 2
    elif completed.stderr.strip():
        _json({"error": "LIVINGWARE_OPERATOR_FAILED", "detail": completed.stderr[-1000:]})
    return completed.returncode


def _kernel_store(args: argparse.Namespace):
    from storage.hosted_postgres import enabled
    if enabled():
        raise ValueError("STANDALONE_KERNEL_REQUIRES_SQLITE_HOSTED_POSTGRES_ENABLED")
    from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path
    if not args.organization or not args.workspace:
        raise ValueError("ORGANIZATION_AND_WORKSPACE_REQUIRED")
    path = ontology_build_store_path(args.workspace_root)
    return OntologyBuildStore(path), path


def command_decision(args: argparse.Namespace) -> int:
    from contracts.ontology_building import ArtifactPinV1
    from contracts.semantic_kernel import DecisionRecord
    store, path = _kernel_store(args)
    try:
        if args.operation == "record":
            value = DecisionRecord.model_validate(json.loads(Path(args.input).read_text(encoding="utf-8")))
            if (value.organization_id, value.workspace_id) != (args.organization, args.workspace):
                raise ValueError("FORBIDDEN_SCOPE")
            if value.purpose not in {"INFERENCE", "EVALUATION", "REVIEW"}:
                raise ValueError("STANDALONE_AUTHORITY_BEARING_DECISION_FORBIDDEN")
            if value.authorization is not None:
                raise ValueError("ORDINARY_DECISION_MUST_NOT_CARRY_AUTHORIZATION")
            for pin in (value.context, value.ontology, *value.evidence):
                if store.get(organization_id=args.organization, workspace_id=args.workspace,
                             artifact_ref=pin.artifact_ref, contract_type={
                                 "context_graph": __import__("contracts.semantic_kernel", fromlist=["ContextGraph"]).ContextGraph,
                                 "ontology": __import__("contracts.semantic_kernel", fromlist=["Ontology"]).Ontology,
                                 "evidence": __import__("contracts.semantic_kernel", fromlist=["Evidence"]).Evidence,
                             }[pin.artifact_kind]) is None:
                    raise ValueError("DECISION_INPUT_PIN_NOT_FOUND")
            store.put(value)
            _json({"stored": True, "pin": value.pin().model_dump(mode="json"), "store": str(path), "purpose": value.purpose})
        else:
            pin = ArtifactPinV1.model_validate_json(Path(args.pin).read_text(encoding="utf-8"))
            if pin.artifact_kind != "decision_record":
                raise ValueError("DECISION_RECORD_PIN_REQUIRED")
            value = store.get(organization_id=args.organization, workspace_id=args.workspace,
                              artifact_ref=pin.artifact_ref, contract_type=DecisionRecord)
            if value is None or value.pin() != pin:
                raise ValueError("DECISION_RECORD_NOT_FOUND_OR_HASH_MISMATCH")
            _json(value.model_dump(mode="json"))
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="semantier-core", description=__doc__)
    try:
        installed_version = version("semantier")
    except PackageNotFoundError:
        installed_version = "unknown"
    parser.add_argument("--version", action="version", version=f"Semantier Core CLI {installed_version}")
    parser.add_argument("--root", help="Semantier repository root; defaults to the current directory")
    capabilities = parser.add_subparsers(dest="capability", required=True)
    knowledge = capabilities.add_parser("knowledge", help="Knowledge Engineering capabilities")
    commands = knowledge.add_subparsers(dest="command", required=True)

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

    capability_list = commands.add_parser("capabilities", help="Report supported and owner-bound knowledge operations")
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
    operations.add_argument("operation", choices=("derive", "validate", "ready", "next", "impact", "explain", "resume"))
    operations.add_argument("plan", help="Governed repository-relative plan reference")
    operations.add_argument("--before", help="Prior plan snapshot for selective impact")
    operations.add_argument("--package", help="Limit projection to one package")
    operations.add_argument("--operator", help="Installed Livingware dependency_operator.py (discovered when omitted)")
    operations.set_defaults(run=command_operations)

    learning = capabilities.add_parser("learning", help="Inspect native ChangeCandidate lifecycle and successor pins")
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "limit", 1) < 1 or getattr(args, "lines", 1) < 1:
        parser.error("limits and line counts must be positive")
    try:
        return args.run(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        _json({"error": str(exc)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

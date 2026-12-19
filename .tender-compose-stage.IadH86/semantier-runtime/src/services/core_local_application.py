"""Local Core application operations shared by native harness adapters."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from contracts.ontology_building import ArtifactPinV1
    from contracts.semantic_kernel import DecisionRecord
    from storage.ontology_build_store import OntologyBuildStore


def _repo_root(value: str | Path | None) -> Path:
    root = Path(value).resolve() if value else Path.cwd().resolve()
    if not (root / "docs/document-governance.yaml").is_file():
        raise ValueError("SEMANTIER_REPOSITORY_REQUIRED")
    return root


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


def project_plan_operation(
    *, repo_root: Path, operation: str, plan_ref: str, before_ref: str | None = None,
    package: str | None = None, operator_path: str | None = None,
) -> tuple[int, Any]:
    if operation not in ("derive", "validate", "ready", "next", "impact", "explain", "resume"):
        raise ValueError("CORE_OPERATION_NOT_SUPPORTED")
    root = _repo_root(repo_root)
    plan = _path_for(root, plan_ref)
    operator = _livingware_operator(operator_path)
    command = [sys.executable, str(operator), operation, str(plan)]
    if before_ref:
        command.extend(["--before", str(_path_for(root, before_ref))])
    if package:
        command.extend(["--package", package])
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.stdout.strip():
        try:
            return completed.returncode, json.loads(completed.stdout)
        except json.JSONDecodeError:
            return 2, {"error": "LIVINGWARE_OPERATOR_INVALID_OUTPUT", "detail": completed.stdout[-1000:]}
    if completed.stderr.strip():
        return completed.returncode, {"error": "LIVINGWARE_OPERATOR_FAILED", "detail": completed.stderr[-1000:]}
    return completed.returncode, None


def record_local_decision(
    *, store: OntologyBuildStore, organization_id: str, workspace_id: str, value: DecisionRecord,
) -> ArtifactPinV1:
    from services.core_knowledge_application import read_knowledge_artifact

    if (value.organization_id, value.workspace_id) != (organization_id, workspace_id):
        raise ValueError("FORBIDDEN_SCOPE")
    if value.purpose not in {"INFERENCE", "EVALUATION", "REVIEW"}:
        raise ValueError("STANDALONE_AUTHORITY_BEARING_DECISION_FORBIDDEN")
    if value.authorization is not None:
        raise ValueError("ORDINARY_DECISION_MUST_NOT_CARRY_AUTHORIZATION")
    for pin in (value.context, value.ontology, *value.evidence):
        try:
            read_knowledge_artifact(store=store, organization_id=organization_id, workspace_id=workspace_id, pin=pin)
        except ValueError as error:
            raise ValueError("DECISION_INPUT_PIN_NOT_FOUND") from error
    store.put(value)
    return value.pin()


def read_local_decision(
    *, store: OntologyBuildStore, organization_id: str, workspace_id: str, pin: ArtifactPinV1,
) -> DecisionRecord:
    from contracts.semantic_kernel import DecisionRecord

    if pin.artifact_kind != "decision_record":
        raise ValueError("DECISION_RECORD_PIN_REQUIRED")
    value = store.get(organization_id=organization_id, workspace_id=workspace_id,
                      artifact_ref=pin.artifact_ref, contract_type=DecisionRecord)
    if value is None or value.pin() != pin:
        raise ValueError("DECISION_RECORD_NOT_FOUND_OR_HASH_MISMATCH")
    return value

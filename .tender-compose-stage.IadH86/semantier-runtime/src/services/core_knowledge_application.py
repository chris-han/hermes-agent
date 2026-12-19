"""Harness-neutral read of precisely pinned, local Core knowledge."""

from contracts.ontology_building import ArtifactPinV1
from contracts.semantic_kernel import ContextGraph, Evidence, Ontology
from storage.ontology_build_store import OntologyBuildStore

_KNOWLEDGE_TYPES = {"context_graph": ContextGraph, "evidence": Evidence, "ontology": Ontology}


def read_knowledge_artifact(
    *, store: OntologyBuildStore, organization_id: str, workspace_id: str, pin: ArtifactPinV1,
) -> ContextGraph | Evidence | Ontology:
    model = _KNOWLEDGE_TYPES.get(pin.artifact_kind)
    if model is None:
        raise ValueError("CORE_KNOWLEDGE_PIN_REQUIRED")
    value = store.get(
        organization_id=organization_id, workspace_id=workspace_id,
        artifact_ref=pin.artifact_ref, contract_type=model,
    )
    if value is None or value.pin() != pin:
        raise ValueError("CORE_KNOWLEDGE_NOT_FOUND_OR_HASH_MISMATCH")
    return value

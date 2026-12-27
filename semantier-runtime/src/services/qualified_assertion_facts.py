"""Project evidenced roles of selected assertions from an exact admitted ontology.

Observation and temporal applicability are source facts. Neither confers authority
to perform an operation. Domain owners supply and review rules and decisions.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import re
from typing import Literal

from contracts.ontology_building import ArtifactPinV1
from contracts.semantic_kernel import (
    ContextAssertion, ContextEdge, ContextGraph, DecisionRecord, Evidence, Ontology, WorkingContext,
    validate_context_admission_transition,
)
from storage.ontology_build_store import OntologyBuildStore


_FRAME_KINDS = {
    "declared_authority": "qualification",
    "competence_ref": "qualification",
    "effective_version": "qualification",
    "qualification_status": "qualification",
    "valid_from": "temporal_condition",
    "valid_until": "temporal_condition",
    "applies_in": "scope",
    "scope_policy": "scope",
}
_EFFECTIVE_REQUIRED = _FRAME_KINDS.keys() - {"scope_policy"}


def qualified_term(value: str) -> str:
    """Injective literal encoding for the native reasoner's unquoted atom language."""
    return "q" + value.encode("utf-8").hex()


def ordinary_fact(assertion: ContextAssertion) -> str:
    """Keep ordinary atoms usable without aliasing a qualified role or a variable."""
    pred = assertion.predicate
    refs = (assertion.subject_ref, assertion.object_ref)
    reserved = pred in _FRAME_KINDS or pred in {"assertion_subject", "assertion_predicate", "assertion_object"}
    if (reserved or pred.startswith("unqualified_") or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", pred)
            or any(not re.fullmatch(r"[a-zA-Z0-9_./:+@-]+", ref) for ref in refs)):
        return f"unqualified_{qualified_term(pred)}({qualified_term(refs[0])}, {qualified_term(refs[1])})"
    return f"{pred}({refs[0]}, {refs[1]})"


@dataclass(frozen=True)
class QualifiedFact:
    assertion_id: str
    predicate: str
    value: str
    evidence: tuple[ArtifactPinV1, ...]

    @property
    def atom(self) -> str:
        return f"{self.predicate}({qualified_term(self.assertion_id)}, {qualified_term(self.value)})"


@dataclass(frozen=True)
class QualificationCoverage:
    assertion_id: str
    status: Literal["COVERED", "UNKNOWN", "OUTSIDE_SCOPE"]
    reason: str
    evidence: tuple[ArtifactPinV1, ...]


@dataclass(frozen=True)
class QualifiedAssertionProjection:
    context_graph: ArtifactPinV1
    ontology: ArtifactPinV1
    working_context: ArtifactPinV1
    observations: tuple[QualifiedFact, ...]
    facts: tuple[QualifiedFact, ...]
    coverage: tuple[QualificationCoverage, ...]


def _pins(pins):
    return tuple(sorted(set(pins), key=lambda p: (p.artifact_kind, p.artifact_ref, p.artifact_hash)))


def _instant(value):
    try:
        instant = datetime.fromisoformat(value)
    except ValueError:
        return None
    return instant if instant.utcoffset() == timedelta(0) else None


def _scope_status(scope, query, policy):
    if policy not in (None, "exact", "path_subtree"):
        return "UNKNOWN", "UNKNOWN_SCOPE_POLICY"
    if policy == "path_subtree":
        source = scope.split("/")
        target = query.split("/")
        if any(part in ("", ".", "..") for part in (*source, *target)):
            return "UNKNOWN", "MALFORMED_SCOPE_PATH"
        if source == target[:len(source)]:
            return "COVERED", "IN_SCOPE"
    elif scope == query:
        return "COVERED", "IN_SCOPE"
    elif policy is None:
        return "UNKNOWN", "SCOPE_POLICY_MISSING"
    return "OUTSIDE_SCOPE", "SCOPE_DISJOINT"


def _effective_status(values, request, world):
    start = _instant(values["valid_from"])
    end = _instant(values["valid_until"])
    if world.mode not in ("point", "current"):
        return "UNKNOWN", "POINT_TIME_REQUIRED"
    at = world.at_time or world.governance_time
    if start is None or end is None or not start <= at < end:
        return "UNKNOWN", "OUTSIDE_VALIDITY_OR_INVALID_INTERVAL"
    if values["qualification_status"] not in ("active", "effective"):
        return "UNKNOWN", "QUALIFICATION_NOT_ACTIVE"
    if values["effective_version"] != request.version:
        return "UNKNOWN", "VERSION_MISMATCH"
    return _scope_status(values["applies_in"], request.scope_ref, values.get("scope_policy"))


def project_assertion_qualifications(*, store: OntologyBuildStore, graph: ContextGraph,
                                     working_context: WorkingContext,
                                     selected: tuple[ContextAssertion, ...], loaded=None) -> QualifiedAssertionProjection:
    """Caller has verified the WorkingContext and selected assertion evidence in this store."""
    request = working_context.qualification
    if request is None:
        raise ValueError("ASSERTION_QUALIFICATION_REQUEST_REQUIRED")
    loaded = {} if loaded is None else loaded

    def read(pin, contract):
        if pin in loaded and isinstance(loaded[pin], contract):
            return loaded[pin]
        item = store.get(organization_id=graph.organization_id, workspace_id=graph.workspace_id,
                         artifact_ref=pin.artifact_ref, contract_type=contract)
        if item is None or item.pin() != pin:
            raise ValueError("UNRESOLVABLE_QUALIFICATION_BASIS")
        return item

    proposal = read(graph.predecessor, ContextGraph)
    admission = read(graph.admission_decision, DecisionRecord)
    validate_context_admission_transition(proposal, admission, graph)
    if admission.result_code != "ADMITTED" or graph.world != proposal.world:
        raise ValueError("QUALIFICATION_ADMISSION_MISMATCH")
    ontology = read(working_context.ontology, Ontology)
    requested = set(request.required_roles)
    effective = request.mode == "EFFECTIVE"
    relevant = set(_FRAME_KINDS) if effective else requested
    by_id = {a.assertion_id: a for a in selected if a.assertion_id in request.assertion_ids}
    proposed = {a.assertion_id: a for a in proposal.assertions if a.assertion_id in by_id}
    if proposed != by_id:
        raise ValueError("QUALIFICATION_ASSERTION_ADMISSION_MISMATCH")
    # Native assertion-backed edge IDs include the assertion identity, endpoints and
    # evidence. Accept this explicit reference only if that exact edge was admitted.
    edge_owner = {ContextEdge.from_assertion(a): a.assertion_id for a in by_id.values()}
    admitted_edges = {edge for edge in graph.edges if edge in edge_owner}
    bound_edges = {edge.edge_id: edge_owner[edge] for edge in proposal.edges if edge in admitted_edges}
    owners = defaultdict(set)
    for assertion_id in by_id:
        owners[assertion_id].add(assertion_id)
    for edge_id, assertion_id in bound_edges.items():
        owners[edge_id].add(assertion_id)
    # No shared namespace exists for free node, edge and assertion references.
    ambiguous = {node.node_id for node in graph.nodes if node.node_id in owners}
    ambiguous.update(edge.edge_id for edge in graph.edges if edge.edge_id in by_id)
    ambiguous.update(a.assertion_id for a in graph.assertions if a.assertion_id in bound_edges)
    frames = defaultdict(list)
    for frame in ontology.semantic_frames:
        if frame.subject_ref in owners and frame.predicate in relevant:
            for assertion_id in owners[frame.subject_ref]:
                frames[assertion_id].append(frame)

    observations, facts, coverage = [], [], []
    witness_available = {}
    for assertion_id in request.assertion_ids:
        assertion = by_id[assertion_id]
        supported = set(assertion.evidence)
        fields = defaultdict(lambda: defaultdict(set))
        invalid = set()
        late = set()
        ambiguous_roles = set()
        for frame in frames[assertion_id]:
            if frame.subject_ref in ambiguous:
                ambiguous_roles.add(frame.predicate)
                continue
            if (frame.frame_kind != _FRAME_KINDS[frame.predicate] or not frame.object_ref.strip() or not frame.evidence
                    or not supported.issuperset(frame.evidence)):
                invalid.add(frame.predicate)
                continue
            for pin in frame.evidence:
                if pin not in witness_available:
                    witness = read(pin, Evidence)
                    known_at = max(witness.recorded_at, witness.observed_at or witness.recorded_at)
                    witness_available[pin] = known_at <= graph.world.governance_time
                if not witness_available[pin]:
                    late.add(frame.predicate)
            fields[frame.predicate][frame.object_ref].update(frame.evidence)
        recorded = [
            QualifiedFact(assertion_id, role, value, _pins(pins))
            for role, choices in sorted(fields.items()) for value, pins in sorted(choices.items())
        ]
        observations.extend(recorded)
        required = requested | _EFFECTIVE_REQUIRED if effective else requested
        missing = required - fields.keys()
        conflicts = {role for role, choices in fields.items() if len(choices) != 1}
        if ambiguous_roles:
            status, reason = "UNKNOWN", "AMBIGUOUS_FRAME_SUBJECT"
        elif invalid:
            status, reason = "UNKNOWN", "UNBOUND_FRAME:" + ",".join(sorted(invalid))
        elif late:
            status, reason = "UNKNOWN", "WITNESS_AFTER_GOVERNANCE_TIME:" + ",".join(sorted(late))
        elif conflicts:
            status, reason = "UNKNOWN", "CONFLICTING_ROLE:" + ",".join(sorted(conflicts))
        elif missing:
            status, reason = "UNKNOWN", "MISSING_ROLE:" + ",".join(sorted(missing))
        elif effective:
            values = {role: next(iter(choices)) for role, choices in fields.items()}
            status, reason = _effective_status(values, request, graph.world)
        else:
            status, reason = "COVERED", "ATTESTED_ONLY"
        witnesses = _pins(pin for fact in recorded for pin in fact.evidence)
        coverage.append(QualificationCoverage(assertion_id, status, reason, witnesses))
        if effective and status != "COVERED":
            continue
        # Every effective atom carries all the guards on its use. A source
        # observation carries its own witnesses even if another role is missing.
        facts.extend(replace(fact, evidence=witnesses) if effective else fact
                     for fact in recorded if fact.predicate in requested - conflicts - invalid - late - ambiguous_roles)
        basis = _pins((*assertion.evidence, *witnesses)) if effective else assertion.evidence
        for role, value in (("subject", assertion.subject_ref), ("predicate", assertion.predicate),
                            ("object", assertion.object_ref)):
            facts.append(QualifiedFact(assertion_id, "assertion_" + role, value, basis))
    return QualifiedAssertionProjection(graph.pin(), ontology.pin(), working_context.pin(),
                                        tuple(observations), tuple(facts), tuple(coverage))

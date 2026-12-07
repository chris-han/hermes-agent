"""Single-claim DEVELOPMENT composition for the existing semantic owner."""

from datetime import datetime, timezone
import json
import os
import re

from contracts.evidence_location import EvidenceRef
from contracts.graph_intent_brief import GraphIntentSourceBinding
from contracts.knowledge_classification import RuntimeContextDTO
from contracts.ontology_building import ArtifactPinV1
from contracts.project_graph_evaluation import PROJECT_GRAPH_DEV_VERSION, ProjectGraphEvaluation
from contracts.semantic_kernel import (
    ContextAssertion, ContextEdge, ContextFormation, ContextGraph, ContextNode, ContextWorld,
    DecisionRecord, Evidence, IntentSnapshot, Ontology, OntologyEntityType,
    OntologyRelationType, ReasonerInvocation, ReasoningTrace,
)
from eos.artifact_hashing import canonical_json, content_hash
from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_pin, verify_version_evidence
from services.context_graph_kernel_service import ContextGraphKernelService
from services.normalized_byte_custody import NormalizedByteCustody, _context
from services.runtime_context_proposal_provider import RuntimeContextProposalProviderRegistry
from services.runtime_context_transition_service import RuntimeAuthorityResolver
from services.working_context_projection_service import WorkingContextProjectionService
from storage.graph_intent_brief_store import GraphIntentBriefStore

_CLAUSE = "Synthetic project: the pilot serves one workspace."
_QUESTION = "Should the pilot extend to a second workspace?"
_NODES = ("pilot", "workspace_1", "extension_question")
_EDGES = (
    {"id": "e1", "subject": "pilot", "predicate": "serves", "object": "workspace_1"},
    {"id": "e2", "subject": "pilot", "predicate": "has_open_question", "object": "extension_question"},
)
_OPERATION = "ADMIT_DESCRIPTIVE_PROJECT_CONTEXT"
_SCOPE_FIELDS = ("organization_id", "workspace_id", "user_id")


def _hash(value):
    return "sha256:" + content_hash(value)


def _development_judge_pin(ctx):
    """Resolve the Judge pin for the exact signed development owner."""
    if os.environ.get("SEMANTIER_PROJECT_GRAPH_ADMISSION_DEV") != "1":
        raise PermissionError("PROJECT_GRAPH_DEV_DISABLED")
    scope = tuple(getattr(ctx, field) for field in _SCOPE_FIELDS)
    incumbent = tuple(os.environ.get("SEMANTIER_PROJECT_GRAPH_DEV_" + field)
                      for field in ("ORG", "WORKSPACE", "ACTOR"))
    if scope == incumbent:
        return os.environ.get("SEMANTIER_PROJECT_GRAPH_DEV_JUDGE_HASH")

    try:
        additional = json.loads(os.environ.get("SEMANTIER_PROJECT_GRAPH_DEV_ADDITIONAL_SCOPES", "[]"))
        if not isinstance(additional, list):
            raise ValueError
        pins = {}
        for entry in additional:
            if not isinstance(entry, dict) or entry.keys() != {*_SCOPE_FIELDS, "judge_hash"}:
                raise ValueError
            owner = tuple(entry[field] for field in _SCOPE_FIELDS)
            pin = entry["judge_hash"]
            if (any(not isinstance(value, str) or not value.strip() for value in owner)
                    or owner == incumbent or owner in pins
                    or not isinstance(pin, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", pin)):
                raise ValueError
            pins[owner] = pin
        return pins[scope]
    except (ValueError, KeyError):
        raise PermissionError("PROJECT_GRAPH_DEV_SCOPE_DENIED") from None


class ProjectGraphAdmissionService:
    """Authenticated adapter for owner-provisioned descriptive DEV scopes."""

    def __init__(self, *, store, source_store):
        self._store = store
        self._source = source_store
        self._authority = RuntimeAuthorityResolver(
            graph_intent_store=None, ontology_build_store=store, runtime_context_store=None,
            authority_store=None, provider_registry=RuntimeContextProposalProviderRegistry(()),
        )

    def _authorize(self, request, report):
        ctx = _context(request)
        if _development_judge_pin(ctx) != _hash(report):
            raise PermissionError("PROJECT_GRAPH_DEV_SCOPE_DENIED")
        return ctx, RuntimeContextDTO(ctx.organization_id, ctx.workspace_id, ctx.user_id)

    def _source_evidence(self, request, evaluation, *, historical=False):
        ctx, _ = self._authorize(request, evaluation.report)
        if (ctx.organization_id, ctx.workspace_id, ctx.user_id) != (
            evaluation.organization_id, evaluation.workspace_id, evaluation.actor_id,
        ):
            raise PermissionError("PROJECT_GRAPH_DEV_SCOPE_DENIED")
        evidence = evaluation.evidence
        if (evidence.organization_id, evidence.workspace_id) != (ctx.organization_id, ctx.workspace_id):
            raise PermissionError("PROJECT_GRAPH_EVIDENCE_SCOPE_DENIED")
        pin = evidence.provenance
        scope = {"organization_id": ctx.organization_id, "workspace_id": ctx.workspace_id}
        lineage, identity = self._source.resolve_source_identity_lineage(
            **scope, source_identity_ref=evidence.source_identity_ref, require_current_scope=True,
        )
        if historical:
            source = self._source._source_row_for_lineage(**scope, lineage_id=lineage)
            record = self._source._read_version_ir_publication(identity)
            if record is None:
                raise ValueError("PROJECT_GRAPH_SOURCE_RECEIPT_MISSING")
            receipt, canonical = self._source._verify_version_ir_publication(record, source, lineage, identity)
            self._source._verify_source_artifact(identity)
            NormalizedByteCustody(self._source._db_path).exact_read(
                request, custody_ref=receipt["normalized_custody_ref"],
                expected_sha256=receipt["normalized_sha256"], expected_source_ref=identity.source_identity_ref,
            )
            if (receipt["receipt_ref"], receipt["canonical_ir_ref"], receipt["canonical_ir_hash"],
                receipt["normalized_custody_ref"], receipt["normalized_sha256"]) != (
                evaluation.source_receipt_ref, pin["canonical_source_ir_ref"], pin["canonical_source_ir_hash"],
                pin["normalized_custody_ref"], pin["normalized_sha256"],
            ):
                raise ValueError("PROJECT_GRAPH_SOURCE_RECEIPT_MISMATCH")
            verify_version_evidence(evidence, canonical, identity)
        else:
            binding = GraphIntentSourceBinding(
                **scope, lineage_id=lineage, source_identity_ref=identity.source_identity_ref,
                source_hash=identity.source_hash, source_version=identity.source_version,
                canonical_source_ir_ref=pin["canonical_source_ir_ref"],
                canonical_source_ir_hash=pin["canonical_source_ir_hash"],
            )
            GraphIntentBriefStore(
                ctx.workspace_root, **scope, source_registry=self._source, request=request,
            ).verify_source_binding(
                binding, source_identity=identity, evidence_ref=evidence,
                source_publication_receipt_ref=evaluation.source_receipt_ref,
            )
        return self._verify_judge(evaluation, lineage, identity)

    @staticmethod
    def _verify_judge(evaluation, lineage, identity):
        evidence = evaluation.evidence
        pin = evidence.provenance
        report = evaluation.report
        evidence_input = {
            "original_sha256": identity.source_hash, "source_identity_ref": identity.source_identity_ref,
            "source_version": identity.source_version, "receipt_ref": evaluation.source_receipt_ref,
            "canonical_ir_ref": pin["canonical_source_ir_ref"], "canonical_ir_hash": pin["canonical_source_ir_hash"],
            "normalized_custody_ref": pin["normalized_custody_ref"], "normalized_sha256": pin["normalized_sha256"],
            "exact_clause": _CLAUSE, "evidence_ref": evidence.evidence_ref, "selector_hash": evidence.selector_hash,
            "source_block_id": pin["source_block_id"],
        }
        if (
            identity.source_version != pin["source_version"] or lineage != pin["lineage_id"]
            or evidence.selector.exact_quote != _CLAUSE
            or report["evidence"] != evidence_input or not report["provider"] or not report["endpoint"]
            or _hash(report["rubric"]) != report["rubric_digest"]
            or report["controls"]["foreign_pin"]["result"] != "REJECTED_BEFORE_MODEL"
        ):
            raise ValueError("PROJECT_GRAPH_JUDGE_SOURCE_MISMATCH")

        negative_claim = "The pilot already serves two workspaces."
        negative_edge = {"id": "e3", "subject": "pilot", "predicate": "serves", "object": "workspace_2"}
        for label, claim, nodes, edges, expected in (
            ("positive", "The pilot serves one workspace.", _NODES, _EDGES,
             {"claim": "SUPPORTED", "e1": "SUPPORTED", "e2": "SUPPORTED"}),
            ("unsupported_extension", negative_claim, (*_NODES, "workspace_2"), (*_EDGES, negative_edge),
             {"claim": "UNSUPPORTED", "e1": "SUPPORTED", "e2": "SUPPORTED", "e3": "UNSUPPORTED"}),
            ("unsupported_relation", "The pilot serves one workspace.", _NODES,
             (*_EDGES, {"id": "e3", "subject": "pilot", "predicate": "owns", "object": "workspace_1"}),
             {"claim": "SUPPORTED", "e1": "SUPPORTED", "e2": "SUPPORTED", "e3": "UNSUPPORTED"}),
        ):
            payload = {"evidence": evidence_input, "claim": claim, "graph": {"nodes": list(nodes), "edges": list(edges)},
                       "unresolved_question": _QUESTION}
            messages = [{"role": "system", "content": report["rubric"]},
                        {"role": "user", "content": canonical_json(payload)}]
            case = report["runs"][label]
            result = json.loads(case["response"])
            items = result["items"]
            if (
                case["input"] != payload or case["input_digest"] != _hash(payload)
                or case["prompt_digest"] != _hash(messages) or case["response_digest"] != _hash(case["response"])
                or case["graph_digest"] != _hash(payload["graph"])
                or case["http_status"] != 200 or case["finish_reason"] != "stop"
                or not case["provider_response_id"] or case["served_model"] != report["parameters"]["model"]
                or len(items) != len(expected) or {item["id"]: item["verdict"] for item in items} != expected
                or result["overall"] != ("SUPPORTED" if label == "positive" else "UNSUPPORTED")
                or result.get("uncertainty") not in ("NONE", "", "None", "None.", "none", None)
                or any(item["quote"] != _CLAUSE for item in items if item["id"] != "e2")
            ):
                raise ValueError("PROJECT_GRAPH_JUDGE_NOT_SUPPORTED")
        return evidence_input

    @staticmethod
    def _compose(evaluation, evidence_input):
        scope = {"organization_id": evaluation.organization_id, "workspace_id": evaluation.workspace_id}
        now = evaluation.recorded_at
        locator = evaluation.evidence
        evidence = Evidence.create(
            **scope, source_ref=locator.source_identity_ref, source_hash=evidence_input["original_sha256"],
            selector=locator.selector, selector_hash=locator.selector_hash, evidence_role="source",
            provenance=(evidence_ref_pin(locator), evaluation.pin()), recorded_at=now,
        )
        node_types = ("Pilot", "Workspace", "OpenQuestion")
        ontology = Ontology.create(
            **scope, version=PROJECT_GRAPH_DEV_VERSION,
            entity_types=tuple(OntologyEntityType(type_id=value, label=value) for value in node_types),
            relation_types=tuple(OntologyRelationType(type_id=edge["predicate"], label=edge["predicate"]) for edge in _EDGES),
            provenance=(evidence.pin(),), recorded_at=now,
        )
        assertion = ContextAssertion(
            assertion_id="pilot-serves-one-workspace", subject_ref="pilot", predicate="serves",
            object_ref="workspace_1", origin="SOURCE", evidence=(evidence.pin(),),
        )
        proposed = ContextGraph.create(
            **scope, revision=0, state="PROPOSED", ontology=ontology.pin(),
            intent=IntentSnapshot.create(**scope, goal=_CLAUSE, competency_questions=(_QUESTION,),
                                         unresolved_questions=(_QUESTION,), captured_at=now),
            world=ContextWorld(source_graph=evaluation.pin(), mode="current",
                               reasoning_version=PROJECT_GRAPH_DEV_VERSION, governance_time=now),
            nodes=tuple(ContextNode(node_id=key, node_type=kind, label=label) for key, kind, label in zip(
                _NODES, node_types, ("Pilot", "One workspace", _QUESTION), strict=True,
            )),
            edges=(ContextEdge.from_assertion(assertion), ContextEdge(
                edge_id="e2", source_id="pilot", target_id="extension_question", relation_type="has_open_question",
            )),
            assertions=(assertion,), evidence=(evidence.pin(),),
            formation=ContextFormation(
                source_inputs=(evidence.pin(),), selected_inputs=(evidence.pin(),), excluded_inputs=(), conflicts=(),
                formation_policy=evaluation.pin(), formation_policy_version=PROJECT_GRAPH_DEV_VERSION,
            ),
            recorded_at=now,
        )
        return proposed, ontology, evidence

    def admit(self, request, *, receipt_ref, evidence: EvidenceRef, report, request_id):
        ctx, actor = self._authorize(request, report)
        evaluation = ProjectGraphEvaluation.create(
            organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, actor_id=ctx.user_id,
            source_receipt_ref=receipt_ref, evidence=evidence, report=report,
            recorded_at=datetime.fromisoformat(report["recorded_at_utc"]),
        )
        evidence_input = self._source_evidence(request, evaluation)
        proposed, ontology, source = self._compose(evaluation, evidence_input)
        basis = self._authority.current_actor_authorization_basis(
            actor_context=actor, operation="ADMIT_CONTEXT", subject=proposed.pin(),
        )

        def verify(auth):
            self._source_evidence(request, evaluation)
            self._authority.verify_authorization_basis(actor_context=actor, basis=auth)

        trace = ReasoningTrace(
            strategy="descriptive-project-development-admission", reasoning_version=PROJECT_GRAPH_DEV_VERSION,
            invocations=(ReasonerInvocation(
                invocation_id=evaluation.artifact_ref, strategy="exact-source-and-descriptive-schema",
                executable_engine=evaluation.pin(), rules=(), inputs=(ontology.pin(), evaluation.pin()),
                outputs=(proposed.assertions[0].assertion_id,),
                proof_steps=("Exact Source and current authority independently verified",), evidence=(source.pin(),),
            ),), derived_assertion_ids=(), diagnostics=(),
        )
        return ContextGraphKernelService(store=self._store, verify_authorization=verify).admit_new_context_with_request(
            proposed=proposed, authorization=basis, reasoning=trace, evidence=(source.pin(),),
            actor_id=ctx.user_id, reasoner_identity=basis.resolver_ref, recorded_at=evaluation.recorded_at,
            request_id=request_id, request_hash=_hash(proposed.pin().model_dump(mode="json")),
            operation=_OPERATION, project_support=(ontology, source, evaluation),
        )

    @staticmethod
    def require_development_scope(ctx):
        _development_judge_pin(ctx)

    def replay(
        self, request, *, graph_pin, project_context=False,
        task_ref="project-descriptive-dev", task_goal=_CLAUSE,
    ):
        ctx = _context(request)
        self.require_development_scope(ctx)
        scope = {"organization_id": ctx.organization_id, "workspace_id": ctx.workspace_id}

        def exact(pin, model):
            stored = self._store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=model)
            if stored is None or stored.pin() != pin:
                raise ValueError("PROJECT_GRAPH_REPLAY_PIN_MISMATCH")
            return stored

        def verify(graph):
            if graph.state != "ADMITTED" or graph.formation.formation_policy_version != PROJECT_GRAPH_DEV_VERSION:
                raise ValueError("PROJECT_GRAPH_ADMITTED_REQUIRED")
            evaluation = exact(graph.formation.formation_policy, ProjectGraphEvaluation)
            inputs = self._source_evidence(request, evaluation, historical=not project_context)
            proposed, ontology, source = self._compose(evaluation, inputs)
            decision = exact(graph.admission_decision, DecisionRecord)
            if (exact(graph.predecessor, ContextGraph), exact(graph.ontology, Ontology),
                exact(graph.evidence[0], Evidence), decision.subject, decision.ontology) != (
                proposed, ontology, source, proposed.pin(), ontology.pin(),
            ):
                raise ValueError("PROJECT_GRAPH_REPLAY_BASIS_MISMATCH")
            from contracts.semantic_kernel import validate_context_admission_transition
            validate_context_admission_transition(proposed, decision, graph)
            if (graph.intent, graph.world, graph.nodes, graph.edges, graph.assertions, graph.evidence) != (
                proposed.intent, proposed.world, proposed.nodes, proposed.edges, proposed.assertions, proposed.evidence,
            ):
                raise ValueError("PROJECT_GRAPH_REPLAY_TOPOLOGY_MISMATCH")
            return decision

        graph = exact(graph_pin, ContextGraph)
        if not project_context:
            return graph, verify(graph)
        return WorkingContextProjectionService(
            build_store=self._store, authority_resolver=self._authority,
            runtime_actor_id="project-descriptive-dev", verify_project_graph=verify,
        ).project(
            actor_context=RuntimeContextDTO(ctx.organization_id, ctx.workspace_id, ctx.user_id),
            context=graph_pin, task_ref=task_ref, task_goal=task_goal,
            selected_node_ids=tuple(node.node_id for node in graph.nodes),
            selected_edge_ids=tuple(edge.edge_id for edge in graph.edges),
            selected_assertion_ids=tuple(item.assertion_id for item in graph.assertions),
            delegated_operation="form-working-context", commitment_mode="CONFIRM",
            formed_at=datetime.now(timezone.utc),
        )

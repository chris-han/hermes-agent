"""Admit file-to-passage relations through the semantic kernel."""

from datetime import datetime, timezone
from typing import Callable

from contracts.knowledge_classification import RuntimeContextDTO
from contracts.semantic_kernel import (
    ContextAssertion,
    ContextEdge,
    ContextGraph,
    ContextNode,
    ContextWorld,
    Evidence,
    FormationInput,
    IntentSnapshot,
    Ontology,
    OntologyEntityType,
    OntologyRelationType,
    ReasoningTrace,
)
from eos.artifact_hashing import content_hash
from services.context_graph_kernel_service import ContextGraphKernelService
from services.runtime_context_transition_service import RuntimeAuthorityResolver
from services.workspace_text_evidence import TextPassage, TextPreview
from storage.ontology_build_store import OntologyBuildStore

VERSION = "workspace-text-context.v1"


def admit_text_context(
    *,
    store: OntologyBuildStore,
    authority: RuntimeAuthorityResolver,
    actor: RuntimeContextDTO,
    command: TextPreview,
    existing_only: bool = False,
    resolve: Callable[[], tuple[TextPassage, ...]],
) -> ContextGraph:
    authority.require_current_actor(actor_context=actor)
    scope = dict(organization_id=actor.organization_id, workspace_id=actor.workspace_id)
    passages = resolve()
    if not passages or tuple(p.selection.artifact_pin for p in passages) != tuple(
        item.artifact_pin for item in command.selections
    ):
        raise ValueError("ARTIFACT_PIN_MISMATCH")
    digest = "sha256:" + content_hash([actor.session_id, VERSION, command.model_dump(mode="json")])
    operation = "ADMIT_WORKSPACE_TEXT_CONTEXT"
    request = dict(request_id=digest, request_hash=digest, operation=operation)
    prior = store.get_operation_result(
        **scope, actor_ref=actor.actor_id, artifact_kind="context_graph", **request
    )
    if prior:
        graph = store.get(**scope, artifact_ref=prior.artifact_ref, contract_type=ContextGraph)
        if graph is None or graph.pin() != prior or graph.state != "ADMITTED":
            raise ValueError("ARTIFACT_PIN_MISMATCH")
        return graph

    if existing_only:
        raise ValueError("ARTIFACT_PIN_MISMATCH")
    now = datetime.now(timezone.utc)
    ontology = Ontology.create(
        **scope,
        version=VERSION,
        predecessor=None,
        entity_types=(
            OntologyEntityType(type_id="DocumentRevision", label="Document revision"),
            OntologyEntityType(type_id="DocumentOccurrence", label="Text passage"),
        ),
        relation_types=(
            OntologyRelationType(type_id="contains_occurrence", label="Contains passage", directional=True),
        ),
        rules=(),
        semantic_frames=(),
        provenance=(),
        recorded_at=now,
    )
    nodes, assertions, witnesses = [], [], []
    for passage in passages:
        ref, selected = passage.reference, passage.selection
        witness = Evidence.create(
            **scope,
            source_ref=ref.source_identity_ref,
            source_hash=passage.quote_hash,
            selector=ref.selector,
            selector_hash=ref.selector_hash,
            evidence_role="source",
            provenance=(selected.artifact_pin, selected.preparation_pin, selected.canonical_source_ir_pin),
            observed_at=ref.created_at,
            source_time=None,
            recorded_at=ref.created_at,
        )
        witnesses.append(witness)
        document = selected.artifact_pin.artifact_ref
        nodes.extend(
            (
                ContextNode(node_id=document, node_type="DocumentRevision", label=passage.original_name),
                ContextNode(node_id=ref.evidence_ref, node_type="DocumentOccurrence", label="Original text"),
            )
        )
        assertions.append(
            ContextAssertion(
                assertion_id="contains:" + ref.evidence_ref,
                subject_ref=document,
                predicate="contains_occurrence",
                object_ref=ref.evidence_ref,
                origin="SOURCE",
                evidence=(witness.pin(),),
            )
        )
    store.put_many((ontology, *witnesses))
    pins = tuple(w.pin() for w in witnesses)
    preparations = tuple(s.preparation_pin for s in command.selections)
    intent = IntentSnapshot.create(
        **scope,
        goal=command.question,
        competency_questions=(command.question,),
        material_dimensions=("document_revision", "source_occurrence"),
        source_roles=("source",),
        required_semantics=("exact_quote",),
        captured_at=now,
    )
    formation = FormationInput.create(
        **scope,
        intent=intent,
        ontology=ontology.pin(),
        evidence=pins,
        policy_pins=preparations,
        predecessor_context=None,
        captured_at=now,
    )

    def verify_pin(pin):
        if pin not in preparations:
            raise ValueError("ARTIFACT_PIN_MISMATCH")

    def verify_authority(basis):
        if tuple(p.selection for p in resolve()) != tuple(p.selection for p in passages):
            raise ValueError("ARTIFACT_PIN_MISMATCH")
        authority.verify_authorization_basis(actor_context=actor, basis=basis)

    kernel = ContextGraphKernelService(
        store=store, verify_external_pin=verify_pin, verify_authorization=verify_authority
    )
    proposed = kernel.form_context(
        formation_input=formation,
        world=ContextWorld(
            source_graph=preparations[0],
            mode="point",
            at_time=now,
            reasoning_version=VERSION,
            governance_time=now,
        ),
        nodes=tuple(nodes),
        edges=tuple(ContextEdge.from_assertion(a) for a in assertions),
        assertions=tuple(assertions),
        selected_evidence=pins,
        excluded_evidence=(),
        conflicts=(),
        formation_policy=preparations[0],
        formation_policy_version=VERSION,
        applied_change_candidate=None,
        recorded_at=now,
        persist=False,
    )
    authorization = authority.current_actor_authorization_basis(
        actor_context=actor,
        operation="ADMIT_CONTEXT",
        subject=proposed.pin(),
        authorization_class="TENANT_MEMBER",
    )
    _, admitted = kernel.admit_new_context_with_request(
        proposed=proposed,
        authorization=authorization,
        reasoning=ReasoningTrace(strategy="exact_text_projection", reasoning_version=VERSION, invocations=()),
        evidence=pins,
        actor_id=actor.actor_id,
        reasoner_identity=VERSION,
        recorded_at=now,
        **request,
    )
    return admitted

"""Scope checks for bounded Tender admission of the retained full intent."""

import os
import re

from contracts.ontology_building import ArtifactPinV1
from contracts.source_scoped_schema_eligibility import SourceScopedSchemaEligibilityV1


def require_occurrence_assurance_scope(context, *, organization_id, workspace_id, source_hash, registration):
    """Use the exact DEVELOPMENT operator selection for experimental Tender sources."""
    from agents.auth_session import RequestContext
    from contracts.knowledge_classification import RuntimeContextDTO
    from eos.authority_validation import EXPERIMENTAL_TENDER_CAPTURE_SHA256, experimental_tender_receiving_source_selected
    from services.runtime_context_transition_service import RuntimeAuthorityResolver
    from services.teaching_candidate_scope import require_teaching_scope

    review = registration.get("experimental_review_hash")
    if review is None:
        require_teaching_scope(context, organization_id=organization_id, workspace_id=workspace_id)
        return
    if (not isinstance(context, RequestContext) or not context.authenticated or not context.user_id
            or (context.organization_id, context.workspace_id) != (organization_id, workspace_id)):
        raise PermissionError("EXPERIMENTAL_TENDER_AUTHENTICATED_SCOPE_REQUIRED")
    if (os.environ.get("SEMANTIER_ENVIRONMENT") != "development" or source_hash != EXPERIMENTAL_TENDER_CAPTURE_SHA256
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", review)
            or not experimental_tender_receiving_source_selected(organization_id, workspace_id, registration["source_id"])):
        raise PermissionError("EXPERIMENTAL_TENDER_DEVELOPMENT_SELECTION_REQUIRED")
    RuntimeAuthorityResolver.require_current_actor(actor_context=RuntimeContextDTO(
        organization_id=organization_id, workspace_id=workspace_id, actor_id=context.user_id),
        authorization_class="TENANT_ADMIN")


def is_full_intent_assurance(*, eligibility, authority, origin_intent):
    """Recognize only a same-workspace DEV bridge over the exact retained intent."""
    if not eligibility.pins.get("occurrence_assessments"):
        return False
    pins = eligibility.pins
    source = pins["proposal_source_binding"]
    registration = pins["registration"]
    if (eligibility.state != "ELIGIBLE" or not eligibility.review_event_ref.startswith("dev-source-local-schema:")
            or (authority.organization_id, authority.workspace_id) != (source["organization_id"], source["workspace_id"])
            or origin_intent != ArtifactPinV1(artifact_kind="graph_intent_brief",
                artifact_ref=pins["proposal_graph_intent_ref"], artifact_hash=pins["proposal_graph_intent_hash"])
            or len(authority.dependencies) != 1):
        raise ValueError("full experimental Tender intent assurance mismatch")
    dependency, = authority.dependencies
    reviewed = {row["section_id"]: row for row in pins["registration_snapshot"]["sections"]}
    rule_sections = [section for section in dependency.sections if "rule_authority" in section.dependency_roles]
    if (not dependency.experimental_review_hash
            or (dependency.source_id, dependency.version_id, dependency.artifact_id, dependency.artifact_hash,
                dependency.experimental_review_hash, dependency.source_content_hash) !=
               (registration["source_id"], registration["version_id"], registration["artifact_id"],
                registration["artifact_hash"], registration.get("experimental_review_hash"), source["source_hash"])
            or not rule_sections
            or any(section.section_id not in reviewed or any(getattr(section, key) != reviewed[section.section_id][key]
                for key in ("stable_locator", "local_hash", "text_hash")) for section in rule_sections)):
        raise ValueError("full experimental Tender authority occurrences mismatch")
    return True


def retained_full_intent_assurance(*, store, scope, manifest, authority):
    """Recover the eligibility bound into the certified schema for release readback."""
    import json
    from contracts.normative_schema import NormativeSchemaContractV1, NormativeSchemaProposalEvidenceV1
    from services.normative_schema_production_service import NormativeSchemaProductionService

    schema_pins = [p for p in manifest.child_artifacts if p.artifact_kind == "normative_schema_contract"]
    if len(schema_pins) != 1:
        return False
    schema_pin, = schema_pins
    schema = store.get(**scope, artifact_ref=schema_pin.artifact_ref, contract_type=NormativeSchemaContractV1)
    if schema is None or schema.schema_hash != schema_pin.artifact_hash or not schema.source_scoped_eligibility_hash:
        return False
    proposal = store.get(**scope, artifact_ref=schema.proposal_evidence_ref, contract_type=NormativeSchemaProposalEvidenceV1)
    if proposal is None or proposal.evidence_hash != schema.proposal_evidence_hash:
        raise ValueError("full experimental Tender schema proposal mismatch")
    raw = json.loads(proposal.input_text).get("source_scoped_eligibility")
    if not raw or not raw.get("pins", {}).get("occurrence_assessments"):
        return False
    if NormativeSchemaProductionService.read_persisted(store=store, **scope, schema_pin=schema_pin)[0] != schema:
        raise ValueError("full experimental Tender schema replay mismatch")
    intent, = (p for p in manifest.child_artifacts if p.artifact_kind == "graph_intent_brief")
    eligibility = SourceScopedSchemaEligibilityV1.model_validate(raw)
    if eligibility.content_hash != schema.source_scoped_eligibility_hash:
        raise ValueError("full experimental Tender eligibility pin mismatch")
    return is_full_intent_assurance(eligibility=eligibility, authority=authority, origin_intent=intent)

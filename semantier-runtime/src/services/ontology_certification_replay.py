"""Recheck unchanged source claims at the current, qualified execution version."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from contracts.law_provision_witness import LawProvisionSourceLocalQualificationV1
from contracts.ontology_admission import RuntimeExecutionEpochV1
from services import deterministic_rule_evaluator
from services.law_provision_witness_service import LawProvisionWitnessService
from services.source_scoped_schema_eligibility import SourceScopedSchemaEligibilityService


def verify_role_extension(previous: dict, selected: dict, candidate) -> None:
    """Allow only added uses of unchanged sections cited by the validated frames."""
    before, after = deepcopy(previous), deepcopy(selected)
    for obj in (before, after):
        for field in ("set_ref", "set_hash", "search_coverage_ref", "search_coverage_hash", "created_at"):
            obj.pop(field, None)
    uses = {
        (ref, frame.frame_kind + "_authority")
        for frame in candidate.frames if frame.frame_kind in {"rule", "precedence"}
        for ref in frame.source_region_refs if ref in frame.evidence_refs
    }
    added = set()
    for old, new in zip(before["dependencies"], after["dependencies"], strict=True):
        if (old.get("experimental_review_hash") or new.get("experimental_review_hash")
                or old.get("source_content_hash") != candidate.source_hash):
            raise ValueError("CERTIFICATION_SOURCE_ROLE_SCOPE_MISMATCH")
        for original, current in zip(old["sections"], new["sections"], strict=True):
            prior = original.pop("dependency_roles")
            updated = current.pop("dependency_roles")
            if not set(prior) <= set(updated) or len(set(updated)) != len(updated):
                raise ValueError("CERTIFICATION_SOURCE_ROLE_REMOVED_OR_DUPLICATED")
            added.update(("legal-section:" + original["section_id"], role)
                         for role in set(updated) - set(prior))
    if before != after or not added or not added <= uses:
        raise ValueError("CERTIFICATION_SOURCE_ROLE_SCOPE_MISMATCH")


def verify_source_results(original: LawProvisionSourceLocalQualificationV1,
                          current: LawProvisionSourceLocalQualificationV1) -> None:
    """Compare every observation, branch and explanation after validating both content identities."""
    def evidence(record):
        payload = record.model_dump(mode="json")
        LawProvisionSourceLocalQualificationV1.model_validate(payload)
        for name in ("content_hash", "evaluator_hash"):
            payload.pop(name)
        for row in payload["results"]:
            for name in ("evaluation_ref", "evaluation_hash", "execution_epoch"):
                row.pop(name)
        return payload

    if (original.outcome != "PASS" or original.material_mismatches or original.unresolved_coverage
            or evidence(original) != evidence(current)):
        raise ValueError("CERTIFICATION_SOURCE_REASSESSMENT_CHANGED")


def _verify_epochs(record, ir_hash):
    plan = record.probe_plan
    expected = RuntimeExecutionEpochV1.create(
        organization_id=plan.organization_id, workspace_id=plan.workspace_id,
        business_event_ref=record.witness.review_event_ref,
        plan_ref=plan.plan_ref, plan_version_hash=plan.plan_hash,
        canonical_normative_ir_hash=ir_hash, effective_policy_ref=plan.plan_ref,
        effective_policy_hash=plan.plan_hash, runtime_program_hash=record.evaluator_hash,
        intake_at=record.evaluated_at, business_effective_at=record.evaluated_at,
    )
    if any(result.execution_epoch != expected.pin() for result in record.results):
        raise ValueError("CERTIFICATION_SOURCE_EPOCH_MISMATCH")


def recheck_source(owner, digest, program_hash):
    """Replay the complete original review chain and separately retain the current probe."""
    path = Path(deterministic_rule_evaluator.__file__)
    if "sha256:" + sha256(path.read_bytes()).hexdigest() != program_hash:
        raise ValueError("CERTIFICATION_SOURCE_PROGRAM_MISMATCH")

    class Recheck(LawProvisionWitnessService):
        current = None

        def _verify_source_local(self, artifact):
            if artifact.evaluator_hash == program_hash:
                return super()._verify_source_local(artifact)
            if self.current is not None:
                raise ValueError("CERTIFICATION_MULTIPLE_SOURCE_REASSESSMENTS")
            result = self._source_local_result(
                witness_hash=artifact.witness.witness_hash, witness_review_ref=artifact.witness.review_event_ref,
                contrast_reviews=[(c.witness_hash, c.review_event_ref) for c in artifact.contrasts],
                observed_semantics=artifact.observed_semantics, coverage=artifact.coverage,
                unresolved_states=artifact.unresolved_states, probe_plan=artifact.probe_plan,
                cases=artifact.cases, evaluated_at=artifact.evaluated_at,
            )
            if result.evaluator_hash != program_hash:
                raise ValueError("CERTIFICATION_SOURCE_PROGRAM_MISMATCH")
            ir_hash = self._load("spans", artifact.span_hash).source_binding.canonical_source_ir_hash
            _verify_epochs(artifact, ir_hash)
            _verify_epochs(result, ir_hash)
            verify_source_results(artifact, result)
            self.current = result

    source = owner.witness
    reader = Recheck(source.root, source_identity=source.source, document=source.document,
        graph_intent=source.intent, profile_id=source.profile_id, profile_hash=source.profile_hash,
        grounding_db_path=source.grounding._db_path)
    replay = SourceScopedSchemaEligibilityService(discovery_service=owner.discovery, assessment_owner=reader)
    eligibility = replay.replay(digest)
    if reader.current is not None:
        reader._persist("source-local", reader.current)
    return eligibility, reader.current


def selected_program(*, store, scope, execution_pin, candidate, validation, authority, run, compiled, representative):
    """Only requalify against the retained current validation, including its exact program."""
    from contracts.ontology_paired_evaluation import ArtifactPayloadPinV1
    from services.ontology_quality_evaluation_service import QualityEvaluationService

    receipt, replayed = QualityEvaluationService.read_source_execution(store=store, **scope, execution_pin=execution_pin)
    of = ArtifactPayloadPinV1.of
    if (run != replayed or run.disposition != "QUALIFIED"
            or receipt.candidate_pin != of(candidate, "candidate_set_ref", "candidate_set_hash")
            or receipt.validation_pin != of(validation, "validation_contract_ref", "validation_contract_hash")
            or receipt.authority_pin != of(authority, "set_ref", "set_hash")
            or receipt.plan_pin != of(compiled, "plan_ref", "plan_hash")
            or of(representative, "evaluation_ref", "evaluation_hash") not in receipt.evaluation_pins
            or receipt.code_units != QualityEvaluationService._code_units()):
        raise ValueError("CERTIFICATION_CURRENT_SOURCE_VALIDATION_REQUIRED")
    return next(unit.code_hash for unit in receipt.code_units if unit.code_ref == "services/deterministic_rule_evaluator.py")

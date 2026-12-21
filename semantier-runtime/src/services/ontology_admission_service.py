"""Server-owned ontology admission readiness and atomic A1 admission."""

from __future__ import annotations

from datetime import datetime

from contracts.ontology_admission import (
    AdmitOntologyCommandV1,
    CertifiedSemanticExecutionPlanV1,
    OntologyAdmissionDecisionV1,
    OntologyReleaseBundleV1,
)
from contracts.ontology_building import ArtifactPinV1, OntologyBuildManifestV1, OntologyOperation
from contracts.ontology_quality import QualityEvaluationRunV1, QualityProfileV1
from eos.artifact_hashing import content_hash
from storage.ontology_build_store import OntologyBuildStore


class OntologyAdmissionService:
    EXPERIMENTAL_PROHIBITED_USES = ("LEGAL_CERTIFICATION", "INSTITUTIONAL_ACTIVATION", "AUTOMATED_BLOCKING")

    @staticmethod
    def experimental_reference_pin(store, scope, manifest, *, require_selected_scope=False):
        from contracts.ontology_certification import NormativeAuthorityDependencySetV1, TenderFormalReferenceChallengeV1
        from eos.authority_validation import EXPERIMENTAL_TENDER_CAPTURE_SHA256, experimental_tender_source_selected

        pins = tuple(p for p in manifest.child_artifacts if p.artifact_kind in {"tender_formal_reference_challenge", "source_validation_execution"})
        if not pins:
            return None
        if len(pins) != 1 or store is None:
            raise ValueError("experimental Article 33 admission scope mismatch")
        pin, = pins
        authority_pins = tuple(p for p in manifest.child_artifacts if p.artifact_kind == "normative_authority_dependency_set")
        if len(authority_pins) != 1:
            raise ValueError("experimental admission requires pinned statutory authority")
        authority_pin, = authority_pins
        authority = store.get(**scope, artifact_ref=authority_pin.artifact_ref,
                              contract_type=NormativeAuthorityDependencySetV1)
        if (authority is None or authority.set_hash != authority_pin.artifact_hash
                or (authority.organization_id, authority.workspace_id) != (scope["organization_id"], scope["workspace_id"])
                or not authority.dependencies):
            raise ValueError("admission requires exact source provenance")
        if pin.artifact_kind == "source_validation_execution" and all(
                dep.experimental_review_hash is None for dep in authority.dependencies):
            # A validation execution describes how the rule was tested. Its
            # registered source decides whether the experimental limits apply.
            from eos.authority_validation import EXPERIMENTAL_TENDER_SOURCE
            from eos.legal_corpus_store import LegalCorpusStore
            from services.ontology_certification_successor_service import OntologyCertificationSuccessorService
            from services.ontology_quality_evaluation_service import QualityEvaluationService

            if any(dep.source_content_hash in (None, EXPERIMENTAL_TENDER_CAPTURE_SHA256)
                   or dep.source_id == EXPERIMENTAL_TENDER_SOURCE for dep in authority.dependencies):
                raise ValueError("ordinary admission requires registered source provenance")
            receipt, run = QualityEvaluationService.read_source_execution(store=store, **scope, execution_pin=pin)
            def matches(kind, payload):
                return payload is not None and tuple(p for p in manifest.child_artifacts if p.artifact_kind == kind) == (
                    ArtifactPinV1(artifact_kind=kind, artifact_ref=payload.artifact_ref, artifact_hash=payload.artifact_hash),)
            if (run.disposition != "QUALIFIED" or not matches("quality_evaluation_run", run.pin())
                    or not matches("normative_authority_dependency_set", receipt.authority_pin)
                    or not matches("compiled_rule_plan", receipt.plan_pin)
                    or not matches("normative_semantic_candidate_set", run.subject)
                    or not matches("validation_contract", run.validation)
                    or not any(matches("runtime_rule_evaluation_set", p) for p in receipt.evaluation_pins)):
                raise ValueError("ordinary source validation admission lineage mismatch")
            if require_selected_scope:
                OntologyCertificationSuccessorService().verify_authority_dependencies(
                    authority=authority, legal_store=LegalCorpusStore())
            return None
        if len(authority.dependencies) != 1 or not authority.dependencies[0].experimental_review_hash:
            raise ValueError("experimental admission requires exact experimental source provenance")
        dependency, = authority.dependencies
        rule_scope = {section.stable_locator for section in dependency.sections if "rule_authority" in section.dependency_roles}
        full_scope = False
        if pin.artifact_kind == "source_validation_execution" and rule_scope != {"article_033"}:
            from services.tender_experimental_scope import retained_full_intent_assurance
            full_scope = retained_full_intent_assurance(store=store, scope=scope, manifest=manifest, authority=authority)
        if (dependency.source_content_hash != EXPERIMENTAL_TENDER_CAPTURE_SHA256
                or (rule_scope != {"article_033"} and not full_scope)
                or (require_selected_scope and not experimental_tender_source_selected(
                    **scope, source_id=dependency.source_id,
                ))):
            raise ValueError("experimental Article 33 admission scope mismatch")
        if pin.artifact_kind == "tender_formal_reference_challenge":
            challenge = store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=TenderFormalReferenceChallengeV1)
            if challenge is None or challenge.challenge_hash != pin.artifact_hash:
                raise ValueError("experimental formal challenge pin mismatch")
            challenge.qualified_outcomes()
        else:
            from services.ontology_certification_successor_service import OntologyCertificationSuccessorService
            from services.ontology_quality_evaluation_service import QualityEvaluationService

            receipt, run = QualityEvaluationService.read_source_execution(store=store, **scope, execution_pin=pin)
            retained = receipt.authority_pin
            if (retained is None or (retained.artifact_ref, retained.artifact_hash) !=
                    (authority_pin.artifact_ref, authority_pin.artifact_hash)
                    or run.pin() not in manifest.child_artifacts
                    or receipt.plan_pin is None
                    or ArtifactPinV1(artifact_kind="compiled_rule_plan", artifact_ref=receipt.plan_pin.artifact_ref,
                                     artifact_hash=receipt.plan_pin.artifact_hash) not in manifest.child_artifacts):
                raise ValueError("experimental product admission lineage mismatch")
            OntologyCertificationSuccessorService._require_experimental_product_quality(run)
        return pin

    @staticmethod
    def require_runtime_release_link(*, store, organization_id, workspace_id, build_pin, accepted_graph_release_ref):
        """Consume an existing admitted release link; never manufacture the bridge."""
        from contracts.ontology_admission import OntologyReleaseBundleV1, OntologyAdmissionDecisionV1, CertifiedSemanticExecutionPlanV1
        from contracts.ontology_building import OntologyBuildManifestV1
        from contracts.ontology_quality import QualityEvaluationRunV1
        scope = dict(organization_id=organization_id, workspace_id=workspace_id)
        if build_pin.artifact_kind != "ontology_build_manifest":
            raise ValueError("RUNTIME_CERTIFIED_BUILD_REQUIRED")
        manifest = store.get(**scope, artifact_ref=build_pin.artifact_ref, contract_type=OntologyBuildManifestV1)
        if manifest is None or manifest.build_hash != build_pin.artifact_hash:
            raise ValueError("RUNTIME_CERTIFIED_BUILD_PIN_MISMATCH")
        execution = [pin for pin in manifest.child_artifacts if pin.artifact_kind == "certified_semantic_execution_plan"]
        if manifest.assurance_profile == "A0_EXPLORATORY" or len(execution) != 1:
            raise ValueError("RUNTIME_CERTIFIED_BUILD_REQUIRED")
        plan = store.get(**scope, artifact_ref=execution[0].artifact_ref, contract_type=CertifiedSemanticExecutionPlanV1)
        if plan is None or plan.execution_plan_hash != execution[0].artifact_hash or plan.assurance_profile != manifest.assurance_profile:
            raise ValueError("RUNTIME_RELEASE_EXECUTION_PIN_MISMATCH")
        for pin in store.list_artifact_pins(**scope, schema_version="ontology_release_bundle.v1"):
            bundle = store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=OntologyReleaseBundleV1)
            if bundle is None or bundle.release_bundle_hash != pin.artifact_hash:
                raise ValueError("RUNTIME_RELEASE_BUNDLE_PIN_MISMATCH")
            if (bundle.build_ref, bundle.build_hash, bundle.accepted_graph_release_ref) != (
                build_pin.artifact_ref, build_pin.artifact_hash, accepted_graph_release_ref
            ):
                continue
            OntologyAdmissionService._verify_release_basis(store, scope, manifest, plan, bundle)
            return
        raise ValueError("CERTIFIED_RUNTIME_RELEASE_BRIDGE_UNAVAILABLE")

    @staticmethod
    def resolve_admitted_release(*, store, organization_id, workspace_id, release_pin,
                                 permit_experimental_advisory=False):
        """Resolve an exact advisory admission and its executable plan within the signed scope."""
        from contracts.ontology_validation import CompiledRulePlanV1

        scope = dict(organization_id=organization_id, workspace_id=workspace_id)
        if release_pin.artifact_kind != "ontology_release_bundle":
            raise ValueError("RUNTIME_RELEASE_BUNDLE_KIND_MISMATCH")
        bundle = store.get(**scope, artifact_ref=release_pin.artifact_ref, contract_type=OntologyReleaseBundleV1)
        if bundle is None or bundle.release_bundle_hash != release_pin.artifact_hash:
            raise ValueError("RUNTIME_RELEASE_BUNDLE_PIN_MISMATCH")
        manifest = store.get(**scope, artifact_ref=bundle.build_ref, contract_type=OntologyBuildManifestV1)
        if manifest is None or manifest.build_hash != bundle.build_hash:
            raise ValueError("RUNTIME_CERTIFIED_BUILD_PIN_MISMATCH")
        execution = tuple((p.artifact_ref, p.artifact_hash) for p in manifest.child_artifacts
                          if p.artifact_kind == "certified_semantic_execution_plan")
        if manifest.assurance_profile == "A0_EXPLORATORY" or execution != (
                (bundle.execution_plan_ref, bundle.execution_plan_hash),):
            raise ValueError("RUNTIME_CERTIFIED_BUILD_REQUIRED")
        plan = store.get(**scope, artifact_ref=bundle.execution_plan_ref, contract_type=CertifiedSemanticExecutionPlanV1)
        if plan is None or plan.execution_plan_hash != bundle.execution_plan_hash or plan.assurance_profile != manifest.assurance_profile:
            raise ValueError("RUNTIME_RELEASE_EXECUTION_PIN_MISMATCH")
        decision = OntologyAdmissionService._verify_release_basis(
            store, scope, manifest, plan, bundle, permit_experimental_advisory=permit_experimental_advisory,
        )
        compiled = store.get(**scope, artifact_ref=plan.compiled_rule_plan_ref, contract_type=CompiledRulePlanV1)
        if compiled is None or (compiled.plan_hash, compiled.candidate_set_ref, compiled.candidate_set_hash,
                compiled.validation_contract_ref, compiled.validation_contract_hash) != (
                plan.compiled_rule_plan_hash, plan.canonical_normative_ir_ref, plan.canonical_normative_ir_hash,
                plan.validation_contract_ref, plan.validation_contract_hash):
            raise ValueError("RUNTIME_RELEASE_COMPILED_PLAN_PIN_MISMATCH")
        return bundle, decision, manifest, plan, compiled

    @staticmethod
    def _verify_release_basis(store, scope, manifest, plan, bundle, *, permit_experimental_advisory=False):
        decision = store.get(**scope, artifact_ref=bundle.admission_decision_ref, contract_type=OntologyAdmissionDecisionV1)
        if decision is None or decision.decision_hash != bundle.admission_decision_hash:
            raise ValueError("RUNTIME_RELEASE_ADMISSION_PIN_MISMATCH")
        if (decision.build_ref, decision.build_hash) != (manifest.build_ref, manifest.build_hash):
            raise ValueError("RUNTIME_RELEASE_ADMISSION_BUILD_MISMATCH")
        expected = (plan.execution_plan_ref, plan.execution_plan_hash)
        if (bundle.execution_plan_ref, bundle.execution_plan_hash) != expected or (
            decision.execution_plan_ref, decision.execution_plan_hash
        ) != expected:
            raise ValueError("RUNTIME_RELEASE_EXECUTION_PIN_MISMATCH")
        formal = OntologyAdmissionService.experimental_reference_pin(store, scope, manifest)
        if formal is not None:
            if (not permit_experimental_advisory or decision.decision != "ADMIT_WITH_LIMITATIONS"
                    or bundle.activation_state != "NOT_ACTIVE" or bundle.accepted_graph_release_ref is not None
                    or decision.prohibited_runtime_uses != OntologyAdmissionService.EXPERIMENTAL_PROHIBITED_USES):
                raise ValueError("experimental release is restricted to tenant Tender advisory")
        elif decision.decision != "ADMIT":
            raise ValueError("RUNTIME_RELEASE_UNRESTRICTED_ADMISSION_REQUIRED")
        if (decision.assurance_profile != manifest.assurance_profile
            or decision.quality_evaluation != plan.quality_evaluation
            or decision.quality_profile != plan.quality_profile):
            raise ValueError("RUNTIME_RELEASE_ADMISSION_PLAN_MISMATCH")
        quality = store.get(**scope, artifact_ref=plan.quality_evaluation.artifact_ref, contract_type=QualityEvaluationRunV1)
        if (quality is None or quality.pin() != plan.quality_evaluation
            or quality.quality_profile != plan.quality_profile
            or (quality.validation.artifact_ref, quality.validation.artifact_hash) != (
                plan.validation_contract_ref, plan.validation_contract_hash)
            or quality.disposition not in {"QUALIFIED", "QUALIFIED_WITH_WARNINGS"}
            or (quality.disposition == "QUALIFIED_WITH_WARNINGS" and not quality.profile_definition.allow_warnings)):
            raise ValueError("RUNTIME_RELEASE_QUALITY_PIN_MISMATCH")
        if quality.subject != ArtifactPinV1(artifact_kind="normative_semantic_candidate_set",
            artifact_ref=plan.canonical_normative_ir_ref, artifact_hash=plan.canonical_normative_ir_hash):
            raise ValueError("RUNTIME_RELEASE_QUALITY_CANDIDATE_MISMATCH")
        return decision

    def admit_persisted(
        self, *, store: OntologyBuildStore, organization_id: str, workspace_id: str,
        command: AdmitOntologyCommandV1, actor_authorized: bool, decided_at: datetime,
    ) -> tuple[OntologyAdmissionDecisionV1, OntologyReleaseBundleV1]:
        """Publish one exact admission and recover it after an interrupted response."""
        scope = dict(organization_id=organization_id, workspace_id=workspace_id)
        manifest = store.get(**scope, artifact_ref=command.build_ref, contract_type=OntologyBuildManifestV1)
        if manifest is None:
            raise KeyError("Ontology build not found")
        operation = dict(**scope, actor_ref=command.actor_ref, operation="ADMIT_ONTOLOGY",
            request_id=command.build_ref,
            request_hash="sha256:" + content_hash({"command": command.model_dump(mode="json"), "build_hash": manifest.build_hash}))
        prior = store.get_operation_result(**operation, artifact_kind="ontology_release_bundle")
        if prior is None:
            def child(kind, contract, hash_field):
                pins = [pin for pin in manifest.child_artifacts if pin.artifact_kind == kind]
                if len(pins) != 1:
                    raise ValueError("admission requires one pinned " + kind)
                artifact = store.get(**scope, artifact_ref=pins[0].artifact_ref, contract_type=contract)
                if artifact is None or getattr(artifact, hash_field) != pins[0].artifact_hash:
                    raise ValueError("admission child pin mismatch: " + kind)
                return artifact

            decision, bundle = self.admit(
                command=command, manifest=manifest,
                quality_evaluation=child("quality_evaluation_run", QualityEvaluationRunV1, "run_hash"),
                quality_profile=child("quality_profile", QualityProfileV1, "profile_hash"),
                execution_plan=child("certified_semantic_execution_plan", CertifiedSemanticExecutionPlanV1, "execution_plan_hash"),
                actor_authorized=actor_authorized, decided_at=decided_at, store=store,
            )
            # Existing managed admissions may predate the operation index.
            # Adopt only the exact deterministic result, preserving its time.
            existing_decision = store.get(**scope, artifact_ref=decision.decision_ref,
                contract_type=OntologyAdmissionDecisionV1)
            existing_bundle = store.get(**scope, artifact_ref=bundle.release_bundle_ref,
                contract_type=OntologyReleaseBundleV1)
            if existing_decision is not None or existing_bundle is not None:
                if (existing_decision is None or existing_bundle is None
                    or existing_decision.model_dump(exclude={"decided_at"}) != decision.model_dump(exclude={"decided_at"})
                    or existing_bundle.model_dump(exclude={"created_at"}) != bundle.model_dump(exclude={"created_at"})):
                    raise ValueError("admission existing result mismatch")
                decision, bundle = existing_decision, existing_bundle
            prior = store.put_many_with_operation_result(**operation, artifacts=(decision, bundle),
                result_pin=ArtifactPinV1(artifact_kind="ontology_release_bundle",
                    artifact_ref=bundle.release_bundle_ref, artifact_hash=bundle.release_bundle_hash))
        bundle = store.get(**scope, artifact_ref=prior.artifact_ref, contract_type=OntologyReleaseBundleV1)
        if bundle is None or bundle.release_bundle_hash != prior.artifact_hash:
            raise ValueError("admission release receipt mismatch")
        decision = store.get(**scope, artifact_ref=bundle.admission_decision_ref, contract_type=OntologyAdmissionDecisionV1)
        if decision is None or (
            decision.decision_hash != bundle.admission_decision_hash
            or (decision.build_ref, decision.build_hash) != (manifest.build_ref, manifest.build_hash)
            or (bundle.build_ref, bundle.build_hash) != (manifest.build_ref, manifest.build_hash)
            or decision.actor_ref != command.actor_ref
            or (decision.execution_plan_ref, decision.execution_plan_hash) != (bundle.execution_plan_ref, bundle.execution_plan_hash)
        ):
            raise ValueError("admission decision receipt mismatch")
        # A cached release still needs its retained successor authorization chain.
        profiles = [p for p in manifest.child_artifacts if p.artifact_kind == 'quality_profile']
        if len(profiles) != 1:
            raise ValueError('admission requires one pinned quality_profile')
        profile = store.get(**scope, artifact_ref=profiles[0].artifact_ref, contract_type=QualityProfileV1)
        if profile is None or profile.pin() != profiles[0]:
            raise ValueError('admission retained profile mismatch')
        if profile.applicability_review is not None:
            runs = [p for p in manifest.child_artifacts if p.artifact_kind == 'quality_evaluation_run']
            if len(runs) != 1:
                raise ValueError('admission requires one pinned quality_evaluation_run')
            run = store.get(**scope, artifact_ref=runs[0].artifact_ref, contract_type=QualityEvaluationRunV1)
            if run is None or run.pin() != runs[0]:
                raise ValueError('admission retained quality run mismatch')
            from services.ontology_quality_profile_service import QualityProfileService
            QualityProfileService.verify_consumer_basis(store=store, profile=profile, run=run)
        return decision, bundle

    def admit(
        self,
        *,
        command: AdmitOntologyCommandV1,
        manifest: OntologyBuildManifestV1,
        quality_evaluation: QualityEvaluationRunV1,
        quality_profile: QualityProfileV1,
        execution_plan: CertifiedSemanticExecutionPlanV1,
        actor_authorized: bool,
        decided_at: datetime,
        store=None,
    ) -> tuple[OntologyAdmissionDecisionV1, OntologyReleaseBundleV1]:
        if command.build_ref != manifest.build_ref:
            raise ValueError("admission command does not name the resolved build")
        if manifest.assurance_profile != execution_plan.assurance_profile:
            raise ValueError("admission assurance profile mismatch")
        quality_evaluation = QualityEvaluationRunV1.model_validate(quality_evaluation)
        quality_profile = QualityProfileV1.model_validate(quality_profile)
        from services.ontology_quality_profile_service import QualityProfileService
        QualityProfileService.verify_consumer_basis(store=store, profile=quality_profile, run=quality_evaluation)
        tenants = {
            (manifest.organization_id, manifest.workspace_id),
            (quality_evaluation.organization_id, quality_evaluation.workspace_id),
            (quality_profile.organization_id, quality_profile.workspace_id),
            (execution_plan.organization_id, execution_plan.workspace_id),
        }
        if len(tenants) != 1:
            raise PermissionError("admission inputs cross governed tenant scope")
        if (execution_plan.quality_evaluation != quality_evaluation.pin()
            or execution_plan.quality_profile != quality_profile.pin()
            or quality_evaluation.quality_profile != quality_profile.pin()
            or quality_evaluation.validation != ArtifactPinV1(artifact_kind="validation_contract",
                artifact_ref=execution_plan.validation_contract_ref, artifact_hash=execution_plan.validation_contract_hash)):
            raise ValueError("admission execution-plan quality pins do not match")
        if quality_evaluation.subject != ArtifactPinV1(artifact_kind="normative_semantic_candidate_set",
            artifact_ref=execution_plan.canonical_normative_ir_ref, artifact_hash=execution_plan.canonical_normative_ir_hash):
            raise ValueError("admission execution-plan candidate pins do not match quality evaluation")
        for pin in (quality_profile.pin(), quality_evaluation.pin()):
            if tuple(item for item in manifest.child_artifacts if item.artifact_kind == pin.artifact_kind) != (pin,):
                raise ValueError("admission manifest quality pins do not match")
        admit_gate = next(
            (gate for gate in manifest.gates if gate.operation is OntologyOperation.ADMIT),
            None,
        )
        if admit_gate is None or admit_gate.decision != "PROCEED" or admit_gate.blocker_refs:
            raise ValueError("admission gate is not ready")
        if quality_evaluation.disposition not in {"QUALIFIED", "QUALIFIED_WITH_WARNINGS"}:
            raise ValueError("admission requires qualified quality evaluation")
        if quality_evaluation.disposition == "QUALIFIED_WITH_WARNINGS" and not quality_profile.allow_warnings:
            raise ValueError("admission quality policy does not permit warnings")
        scope = dict(organization_id=manifest.organization_id, workspace_id=manifest.workspace_id)
        formal = self.experimental_reference_pin(store, scope, manifest, require_selected_scope=True)

        decision_basis = {
            "build_ref": manifest.build_ref,
            "build_hash": manifest.build_hash,
            "assurance_profile": manifest.assurance_profile,
            "assurance_policy_ref": execution_plan.assurance_policy_ref,
            "assurance_policy_hash": execution_plan.assurance_policy_hash,
            "quality_profile": quality_profile.pin().model_dump(mode="json"),
            "quality_evaluation": quality_evaluation.pin().model_dump(mode="json"),
            "execution_plan_ref": execution_plan.execution_plan_ref,
            "execution_plan_hash": execution_plan.execution_plan_hash,
            "actor_ref": command.actor_ref,
            "decision": "ADMIT_WITH_LIMITATIONS" if formal else "ADMIT",
        }
        limits = dict(unsupported_scope=(), unresolved_items=(), prohibited_runtime_uses=())
        if formal is not None:
            limits = dict(unsupported_scope=("OTHER_STATUTORY_PREDICATES",),
                          unresolved_items=("NO_HUMAN_LEGAL_CERTIFICATION",),
                          prohibited_runtime_uses=self.EXPERIMENTAL_PROHIBITED_USES)
            decision_basis.update(limits)
        decision_digest = content_hash(decision_basis)
        decision = OntologyAdmissionDecisionV1(
            decision_ref=f"ontology-admission:{decision_digest}",
            decision_hash=f"sha256:{decision_digest}",
            organization_id=manifest.organization_id,
            workspace_id=manifest.workspace_id,
            decided_at=decided_at,
            **(limits | decision_basis),
        )
        bundle_basis = {
            "build_ref": manifest.build_ref,
            "build_hash": manifest.build_hash,
            "admission_decision_ref": decision.decision_ref,
            "admission_decision_hash": decision.decision_hash,
            "execution_plan_ref": execution_plan.execution_plan_ref,
            "execution_plan_hash": execution_plan.execution_plan_hash,
        }
        bundle_digest = content_hash(bundle_basis)
        bundle = OntologyReleaseBundleV1(
            release_bundle_ref=f"ontology-release:{bundle_digest}",
            release_bundle_hash=f"sha256:{bundle_digest}",
            organization_id=manifest.organization_id,
            workspace_id=manifest.workspace_id,
            governed_rule_artifact_refs=(),
            activation_state="NOT_ACTIVE",
            created_at=decided_at,
            **bundle_basis,
        )
        return decision, bundle


__all__ = ["OntologyAdmissionService"]

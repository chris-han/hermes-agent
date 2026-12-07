"""Offline ontology audit export with no parser, retrieval, reasoner, or model calls."""

from __future__ import annotations

from contracts.artifact_pin import ArtifactPinV1
from contracts.ontology_audit import OntologyAuditArtifactV1, OntologyAuditExportV1
from contracts.ontology_building import OntologyBuildManifestV1
from contracts.ontology_build_inputs import OntologyBuildInputEnvelopeV1
from eos.artifact_hashing import content_hash
from storage.ontology_build_store import OntologyBuildStore


class OntologyAuditService:
    def export(
        self, *, store: OntologyBuildStore, organization_id: str,
        workspace_id: str, build_ref: str,
    ) -> OntologyAuditExportV1:
        manifest = store.get(
            organization_id=organization_id, workspace_id=workspace_id,
            artifact_ref=build_ref, contract_type=OntologyBuildManifestV1,
        )
        if manifest is None:
            raise LookupError("ontology build not found")
        scope = dict(organization_id=organization_id, workspace_id=workspace_id)
        archived = {}
        envelope_pins = [pin for pin in manifest.child_artifacts if pin.artifact_kind == "ontology_build_inputs"]
        input_manifest = manifest
        if (not envelope_pins and manifest.assurance_profile == "A1_INTERNAL_POLICY_MVL"
                and manifest.predecessor_build_ref is not None):
            predecessor = store.get(**scope, artifact_ref=manifest.predecessor_build_ref,
                                    contract_type=OntologyBuildManifestV1)
            if predecessor is not None:
                if ((predecessor.organization_id, predecessor.workspace_id) != (organization_id, workspace_id)
                        or predecessor.build_hash != manifest.predecessor_build_hash):
                    raise ValueError("audit predecessor build pin mismatch")
                envelope_pins = [pin for pin in predecessor.child_artifacts
                                 if pin.artifact_kind == "ontology_build_inputs"]
                input_manifest = predecessor
        if len(envelope_pins) > 1:
            raise ValueError("audit requires one exact source-first input envelope")
        artifacts = []
        for pin in envelope_pins:
            envelope = store.get(**scope,
                                 artifact_ref=pin.artifact_ref, contract_type=OntologyBuildInputEnvelopeV1)
            if envelope is None or (envelope.envelope_ref, envelope.envelope_hash) != (pin.artifact_ref, pin.artifact_hash):
                raise ValueError("pinned audit input envelope is missing or invalid")
            if (envelope.organization_id, envelope.workspace_id, envelope.build_ref) != (
                organization_id, workspace_id, input_manifest.build_ref
            ):
                raise ValueError("audit input envelope tenant/build mismatch")
            for item in envelope.audit_inputs():
                archived[(item.artifact_kind, item.artifact_ref, item.artifact_hash)] = item
            supplied = {(item.artifact_kind, item.artifact_ref, item.artifact_hash)
                        for item in input_manifest.child_artifacts}
            if not set(archived) <= supplied:
                raise ValueError("manifest does not preserve exact archived input pins")
            if input_manifest is not manifest:
                source_kinds = {"graph_intent_brief", "source_identity", "canonical_source_ir"}
                successor_inputs = {(item.artifact_kind, item.artifact_ref, item.artifact_hash)
                                    for item in manifest.child_artifacts if item.artifact_kind in source_kinds}
                if successor_inputs != {key for key in archived if key[0] in source_kinds}:
                    raise ValueError("audit certified build source pins differ from its predecessor")
                artifacts.extend((
                    OntologyAuditArtifactV1(
                        artifact_kind="ontology_predecessor_manifest", artifact_ref=input_manifest.build_ref,
                        artifact_hash=input_manifest.build_hash, schema_version=input_manifest.schema_version,
                        payload=input_manifest.model_dump(mode="json"),
                    ),
                    OntologyAuditArtifactV1(
                        artifact_kind=pin.artifact_kind, artifact_ref=pin.artifact_ref, artifact_hash=pin.artifact_hash,
                        schema_version=envelope.schema_version, payload=envelope.model_dump(mode="json"),
                    ),
                ))
        for pin in manifest.child_artifacts:
            key = (pin.artifact_kind, pin.artifact_ref, pin.artifact_hash)
            if key in archived:
                artifacts.append(archived[key])
                continue
            raw = store.get_raw(
                organization_id=organization_id, workspace_id=workspace_id,
                artifact_ref=pin.artifact_ref,
            )
            if raw is None or raw["artifact_hash"] != pin.artifact_hash:
                raise ValueError(f"pinned audit artifact is missing or invalid: {pin.artifact_kind}")
            artifacts.append(OntologyAuditArtifactV1(
                artifact_kind=pin.artifact_kind, artifact_ref=pin.artifact_ref,
                artifact_hash=pin.artifact_hash, schema_version=raw["schema_version"],
                payload=raw["payload"],
            ))
        execution_pins = [pin for pin in manifest.child_artifacts if pin.artifact_kind == "source_validation_execution"]
        if execution_pins:
            if len(execution_pins) != 1:
                raise ValueError("audit requires one exact source validation execution")
            self._include_source_execution(store, organization_id, workspace_id, execution_pins[0], artifacts)
            artifacts.sort(key=lambda item: (item.artifact_kind.encode("utf-8"), item.artifact_ref.encode("utf-8")))
        ordered = tuple(sorted(artifacts, key=lambda item: item.artifact_kind.encode("utf-8")))
        basis = {
            "organization_id": organization_id, "workspace_id": workspace_id,
            "build_ref": manifest.build_ref, "build_hash": manifest.build_hash,
            "artifacts": [item.model_dump(mode="json") for item in ordered],
            "replay_mode": "OFFLINE_PINNED_ONLY",
            "exported_at": manifest.created_at.isoformat().replace("+00:00", "Z"),
        }
        digest = content_hash(basis)
        return OntologyAuditExportV1(
            audit_ref=f"ontology-audit:{digest}", audit_hash=f"sha256:{digest}",
            **basis,
        )


    @staticmethod
    def _include_source_execution(store, organization_id, workspace_id, execution_pin, artifacts):
        from services.ontology_quality_evaluation_service import QualityEvaluationService
        from services.validation_contract_review_service import ValidationContractReviewService

        scope = dict(organization_id=organization_id, workspace_id=workspace_id)
        receipt, run = QualityEvaluationService.read_source_execution(store=store, **scope, execution_pin=execution_pin)
        review, _ = ValidationContractReviewService.read_source_decision_persisted(
            store=store, **scope, decision_pin=ArtifactPinV1(artifact_kind="source_validation_review_decision",
                artifact_ref=receipt.review_pin.artifact_ref, artifact_hash=receipt.review_pin.artifact_hash),
        )
        included = {(item.artifact_kind, item.artifact_ref): item for item in artifacts}

        def include(kind, ref, digest, payload_hash=None):
            raw = store.get_raw(**scope, artifact_ref=ref)
            if (raw is None or raw["artifact_hash"] != digest
                    or (payload_hash is not None and "sha256:" + content_hash(raw["payload"]) != payload_hash)):
                raise ValueError(f"pinned source execution audit dependency is missing or invalid: {kind}")
            item = OntologyAuditArtifactV1(artifact_kind=kind, artifact_ref=ref, artifact_hash=digest,
                                           schema_version=raw["schema_version"], payload=raw["payload"])
            key = (kind, ref)
            if key in included and included[key] != item:
                raise ValueError("source execution audit dependency conflicts with manifest")
            if key not in included:
                artifacts.append(item)
                included[key] = item
            return item.payload

        typed = (
            ("normative_semantic_candidate_set", receipt.candidate_pin),
            ("normative_semantic_candidate_set", receipt.predecessor_pin),
            ("source_validation_review_decision", receipt.review_pin),
            ("validation_contract", receipt.validation_pin),
            ("quality_profile", receipt.profile_pin),
            ("normative_authority_dependency_set", receipt.authority_pin),
            ("quality_evaluation_run", receipt.run_pin),
            ("compiled_rule_plan", receipt.plan_pin),
            *(("runtime_semantic_evaluation_bundle", pin) for pin in receipt.evaluation_pins),
        )
        for kind, pin in typed:
            if pin is not None:
                include(kind, pin.artifact_ref, pin.artifact_hash, pin.payload_hash)
        for pin in (*review.case_review_pins, run.profile_definition.applicability_review,
                    run.profile_definition.predecessor_profile):
            if pin is not None:
                include(pin.artifact_kind, pin.artifact_ref, pin.artifact_hash)
        seen = set()
        ref, digest = review.proposal_ref, review.proposal_hash
        while ref not in seen:
            seen.add(ref)
            payload = include("source_validation_proposal_evidence", ref, digest)
            prior = payload.get("predecessor_proposal_pin")
            if prior is None:
                break
            ref, digest = prior["artifact_ref"], prior["artifact_hash"]
        else:
            raise ValueError("cyclic source validation proposal lineage")


__all__ = ["OntologyAuditService"]

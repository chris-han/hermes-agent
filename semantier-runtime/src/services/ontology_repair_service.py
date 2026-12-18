"""Append-only source-semantic frame repair and exact downstream invalidation."""

from __future__ import annotations

from datetime import datetime

from contracts.normative_semantics import NormativeFrameV1, NormativeSemanticCandidateSetV1
from contracts.ontology_repair import RepairImpactV1
from eos.artifact_hashing import content_hash


class OntologyRepairService:
    def add_missing_frame(
        self,
        *,
        predecessor: NormativeSemanticCandidateSetV1,
        frame: NormativeFrameV1,
        repair_ref: str,
        validation_contract_ref: str,
        created_at: datetime,
    ) -> tuple[NormativeSemanticCandidateSetV1, RepairImpactV1]:
        if any(item.frame_id == frame.frame_id for item in predecessor.frames):
            raise ValueError("repair frame already exists")
        frames = tuple(sorted(
            (*predecessor.frames, frame), key=lambda item: item.frame_id.encode("utf-8")
        ))
        basis = {
            "predecessor_candidate_set_ref": predecessor.candidate_set_ref,
            "predecessor_candidate_set_hash": predecessor.candidate_set_hash,
            "repair_ref": repair_ref,
            "frames": [item.model_dump(mode="json") for item in frames],
        }
        digest = content_hash(basis)
        payload = predecessor.model_dump(mode="json")
        payload.update(
            candidate_set_ref=f"normative-candidate-set:{digest}",
            candidate_set_hash=f"sha256:{digest}",
            frames=[item.model_dump(mode="json") for item in frames],
            predecessor_candidate_set_ref=predecessor.candidate_set_ref,
            predecessor_candidate_set_hash=predecessor.candidate_set_hash,
            change_cause="bounded_repair",
            triggering_ref=repair_ref,
            compiled_at=created_at.isoformat(),
        )
        successor = NormativeSemanticCandidateSetV1.model_validate(payload)
        preserved = tuple(item.frame_id for item in predecessor.frames)
        impact_basis = {
            "repair_ref": repair_ref,
            "predecessor": predecessor.candidate_set_ref,
            "successor": successor.candidate_set_ref,
            "changed_frame_refs": (frame.frame_id,),
            "preserved_frame_refs": preserved,
            "validation_contract_ref": validation_contract_ref,
        }
        impact_digest = content_hash(impact_basis)
        impact = RepairImpactV1(
            impact_ref=f"repair-impact:{impact_digest}",
            impact_hash=f"sha256:{impact_digest}",
            repair_ref=repair_ref,
            predecessor_candidate_set_ref=predecessor.candidate_set_ref,
            successor_candidate_set_ref=successor.candidate_set_ref,
            changed_frame_refs=(frame.frame_id,),
            preserved_frame_refs=preserved,
            validation_contract_ref=validation_contract_ref,
            invalidated_result_kinds=("quality_evaluation_run",),
            created_at=created_at,
        )
        return successor, impact

    def delete_frame(
        self,
        *,
        predecessor: NormativeSemanticCandidateSetV1,
        frame_id: str,
        linked_critical_coverage_gap_open: bool,
        governed_scope_successor_ref: str | None,
    ) -> None:
        del predecessor, frame_id
        if linked_critical_coverage_gap_open and governed_scope_successor_ref is None:
            raise PermissionError(
                "source-grounded deletion is forbidden while a critical coverage gap is open"
            )
        raise NotImplementedError("deletion requires a separately governed scope successor")


__all__ = ["OntologyRepairService"]

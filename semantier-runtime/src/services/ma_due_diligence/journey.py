"""Attributable review and memo snapshots on the native Workspace artifact owner."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from contracts.ma_due_diligence import (
    DiligenceCommand,
    DiligenceRecordV1,
    comparison_basis,
    memo_snapshot,
    pin,
)
from storage.ontology_build_store import OntologyBuildStore

from .finance import normalize_terms
from .projection import compare
from .screening import compile_program


def _selected(snapshot):
    return next((t for t in snapshot["targets"] if t["id"] == snapshot["selected"]), None)


def _judgments(records):
    current = {}
    for record in records:
        if record.action == "review":
            target = _selected(record.snapshot)
            current.setdefault(target["id"], target["contract"]["review"])
    return current


def _comparison(saved, terms):
    """Project baseline values from the immutable memo, without re-evaluation."""
    snapshot = saved.snapshot
    previous = snapshot["terms"]
    targets = {}
    for target in snapshot["targets"]:
        screen = target["screen"]
        targets[target["id"]] = dict(
            name=target["name"],
            identity=target["identity"],
            consideration=target["finance"]["consideration"],
            filing=screen["filing"],
            framework=screen["eu"],
            review=target["contract"]["status"],
            rows={row["id"]: row["status"] for row in target["rows"]},
            verdict=target["verdict"],
            finance=target["finance"],
            basis=target["contract"]["basis"],
        )
    return dict(
        from_pin=saved.record_hash,
        at=snapshot["memo"]["at"],
        terms=previous,
        targets=targets,
        changed=[key for key, value in terms.items() if previous.get(key) != value],
    )


@dataclass
class Diligence:
    store: OntologyBuildStore
    load: Callable[[], dict]
    verify: Callable[[], None]
    organization_id: str
    workspace_id: str
    actor_ref: str

    @property
    def scope(self):
        return dict(organization_id=self.organization_id, workspace_id=self.workspace_id)

    @property
    def owner(self):
        return dict(**self.scope, actor_ref=self.actor_ref, operation="ma_diligence.v1")

    def _pins(self):
        return self.store.list_operation_results(**self.owner, artifact_kind="ma_diligence_record")

    def _read(self, identity):
        record = self.store.get(
            **self.scope, artifact_ref=identity.artifact_ref, contract_type=DiligenceRecordV1
        )
        if record is None or record.pin() != identity or record.actor_ref != self.actor_ref:
            raise ValueError("RECEIPT_MISMATCH")
        return record

    def _live(self, pack, terms, selected, reviews, baseline):
        program = compile_program(pack, **self.scope)
        data = compare(program, pack, terms, reviews)
        entities = [t["id"] for t in data["targets"]]
        data["selected"] = selected if selected in entities else next(iter(entities), None)
        if baseline:
            data["comparison"] = _comparison(baseline, terms)
        data["basis"] = comparison_basis(self.owner, data)
        return data

    def _retained(self, record, records):
        snapshot = dict(record.snapshot)
        if record.action == "save":
            snapshot.update(pin=record.record_hash, historical=True)
        return self._output(snapshot, records)

    def _output(self, data, records):
        self.verify()
        history = [
            dict(
                pin=record.record_hash,
                at=record.snapshot["memo"]["at"],
                label=record.snapshot["selected"] + " · " + record.snapshot["terms"]["thesis"][:55],
            )
            for record in records
            if record.action == "save"
        ]
        return dict(**data, history=history)

    def run(self, payload: dict) -> dict:
        self.verify()
        cmd = DiligenceCommand.model_validate(payload)
        prior = self._pins()
        records = sorted((self._read(p) for p in prior), key=lambda item: item.ordinal, reverse=True)
        request = dict(
            **self.owner, request_id=str(cmd.request_id), request_hash=pin(cmd.model_dump(mode="json"))
        )
        if cmd.request_id:
            winner = self.store.get_operation_result(**request, artifact_kind="ma_diligence_record")
            if winner:
                committed = self._read(winner)
                if winner not in prior:
                    records.insert(0, committed)
                return self._retained(committed, records)
        selected, terms = cmd.selected, cmd.terms or {}
        baseline = None
        if requested := cmd.pin or cmd.against:
            baseline = next((r for r in records if r.action == "save" and r.record_hash == requested), None)
            if baseline is None:
                raise KeyError("MEMO_NOT_FOUND")
            if cmd.action == "reopen":
                return self._retained(baseline, records)
            if cmd.action == "resume":
                selected, terms = baseline.snapshot["selected"], baseline.snapshot["terms"]
        pack = self.load()
        reviews = _judgments(records)
        data = self._live(pack, normalize_terms(pack, terms), selected, reviews, baseline)
        if cmd.action not in ("review", "save"):
            return self._output(data, records)
        target = _selected(data)
        if target is None or data["selected"] != selected or cmd.basis != data["basis"]:
            raise ValueError("STALE_BASIS")
        timestamp = datetime.now(timezone.utc)
        at = timestamp.isoformat()
        if cmd.action == "review":
            contract = target["contract"]
            if contract["basis"] != cmd.evidence or not contract["can_review"]:
                raise ValueError("REVIEW_EVIDENCE_UNRESOLVED")
            review = dict(
                **cmd.review.model_dump(),
                reviewer=self.actor_ref,
                entity=selected,
                at=at,
                basis=cmd.evidence,
                proposal=contract["proposal"],
                support=contract["support"],
            )
            reviews[selected] = dict(**review, pin=pin(dict(scope=self.scope, review=review)))
            data = self._live(pack, data["terms"], selected, reviews, baseline)
        else:
            data["memo"] = memo_snapshot(data, cmd.rationale, at)

        record = DiligenceRecordV1.create(
            **self.scope,
            actor_ref=self.actor_ref,
            action=cmd.action,
            request_id=cmd.request_id,
            ordinal=len(records) + 1,
            created_at=timestamp,
            snapshot=data,
        )

        def current():
            # The existing store serializes writes. Its post-insert verifier
            # sees this receipt and must see exactly the prior history too.
            self.verify()
            if [item for item in self._pins() if item != record.pin()] != list(prior):
                raise ValueError("STALE_BASIS")

        winner = self.store.put_many_with_operation_result(
            **request,
            artifacts=(record,),
            result_pin=record.pin(),
            verify_before_commit=current,
        )
        committed = self._read(winner)
        return self._retained(committed, [committed, *records])

"""Resolve Tutor material through signed scope and the governed source owners."""

from agents.auth_session import request_context_from_request
from contracts.evidence_location import EvidenceRef
from semantier.knowledge_feature_packs.evidence_selector_builder import build_evidence_selector, evidence_ref_for_block
from contracts.tutor_learning import TutorSourceEntry
from storage.graph_intent_brief_store import GraphIntentBriefStore


class TutorSourceService:
    def __init__(self, source_registry):
        self.registry = source_registry

    def _prepared_source(self, request, *, preparation_service, artifact_pin, preparation_pin):
        ctx = request_context_from_request(request, include_dataset_context=False)
        if not (ctx.authenticated and ctx.user_id and ctx.membership_status == "active"):
            raise PermissionError("TUTOR_SOURCE_ACCESS_DENIED")
        prepared, (identity, document) = preparation_service.resolve_prepared_design_source(
            ctx=ctx, artifact_pin=artifact_pin, preparation_pin=preparation_pin,
        )
        registered = self._current_identity(ctx, identity.source_identity_ref)
        if identity != registered:
            raise ValueError("TUTOR_SOURCE_VERSION_MISMATCH")
        return prepared, identity, document

    def passages(self, request, *, preparation_service, artifact_pin, preparation_pin, offset):
        _, _, document = self._prepared_source(request, preparation_service=preparation_service,
                                               artifact_pin=artifact_pin, preparation_pin=preparation_pin)
        blocks = document.blocks[offset:offset + 50]
        passages = []
        for block in blocks:
            quote = build_evidence_selector(document, block).exact_quote
            if quote:
                passages.append({"block_id": block.block_id, "excerpt": quote[:240]})
        end = offset + len(blocks)
        return {"passages": passages, "next_offset": end if end < len(document.blocks) else None}

    def select_prepared(self, request, *, preparation_service, artifact_pin, preparation_pin, block_ids):
        prepared, identity, document = self._prepared_source(
            request, preparation_service=preparation_service, artifact_pin=artifact_pin, preparation_pin=preparation_pin)
        selected = tuple(block_ids)
        blocks = {block.block_id: block for block in document.blocks}
        if not selected or len(set(selected)) != len(selected) or any(key not in blocks for key in selected):
            raise ValueError("TUTOR_SOURCE_SELECTION_INVALID")
        entries = []
        for key in selected:
            ref = evidence_ref_for_block(document, blocks[key], source_identity=identity,
                                         created_at=identity.created_at)
            ref = ref.model_copy(update={"provenance": {
                **ref.provenance, "canonical_source_ir_ref": prepared.canonical_source_ir_pin.artifact_ref,
                "canonical_source_ir_hash": prepared.canonical_source_ir_pin.artifact_hash,
                "source_version": identity.source_version,
            }})
            entries.append(TutorSourceEntry.from_resolved(ref, identity, document))
        return tuple(entries)

    def resolve_current(self, request, ref: EvidenceRef) -> TutorSourceEntry:
        ctx = request_context_from_request(request, include_dataset_context=False)
        if not (ctx.authenticated and ctx.user_id and ctx.membership_status == "active"
                and ctx.organization_id == ref.organization_id and ctx.workspace_id == ref.workspace_id):
            raise PermissionError("TUTOR_SOURCE_ACCESS_DENIED")
        registered = self._current_identity(ctx, ref.source_identity_ref)
        scope = {"organization_id": ctx.organization_id, "workspace_id": ctx.workspace_id}
        ir_ref = ref.provenance.get("canonical_source_ir_ref")
        ir_hash = ref.provenance.get("canonical_source_ir_hash")
        if not isinstance(ir_ref, str) or not isinstance(ir_hash, str):
            raise ValueError("TUTOR_SOURCE_IR_PIN_REQUIRED")
        owner = GraphIntentBriefStore(ctx.workspace_root, **scope, source_registry=self.registry, request=request)
        identity, document = owner.resolve_evidence_source(
            source_identity_ref=ref.source_identity_ref, canonical_source_ir_ref=ir_ref,
            canonical_source_ir_hash=ir_hash, request=request, evidence_provenance=ref.provenance,
        )
        if identity != registered:
            raise ValueError("TUTOR_SOURCE_VERSION_MISMATCH")
        return TutorSourceEntry.from_resolved(ref, identity, document)

    def _current_identity(self, ctx, source_identity_ref):
        scope = {"organization_id": ctx.organization_id, "workspace_id": ctx.workspace_id}
        lineage, registered = self.registry.resolve_source_identity_lineage(
            **scope, source_identity_ref=source_identity_ref, require_current_scope=True,
        )
        if self.registry.resolve_current_source_identity(**scope, lineage_id=lineage) != registered:
            raise ValueError("TUTOR_SOURCE_NO_LONGER_CURRENT")
        return registered

    def require_current_entry(self, request, entry: TutorSourceEntry) -> None:
        if entry.locator is None:
            raise ValueError("TUTOR_SOURCE_LOCATOR_UNAVAILABLE")
        if self.resolve_current(request, entry.locator) != entry:
            raise ValueError("TUTOR_SOURCE_ENTRY_CHANGED")

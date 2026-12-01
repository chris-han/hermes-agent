"""Zero-inference documentary authoring through existing source and artifact owners."""

from pathlib import Path
from hashlib import sha256
from contracts.source_grounded_fact import (
    SourceGroundedFactDefinitionV1,
    SourceGroundedFactSensorV1,
)
from contracts.runtime_semantic_source_region import RuntimeSemanticSourceRegionV1
from eos.artifact_hashing import content_hash
from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path
from storage.knowledge_builder_store import KnowledgeBuilderStore
from services.runtime_semantic_source_region_service import (
    RuntimeSemanticSourceRegionService,
)


class SourceGroundedFactSensorService:
    def __init__(self, *, workspace_root, db_path):
        self.workspace_root = Path(workspace_root).resolve()
        self.runtime_root = self.workspace_root.parent.parent
        self.db_path = Path(db_path)

    def _scope(self, ctx, store):
        from agents.model_gateway.auth import current_membership

        if not ctx.authenticated or not current_membership(
            ctx.user_id, ctx.organization_id, ctx.workspace_id
        ):
            raise PermissionError("DOCUMENTARY_CURRENT_MEMBER_REQUIRED")
        if (
            Path(ctx.workspace_root).resolve() != self.workspace_root
            or self.workspace_root.name != ctx.workspace_id
            or self.workspace_root.parent.name != "workspaces"
            or not isinstance(store, OntologyBuildStore)
            or store._path.resolve()
            != ontology_build_store_path(self.workspace_root).resolve()
        ):
            raise ValueError("DOCUMENTARY_WORKSPACE_OWNER_MISMATCH")
        return dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)

    def admit(
        self,
        *,
        ctx,
        store,
        normalized_document_artifact_ref,
        evidence_refs,
        fact_ref,
        source_meaning,
        conditional_wording=(),
    ):
        scope = self._scope(ctx, store)
        refs = tuple(sorted(set(evidence_refs)))
        if not refs or len(refs) != len(evidence_refs):
            raise ValueError("DOCUMENTARY_EXACT_EVIDENCE_REQUIRED")
        regions = RuntimeSemanticSourceRegionService(
            runtime_root=self.runtime_root, db_path=self.db_path
        ).resolve(
            **scope, normalized_document_artifact_ref=normalized_document_artifact_ref
        )
        selected = [
            a
            for r in regions
            for a in r.evidence
            if a.evidence_ref.evidence_ref in refs
        ]
        if tuple(sorted(a.evidence_ref.evidence_ref for a in selected)) != refs:
            raise ValueError("DOCUMENTARY_EVIDENCE_NOT_IN_SOURCE")
        binding = regions[0].source_binding
        text = "\n".join(a.evidence_ref.selector.exact_quote.strip() for a in selected)
        region = RuntimeSemanticSourceRegionV1(
            schema_version="runtime_semantic_source_region.v1",
            source_region_ref="documentary-region:" + content_hash(refs),
            text=text,
            text_hash="sha256:" + sha256(text.encode()).hexdigest(),
            source_binding=binding,
            evidence=tuple(selected),
        )
        # Resolve the actual governed original, not a caller-supplied byte/IR pair.
        builder = KnowledgeBuilderStore(self.db_path, workspace_root=self.runtime_root)
        try:
            _, identity = builder.resolve_source_identity_lineage(
                **scope, source_identity_ref=binding.source_identity_ref
            )
            if identity is None:
                raise ValueError("DOCUMENTARY_REGISTERED_SOURCE_REQUIRED")
            raw = builder._verify_source_artifact(identity).read_bytes()
        finally:
            builder.close()
        if "sha256:" + sha256(raw).hexdigest() != binding.source_hash:
            raise ValueError("DOCUMENTARY_ORIGINAL_HASH_MISMATCH")
        from semantier.knowledge_feature_packs.canonical_source_ir_native_adapter import (
            adapt_docx_bytes,
        )
        from semantier.knowledge_feature_packs.evidence_resolver import (
            resolve_evidence_ref,
        )

        document = adapt_docx_bytes(
            raw, source_identity_ref=binding.source_identity_ref
        )
        if (
            "sha256:"
            + content_hash(
                document.model_dump(mode="json", by_alias=True, exclude_none=False)
            )
            != binding.canonical_source_ir.artifact_hash
        ):
            raise ValueError("DOCUMENTARY_ORIGINAL_IR_MISMATCH")
        for anchor in region.evidence:
            resolved = resolve_evidence_ref(
                anchor.evidence_ref,
                document,
                artifact_ref=binding.canonical_source_ir.artifact_ref,
                selector_hash=anchor.evidence_ref.selector_hash,
            )
            if resolved.status != "exact":
                raise ValueError("DOCUMENTARY_SOURCE_NOT_EXACT")
        definition = SourceGroundedFactDefinitionV1.create(
            **scope,
            fact_ref=fact_ref,
            source_meaning=source_meaning,
            authored_by=ctx.user_id,
            original_source_ref=binding.source_identity_ref,
            original_source_hash=binding.source_hash,
            canonical_source_ir_pin=binding.canonical_source_ir,
            evidence_refs=refs,
            source_region=region,
            conditional_wording=tuple(conditional_wording),
        )
        sensor = SourceGroundedFactSensorV1.from_definition(definition)
        self._scope(ctx, store)
        store.put_many((definition, sensor))
        return self.replay(ctx=ctx, store=store, sensor_pin=sensor.pin())

    def replay(self, *, ctx, store, sensor_pin):
        """Retained artifacts only: no parser, retrieval or inference invocation."""
        scope = self._scope(ctx, store)
        if sensor_pin.artifact_kind != SourceGroundedFactSensorV1.KIND:
            raise ValueError("DOCUMENTARY_SENSOR_REQUIRED")
        sensor = store.get(
            **scope,
            artifact_ref=sensor_pin.artifact_ref,
            contract_type=SourceGroundedFactSensorV1,
        )
        if sensor is None or sensor.pin() != sensor_pin:
            raise ValueError("DOCUMENTARY_SENSOR_NOT_RETAINED")
        definition = store.get(
            **scope,
            artifact_ref=sensor.definition.artifact_ref,
            contract_type=SourceGroundedFactDefinitionV1,
        )
        if (
            definition is None
            or definition.pin() != sensor.definition
            or SourceGroundedFactSensorV1.from_definition(definition) != sensor
        ):
            raise ValueError("DOCUMENTARY_DEFINITION_SENSOR_MISMATCH")
        return definition, sensor

"""Scoped source preparation in the existing review/store boundary. No inference.

The native position map is frozen by Native Preparation; reads do not parse raw
files or infer findings. POC hints, a rule corpus and graph basis are optional.
"""

from contracts.tender_review import (
    TenderScopedReviewContextV1,
    TenderScopedReviewCommandV2,
    TenderScopedReviewContextV2,
    TenderScopedPositionV1,
)
from eos.artifact_hashing import content_hash
from contracts.tender_review import DocumentaryOccurrenceV1
from hashlib import sha256
from semantier.knowledge_feature_packs.evidence_selector_builder import (
    build_evidence_selectors,
)

OPERATION = "TENDER_SCOPED_REVIEW_CONTEXT"


def _native_positions(identity, document):
    maps = [entry for entry in document.assets
            if entry.get("kind") == "docx_native_position_map" and entry.get("version") == "1"]
    if len(maps) == 1 and maps[0]["source_hash"] == identity.source_hash:
        return maps[0]["positions"]
    return None


def source_item_scopes(identity, document, items):
    """Annotate exact, unambiguous paragraph selections for native review."""
    positions = _native_positions(identity, document)
    if positions is None or [row["position"] for row in positions] != list(range(1, len(positions) + 1)):
        return
    by_span = {}
    for row in positions:
        if not row["empty"] and not row["has_graphics"]:
            key = (row["block_ref"], row["start_offset"], row["end_offset"])
            by_span.setdefault(key, []).append(row["position"])
    for item in items:
        location = item["resolved_location"] or {}
        if location.get("kind") != "docx_structural_range" or item["block_type"] != "paragraph":
            continue
        key = (item["subject"]["source_block_ref"], location["startOffset"], location["endOffset"])
        matches = by_span.get(key, ())
        if len(matches) == 1:
            item["native_scope"] = dict(kind="DOCX_BODY_PARAGRAPH_RANGE", start=matches[0], end=matches[0])


def project(identity, document, pin, scope):
    native = _native_positions(identity, document)
    if native is None:
        raise ValueError("SOURCE_INCOMPLETE_NATIVE_POSITION_MAP")
    if [r["position"] for r in native] != list(
        range(1, len(native) + 1)
    ) or scope.end > len(native):
        raise ValueError("SOURCE_INCOMPLETE_NATIVE_SCOPE")
    blocks = {b.block_id: b for b in document.blocks}
    included = native[scope.start - 1 : scope.end]
    selected = [
        blocks[r["block_ref"]]
        for r in included
        if r["block_ref"] in blocks and not r["empty"]
    ]
    selectors = build_evidence_selectors(document, selected)
    rows = []
    for row in native[scope.start - 1 : scope.end]:
        if row["has_graphics"]:
            raise ValueError("SOURCE_INCOMPLETE_NATIVE_GRAPHICS")
        if row["empty"]:
            rows.append(
                TenderScopedPositionV1(
                    position=row["position"], text="", occurrence=None
                )
            )
            continue
        block = blocks.get(row["block_ref"])
        if block is None or not isinstance(block.content, str):
            raise ValueError("SOURCE_INCOMPLETE_NATIVE_MAPPING")
        start, end = row["start_offset"], row["end_offset"]
        if not 0 <= start < end <= len(block.content):
            raise ValueError("SOURCE_INCOMPLETE_NATIVE_SPAN")
        quote = block.content[start:end]
        # Context selectors must not leak neighboring unqualified paragraphs.
        # The selector is reconstructed for this span by the existing builder;
        # prefix/suffix are only within this included native paragraph.
        from semantier.knowledge_feature_packs.evidence_selector_builder import (
            evidence_ref_for_block,
        )
        from semantier.knowledge_feature_packs.evidence_resolver import (
            resolve_evidence_ref,
        )

        selector = selectors[block.block_id].model_copy(
            update={
                "exact_quote": quote,
                "normalized_quote": None,
                "prefix": None,
                "suffix": None,
                "table": None,
                "selector_kind": "composite",
            }
        )
        ref = evidence_ref_for_block(
            document,
            block,
            source_identity=identity,
            selector=selector,
            created_at=identity.created_at,
        )
        ref = ref.model_copy(
            update={
                "provenance": {
                    **ref.provenance,
                    "start_offset": start,
                    "end_offset": end,
                    "canonical_source_ir_ref": pin.artifact_ref,
                    "canonical_source_ir_hash": pin.artifact_hash,
                    "source_version": identity.source_version,
                }
            }
        )
        resolved = resolve_evidence_ref(
            ref,
            document,
            artifact_ref=pin.artifact_ref,
            selector_hash=ref.selector_hash,
        )
        if resolved.status != "exact":
            raise ValueError("SCOPED_EVIDENCE_NOT_EXACT")
        value = DocumentaryOccurrenceV1(
            identity=identity,
            canonical_source_ir_pin=pin,
            evidence=ref,
            location=resolved.location,
            exact_quote=quote,
            quote_hash="sha256:" + sha256(quote.encode()).hexdigest(),
        )
        rows.append(
            TenderScopedPositionV1(
                position=row["position"], text=quote, occurrence=value
            )
        )
    return tuple(rows)


def validate_citation(review, *, position, evidence_ref, quote):
    row = next((p for p in review.positions if p.position == position), None)
    if (
        row is None
        or row.occurrence is None
        or row.text != quote
        or row.occurrence.evidence.evidence_ref != evidence_ref
    ):
        raise ValueError("CITATION_OUTSIDE_FROZEN_SCOPE")


def read(owner, ctx, pin, *, historical=False):
    review, _, _ = read_bound_review(owner, ctx, pin, historical=historical)
    return review


def read_bound_review(owner, ctx, pin, *, historical=False):
    try:
        value = owner._get(ctx, pin, TenderScopedReviewContextV2)
    except KeyError:
        value = owner._get(ctx, pin, TenderScopedReviewContextV1)
    identity, document = owner._preparation.resolve_runtime_target(
        ctx=ctx,
        artifact_pin=value.target_artifact_pin,
        preparation_pin=value.preparation_pin,
    )
    prep = owner._preparation.resolve(
        ctx=ctx,
        artifact_pin=value.target_artifact_pin,
        preparation_pin=value.preparation_pin,
        purpose="RUNTIME_TARGET",
    )
    if (
        identity.source_identity_ref,
        identity.source_hash,
        identity.source_version,
        prep.canonical_source_ir_pin,
    ) != (
        value.source_identity_ref,
        value.source_hash,
        value.source_version,
        value.canonical_source_ir_pin,
    ):
        raise ValueError("SCOPED_SOURCE_BINDING_MISMATCH")
    cursor = source_set = None
    if isinstance(value, TenderScopedReviewContextV2):
        if historical:
            cursor = owner._artifacts._cursors.get_revision(
                ctx=ctx, cursor_ref=value.cursor_ref, revision=value.material_context_revision
            )
            owner._target(ctx, cursor, value.target_artifact_pin, value.preparation_pin)
        else:
            cursor = owner._cursor(ctx, value.cursor_ref)
        source_set = _design_source_set(owner, ctx, cursor)
        if (cursor.revision != value.material_context_revision
                or cursor.design_binding_set_pin != value.source_scope_binding_set_pin
                or source_set.revision != value.source_scope_binding_set_revision):
            raise ValueError("STALE_SOURCE_SCOPE_BINDING_SET")
    expected = project(identity, document, prep.canonical_source_ir_pin, value.scope)
    if expected != value.positions:
        raise ValueError("SCOPED_PACKET_BINDING_MISMATCH")
    for row in value.positions:
        if row.occurrence:
            validate_citation(
                value,
                position=row.position,
                evidence_ref=row.occurrence.evidence.evidence_ref,
                quote=row.text,
            )
    return value, cursor, source_set


def _prepared_scope(owner, ctx, command):
    cursor = owner._cursor(ctx, command.cursor_ref)
    if cursor.revision != command.expected_material_context_revision:
        raise ValueError("STALE_MATERIAL_CONTEXT")
    if isinstance(command, TenderScopedReviewCommandV2):
        source_set = _design_source_set(owner, ctx, cursor)
        if (cursor.design_binding_set_pin != command.expected_source_scope_binding_set_pin
                or source_set.revision != command.expected_source_scope_binding_set_revision):
            raise ValueError("STALE_SOURCE_SCOPE_BINDING_SET")
    target = owner._target(
        ctx, cursor, command.target_artifact_pin, command.preparation_pin
    )
    _, prep, identity, document, _ = target
    if (
        identity.source_identity_ref,
        identity.source_hash,
        identity.source_version,
        prep.canonical_source_ir_pin,
    ) != (
        command.source_identity_ref,
        command.source_hash,
        command.source_version,
        command.canonical_source_ir_pin,
    ):
        raise ValueError("SCOPED_SOURCE_BINDING_MISMATCH")
    return cursor, target


def _design_source_set(owner, ctx, cursor):
    from contracts.ontology_workbench_context import LifecycleArtifactBindingSetV1

    value = owner._store.get(
        organization_id=ctx.organization_id,
        workspace_id=ctx.workspace_id,
        artifact_ref=cursor.design_binding_set_pin.artifact_ref,
        contract_type=LifecycleArtifactBindingSetV1,
    )
    from contracts.ontology_building import ArtifactPinV1

    value_pin = None if value is None else ArtifactPinV1(
        artifact_kind="lifecycle_artifact_binding_set",
        artifact_ref=value.binding_set_ref,
        artifact_hash=value.binding_set_hash,
    )
    if (value is None or value_pin != cursor.design_binding_set_pin
            or (value.organization_id, value.workspace_id, value.lifecycle, value.role)
            != (ctx.organization_id, ctx.workspace_id, "DESIGN", "SOURCE")):
        raise ValueError("CURSOR_DESIGN_SOURCE_SET_MISMATCH")
    return value


def design_source_documents(owner, ctx, cursor):
    """Resolve every active DESIGN/SOURCE binding into pinned native evidence."""
    source_set = _design_source_set(owner, ctx, cursor)
    documents = []
    for entry in source_set.entries:
        if entry.state != "ACTIVE":
            raise ValueError("STALE_SOURCE_SCOPE_BINDING_SET")
        if entry.preparation_pin is None:
            raise ValueError("DESIGN_SOURCE_PREPARATION_REQUIRED")
        identity, document = owner._preparation.resolve_design_source(
            ctx=ctx,
            artifact_pin=entry.artifact_pin,
            preparation_pin=entry.preparation_pin,
        )
        prepared = owner._preparation.resolve(
            ctx=ctx,
            artifact_pin=entry.artifact_pin,
            preparation_pin=entry.preparation_pin,
            purpose="DESIGN_SOURCE",
        )
        if (entry.source_identity_pin != prepared.source_identity_pin
                or entry.canonical_source_ir_pin != prepared.canonical_source_ir_pin):
            raise ValueError("DESIGN_SOURCE_BINDING_MISMATCH")
        items = owner._items(identity, document, prepared)
        expected_blocks = [
            block for block in document.blocks
            if block.block_type in ("paragraph", "cell")
            and isinstance(block.content, str) and block.content.strip()
        ]
        if len(items) != len(expected_blocks):
            raise ValueError("DESIGN_SOURCE_NATIVE_EVIDENCE_INCOMPLETE")
        documents.append(dict(
            artifact_pin=entry.artifact_pin.model_dump(mode="json"),
            preparation_pin=entry.preparation_pin.model_dump(mode="json"),
            source_identity_pin=entry.source_identity_pin.model_dump(mode="json"),
            canonical_source_ir_pin=entry.canonical_source_ir_pin.model_dump(mode="json"),
            source_identity_ref=identity.source_identity_ref,
            source_hash=identity.source_hash,
            source_version=identity.source_version,
            provisions=[dict(
                subject=item["subject"],
                evidence=item["evidence"],
                exact_quote=item["exact_quote"],
                resolved_location=item["resolved_location"],
            ) for item in items],
        ))
    return tuple(documents)


def form_document_context(owner, ctx, command):
    from contracts.knowledge_classification import RuntimeContextDTO
    from services.tender_decision_context_formation_service import TenderDecisionContextFormationService

    owner._scope(ctx)
    cursor, (_, prep, identity, document, _) = _prepared_scope(owner, ctx, command)
    actor = RuntimeContextDTO(
        organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
        actor_id=ctx.user_id, session_id=owner._session,
    )

    def verify_target():
        current, _ = _prepared_scope(owner, ctx, command)
        if current.cursor_head_hash != cursor.cursor_head_hash:
            raise ValueError("STALE_MATERIAL_CONTEXT")

    return TenderDecisionContextFormationService(
        build_store=owner._store, authority_resolver=owner._artifacts._authority,
    ).admit_document(
        actor_context=actor, command=command,
        positions=project(identity, document, prep.canonical_source_ir_pin, command.scope),
        verify_target=verify_target,
        review_record_pin=command.review_record_pin,
    )


def create(owner, ctx, command):
    command = TenderScopedReviewCommandV2.model_validate(command.model_dump(mode="json"))
    owner._scope(ctx)
    request_hash = "sha256:" + content_hash(
        dict(session=owner._session, command=command.model_dump(mode="json"))
    )
    args = dict(
        organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
        actor_ref=ctx.user_id, operation=OPERATION,
        request_id=command.request_id, request_hash=request_hash,
    )
    prior = owner._store.get_operation_result(**args, artifact_kind=TenderScopedReviewContextV1.KIND)
    if prior:
        return read(owner, ctx, prior)
    cursor, target = _prepared_scope(owner, ctx, command)
    _, prep, identity, document, _ = target
    positions = project(identity, document, prep.canonical_source_ir_pin, command.scope)
    value = TenderScopedReviewContextV2.create(
        **owner._basis(ctx, target),
        request_id=command.request_id,
        idempotency_key=command.request_id,
        intent=command.intent,
        scope=command.scope.model_dump(mode="json"),
        source_version=identity.source_version,
        cursor_ref=cursor.cursor_ref,
        material_context_revision=cursor.revision,
        source_scope_binding_set_pin=command.expected_source_scope_binding_set_pin.model_dump(mode="json"),
        source_scope_binding_set_revision=command.expected_source_scope_binding_set_revision,
        packet_hash="sha256:"
        + content_hash([p.model_dump(mode="json") for p in positions]),
        positions=[p.model_dump(mode="json") for p in positions],
    )

    def verify():
        current = owner._cursor(ctx, command.cursor_ref)
        if current.cursor_head_hash != cursor.cursor_head_hash:
            raise ValueError("STALE_MATERIAL_CONTEXT")
        owner._target(
            ctx, current, command.target_artifact_pin, command.preparation_pin
        )

    pin = owner._store.put_many_with_operation_result(
        **args, artifacts=(value,), result_pin=value.pin(), verify_before_commit=verify
    )
    return read(owner, ctx, pin)

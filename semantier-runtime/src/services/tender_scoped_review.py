"""Scoped source preparation in the existing review/store boundary. No inference.

The native position map is frozen by Native Preparation; reads do not parse raw
files or infer findings. POC hints, a rule corpus and graph basis are optional.
"""

from contracts.tender_review import (
    TenderScopedReviewCommandV1,
    TenderScopedReviewContextV1,
    TenderScopedPositionV1,
)
from eos.artifact_hashing import content_hash
from contracts.tender_review import DocumentaryOccurrenceV1
from hashlib import sha256
from semantier.knowledge_feature_packs.evidence_selector_builder import (
    build_evidence_selectors,
)

OPERATION = "TENDER_SCOPED_REVIEW_CONTEXT"


def project(identity, document, pin, scope):
    maps = [
        m
        for m in document.assets
        if m.get("kind") == "docx_native_position_map" and m.get("version") == "1"
    ]
    if len(maps) != 1 or maps[0]["source_hash"] != identity.source_hash:
        raise ValueError("SOURCE_INCOMPLETE_NATIVE_POSITION_MAP")
    native = maps[0]["positions"]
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


def read(owner, ctx, pin):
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
    return value


def create(owner, ctx, command):
    command = TenderScopedReviewCommandV1.model_validate(
        command.model_dump(mode="json")
    )
    owner._scope(ctx)
    request_hash = "sha256:" + content_hash(
        dict(session=owner._session, command=command.model_dump(mode="json"))
    )
    args = dict(
        organization_id=ctx.organization_id,
        workspace_id=ctx.workspace_id,
        actor_ref=ctx.user_id,
        operation=OPERATION,
        request_id=command.request_id,
        request_hash=request_hash,
    )
    prior = owner._store.get_operation_result(
        **args, artifact_kind=TenderScopedReviewContextV1.KIND
    )
    if prior:
        return read(owner, ctx, prior)
    cursor = owner._cursor(ctx, command.cursor_ref)
    if cursor.revision != command.expected_material_context_revision:
        raise ValueError("STALE_MATERIAL_CONTEXT")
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
    positions = project(identity, document, prep.canonical_source_ir_pin, command.scope)
    value = TenderScopedReviewContextV1.create(
        **owner._basis(ctx, target),
        request_id=command.request_id,
        idempotency_key=command.request_id,
        intent=command.intent,
        scope=command.scope.model_dump(mode="json"),
        source_version=identity.source_version,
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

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


def _pdf_scoped_positions(identity, document, scope):
    """Select exact native page blocks from the already prepared original."""
    blocks = {block.block_id: block for block in document.blocks}
    pages = {}
    for mapping in document.source_map.mappings:
        for locator in mapping.source_locators:
            page = locator.native_metadata.get("page")
            if (locator.format != "pdf" or type(page) is not int
                    or not scope.start <= page <= scope.end):
                continue
            if (page in pages or locator.source_hash != identity.source_hash
                    or locator.source_identity_ref != identity.source_identity_ref
                    or len(mapping.source_locators) != 1 or len(mapping.block_ids) != 1
                    or mapping.transformation.kind != "one_to_one"):
                raise ValueError("SOURCE_INCOMPLETE_NATIVE_MAPPING")
            block = blocks.get(mapping.block_ids[0])
            if block is None or not isinstance(block.content, str) or not block.content.strip():
                raise ValueError("SOURCE_INCOMPLETE_NATIVE_SPAN")
            pages[page] = {
                "position": page, "block_ref": block.block_id, "empty": False,
                "has_graphics": False, "start_offset": 0, "end_offset": len(block.content),
            }
    if len(pages) != scope.end - scope.start + 1:
        raise ValueError("SOURCE_INCOMPLETE_NATIVE_SCOPE")
    return [pages[page] for page in range(scope.start, scope.end + 1)]


def source_item_scopes(identity, document, items):
    """Annotate exact, unambiguous native review selections."""
    if identity.media_type == "application/pdf":
        by_page = {}
        for item in items:
            location = item["resolved_location"] or {}
            page = location.get("page")
            if location.get("kind") == "pdf_page_rect" and type(page) is int and page > 0:
                by_page.setdefault(page, []).append(item)
        for page, candidates in by_page.items():
            if len(candidates) == 1 and candidates[0]["resolved_location"].get("precision") == "span":
                candidates[0]["native_scope"] = dict(kind="PDF_PAGE_RANGE", start=page, end=page)
        return
    docx_item_scopes(identity, document, items)


def docx_item_scopes(source, document, items):
    """Use the frozen source hash and unambiguous native offsets for review and export."""
    positions = _native_positions(source, document)
    if positions is None or [row["position"] for row in positions] != list(range(1, len(positions) + 1)):
        return
    by_span = {}
    for row in positions:
        if not row["empty"] and not row["has_graphics"]:
            key = (row["block_ref"], row["start_offset"], row["end_offset"])
            by_span.setdefault(key, []).append(row["position"])
    for item in items:
        location = item["resolved_location"] or {}
        if location.get("kind") != "docx_structural_range" or item["block_type"] not in ("paragraph", "cell"):
            continue
        key = (item["subject"]["source_block_ref"], location["startOffset"], location["endOffset"])
        matches = by_span.get(key, ())
        if len(matches) == 1:
            item["native_scope"] = dict(kind="DOCX_BODY_PARAGRAPH_RANGE", start=matches[0], end=matches[0])


def cell_paragraph_items(identity, document, pin):
    from services.tender_related_evidence import candidate_paragraphs, passages

    native = _native_positions(identity, document)
    if not native or any(row["position"] != i for i, row in enumerate(native, 1)):
        return
    blocks = {b.block_id: b for b in document.blocks}
    candidates = candidate_paragraphs(passages(document, native))
    for row in native:
        if row["position"] not in candidates:
            continue
        block = blocks[row["block_ref"]]
        if row["start_offset"] == 0 and row["end_offset"] == len(block.content):
            continue
        try:
            position, = _project_rows(identity, document, pin, [row])
        except ValueError:
            # Leave the whole cell available if a child cannot be located exactly.
            continue
        occurrence = position.occurrence
        evidence = occurrence.evidence
        yield dict(subject=dict(kind="SOURCE_OCCURRENCE", source_block_ref=block.block_id,
                                evidence_ref=evidence.evidence_ref, selector_hash=evidence.selector_hash),
                   exact_quote=position.text, resolved_location=occurrence.location,
                   block_type="cell", ordinal=block.ordinal,
                   evidence=evidence.model_dump(mode="json", by_alias=True))


def project(identity, document, pin, scope, *, evidence_role="source"):
    if evidence_role not in {"source", "target"}:
        raise ValueError("INVALID_DOCUMENT_EVIDENCE_ROLE")
    if scope.kind == "PDF_PAGE_RANGE":
        included = _pdf_scoped_positions(identity, document, scope)
    else:
        native = _native_positions(identity, document)
        if native is None:
            raise ValueError("SOURCE_INCOMPLETE_NATIVE_POSITION_MAP")
        if [r["position"] for r in native] != list(
            range(1, len(native) + 1)
        ) or scope.end > len(native):
            raise ValueError("SOURCE_INCOMPLETE_NATIVE_SCOPE")
        included = native[scope.start - 1 : scope.end]
    return _project_rows(identity, document, pin, included, evidence_role=evidence_role)


def _project_rows(identity, document, pin, included, *, evidence_role="source"):
    blocks = {b.block_id: b for b in document.blocks}
    selected = [
        blocks[r["block_ref"]]
        for r in included
        if r["block_ref"] in blocks and not r["empty"]
    ]
    selectors = build_evidence_selectors(document, selected)
    rows = []
    for row in included:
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
            resolve_pinned_quote,
        )

        # The subject hash excludes provenance offsets. Distinguish identical
        # child paragraphs of one cell without exposing surrounding text.
        path = selectors[block.block_id].structural_path
        if block.block_type == "cell" and block.content.count(quote) > 1:
            path = [*path, "paragraph", str(row["position"])]
        selector = selectors[block.block_id].model_copy(
            update={
                "structural_path": path,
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
            selector=selector, evidence_role=evidence_role,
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
        resolved = resolve_pinned_quote(
            ref,
            document,
            artifact_ref=pin.artifact_ref,
            quote=quote,
            source_hash=identity.source_hash,
        )
        if resolved is None:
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


def _related_scope(identity, document, prep, command):
    from services.tender_related_evidence import ROLE_IDS, passages, preview

    selected, = project(identity, document, prep.canonical_source_ir_pin, command.scope)
    if selected.occurrence is None or not selected.text.strip():
        raise ValueError("EMPTY_RELATED_EVIDENCE_SELECTION")
    native = _native_positions(identity, document)
    result = preview(passages(document, native), selected.position, command.preparation_pin)
    rows = _project_rows(identity, document, prep.canonical_source_ir_pin,
                         [native[link["id"] - 1] for link in result["links"]])
    for link, row in zip(result["links"], rows, strict=True):
        if row.occurrence is None or row.position != link["id"] or row.text != link["quote"]:
            raise ValueError("RELATED_EVIDENCE_MISMATCH")
        link["assertion_id"] = f"related:{ROLE_IDS[link['role']]}:{row.position}"
        link["occurrence"] = row.occurrence.model_dump(mode="json", by_alias=True)
    from prompts.loader import load_repo_prompt

    result["task"] = load_repo_prompt("hosted_workspace/tender_related_review.md",
                                      allowed_namespace="hosted_workspace").text.strip()
    result["selected"] = selected.model_dump(mode="json", by_alias=True)
    return result, rows


def preview_related(owner, ctx, command):
    owner._scope(ctx)
    _, (_, prep, identity, document, _) = _prepared_scope(owner, ctx, command)
    result, _ = _related_scope(identity, document, prep, command)
    expected = [(f"paragraph:{command.scope.start}", result["selected"]["text"])]
    expected.extend((link["assertion_id"], link["quote"]) for link in result["links"])
    # Recover a committed answer only through the original authenticated session owner.
    from agents.core_decision_context import read_document_decision_result

    for pin in owner._store.list_session_continuation_pins(
            organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, session_id=owner._session):
        try:
            saved = read_document_decision_result(
                ctx, store=owner._store, session_id=owner._session, basis_pin=pin,
                preparation_pin=command.preparation_pin, formation_pin=None,
            )
        except (KeyError, ValueError):
            continue
        checks = saved.claim_checks
        if checks is None or [(link.assertion_id, link.quote) for link in checks.links] != expected:
            continue
        if tuple(result["missing"]) != saved.unresolved_questions:
            continue
        result["retained"] = dict(
            basis=pin.model_dump(mode="json"), answer=saved.answer,
            message_id=saved.message_id, checks=checks.model_dump(mode="json"),
        )
        break
    return result


def verify_related_report(target, records, checks):
    """The cited paragraph and recorded decision must refer to the same native span."""
    from contracts.tender_review import TenderNativeScopeV1

    _, prep, identity, document, _ = target
    first = checks.links[0]
    position = int(first.assertion_id.removeprefix("paragraph:"))
    selected, = project(identity, document, prep.canonical_source_ir_pin, TenderNativeScopeV1(
        kind="DOCX_BODY_PARAGRAPH_RANGE", start=position, end=position,
    ))
    if (not selected.occurrence or first.quote != selected.text
            or not any(record.status == "RECORDED" and record.exact_quote == first.quote
                       and record.resolved_location == selected.occurrence.location
                       and record.source_hash == identity.source_hash
                       for record in records)):
        raise ValueError("DOCUMENT_DECISION_RECORD_SCOPE_MISMATCH")


def form_document_context(owner, ctx, command):
    from contracts.evidence_location import EvidenceRef
    from contracts.knowledge_classification import RuntimeContextDTO
    from services.tender_decision_context_formation_service import TenderDecisionContextFormationService

    owner._scope(ctx)
    cursor, (_, prep, identity, document, _) = _prepared_scope(owner, ctx, command)
    source_set_pin = command.expected_source_scope_binding_set_pin
    related = ()
    gaps = ()
    if command.related_evidence_pin is not None:
        preview, rows = _related_scope(identity, document, prep, command)
        if preview["pin"] != command.related_evidence_pin:
            raise ValueError("STALE_RELATED_EVIDENCE")
        related = tuple((row, link["role"]) for row, link in zip(rows, preview["links"], strict=True))
        gaps = tuple(preview["missing"])
    supporting = ()
    if source_set_pin is not None:
        if source_set_pin != cursor.design_binding_set_pin:
            raise ValueError("STALE_SOURCE_SCOPE_BINDING_SET")
        citations = command.supporting_citations
        owner._validate_supporting_citations(ctx, citations, design_source_set=_design_source_set(owner, ctx, cursor))
        supporting = tuple(EvidenceRef.model_validate(citation.evidence) for citation in citations)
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
        supporting=supporting, related=related, gaps=gaps,
        related_cursor=cursor if command.related_evidence_pin is not None else None,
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

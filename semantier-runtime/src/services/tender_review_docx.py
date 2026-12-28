"""Deterministic native-report projection onto retained original DOCX bytes."""
from hashlib import sha256
from io import BytesIO
import zipfile
from xml.etree import ElementTree

from contracts.canonical_source_ir import CanonicalSourceDocument
from contracts.evidence_location import EvidenceRef
from contracts.tender_legal_compliance import TenderFrozenComplianceDecisionV1
from contracts.tender_review import (
    ADMITTED_ADVISORY_DOCX_POLICY, TenderReviewReportV1, TenderReviewReportV2, TenderReviewReportV3,
)
from eos.artifact_hashing import content_hash
from plugins.tender_sensitive_term_detection_modeling.docx_output import write_labeled_docx_bytes, _parse_preserving_xml, _isolated_xml_namespaces
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref, lineage_for_evidence_ref

NATIVE_DOCX_POLICY = "tender_native_report_docx.v1"
CONCISE_NATIVE_DOCX_POLICY = "tender_native_report_docx.v2"
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _cell_paragraph(body, locator, block, position):
    """Cross-check the prepared paragraph against its direct table, row and cell."""
    path = locator.ordinal_path
    address = [block.structure.get(key) for key in ("tableOrdinal", "rowOrdinal", "columnOrdinal")]
    if (list(path[1:]) != ["table", address[0], "row", address[1], "cell", address[2]]
            or any(type(i) is not int or i < 1 for i in [position, *address])):
        raise ValueError("DRAFT_EXACT_PARAGRAPH_REQUIRED")
    table_index, row_index, cell_index = address
    try:
        table = body.findall(_W + "tbl")[table_index - 1]
        row = table.findall(_W + "tr")[row_index - 1]
        cell = row.findall(_W + "tc")[cell_index - 1]
        paragraph = list(body.iter(_W + "p"))[position - 1]
    except IndexError as error:
        raise ValueError("DRAFT_EXACT_PARAGRAPH_REQUIRED") from error
    if table is not body[path[0] - 1] or paragraph not in cell.findall(_W + "p"):
        raise ValueError("DRAFT_EXACT_PARAGRAPH_REQUIRED")
    return paragraph


@_isolated_xml_namespaces
def render_exact_draft_successor(*, document, source_bytes, source_hash, source_block_ref,
                                 exact_quote, replacement, native_position=None):
    """Render one prepared DOCX occurrence as new bytes; never write or authorize a draft."""
    if source_hash != "sha256:" + sha256(source_bytes).hexdigest():
        raise ValueError("DRAFT_ORIGINAL_PIN_MISMATCH")
    if (not replacement.strip() or replacement == exact_quote or
            any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF or ord(c) in (0xFFFE, 0xFFFF)
                for c in replacement)):
        raise ValueError("DRAFT_REPLACEMENT_REQUIRED")
    blocks = [block for block in document.blocks if block.block_id == source_block_ref]
    locators = [locator for m in document.source_map.mappings if m.block_ids == [source_block_ref]
                for locator in m.source_locators]
    if (len(blocks) != 1 or blocks[0].block_type not in ("paragraph", "cell")
            or (blocks[0].block_type == "paragraph" and blocks[0].content != exact_quote)
            or len(locators) != 1):
        raise ValueError("DRAFT_EXACT_PARAGRAPH_REQUIRED")
    locator = locators[0]
    if (locator.format != "docx" or locator.source_hash != source_hash
            or locator.source_identity_ref != document.source_identity_ref
            or locator.package_part != "word/document.xml" or not locator.ordinal_path
            or type(locator.ordinal_path[0]) is not int or locator.ordinal_path[0] < 1):
        raise ValueError("DRAFT_EXACT_PARAGRAPH_REQUIRED")

    output = BytesIO()
    part = "word/document.xml"
    with zipfile.ZipFile(BytesIO(source_bytes)) as source:
        names = source.namelist()
        if len(set(names)) != len(names) or part not in names:
            raise ValueError("DRAFT_INVALID_DOCX_PACKAGE")
        root = _parse_preserving_xml(source.read(part))
        body = root.find(_W + "body")
        index = locator.ordinal_path[0] - 1
        if body is None or index >= len(body):
            raise ValueError("DRAFT_EXACT_PARAGRAPH_REQUIRED")
        if blocks[0].block_type == "cell":
            paragraph = _cell_paragraph(body, locator, blocks[0], native_position)
        elif len(locator.ordinal_path) == 1 and body[index].tag == _W + "p":
            paragraph = body[index]
        else:
            raise ValueError("DRAFT_EXACT_PARAGRAPH_REQUIRED")
        runs = paragraph.findall(_W + "r")
        if (len(runs) != 1 or any(node.tag not in {_W + "pPr", _W + "r"} for node in paragraph)
                or any(node.tag not in {_W + "rPr", _W + "t"} for node in runs[0])):
            raise ValueError("DRAFT_PARAGRAPH_LAYOUT_UNSUPPORTED")
        text = runs[0].findall(_W + "t")
        if len(text) != 1 or len(text[0]) or text[0].text != exact_quote:
            raise ValueError("DRAFT_EXACT_PARAGRAPH_REQUIRED")
        text[0].text = replacement
        if replacement != replacement.strip():
            text[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        with zipfile.ZipFile(output, "w") as successor:
            successor.comment = source.comment
            for member in source.infolist():
                if member.filename == part:
                    data = ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
                else:
                    data = source.read(member)
                successor.writestr(member, data)
    return output.getvalue()


def render_native_report_docx(*, report, document, source_bytes, incremental=None):
    """Use frozen decisions only, without legacy detection-run membership."""
    report_models = {
        "tender_review_report.v1": TenderReviewReportV1,
        "tender_review_report.v2": TenderReviewReportV2,
        "tender_review_report.v3": TenderReviewReportV3,
    }
    report_model = report_models.get(getattr(report, "schema_version", None))
    if report_model is None:
        raise ValueError("TENDER_REVIEW_REPORT_SCHEMA_UNSUPPORTED")
    report = report_model.model_validate(report.model_dump(mode="json"))
    document = CanonicalSourceDocument.model_validate(document.model_dump(mode="json", by_alias=True))
    if (document.source_identity_ref != report.source_identity_ref
        or "sha256:" + sha256(source_bytes).hexdigest() != report.source_hash
        or "sha256:" + content_hash(document.model_dump(mode="json", by_alias=True, exclude_none=False))
            != report.canonical_source_ir_pin.artifact_hash):
        raise ValueError("REPORT_SOURCE_PIN_MISMATCH")
    if report.admitted_advisory is not None:
        return _render_admitted_advisory(report=report, document=document, source_bytes=source_bytes)
    if (report.episode_pin is None and report.native_basis_snapshot is None
            and (report.records or report.schema_version == "tender_review_report.v3")):
        return _render_opinions(report=report, document=document, source_bytes=source_bytes, incremental=bool(incremental))
    if report.episode_pin is None or report.native_basis_snapshot is None:
        raise ValueError("NATIVE_REPORT_REQUIRED")
    entries = tuple(TenderFrozenComplianceDecisionV1.model_validate(raw)
                    for raw in report.native_basis_snapshot.get("compliance_decisions", ()))
    if not entries:
        raise ValueError("FROZEN_COMPLIANCE_DECISIONS_REQUIRED")
    policy = report.native_basis_snapshot.get("docx_projection_policy", NATIVE_DOCX_POLICY)
    if incremental is None:
        incremental = policy == "tender_native_report_docx.v3"
    if policy not in {NATIVE_DOCX_POLICY, CONCISE_NATIVE_DOCX_POLICY, "tender_native_report_docx.v3"}:
        raise ValueError("NATIVE_DOCX_POLICY_UNSUPPORTED")
    selections = report.native_basis_snapshot.get("compliance_selection", ())
    # Only explicit successor edges change legacy annotation selection. Old
    # snapshots without that field retain their original byte-level renderer.
    superseded = {pin['artifact_ref'] for item in selections for pin in item.get('superseded', ())}
    entries = tuple(entry for entry in entries if entry.decision.artifact_ref not in superseded)
    blocks = {block.block_id: block for block in document.blocks}
    elements, findings, unsupported = [], [], []
    with zipfile.ZipFile(BytesIO(source_bytes)) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
        existing_comments = "word/comments.xml" in archive.namelist() or root.find(".//" + _W + "commentReference") is not None
        body = root.find(_W + "body")
        body_nodes = [] if body is None else (list(body) if incremental else [node for node in body if node.tag in {_W + "p", _W + "tbl"}])

    for entry in entries:
        basis, decision = entry.basis, entry.decision
        if (basis.target_ir != report.canonical_source_ir_pin
            or basis.finding.source_hash != report.source_hash
            or basis.finding.source_identity_ref != report.source_identity_ref):
            raise ValueError("REPORT_COMPLIANCE_SOURCE_MISMATCH")
        source_text = "Normative source/article/version: unavailable; qualified binding missing."
        if basis.normative is not None:
            source_text = "\n".join(
                f"Source: {p.source_title}; article: {p.article_locator}; version: {p.version_label} "
                f"({p.version_id}); original: {p.identity.source_identity_ref} {p.identity.source_hash}; "
                f"quote: {p.evidence.selector.exact_quote}"
                for p in basis.normative.provisions)
        if basis.advisory is not None:
            a = basis.advisory
            p = a.proposal
            source_text = "\n".join((
                "OWNER_ADOPTED_INTERNAL_ADVISORY; nonbinding internal assistance; independent_legal_validation=NOT_ESTABLISHED",
                f"Owner: {a.adoption.actor_id}; adopted: {a.adoption.adopted_at.isoformat()}; policy: {p.policy_ref} {p.policy_hash}",
                f"Source decision: {a.source_decision.artifact_ref}; interpretation decision: {a.interpretation_decision.artifact_ref}",
                f"Rule: {p.rule_ref}; plan: {p.plan.artifact_ref} {p.plan.artifact_hash}",
                "Conditions / exceptions / precedence: " + a.plan.model_dump_json(),
                "Unresolved: " + ", ".join((*p.unknowns, *basis.gaps)),
                *(f"Source: {identity.original_name}; version: {citation['version']}; original: {identity.source_identity_ref} {identity.source_hash}; quote: {evidence.selector.exact_quote}"
                  for identity, ir, evidence, citation in basis.original_provisions())))
        if policy in {CONCISE_NATIVE_DOCX_POLICY, "tender_native_report_docx.v3"} and basis.advisory is not None:
            # Full conditions, source quotes and compiled plan remain frozen in
            # JSON. Every occurrence still carries a readable source and reason.
            source_groups = {}
            for identity, ir, evidence, citation in basis.original_provisions():
                key = (identity.source_identity_ref, identity.source_hash, citation['version'])
                if key not in source_groups:
                    source_groups[key] = [identity, citation, 0]
                source_groups[key][2] += 1
            source_text = "\n".join((
                "OWNER_ADOPTED_INTERNAL_ADVISORY; nonbinding internal assistance; independent_legal_validation=NOT_ESTABLISHED",
                f"Outcome: {entry.verification.outcome}; rule: {p.rule_ref}; plan: {p.plan.artifact_ref} {p.plan.artifact_hash}",
                "Unresolved: " + ", ".join((*p.unknowns, *basis.gaps)),
                *(f"Source: {identity.original_name}; article/location: {citation['article']}; version: {citation['version']}; original: {identity.source_identity_ref} {identity.source_hash}; source spans: {count} (complete inventory and quotations in frozen JSON)"
                  for identity, citation, count in source_groups.values())))
        selections = report.native_basis_snapshot.get("compliance_selection", ())
        selection = next((item for item in selections
                          if item["finding"] == decision.subject.model_dump(mode="json")), None)
        selection_lines = ("Assessment selection: " + selection["status"],) if selection else ()
        reason = "\n".join((f"Decision: {decision.artifact_ref} {decision.artifact_hash}",
            f"Report: {report.report_ref} {report.report_hash}", *selection_lines,
            "Reason: " + ", ".join(entry.verification.diagnostics), source_text,
            "Scoped evaluation; unresolved inputs do not establish a legal violation."))
        for raw in basis.finding.model_dump(mode="json", by_alias=True)["evidenceRefs"]:
            evidence = EvidenceRef.model_validate(raw)
            occurrence_id = decision.artifact_ref + ":" + evidence.evidence_ref
            def reject(code):
                unsupported.append(dict(finding_id=occurrence_id, decision_ref=decision.artifact_ref,
                                        evidence_ref=evidence.evidence_ref, reason=code))
            if existing_comments and not incremental:
                reject("EXISTING_DOCX_COMMENTS_UNSUPPORTED")
                continue
            resolved = resolve_evidence_ref(evidence, document,
                artifact_ref=report.canonical_source_ir_pin.artifact_ref, selector_hash=evidence.selector_hash)
            if resolved.status not in {"exact", "relocated_exact"} or resolved.location.get("kind") != "docx_structural_range":
                reject("EXACT_DOCX_OCCURRENCE_REQUIRED:" + resolved.status + ":" + str(resolved.location.get("reason", "unsupported location")))
                continue
            lineage = lineage_for_evidence_ref(evidence, document)
            block = blocks[lineage.source_block_id]
            loc = lineage.source_locator
            path = resolved.location["structuralPath"]
            if loc.get("packagePart") != "word/document.xml" or not path or type(path[0]) is not int:
                reject("DOCX_LOCATION_UNSUPPORTED")
                continue
            body_index = path[0]
            node = body_nodes[body_index - 1] if 1 <= body_index <= len(body_nodes) else None
            writer_index = sum(n.tag in {_W+"p", _W+"tbl"} for n in body_nodes[:body_index]) if incremental else body_index
            element = dict(anchor_ref=occurrence_id, text=block.content, body_index=writer_index)
            paragraph = None
            if block.block_type == "paragraph" and len(path) == 1 and node is not None and node.tag == _W + "p":
                element["kind"] = "paragraph"
                paragraph = node
            elif (block.block_type == "cell" and len(path) == 7 and path[1::2] == ["table", "row", "cell"]
                  and all(type(path[i]) is int and path[i] > 0 for i in (2, 4, 6))
                  and node is not None and node.tag == _W + "tbl"):
                tables = [item for item in body_nodes if item.tag == _W + "tbl"]
                rows = node.findall(_W + "tr")
                cells = rows[path[4]-1].findall(_W + "tc") if path[4] <= len(rows) else []
                cell = cells[path[6]-1] if path[6] <= len(cells) else None
                if path[2] <= len(tables) and tables[path[2]-1] is node and cell is not None:
                    paragraphs = cell.findall(_W + "p")
                    if len(paragraphs) == 1 and not cell.findall(_W + "tbl"):
                        paragraph = paragraphs[0]
                element.update(kind="table_cell", table_index=path[2], row_index=path[4], cell_index=path[6])
            # The shared writer splits plain runs. Do not erase fields, hyperlinks,
            # tracked changes, tabs, breaks or multi-paragraph cell content.
            if (paragraph is None or not incremental and (any(child.tag not in {_W+"pPr", _W+"r"} for child in paragraph)
                or any(part.tag not in {_W+"rPr", _W+"t"} for run in paragraph.findall(_W+"r") for part in run))):
                reject("DOCX_LOCATION_OR_MARKUP_UNSUPPORTED")
                continue
            elements.append(element)
            findings.append(dict(finding_id=occurrence_id, target_anchor_ref=occurrence_id,
                matched_text=resolved.location["exactText"], start_offset=resolved.location["startOffset"],
                end_offset=resolved.location["endOffset"], issue_type=decision.result_code,
                judgment_basis=reason))
    if findings:
        rendered, manifest = write_labeled_docx_bytes(source_docx_bytes=source_bytes,
            canonical_document={"elements": elements}, findings=findings, created_by=report.recorded_by,
            created_at=report.recorded_at.isoformat(), legacy=not incremental)
    else:
        rendered, manifest = source_bytes, dict(comments_written=0, unsupported_findings=[], comment_ranges=[])
    if incremental:
        manifest["comment_writer_version"] = "native_ooxml_comments.v4"
    manifest.update(native_projection_policy="tender_native_report_docx.v3" if incremental else policy, report_pin=report.pin().model_dump(mode="json"),
                    decision_pins=[entry.decision.pin().model_dump(mode="json") for entry in entries])
    manifest["unsupported_findings"] = unsupported + manifest["unsupported_findings"]
    return _append_citation_register(rendered, report), manifest


def _readable_location(location):
    """Present full structured location values without JSON-escaped line feeds in Word comments."""
    import json
    return "\n".join(
        f"{key}: {value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)}"
        for key, value in sorted(location.items())
    )


def admitted_advisory_docx_binding(report):
    advisory = report.admitted_advisory
    return {
        'release_pin': advisory.release_pin.model_dump(mode='json'),
        'compiled_plan_pin': advisory.compiled_plan_pin.model_dump(mode='json'),
        'occurrence': advisory.target_evidence['subject'],
    }


def _proof_note(proof):
    if proof is None:
        return ()
    review = proof.observation
    comparison = review.review.comparison
    return (
        f"假设采购人在 {review.assumed_day.isoformat()} 采用本条款。仅核查会话草稿中的技术证明方式，未认定实际采纳或法律批准。",
        comparison.procurement_reason, comparison.contract_reason, comparison.limits,
        *(f"{item.rule_id} · {item.proposed_outcome}" for item in proof.dispositions),
        f"证据记录 {review.receipt_hash}", f"事实版本 {proof.facts_projection.artifact_hash}",
    )


def _render_admitted_advisory(*, report, document, source_bytes):
    advisory = report.admitted_advisory
    occurrence = advisory.target_evidence
    evidence = EvidenceRef.model_validate(occurrence['evidence'])
    subject = occurrence['subject']
    resolved = resolve_evidence_ref(evidence, document, artifact_ref=report.canonical_source_ir_pin.artifact_ref,
                                    selector_hash=subject['selector_hash'])
    if (resolved.status not in {'exact', 'relocated_exact'} or resolved.location != occurrence['resolved_location']
        or evidence.evidence_ref != subject['evidence_ref']
        or evidence.provenance.get('source_block_id') != subject['source_block_ref']):
        raise ValueError('ADVISORY_DOCX_EXACT_OCCURRENCE_REQUIRED')

    with zipfile.ZipFile(BytesIO(source_bytes)) as archive:
        body = ElementTree.fromstring(archive.read('word/document.xml')).find(_W + 'body')
    nodes = list(body) if body is not None else []
    block = next((item for item in document.blocks if item.block_id == subject['source_block_ref']), None)
    element, reason = _documentary_anchor(nodes, block, resolved.location, evidence.evidence_ref, incremental=True)
    if reason:
        raise ValueError('ADVISORY_DOCX_EXACT_OCCURRENCE_REQUIRED:' + reason)

    plan, release = advisory.compiled_plan_pin, advisory.release_pin
    note = '\n'.join((
        'Admitted source-scoped advisory. A legal finding has not been made.', advisory.platform_warning,
        *_proof_note(advisory.draft_proof),
        f'Report: {report.report_ref} {report.report_hash}',
        f'Admitted release: {release.artifact_ref} {release.artifact_hash}',
        f'Compiled plan: {plan.artifact_ref} {plan.artifact_hash}',
        f'Occurrence: {evidence.evidence_ref} {evidence.selector_hash}',
        f'Diagnostic outcome: {advisory.diagnostic_summary}',
        'Unresolved inputs: ' + (', '.join(advisory.unknown_fact_refs) or 'none recorded'),
        *(f"Rule: {rule['rule_id']}; outcome: {rule['outcome']}" for rule in advisory.rule_evaluations),
        *(f"Source: {section['source_id']}; version: {section['version_id']}; "
          f"section: {section['stable_locator']} ({section['section_id']}); text hash: {section['text_hash']}"
          for section in advisory.legal_sections),
    ))
    location = resolved.location
    _anchor_cell_paragraphs(report, document, [(element, block, location)])
    start, end = _comment_offsets(element, location)
    rendered, manifest = write_labeled_docx_bytes(
        source_docx_bytes=source_bytes, canonical_document={'elements': [element]},
        findings=[dict(finding_id=evidence.evidence_ref, target_anchor_ref=evidence.evidence_ref,
                       matched_text=location['exactText'], start_offset=start, end_offset=end,
                       issue_type='ADMITTED_ADVISORY', judgment_basis=note)],
        created_by=report.recorded_by, created_at=report.recorded_at.isoformat(), legacy=False,
    )
    if manifest['comments_written'] != 1 or manifest['unsupported_findings']:
        raise ValueError('ADVISORY_DOCX_COMMENT_NOT_WRITTEN')
    manifest.update(native_projection_policy=ADMITTED_ADVISORY_DOCX_POLICY,
                    report_pin=report.pin().model_dump(mode='json'), decision_pins=[], review_record_pins=[],
                    admitted_advisory_binding=admitted_advisory_docx_binding(report))
    if report.schema_version == "tender_review_report.v3":
        manifest["document_revision"] = report.document_revision.model_dump(mode="json")
        manifest["legal_verification_status"] = report.legal_verification_status
    return rendered, manifest


def _anchor_cell_paragraphs(report, document, anchors):
    """Map exact cell paragraphs once for the report using the frozen source and offsets."""
    items = []
    for element, block, location in anchors:
        if block.block_type != "cell" or block.content == location["exactText"]:
            continue
        items.append(dict(block_type="cell", subject={"source_block_ref": block.block_id},
                          resolved_location=location, element=element))
    if not items:
        return
    from services.tender_scoped_review import docx_item_scopes

    docx_item_scopes(report, document, items)
    for item in items:
        if "native_scope" in item:
            item["element"].update(native_position=item["native_scope"]["start"],
                                   text=item["resolved_location"]["exactText"])


def _comment_offsets(element, location):
    # A native paragraph anchor addresses the whole paragraph. The stored
    # occurrence still uses cell-relative offsets for review and coverage.
    if "native_position" in element:
        return 0, len(element["text"])
    return location["startOffset"], location["endOffset"]


def _documentary_anchor(nodes, block, location, anchor_ref, *, incremental, existing=False):
    path = location.get("structuralPath", [])
    node = nodes[path[0]-1] if path and type(path[0]) is int and 1 <= path[0] <= len(nodes) else None
    reason = None
    if existing and not incremental:
        reason = "EXISTING_DOCX_COMMENTS_UNSUPPORTED"
    elif (location.get("kind") != "docx_structural_range" or block is None or node is None):
        reason = "DOCUMENTARY_DOCX_LOCATION_UNSUPPORTED"
    elif incremental and block.block_type == "cell" and len(path) == 7 and path[1::2] == ["table","row","cell"] and node.tag == _W+"tbl":
        if not all(type(path[i]) is int and path[i] > 0 for i in (2,4,6)):
            reason = "DOCX_TABLE_CELL_COORDINATES_REQUIRED"
    elif block.block_type != "paragraph" or len(path) != 1 or node.tag != _W+"p":
        reason = "DOCUMENTARY_DOCX_LOCATION_UNSUPPORTED"
    elif not incremental and (any(c.tag not in {_W+"pPr",_W+"r"} for c in node)
          or any(c.tag not in {_W+"rPr",_W+"t"} for r in node.findall(_W+"r") for c in r)):
        reason = "DOCX_LOCATION_OR_MARKUP_UNSUPPORTED"
    if reason:
        return None, reason
    # Canonical native positions count every body child, including content
    # controls. The comment writer counts only direct paragraphs/tables.
    writer_index = sum(n.tag in {_W+"p", _W+"tbl"} for n in nodes[:path[0]]) if incremental else path[0]
    element = dict(anchor_ref=anchor_ref,kind="paragraph",text=block.content,body_index=writer_index)
    if block.block_type == "cell":
        element.update(kind="table_cell",table_index=path[2],row_index=path[4],cell_index=path[6])
    return element, None


def _render_opinions(*, report, document, source_bytes, incremental=False):
    """Documentary notes on original bytes; no assessment is manufactured."""
    elements, findings, unsupported = [], [], []
    blocks = {b.block_id:b for b in document.blocks}
    with zipfile.ZipFile(BytesIO(source_bytes)) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
        existing = "word/comments.xml" in archive.namelist() or root.find(".//"+_W+"commentReference") is not None
        body = root.find(_W+"body")
        nodes = [] if body is None else (list(body) if incremental else [n for n in body if n.tag in {_W+"p",_W+"tbl"}])
    anchored = []
    for record in report.records:
        location = record.resolved_location
        block = blocks.get(record.subject.source_block_ref)
        element, reason = _documentary_anchor(nodes, block, location, record.record_ref,
                                              incremental=incremental, existing=existing)
        if reason:
            unsupported.append(dict(finding_id=record.record_ref, reason=reason))
            continue
        anchored.append((record, element, block, location))
    anchors = ((element, block, location) for _, element, block, location in anchored)
    _anchor_cell_paragraphs(report, document, anchors)
    for record, element, _, location in anchored:
        start, end = _comment_offsets(element, location)
        citations = []
        for citation in record.supporting_citations or ():
            citations.append("\n".join((
                "Reviewer-selected supporting citation; applicability UNKNOWN",
                f"Source: {citation.source_identity['originalName']}; source/version: {citation.source_identity_ref} {citation.source_hash}",
                f"IR: {citation.canonical_source_ir_pin.artifact_ref} {citation.canonical_source_ir_pin.artifact_hash}",
                f"Occurrence: {citation.subject.evidence_ref}; selector: {citation.subject.selector_hash}",
                "Location: " + _readable_location(citation.resolved_location),
                "Quote: " + citation.exact_quote)))
        development = []
        if record.dev_preview_snapshot is not None:
            from contracts.tender_dev_preview import TenderDevPreviewV1
            preview = TenderDevPreviewV1.model_validate(record.dev_preview_snapshot)
            binding = preview.model_binding
            if preview.missing_basis is not None:
                development = [preview.authority,
                    ('暂无法完成适用性判断 / Applicability not yet established.' if any(r['outcome'] == 'UNKNOWN' for r in preview.missing_basis['rules']) else 'Scoped DEVELOPMENT conditional evaluation; no legal certification.'),
                    'UNKNOWN is not a confirmed violation or a legality judgment.',
                    '机构政策采纳未确认 / Institutional policy adoption is not established.']
                if preview.missing_basis['status'] != 'LINKED':
                    development.append('规则执行依据暂不可关联 / Exact rule proof is unavailable.')
                if preview.missing_basis['status'] != 'LINKED':
                    development.extend(f"Recorded rule: {r.rule_id}; outcome: {r.outcome}; rule/source association unavailable." for r in preview.evaluation.rule_evaluations)
                for rule in preview.missing_basis['rules']:
                    version = rule['source_version'] if 'sha256:' not in rule['source_version'] else 'Frozen source edition (exact version retained in report)'
                    development.append(f"Rule: {rule['rule_id']}; outcome: {rule['outcome']}; reason: {rule['reason_code']}; version: {version}")
                    if rule['conditions'] and rule['jointly_required']:
                        development.append('All listed mandatory qualifications must be established jointly; one alone cannot qualify the conclusion.')
                    for i, condition in enumerate(rule['conditions'], 1):
                        development.extend((f"{i}. {condition['definition']} ({condition['observed_state']})",
                            'Why required: ' + condition['effect'],
                            'Evidence to check: ' + condition['recommended_evidence']))
                        for source in condition['sources']:
                            development.append(f"Source: {source['identity']['originalName']}; version: {version}; role: {rule['source_role']}; clause: {source['evidence']['selector']['exactQuote']}")
                development.append('Reviewer may request material or leave this unresolved and continue review.')
            else:
                development = [preview.authority,
                    f"Report: {report.report_ref} {report.report_hash}",
                    "Previous record: " + (record.predecessor_record_pin.model_dump_json() if record.predecessor_record_pin else "none"),
                    'Advisory only; UNKNOWN does not establish unlawful conduct; counterfactuals are not document facts.',
                    f"Preview: {preview.preview_ref} {preview.preview_hash}",
                    f"Compiled plan: {preview.evaluation.plan.artifact_ref} {preview.evaluation.plan.artifact_hash}",
                    f"Binding: {binding['binding_hash']}; source version: {binding['source_version']}; source hash: {binding['source_hash']}",
                    f"Replay: {preview.evaluation.evaluation_ref} {preview.evaluation.evaluation_hash}; epoch: {preview.execution_epoch.epoch_ref}",
                    f"Target: {record.source_identity_ref} {record.source_hash}; occurrence: {record.subject.evidence_ref}; selector: {record.subject.selector_hash}",
                    'Observation kind: ' + preview.observation_kind,
                    'Observed facts: ' + __import__('json').dumps(preview.observed_facts.facts, ensure_ascii=False, sort_keys=True),
                    'Observation basis: ' + preview.observation_note]
                for outcome in preview.evaluation.rule_evaluations:
                    rule = next(r for r in binding['rules'] if r['rule_id'] == outcome.rule_id)
                    development.append(f"Rule: {outcome.rule_id}; outcome: {outcome.outcome}; rule hash: {rule['rule_hash']}; frame hash: {rule['frame_hash']}")
                    for source in binding['source_evidence']:
                        if source['evidence']['evidenceRef'] in rule['evidence_refs']:
                            development.append('Source citation: ' + __import__('json').dumps(source, ensure_ascii=False, sort_keys=True))
        note = "\n".join((*development, "Documentary reviewer opinion; no legal conclusion", ("Exact review and source pins retained in frozen report." if record.dev_preview_snapshot and record.dev_preview_snapshot.get("missing_basis") is not None else f"Record: {record.record_ref} {record.record_hash}"),
            f"Reviewer: {record.recorded_by}; status: {record.status}; action: {record.action}",
            record.user_note, record.proposed_replacement, record.requested_material,
            *( [f"Model suggestion (unverified): {record.professional_assessment_pin.artifact_ref} {record.professional_assessment_pin.artifact_hash}"] if record.professional_assessment_pin else []), *citations))
        elements.append(element)
        findings.append(dict(finding_id=record.record_ref,target_anchor_ref=record.record_ref,
            matched_text=location["exactText"],start_offset=start,end_offset=end,
            issue_type="DOCUMENTARY_OPINION",judgment_basis=note))
    if findings:
        rendered, manifest = write_labeled_docx_bytes(source_docx_bytes=source_bytes, canonical_document={"elements":elements},
            findings=findings, created_by=report.recorded_by, created_at=report.recorded_at.isoformat(), legacy=not incremental)
    else:
        rendered, manifest = source_bytes, dict(comments_written=0,unsupported_findings=[],comment_ranges=[])
    if incremental:
        manifest["comment_writer_version"] = "native_ooxml_comments.v4"
    manifest.update(native_projection_policy=("tender_documentary_opinion_docx.v3" if any(r.dev_preview_snapshot and r.dev_preview_snapshot.get("missing_basis") is not None for r in report.records) else "tender_documentary_opinion_docx.v2") if incremental else "tender_documentary_opinion_docx.v1",report_pin=report.pin().model_dump(mode="json"),
        decision_pins=[],review_record_pins=[r.pin().model_dump(mode="json") for r in report.records])
    if report.schema_version == "tender_review_report.v3":
        manifest["document_revision"] = report.document_revision.model_dump(mode="json")
        manifest["legal_verification_status"] = report.legal_verification_status
    if manifest['native_projection_policy'] == 'tender_documentary_opinion_docx.v3':
        manifest['missing_basis_projections'] = [dict(record_pin=r.pin().model_dump(mode='json'),
            preview_pin=r.dev_preview_pin.model_dump(mode='json'), projection=r.dev_preview_snapshot['missing_basis'])
            for r in report.records if r.dev_preview_snapshot and r.dev_preview_snapshot.get('missing_basis') is not None]
    manifest["unsupported_findings"] = unsupported + manifest["unsupported_findings"]
    return _append_citation_register(rendered, report), manifest


@_isolated_xml_namespaces
def _append_citation_register(rendered, report):
    """A readable frozen reference register also covers unsupported comment positions."""
    records = [r for r in report.records if r.supporting_citations]
    if not records:
        return rendered  # Keep every historical no-citation byte unchanged.
    with zipfile.ZipFile(BytesIO(rendered)) as archive:
        root = _parse_preserving_xml(archive.read("word/document.xml"))
        body = root.find(_W+"body")
        if body is None:
            raise ValueError("DOCX_BODY_REQUIRED")
        lines = ["Reviewer-selected supporting references — documentary opinion; applicability UNKNOWN"]
        for record in records:
            lines.extend((f"Opinion: {record.record_ref} {record.record_hash}", f"Reviewer: {record.recorded_by}; saved: {record.recorded_at.isoformat()}"))
            for citation in record.supporting_citations:
                lines.extend((f"Source: {citation.source_identity['originalName']}; version: {citation.source_hash}",
                    f"Source identity: {citation.source_identity_ref}",
                    f"Preparation: {citation.preparation_pin.artifact_ref} {citation.preparation_pin.artifact_hash}",
                    f"IR: {citation.canonical_source_ir_pin.artifact_ref} {citation.canonical_source_ir_pin.artifact_hash}",
                    f"Occurrence: {citation.subject.evidence_ref}; selector: {citation.subject.selector_hash}",
                    "Location: " + __import__('json').dumps(citation.resolved_location, ensure_ascii=False, sort_keys=True),
                    "Quote: " + citation.exact_quote))
        section = body.find(_W+"sectPr")
        insert = list(body).index(section) if section is not None else len(body)
        for line in lines:
            para = ElementTree.Element(_W+"p")
            text = ElementTree.SubElement(ElementTree.SubElement(para,_W+"r"),_W+"t")
            text.text = line
            body.insert(insert,para); insert += 1
        result = BytesIO()
        with zipfile.ZipFile(result,"w") as output:
            for info in archive.infolist():
                output.writestr(info,ElementTree.tostring(root,encoding="utf-8",xml_declaration=True) if info.filename=="word/document.xml" else archive.read(info.filename))
    return result.getvalue()

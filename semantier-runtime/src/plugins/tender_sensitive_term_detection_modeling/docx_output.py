from __future__ import annotations

import zipfile
from copy import deepcopy
from functools import wraps
from threading import RLock
from datetime import datetime, timezone
from io import BytesIO
from typing import Any
from xml.etree import ElementTree

from services.governed_artifact_service import StoreBackedGovernedArtifactService

COMMENT_WRITER_VERSION = "native_ooxml_comments.v4"
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
_XML_NS = "http://www.w3.org/XML/1998/namespace"
_W = f"{{{_W_NS}}}"
_REL = f"{{{_REL_NS}}}"
_CT = f"{{{_CT_NS}}}"
_XML = f"{{{_XML_NS}}}"

ElementTree.register_namespace("w", _W_NS)
ElementTree.register_namespace("r", _R_NS)


# ElementTree's prefix registry is process-global. Source-specific prefixes must
# not alter later exports (including frozen legacy projections).
_NAMESPACE_LOCK = RLock()


def _isolated_xml_namespaces(writer):
    @wraps(writer)
    def write(*args, **kwargs):
        with _NAMESPACE_LOCK:
            previous = ElementTree._namespace_map.copy()
            try:
                return writer(*args, **kwargs)
            finally:
                ElementTree._namespace_map.clear()
                ElementTree._namespace_map.update(previous)
    return write


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _docx_targets_by_body_index(
    document_xml: bytes,
) -> tuple[ElementTree.Element, dict[int, ElementTree.Element], dict[tuple[int, int, int], ElementTree.Element]]:
    root = ElementTree.fromstring(document_xml)
    body = root.find(f"{_W}body")
    if body is None:
        raise ValueError("DOCX_BODY_MISSING")
    body_index = 0
    table_index = 0
    paragraphs: dict[int, ElementTree.Element] = {}
    table_cells: dict[tuple[int, int, int], ElementTree.Element] = {}
    for child in list(body):
        if child.tag not in {f"{_W}p", f"{_W}tbl"}:
            continue
        body_index += 1
        if child.tag == f"{_W}p":
            paragraphs[body_index] = child
            continue
        table_index += 1
        for row_index, row in enumerate(child.findall(f"{_W}tr"), start=1):
            for cell_index, cell in enumerate(row.findall(f"{_W}tc"), start=1):
                paragraph = cell.find(f"{_W}p")
                if paragraph is not None:
                    table_cells[(table_index, row_index, cell_index)] = paragraph
    return root, paragraphs, table_cells


def _ensure_comments_relationship(rels_xml: bytes | None) -> bytes:
    if rels_xml:
        root = ElementTree.fromstring(rels_xml)
    else:
        root = ElementTree.Element(f"{_REL}Relationships")
    for rel in root.findall(f"{_REL}Relationship"):
        if rel.attrib.get("Type") == (
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments"
        ):
            return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
    max_id = 0
    for rel in root.findall(f"{_REL}Relationship"):
        rel_id = rel.attrib.get("Id", "")
        if rel_id.startswith("rId") and rel_id[3:].isdigit():
            max_id = max(max_id, int(rel_id[3:]))
    ElementTree.SubElement(
        root,
        f"{_REL}Relationship",
        {
            "Id": f"rId{max_id + 1}",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments",
            "Target": "comments.xml",
        },
    )
    return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)


def _ensure_comments_content_type(content_types_xml: bytes) -> bytes:
    root = ElementTree.fromstring(content_types_xml)
    for override in root.findall(f"{_CT}Override"):
        if override.attrib.get("PartName") == "/word/comments.xml":
            return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
    ElementTree.SubElement(
        root,
        f"{_CT}Override",
        {
            "PartName": "/word/comments.xml",
            "ContentType": "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml",
        },
    )
    return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)


def _comments_xml(comments: list[dict[str, Any]]) -> bytes:
    root = ElementTree.Element(f"{_W}comments")
    for index, comment in enumerate(comments):
        node = ElementTree.SubElement(
            root,
            f"{_W}comment",
            {
                f"{_W}id": str(index),
                f"{_W}author": str(comment.get("author") or "Semantier"),
                f"{_W}date": str(comment.get("created_at") or _now_iso()),
            },
        )
        paragraph = ElementTree.SubElement(node, f"{_W}p")
        run = ElementTree.SubElement(paragraph, f"{_W}r")
        text = ElementTree.SubElement(run, f"{_W}t")
        text.text = str(comment["text"])
    return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)


def _append_readable_comment_text(comment_node: ElementTree.Element, value: str) -> None:
    """Represent comment line feeds with WordprocessingML breaks, not raw w:t whitespace."""
    paragraph = ElementTree.SubElement(comment_node, f"{_W}p")
    run = ElementTree.SubElement(paragraph, f"{_W}r")
    for index, line in enumerate(value.replace("\r\n", "\n").replace("\r", "\n").split("\n")):
        if index:
            ElementTree.SubElement(run, f"{_W}br")
        text = ElementTree.SubElement(run, f"{_W}t")
        if line[:1].isspace() or line[-1:].isspace():
            text.set(_XML + "space", "preserve")
        text.text = line


def _append_comment_reference(paragraph: ElementTree.Element, comment_id: int) -> None:
    start = ElementTree.Element(f"{_W}commentRangeStart", {f"{_W}id": str(comment_id)})
    end = ElementTree.Element(f"{_W}commentRangeEnd", {f"{_W}id": str(comment_id)})
    ref_run = ElementTree.Element(f"{_W}r")
    ElementTree.SubElement(ref_run, f"{_W}commentReference", {f"{_W}id": str(comment_id)})
    insert_at = len(paragraph)
    paragraph.insert(insert_at, start)
    paragraph.insert(insert_at + 1, end)
    paragraph.insert(insert_at + 2, ref_run)


def _paragraph_text(paragraph: ElementTree.Element) -> str:
    return "".join(text.text or "" for text in paragraph.iter(f"{_W}t"))


def _text_run(text_value: str) -> ElementTree.Element:
    run = ElementTree.Element(f"{_W}r")
    text = ElementTree.SubElement(run, f"{_W}t")
    if text_value[:1].isspace() or text_value[-1:].isspace():
        text.attrib[f"{_XML}space"] = "preserve"
    text.text = text_value
    return run


def _append_exact_comment_range(
    paragraph: ElementTree.Element,
    comment_id: int,
    matched_text: str,
) -> None:
    start = ElementTree.Element(f"{_W}commentRangeStart", {f"{_W}id": str(comment_id)})
    end = ElementTree.Element(f"{_W}commentRangeEnd", {f"{_W}id": str(comment_id)})
    ref_run = ElementTree.Element(f"{_W}r")
    ElementTree.SubElement(ref_run, f"{_W}commentReference", {f"{_W}id": str(comment_id)})
    paragraph.append(start)
    paragraph.append(_text_run(matched_text))
    paragraph.append(end)
    paragraph.append(ref_run)


def _apply_paragraph_comment_ranges(
    paragraph: ElementTree.Element,
    ranges: list[dict[str, Any]],
) -> None:
    paragraph_text = _paragraph_text(paragraph)
    sorted_ranges = sorted(ranges, key=lambda item: int(item["start_offset"]))
    previous_end = 0
    paragraph_properties = [child for child in list(paragraph) if child.tag == f"{_W}pPr"][:1]
    source_runs = [
        child
        for child in list(paragraph)
        if child.tag == f"{_W}r" and _run_text(child)
    ]
    for child in list(paragraph):
        paragraph.remove(child)
    for child in paragraph_properties:
        paragraph.append(child)
    if not source_runs:
        source_runs = []

    def append_text_segment(start: int, end: int) -> None:
        if end <= start:
            return
        cursor = 0
        for run in source_runs:
            run_text = _run_text(run)
            run_start = cursor
            run_end = cursor + len(run_text)
            overlap_start = max(start, run_start)
            overlap_end = min(end, run_end)
            if overlap_end > overlap_start:
                clone = deepcopy(run)
                text_nodes = list(clone.iter(f"{_W}t"))
                if text_nodes:
                    text_nodes[0].text = run_text[overlap_start - run_start : overlap_end - run_start]
                    for text_node in text_nodes[1:]:
                        text_node.text = ""
                    paragraph.append(clone)
            cursor = run_end
        if not source_runs:
            paragraph.append(_text_run(paragraph_text[start:end]))

    for item in sorted_ranges:
        start = int(item["start_offset"])
        end = int(item["end_offset"])
        append_text_segment(previous_end, start)
        paragraph.append(
            ElementTree.Element(f"{_W}commentRangeStart", {f"{_W}id": str(item["comment_id"])})
        )
        append_text_segment(start, end)
        paragraph.append(
            ElementTree.Element(f"{_W}commentRangeEnd", {f"{_W}id": str(item["comment_id"])})
        )
        ref_run = ElementTree.Element(f"{_W}r")
        ElementTree.SubElement(ref_run, f"{_W}commentReference", {f"{_W}id": str(item["comment_id"])})
        paragraph.append(ref_run)
        previous_end = end
    if previous_end < len(paragraph_text):
        append_text_segment(previous_end, len(paragraph_text))


def _run_text(run: ElementTree.Element) -> str:
    return "".join(text.text or "" for text in run.iter(f"{_W}t"))


def _comment_text(finding: dict[str, Any]) -> str:
    verdict = finding.get("verdict") if isinstance(finding.get("verdict"), dict) else {}
    issue = finding.get("issue_type") or verdict.get("severity") or verdict.get("decision") or "finding"
    basis = finding.get("judgment_basis") or verdict.get("remediation_action") or ""
    ontology_rule_id = finding.get("ontology_rule_id") or verdict.get("ontology_rule_id") or ""
    priority = finding.get("priority") or verdict.get("priority") or ""
    evidence = " ".join(
        item
        for item in (
            f"rule={ontology_rule_id}" if ontology_rule_id else "",
            f"priority={priority}" if priority else "",
        )
        if item
    )
    return f"{issue}: {finding.get('matched_text', '')}. {evidence} {basis}".strip()


def _parse_preserving_xml(raw):
    # Keep extension prefixes (including mc:Ignorable values), comments and PIs.
    namespaces = {}
    for _event, pair in ElementTree.iterparse(BytesIO(raw), events=("start-ns",)):
        prefix, uri = pair
        if prefix in namespaces and namespaces[prefix] != uri:
            raise ValueError("DOCX_NAMESPACE_REBINDING_UNSUPPORTED")
        namespaces[prefix] = uri
        if not (prefix.startswith("ns") and prefix[2:].isdigit()):
            ElementTree.register_namespace(prefix, uri)
    root = ElementTree.fromstring(raw, parser=ElementTree.XMLParser(
        target=ElementTree.TreeBuilder(insert_comments=True, insert_pis=True)))
    used = {node.tag.split("}")[0][1:] for node in root.iter() if isinstance(node.tag,str) and node.tag.startswith("{")}
    used.update(key.split("}")[0][1:] for node in root.iter() for key in node.attrib if key.startswith("{"))
    for prefix, uri in namespaces.items():
        if uri not in used and prefix != "xml":
            root.set("xmlns:"+prefix if prefix else "xmlns", uri)
    return root


def _legacy_comment_graph(source, root):
    names = source.namelist()
    comments = _parse_preserving_xml(source.read("word/comments.xml")) if "word/comments.xml" in names else ElementTree.Element(_W+"comments")
    if comments.tag != _W+"comments":
        raise ValueError("DOCX_EXISTING_COMMENTS_MALFORMED:ROOT")
    definitions = {}
    for node in comments.findall(_W+"comment"):
        value = node.get(_W+"id", "")
        if not value.isascii() or not value.lstrip("+-").isdecimal() or value[:1] in "+-" and value[1:2] in "+-" or int(value) in definitions:
            raise ValueError("DOCX_EXISTING_COMMENTS_MALFORMED:ID")
        definitions[int(value)] = node
    markers = {kind:{} for kind in ("commentRangeStart","commentRangeEnd","commentReference")}
    stack = []
    positions = {}
    offset = 0
    for node in root.iter():
        if node.tag == _W+"t":
            offset += len(node.text or "")
        for kind, values in markers.items():
            if node.tag != _W+kind:
                continue
            value = node.get(_W+"id", "")
            if not value.isascii() or not value.lstrip("+-").isdecimal() or value[:1] in "+-" and value[1:2] in "+-" or int(value) not in definitions or int(value) in values:
                raise ValueError("DOCX_EXISTING_COMMENTS_MALFORMED:REFERENCE")
            key = int(value)
            values[key] = offset
            if kind == "commentRangeStart":
                stack.append(key)
            elif kind == "commentRangeEnd":
                if not stack or stack.pop() != key:
                    raise ValueError("DOCX_EXISTING_COMMENTS_MALFORMED:CROSSING_RANGE")
                positions[key] = (markers["commentRangeStart"][key],offset)
    if stack or set(markers["commentReference"]) != set(definitions) or set(markers["commentRangeStart"]) != set(markers["commentRangeEnd"]):
        raise ValueError("DOCX_EXISTING_COMMENTS_MALFORMED:UNBALANCED")
    if any(markers["commentReference"][key] < end for key,(_start,end) in positions.items()):
        raise ValueError("DOCX_EXISTING_COMMENTS_MALFORMED:REFERENCE_ORDER")
    if "word/comments.xml" in names:
        rels = ElementTree.fromstring(source.read("word/_rels/document.xml.rels")) if "word/_rels/document.xml.rels" in names else None
        links = [] if rels is None else [r for r in rels if r.get("Type", "").endswith("/comments")]
        if len(links) != 1 or links[0].get("Target") not in {"comments.xml","/word/comments.xml"} or links[0].get("TargetMode") == "External":
            raise ValueError("DOCX_EXISTING_COMMENTS_MALFORMED:RELATIONSHIP")
        types = ElementTree.fromstring(source.read("[Content_Types].xml"))
        entries = [n for n in types if n.get("PartName") == "/word/comments.xml"]
        if len(entries) != 1 or entries[0].get("ContentType") != "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml":
            raise ValueError("DOCX_EXISTING_COMMENTS_MALFORMED:CONTENT_TYPE")
    return comments, set(definitions), positions


def _splittable_text_run(run):
    seen_text = False
    for child in run:
        if child.tag == _W+"t":
            seen_text = True
        elif child.tag != _W+"rPr" and (child.tag != _W+"lastRenderedPageBreak" or seen_text):
            return False
    return True


def _incremental_target_reason(paragraph, start, end, root, *, tracked=False, scoped_cell=False):
    for cell in root.iter(_W+"tc"):
        if paragraph in list(cell):
            if scoped_cell:
                if (tracked or start != 0 or end != len(_paragraph_text(paragraph))
                        or any(child.tag not in {_W+"tcPr", _W+"p"} for child in cell)):
                    return "DOCX_COMPLEX_TABLE_CELL_UNSUPPORTED"
            elif len(cell.findall(_W+"p")) != 1 or cell.find(_W+"tbl") is not None:
                return "DOCX_COMPLEX_TABLE_CELL_UNSUPPORTED"
    if any(n.tag in {_W+"fldChar",_W+"instrText",_W+"fldSimple"} for n in paragraph.iter()):
        return "DOCX_FIELD_TARGET_UNSUPPORTED"
    cursor = 0
    for child in paragraph:
        size = len(_paragraph_text(child))
        intersects = start < cursor+size and end > cursor
        # Comments leave zero-width bookmarks in place. A tracked replacement
        # would remove intervening nodes, so keep rejecting it across bookmarks.
        if not tracked and child.tag in {_W+"bookmarkStart", _W+"bookmarkEnd"} and not len(child):
            continue
        if child.tag not in {_W+"pPr",_W+"r",_W+"commentRangeStart",_W+"commentRangeEnd"}:
            if intersects or not size and start < cursor < end:
                return "DOCX_LOCATION_OR_MARKUP_UNSUPPORTED"
        elif child.tag == _W+"r" and intersects:
            if not _splittable_text_run(child):
                return "DOCX_LOCATION_OR_MARKUP_UNSUPPORTED"
            if child.find(_W+"lastRenderedPageBreak") is not None and (not tracked or start < cursor):
                return "DOCX_LOCATION_OR_MARKUP_UNSUPPORTED"
        cursor += size
    return None


def _apply_tracked_replacement(paragraph, runs, item):
    deletion = ElementTree.Element(_W+"del", {
        _W+"id": str(item["deletion_id"]), _W+"author": item["author"], _W+"date": item["date"],
    })
    insertion = ElementTree.Element(_W+"ins", {
        **deletion.attrib, _W+"id": str(item["insertion_id"]),
    })
    insert_run = _text_run(item["replacement_text"])
    properties = runs[0].find(_W+"rPr")
    if properties is not None:
        insert_run.insert(0, deepcopy(properties))
    insertion.append(insert_run)
    index = list(paragraph).index(runs[0])
    for run in runs:
        paragraph.remove(run)
        for node in run.findall(_W+"t"):
            node.tag = _W+"delText"
        deletion.append(run)
    paragraph.insert(index, deletion)
    paragraph.insert(index+1, insertion)
    return deletion, insertion


def _apply_incremental_ranges(paragraph, ranges):
    # Split only text runs containing a boundary. Keep every original non-text
    # child in its original order, including all legacy anchors/references.
    boundaries = {int(r[k]) for r in ranges for k in ("start_offset","end_offset")}
    cursor = 0
    for run in list(paragraph):
        size = len(_paragraph_text(run))
        cuts = sorted(b-cursor for b in boundaries if cursor < b < cursor+size)
        tracked = any("replacement_text" in item and item["start_offset"] < cursor+size
                      and item["end_offset"] > cursor for item in ranges)
        if size and (cuts or tracked) and run.findall(_W+"lastRenderedPageBreak"):
            # Word's cached break belongs before the original text, outside the revision.
            marker_run = deepcopy(run)
            for node in marker_run.findall(_W+"t"):
                marker_run.remove(node)
            for node in run.findall(_W+"lastRenderedPageBreak"):
                run.remove(node)
            paragraph.insert(list(paragraph).index(run), marker_run)
        if cuts:
            if run.tag != _W+"r" or not _splittable_text_run(run):
                raise ValueError("DOCX_UNSAFE_RUN_SPLIT")
            index = list(paragraph).index(run)
            paragraph.remove(run)
            text = _run_text(run)
            points = [0,*cuts,size]
            for a,b in zip(points,points[1:]):
                clone = deepcopy(run)
                text_cursor = 0
                for node in list(clone.findall(_W+"t")):
                    value = node.text or ""
                    lo,hi = max(a,text_cursor), min(b,text_cursor+len(value))
                    if lo >= hi:
                        clone.remove(node)
                    else:
                        node.text = value[lo-text_cursor:hi-text_cursor]
                        if node.text[:1].isspace() or node.text[-1:].isspace():
                            node.set(_XML+"space","preserve")
                    text_cursor += len(value)
                paragraph.insert(index,clone); index += 1
        cursor += size
    # Reverse processing leaves earlier offsets unchanged and handles adjacency.
    for item in sorted(ranges,key=lambda r:int(r["start_offset"]),reverse=True):
        cursor = 0
        first = last = None
        for child in paragraph:
            size = len(_paragraph_text(child))
            if size and cursor == item["start_offset"]:
                first = child
            if size and cursor+size == item["end_offset"]:
                last = child
            cursor += size
        if first is None or last is None:
            raise ValueError("DOCX_EXACT_BOUNDARY_REQUIRED")
        if "replacement_text" in item:
            children = list(paragraph)
            first, last = _apply_tracked_replacement(
                paragraph, children[children.index(first):children.index(last)+1], item,
            )
        cid = str(item["comment_id"])
        paragraph.insert(list(paragraph).index(first),ElementTree.Element(_W+"commentRangeStart",{_W+"id":cid}))
        index = list(paragraph).index(last)+1
        paragraph.insert(index,ElementTree.Element(_W+"commentRangeEnd",{_W+"id":cid}))
        ref = ElementTree.Element(_W+"r")
        ElementTree.SubElement(ref,_W+"commentReference",{_W+"id":cid})
        paragraph.insert(index+1,ref)


@_isolated_xml_namespaces
def write_labeled_docx_bytes(
    *,
    source_docx_bytes: bytes,
    canonical_document: dict[str, Any],
    findings: list[dict[str, Any]],
    created_by: str,
    created_at: str | None = None,
    legacy: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    if created_at is not None:
        instant = datetime.fromisoformat(created_at)
        if instant.tzinfo is None or instant.utcoffset() != timezone.utc.utcoffset(instant):
            raise ValueError("DOCX_COMMENT_UTC_REQUIRED")
    elements_by_anchor = {
        str(element.get("anchor_ref") or element.get("id")): element
        for element in canonical_document.get("elements") or []
    }
    for element in canonical_document.get("elements") or []:
        if element.get("kind") != "table":
            continue
        for row in element.get("rows") or []:
            for cell in row.get("cells") or []:
                anchor_ref = str(cell.get("anchor_ref") or "")
                if anchor_ref:
                    elements_by_anchor[anchor_ref] = {
                        **cell,
                        "kind": "table_cell",
                        "body_index": element.get("body_index"),
                        "table_index": element.get("table_index"),
                        "row_index": cell.get("row") or row.get("row"),
                        "cell_index": cell.get("column"),
                    }
    paragraph_comments: list[dict[str, Any]] = []
    pending_ranges_by_target: dict[ElementTree.Element, list[dict[str, Any]]] = {}
    unsupported: list[dict[str, Any]] = []
    output_buffer = BytesIO()
    with zipfile.ZipFile(BytesIO(source_docx_bytes)) as source:
        document_root, paragraphs, table_cells = _docx_targets_by_body_index(source.read("word/document.xml"))
        legacy_comments, occupied, legacy_positions = ElementTree.Element(_W+"comments"), set(), {}
        native_cells = {}
        if not legacy:
            try:
                document_root = _parse_preserving_xml(source.read("word/document.xml"))
                legacy_comments, occupied, legacy_positions = _legacy_comment_graph(source, document_root)
            except (ValueError, ElementTree.ParseError) as exc:
                diagnostic = str(exc) if str(exc).startswith("DOCX_") else "DOCX_EXISTING_COMMENTS_MALFORMED:XML"
                return source_docx_bytes, dict(comment_writer_version=COMMENT_WRITER_VERSION,comments_written=0,
                    comments_preserved=0,comment_ranges=[],unsupported_findings=[dict(finding_id=str(f.get("finding_id") or ""),reason=diagnostic) for f in findings])
            # Target lookup must refer to the preserving tree, not a second parse.
            body = document_root.find(_W+"body")
            paragraphs, table_cells = {}, {}
            positions = {p: i for i, p in enumerate(body.iter(_W+"p"), 1)}
            table_index = 0
            for index,node in enumerate([n for n in body if n.tag in {_W+"p",_W+"tbl"}],1):
                if node.tag == _W+"p":
                    paragraphs[index] = node
                else:
                    table_index += 1
                    for ri,row in enumerate(node.findall(_W+"tr"),1):
                        for ci,cell in enumerate(row.findall(_W+"tc"),1):
                            key = (table_index, ri, ci)
                            children = cell.findall(_W+"p")
                            if children:
                                table_cells[key] = children[0]
                            for para in children:
                                native_cells[key, positions[para]] = para
        # Revision IDs share Word's annotation ID space. Leave existing markup intact.
        next_revision_id = 1 + max(
            (int(value) for node in document_root.iter()
             if (value := node.get(_W+"id")) and value.isdecimal()), default=0,
        ) + len(findings)
        def occurrence_order(finding):
            element = elements_by_anchor.get(str(finding.get("target_anchor_ref") or ""), {})
            return (int(element.get("body_index") or 0), int(element.get("table_index") or 0),
                int(element.get("row_index") or 0), int(element.get("cell_index") or 0),
                str(element.get("native_position", "")).zfill(12),
                str(finding.get("start_offset", "")).zfill(12), str(finding.get("finding_id") or ""))
        for finding in findings if legacy else sorted(findings,key=occurrence_order):
            element = elements_by_anchor.get(str(finding.get("target_anchor_ref") or ""))
            finding_id = str(finding.get("finding_id") or "")
            if not element:
                unsupported.append({"finding_id": finding_id, "reason": "DOCX_ANCHOR_NOT_FOUND"})
                continue
            target_kind = str(element.get("kind") or "")
            scoped_cell = target_kind == "table_cell" and "native_position" in element
            if target_kind == "paragraph":
                paragraph = paragraphs.get(int(element.get("body_index") or 0))
                missing_reason = "DOCX_PARAGRAPH_NOT_FOUND"
            elif target_kind == "table_cell":
                try:
                    cell_key = (
                        int(element.get("table_index") or 0),
                        int(element.get("row_index") or element.get("row") or 0),
                        int(element.get("cell_index") or element.get("column") or 0),
                    )
                except (TypeError, ValueError):
                    unsupported.append({"finding_id": finding_id, "reason": "DOCX_TABLE_CELL_COORDINATES_REQUIRED"})
                    continue
                if scoped_cell:
                    position = element["native_position"]
                    paragraph = native_cells.get((cell_key, position)) if type(position) is int else None
                else:
                    paragraph = table_cells.get(cell_key)
                missing_reason = "DOCX_TABLE_CELL_NOT_FOUND"
            else:
                unsupported.append({"finding_id": finding_id, "reason": "DOCX_ANCHOR_KIND_UNSUPPORTED"})
                continue
            if paragraph is None:
                unsupported.append({"finding_id": finding_id, "reason": missing_reason})
                continue
            paragraph_text = _paragraph_text(paragraph)
            canonical_text = str(element.get("text") or "")
            if scoped_cell and (not canonical_text or canonical_text != paragraph_text
                                or finding.get("matched_text") != paragraph_text):
                unsupported.append({"finding_id": finding_id, "reason": "DOCX_ANCHOR_TEXT_MISMATCH"})
                continue
            if canonical_text and canonical_text != paragraph_text.strip():
                unsupported.append({"finding_id": finding_id, "reason": "DOCX_ANCHOR_TEXT_MISMATCH"})
                continue
            try:
                start = int(finding.get("start_offset"))
                end = int(finding.get("end_offset"))
            except (TypeError, ValueError):
                unsupported.append({"finding_id": finding_id, "reason": "DOCX_FINDING_OFFSETS_REQUIRED"})
                continue
            if start < 0 or end <= start:
                unsupported.append({"finding_id": finding_id, "reason": "DOCX_FINDING_OFFSETS_INVALID"})
                continue
            leading_trim = len(paragraph_text) - len(paragraph_text.lstrip())
            absolute_start = leading_trim + start
            absolute_end = leading_trim + end
            matched_text = str(finding.get("matched_text") or "")
            if absolute_end > len(paragraph_text):
                unsupported.append({"finding_id": finding_id, "reason": "DOCX_FINDING_RANGE_OUT_OF_BOUNDS"})
                continue
            if matched_text and paragraph_text[absolute_start:absolute_end] != matched_text:
                unsupported.append({"finding_id": finding_id, "reason": "DOCX_FINDING_RANGE_TEXT_MISMATCH"})
                continue
            if not legacy:
                reason = _incremental_target_reason(
                    paragraph, absolute_start, absolute_end, document_root,
                    tracked="replacement_text" in finding, scoped_cell=scoped_cell,
                )
                # Compare absolute text positions for legacy/new crossing ranges.
                base = 0
                for node in document_root.iter():
                    if node is paragraph:
                        break
                    if node.tag == _W+"t":
                        base += len(node.text or "")
                a,b = base+absolute_start,base+absolute_end
                if any(x <= a < y < b or a < x < b <= y for x,y in legacy_positions.values()):
                    reason = "DOCX_EXISTING_COMMENT_RANGE_CROSSING_UNSUPPORTED"
                if reason:
                    unsupported.append(dict(finding_id=finding_id,reason=reason))
                    continue
            revision = {}
            if "replacement_text" in finding:
                replacement = finding["replacement_text"]
                if (legacy or not isinstance(replacement, str) or not replacement.strip()
                        or any(c in replacement for c in "\r\n\t")
                        or not matched_text or replacement == matched_text):
                    unsupported.append(dict(finding_id=finding_id, reason="DOCX_TRACKED_REPLACEMENT_INVALID"))
                    continue
                cursor = 0
                formats = set()
                for node in paragraph:
                    size = len(_paragraph_text(node))
                    if size and absolute_start < cursor + size and absolute_end > cursor:
                        properties = node.find(_W+"rPr")
                        formats.add(ElementTree.tostring(properties) if properties is not None and len(properties) else b"")
                    cursor += size
                if len(formats) != 1 or any(a < y and b > x for x, y in legacy_positions.values()):
                    unsupported.append(dict(finding_id=finding_id, reason="DOCX_TRACKED_REPLACEMENT_MARKUP_UNSUPPORTED"))
                    continue
                revision = dict(replacement_text=replacement, deletion_id=next_revision_id,
                                insertion_id=next_revision_id+1, author=created_by, date=created_at or _now_iso())
                next_revision_id += 2
            ranges = pending_ranges_by_target.setdefault(paragraph, [])
            if any(
                absolute_start < int(item["end_offset"]) and absolute_end > int(item["start_offset"])
                for item in ranges
            ):
                unsupported.append({"finding_id": finding_id, "reason": "DOCX_FINDING_RANGE_OVERLAP_UNSUPPORTED"})
                continue
            comment_id = len(paragraph_comments) if legacy else 0
            while comment_id in occupied:
                comment_id += 1
            occupied.add(comment_id)
            ranges.append(
                {
                    "finding_id": finding_id,
                    "comment_id": comment_id,
                    "target_anchor_ref": str(finding.get("target_anchor_ref") or ""),
                    "start_offset": absolute_start,
                    "end_offset": absolute_end,
                    **({"native_position": element["native_position"]} if scoped_cell else {}),
                    **revision,
                }
            )
            paragraph_comments.append(
                {
                    "comment_id": comment_id,
                    "author": created_by,
                    "created_at": created_at if created_at is not None else _now_iso(),
                    "text": finding.get("comment_text") or _comment_text(finding),
                }
            )
        for paragraph, ranges in pending_ranges_by_target.items():
            (_apply_paragraph_comment_ranges if legacy else _apply_incremental_ranges)(paragraph, ranges)
        if not legacy and not paragraph_comments:
            return source_docx_bytes, dict(comment_writer_version=COMMENT_WRITER_VERSION,
                comment_projection_schema_version="tender_docx_comment_projection.v1",comments_written=0,
                comments_preserved=len(legacy_comments.findall(_W+"comment")),unsupported_findings=unsupported,comment_ranges=[])
        if not legacy:
            for comment in paragraph_comments:
                node = ElementTree.SubElement(legacy_comments,_W+"comment",{_W+"id":str(comment["comment_id"]),
                    _W+"author":comment["author"],_W+"date":comment["created_at"]})
                _append_readable_comment_text(node, comment["text"])
        replacements = {
            "word/document.xml": ElementTree.tostring(
                document_root, encoding="utf-8", xml_declaration=True
            ),
            "word/comments.xml": _comments_xml(paragraph_comments) if legacy else ElementTree.tostring(legacy_comments,encoding="utf-8",xml_declaration=True),
        }
        try:
            content_types_xml = source.read("[Content_Types].xml")
        except KeyError:
            content_types_xml = (
                b'<?xml version="1.0" encoding="UTF-8"?>'
                b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                b'<Override PartName="/word/document.xml" '
                b'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                b"</Types>"
            )
        replacements["[Content_Types].xml"] = _ensure_comments_content_type(content_types_xml)
        try:
            rels_xml = source.read("word/_rels/document.xml.rels")
        except KeyError:
            rels_xml = None
        replacements["word/_rels/document.xml.rels"] = _ensure_comments_relationship(rels_xml)
        if not legacy:
            # Existing registrations are immutable if already correct.
            if rels_xml and any(r.get("Type","").endswith("/comments") for r in ElementTree.fromstring(rels_xml)):
                replacements.pop("word/_rels/document.xml.rels")
            if any(n.get("PartName") == "/word/comments.xml" for n in ElementTree.fromstring(content_types_xml)):
                replacements.pop("[Content_Types].xml")

        with zipfile.ZipFile(output_buffer, "w", compression=zipfile.ZIP_DEFLATED) as output:
            def write_replacement(name, data):
                if created_at is None:
                    output.writestr(name, data)
                else:
                    # Fixed ZIP metadata, independent of process clock/timezone.
                    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    output.writestr(info, data)
            written = set()
            for info in source.infolist():
                if info.filename in replacements:
                    write_replacement(info.filename, replacements[info.filename])
                    written.add(info.filename)
                else:
                    output.writestr(info, source.read(info.filename))
            for name, data in replacements.items():
                if name not in written:
                    write_replacement(name, data)
    projection_manifest = {
        "comment_projection_schema_version": "tender_docx_comment_projection.v1",
        "comment_writer_version": "native_ooxml_comments.v2" if legacy else COMMENT_WRITER_VERSION,
        "comments_written": len(paragraph_comments),
        "unsupported_findings": unsupported,
        "comment_ranges": [
            {
                "finding_id": str(item["finding_id"]),
                "comment_id": int(item["comment_id"]),
                "target_anchor_ref": str(item["target_anchor_ref"]),
                "start_offset": int(item["start_offset"]),
                "end_offset": int(item["end_offset"]),
                **{key: item[key] for key in ("deletion_id", "insertion_id", "native_position") if key in item},
            }
            for ranges in pending_ranges_by_target.values()
            for item in sorted(ranges, key=lambda value: int(value["comment_id"]))
        ],
    }
    if not legacy:
        projection_manifest["comments_preserved"] = len(legacy_comments.findall(_W+"comment"))-len(paragraph_comments)
    return output_buffer.getvalue(), projection_manifest


def generate_labeled_docx(*, ctx: Any, **kwargs: Any) -> dict[str, Any]:
    db_path = kwargs.pop("db_path", None)
    service = kwargs.pop("artifact_service", None) or StoreBackedGovernedArtifactService(db_path=db_path)
    return service.create_labeled_docx_derivative(
        ctx=ctx,
        comment_writer_version=COMMENT_WRITER_VERSION,
        writer=write_labeled_docx_bytes,
        **kwargs,
    )

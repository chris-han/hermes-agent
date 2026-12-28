"""Exact, reversible native Word operations for the Tender working copy.

The reader and writer share one ordinal space (body paragraphs, including cells).
All changes are on separately retained bytes. No approval or issue event is implied.
"""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
from io import BytesIO
import re
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile, ZipInfo

from plugins.tender_sensitive_term_detection_modeling.docx_output import (
    _W,
    _XML,
    _append_readable_comment_text,
    _apply_incremental_ranges,
    _ensure_comments_content_type,
    _ensure_comments_relationship,
    _incremental_target_reason,
    _isolated_xml_namespaces,
    _legacy_comment_graph,
    _paragraph_text,
    _parse_preserving_xml,
    _splittable_text_run,
)

_BODY = "word/document.xml"
_COMMENTS = "word/comments.xml"
_LINKS = "word/_rels/document.xml.rels"
_TYPES = "[Content_Types].xml"
_TRACKED = {
    _W + tag
    for tag in (
        "ins",
        "del",
        "moveFrom",
        "moveTo",
        "moveFromRangeStart",
        "moveToRangeStart",
        "cellIns",
        "cellDel",
        "rPrChange",
        "pPrChange",
        "tblPrChange",
        "tcPrChange",
    )
}


def _package(raw):
    if not raw or len(raw) > 12 * 1024 * 1024:
        raise ValueError("DOCX_SIZE_OR_TYPE")
    try:
        with ZipFile(BytesIO(raw)) as z:
            members = z.infolist()
            names = {part.filename for part in members}
            if (
                not {_BODY, _LINKS, _TYPES}.issubset(names)
                or len(names) != len(members)
                or len(members) > 3000
                or sum(m.file_size for m in members) > 64 * 1024 * 1024
                or any(
                    m.flag_bits & 1
                    or m.filename.startswith(("/", "\\"))
                    or ".." in m.filename.split("/")
                    for m in members
                )
            ):
                raise ValueError("INVALID_DOCX")
            if any(
                n.lower().endswith("vbaproject.bin")
                or n.startswith(("_xmlsignatures/", "word/embeddings/"))
                for n in names
            ):
                raise ValueError("UNSUPPORTED_WORD_CONTENT")
            if b"wordprocessingml.document.main+xml" not in z.read(_TYPES):
                raise ValueError("INVALID_DOCX")
            for name in names:
                if name.endswith((".xml", ".rels")):
                    xml = z.read(name)
                    if (
                        b"<!DOCTYPE" in xml.upper()
                        or b"<!ENTITY" in xml.upper()
                        or b"\x00" in xml
                    ):
                        raise ValueError("INVALID_DOCX")
                    if name.endswith(".rels"):
                        if any(
                            n.get("TargetMode") == "External"
                            and not n.get("Type", "").endswith("/hyperlink")
                            for n in ET.fromstring(xml)
                        ):
                            raise ValueError("UNSUPPORTED_WORD_CONTENT")
                    if (
                        name.startswith("word/")
                        and b"http://schemas.openxmlformats.org/wordprocessingml" in xml
                    ):
                        if any(
                            node.tag in _TRACKED for node in ET.fromstring(xml).iter()
                        ):
                            raise ValueError("REVISIONS_UNRESOLVED")
            root = _parse_preserving_xml(z.read(_BODY))
            comments, ids, _ = _legacy_comment_graph(z, root)
            body = root.find(_W + "body")
            if body is None or not list(body.iter(_W + "p")):
                raise ValueError("INVALID_DOCX")
            return root, body, comments, ids
    except (
        BadZipFile,
        ET.ParseError,
        KeyError,
        OverflowError,
        RuntimeError,
        OSError,
    ) as exc:
        raise ValueError("INVALID_DOCX") from exc


def _location(body):
    result = {}
    for table, tbl in enumerate(body.iter(_W + "tbl"), 1):
        for row, tr in enumerate(tbl.findall(_W + "tr"), 1):
            for column, tc in enumerate(tr.findall(_W + "tc"), 1):
                for p in tc.findall(_W + "p"):
                    result[p] = f"表 {table} · 第 {row} 行 · 第 {column} 列"
    return result


@_isolated_xml_namespaces
def parse_document(raw):
    _, body, comments, _ = _package(raw)
    locations = _location(body)
    clauses = []
    blockers = []
    if any(
        n.tag
        in {
            _W + v
            for v in (
                "drawing",
                "pict",
                "object",
                "altChunk",
                "fldSimple",
                "fldChar",
                "instrText",
                "vanish",
                "txbxContent",
                "subDoc",
                "sdt",
                "sym",
            )
        }
        or (isinstance(n.tag, str) and n.tag.endswith("}oMath"))
        for n in body.iter()
    ):
        blockers.append("文档含图形、域或特殊内容，需人工核实。")
    for ordinal, p in enumerate(body.iter(_W + "p"), 1):
        text = _paragraph_text(p)
        if text.strip():
            clauses.append(
                dict(
                    ordinal=ordinal,
                    text=text,
                    location=locations.get(p, f"段落 {ordinal}"),
                )
            )
    if (
        not clauses
        or len(clauses) > 3000
        or sum(len(c["text"]) for c in clauses) > 350000
    ):
        raise ValueError("UNREVIEWABLE_DOCUMENT")
    return dict(
        clauses=clauses,
        blockers=blockers,
        comments=[_paragraph_text(n) for n in comments.findall(_W + "comment")],
    )


def supplemental_text(raw):
    """Inspect out-of-body stories for coverage gaps after package validation."""
    with ZipFile(BytesIO(raw)) as package:
        for part in sorted(package.namelist()):
            if re.fullmatch(
                r"word/(?:header[0-9]*|footer[0-9]*|footnotes|endnotes)\.xml", part
            ):
                for p in ET.fromstring(package.read(part)).iter(_W + "p"):
                    text = _paragraph_text(p).strip()
                    if text:
                        yield text


def resolve_clause(parsed, ordinal, text):
    matches = [
        c
        for c in parsed["clauses"]
        if c["text"] == text and (ordinal is None or ordinal == c["ordinal"])
    ]
    if len(matches) != 1:
        raise ValueError("AMBIGUOUS_EDIT")
    return matches[0]


def _terms(text):
    return list(
        dict.fromkeys(
            term.strip() for term in re.split(r"[、,，；;\n]+", text) if term.strip()
        )
    )


@_isolated_xml_namespaces
def read_policy(raw):
    """The cue column is selected by header. Detail and summary are independent sources."""
    _, body, _, _ = _package(raw)
    ordinals = {p: i for i, p in enumerate(body.iter(_W + "p"), 1)}
    sections = []
    rows = []
    detail = set()
    heading = ""
    table = 0
    for element in body:
        if element.tag == _W + "p":
            text = _paragraph_text(element).strip()
            if text:
                heading = text
                if re.match(r"^[一二三四五六七八九十]+[、.]", text):
                    sections.append(text)
            continue
        if element.tag != _W + "tbl":
            continue
        table += 1
        records = element.findall(_W + "tr")
        if len(records) < 2:
            raise ValueError("INVALID_POLICY")
        heads = [_paragraph_text(c).strip() for c in records[0].findall(_W + "tc")]
        candidates = [
            i
            for i, n in enumerate(heads)
            if n in ("违规敏感词", "敏感词", "关注词", "筛查词")
        ]
        if len(candidates) != 1 or "场景分类" not in heads:
            raise ValueError("INVALID_POLICY")
        column = candidates[0]
        summary = "风险类型" in heads
        for row, tr in enumerate(records[1:], 2):
            cells = tr.findall(_W + "tc")
            if len(cells) != len(heads) or len(cells[column].findall(_W + "p")) != 1:
                raise ValueError("INVALID_POLICY")
            values = [_paragraph_text(c) for c in cells]
            text = values[column]
            cues = _terms(text)
            if not cues or len(cues) > 300 or max(map(len, cues)) > 256:
                raise ValueError("INVALID_POLICY")
            if not summary:
                detail.update(cues)
            rows.append(
                dict(
                    id=f"cell-{table}-{row}-{column + 1}",
                    table=table,
                    row=row,
                    column=column + 1,
                    ordinal=ordinals[cells[column].find(_W + "p")],
                    scenario=" · ".join(filter(None, [heading, *values[:column]])),
                    cues=cues,
                    text=text,
                    context=values,
                    summary=summary,
                    additional=[],
                )
            )
    if not rows or len(rows) > 300 or not detail:
        raise ValueError("INVALID_POLICY")
    for item in rows:
        if item["summary"]:
            item["additional"] = [cue for cue in item["cues"] if cue not in detail]
    return dict(sections=sections or ["敏感词明细"], cells=rows)


def _write(raw, root, comments=None):
    output = BytesIO()

    def xml(tree):
        return ET.tostring(tree, encoding="utf-8", xml_declaration=True)

    with ZipFile(BytesIO(raw)) as src, ZipFile(output, "w") as dst:
        dst.comment = src.comment
        replace = {_BODY: xml(root)}
        if comments is not None:
            replace[_COMMENTS] = xml(comments)
            if _COMMENTS not in src.namelist():
                replace[_LINKS] = _ensure_comments_relationship(src.read(_LINKS))
                replace[_TYPES] = _ensure_comments_content_type(src.read(_TYPES))
        for part in src.infolist():
            body = (
                replace.pop(part.filename)
                if part.filename in replace
                else src.read(part)
            )
            dst.writestr(part, body)
        for path, data in replace.items():
            # New parts inherit the source's timestamp. Downloading a previous
            # report at a different time must produce byte-for-byte identical Word.
            body_info = src.getinfo(_BODY)
            dst.writestr(
                ZipInfo(path, body_info.date_time),
                data,
                compress_type=body_info.compress_type,
            )
    return output.getvalue()


def _replace(paragraph, before, after):
    """Retain properties of surviving text, assigning inserted text to its origin run."""
    if (
        not after.strip()
        or after == before
        or len(after) > 16000
        or len(before) > 16000
        or any(
            ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF or c in "\ufffe\uffff"
            for c in after
        )
    ):
        raise ValueError("DRAFT_REPLACEMENT_REQUIRED")
    if any(
        node.tag
        not in {
            _W + "pPr",
            _W + "r",
            _W + "bookmarkStart",
            _W + "bookmarkEnd",
            _W + "commentRangeStart",
            _W + "commentRangeEnd",
            _W + "proofErr",
        }
        for node in paragraph
    ):
        raise ValueError("DRAFT_PARAGRAPH_LAYOUT_UNSUPPORTED")
    texts = []
    owners = []
    for run in paragraph.findall(_W + "r"):
        if not _splittable_text_run(run):
            if not all(n.tag in {_W + "rPr", _W + "commentReference"} for n in run):
                raise ValueError("DRAFT_PARAGRAPH_LAYOUT_UNSUPPORTED")
            continue
        for t in run.findall(_W + "t"):
            owners.extend([len(texts)] * len(t.text or ""))
            texts.append(t)
    if not owners or "".join(t.text or "" for t in texts) != before:
        raise ValueError("AMBIGUOUS_EDIT")
    replacements = [""] * len(texts)
    for op, i, j, k, stop in SequenceMatcher(None, before, after).get_opcodes():
        if op == "equal":
            for index in range(i, j):
                replacements[owners[index]] += before[index]
        elif op != "delete":
            replacements[owners[min(i, len(owners) - 1)]] += after[k:stop]
    for t, value in zip(texts, replacements):
        t.text = value
        if value != value.strip():
            t.set(_XML + "space", "preserve")


@_isolated_xml_namespaces
def change_text(raw, edits):
    """Every edit names one current paragraph and its entire expected text."""
    if not edits:
        raise ValueError("DRAFT_REPLACEMENT_REQUIRED")
    original = parse_document(raw)
    root, body, _, _ = _package(raw)
    ps = list(body.iter(_W + "p"))
    for ordinal, (before, after) in edits.items():
        item = resolve_clause(original, ordinal, before)
        _replace(ps[ordinal - 1], before, after)
        item["text"] = after
    result = _write(raw, root)
    if parse_document(result) != original:
        raise ValueError("WORD_COPY_VERIFICATION_FAILED")
    return result


@_isolated_xml_namespaces
def annotate(raw, notes, *, author):
    """Reuse the native writer's boundary splits and existing-comment checks."""
    if not notes:
        raise ValueError("NO_COMMENT_RANGES")
    root, body, comments, ids = _package(raw)
    ps = list(body.iter(_W + "p"))
    new = defaultdict(list)
    for ordinal, start, quote, text in notes:
        if not quote or not text.strip() or not 0 < ordinal <= len(ps) or start < 0:
            raise ValueError("INVALID_COMMENT_RANGE")
        p = ps[ordinal - 1]
        end = start + len(quote)
        if _paragraph_text(p)[start:end] != quote:
            raise ValueError("INVALID_COMMENT_RANGE")
        reason = _incremental_target_reason(p, start, end, root)
        if reason:
            raise ValueError(reason)
        cid = max(ids, default=-1) + 1
        ids.add(cid)
        node = ET.SubElement(
            comments, _W + "comment", {_W + "id": str(cid), _W + "author": author}
        )
        _append_readable_comment_text(node, text)
        new[ordinal].append(dict(start_offset=start, end_offset=end, comment_id=cid))
    for ordinal, ranges in new.items():
        _apply_incremental_ranges(ps[ordinal - 1], ranges)
    result = _write(raw, root, comments)
    check = parse_document(result)
    if check["clauses"] != parse_document(raw)["clauses"] or len(
        check["comments"]
    ) != len(ids):
        raise ValueError("WORD_COPY_VERIFICATION_FAILED")
    return result

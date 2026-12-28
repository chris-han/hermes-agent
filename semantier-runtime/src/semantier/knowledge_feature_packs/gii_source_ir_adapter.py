"""Bounded Gesetze im Internet law XML/ZIP adapter for the existing CanonicalSourceIR.

Recognizes a document format, not its legal authority, currentness, publication,
licence, or admission. Never extracts archive files, fetches a DTD, or executes
source content. Original archive identity remains the source owner identity.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import PurePosixPath
import re
import stat
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
from zlib import error as ZlibError

from contracts.canonical_source_ir import (
    CanonicalSourceDocument, ParserTrace, SourceBlock, SourceLocator,
    SourceMap, SourceMapping, Transformation, content_hash, source_block_identity,
)

GII_XML = "application/xml"
GII_ZIP = "application/zip"
GII_MEDIA_TYPES = frozenset({GII_XML, GII_ZIP})
MAX_GII_ZIP_BYTES = 4 * 1024 * 1024
MAX_GII_XML_BYTES = 8 * 1024 * 1024
MAX_GII_UNCOMPRESSED_BYTES = 10 * 1024 * 1024
MAX_GII_MEMBERS = 32
MAX_GII_XML_NODES = 100_000
MAX_GII_XML_DEPTH = 64
MAX_GII_BLOCKS = 12_000
MAX_GII_DERIVED_TEXT_CHARS = 16 * 1024 * 1024
MAX_GII_COMMON_METADATA_BYTES = 16 * 1024
MAX_GII_LOCATOR_TEXT_BYTES = 8 * 1024
MAX_GII_SERIALIZED_IR_BYTES = 32 * 1024 * 1024
_HASH_SIZE_PLACEHOLDER = "sha256:" + "0" * 64
_DTD = frozenset({
    "http://www.gesetze-im-internet.de/dtd/1.01/gii-norm.dtd",
    "https://www.gesetze-im-internet.de/dtd/1.01/gii-norm.dtd",
})
_DTD_DECLARATION = re.compile(
    r"""<!DOCTYPE\s+dokumente\s+SYSTEM\s+(["'])(https?://www\.gesetze-im-internet\.de/dtd/1\.01/gii-norm\.dtd)\1\s*>"""
)
_SAFE_MEMBER = re.compile(r"[A-Za-z0-9_.-]+\.(?:xml|jpg|jpeg)", re.ASCII | re.I)
_LAW_ID = re.compile(r"BJNR[A-Z0-9]{6,36}", re.ASCII)
_XML_ENCODING = re.compile(r"""<\?xml\b[^>]*\bencoding\s*=\s*(["'])([^"']+)\1""", re.I)
_ADAPTER = "semantier.canonical_source_ir.native.gii.v1"
_TEXT_TAGS = frozenset({"P", "DT", "DD", "LA", "entry", "Title", "fussnoten"})


def _sha(data: bytes) -> str:
    return "sha256:" + sha256(data).hexdigest()


def _require(condition: bool, error: str) -> None:
    if not condition:
        raise ValueError(error)


class _BoundedGiiTree(ET.TreeBuilder):
    """stdlib XML parser target: allow only the known external DTD declaration.

    ElementTree does not resolve that declaration. Entity/subset and encoding
    checks happen before parsing; this target also bounds depth and node count.
    """
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.nodes = 0
        self.dtd_seen = False

    def doctype(self, name, pubid, system):
        _require(not self.dtd_seen and name == "dokumente" and pubid is None
                 and system in _DTD, "GII_UNSUPPORTED_DOCTYPE")
        self.dtd_seen = True

    def start(self, tag, attrs):
        self.depth += 1
        self.nodes += 1
        _require(self.depth <= MAX_GII_XML_DEPTH and self.nodes <= MAX_GII_XML_NODES,
                 "GII_XML_STRUCTURE_LIMIT")
        return super().start(tag, attrs)

    def end(self, tag):
        self.depth -= 1
        return super().end(tag)


@dataclass(frozen=True)
class _GiiPayload:
    root: ET.Element
    xml_bytes: bytes
    xml_name: str
    source_hash: str
    media_type: str
    assets: tuple[dict, ...]


def _safe_name(name: str) -> bool:
    return bool(_SAFE_MEMBER.fullmatch(name)) and name == PurePosixPath(name).name and ".." not in name


def _parse_xml(data: bytes) -> ET.Element:
    _require(0 < len(data) <= MAX_GII_XML_BYTES, "GII_XML_SIZE_LIMIT")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("GII_XML_UTF8_REQUIRED") from exc
    encoding = _XML_ENCODING.search(text[:256])
    _require("\x00" not in text and (encoding is None or encoding.group(2).lower() == "utf-8"),
             "GII_XML_UTF8_REQUIRED")
    _require(not re.search(r"<!ENTITY\b", text, re.I), "GII_XML_ENTITY_FORBIDDEN")
    declarations = list(_DTD_DECLARATION.finditer(text))
    # Do not admit arbitrary XML, internal subsets, or additional DTD declarations.
    _require(len(declarations) == 1 and len(re.findall(r"<!DOCTYPE\b", text, re.I)) == 1,
             "GII_UNSUPPORTED_DOCTYPE")
    builder = _BoundedGiiTree()
    try:
        root = ET.fromstring(data, parser=ET.XMLParser(target=builder))
    except (ET.ParseError, RecursionError, OverflowError) as exc:
        raise ValueError("GII_XML_MALFORMED") from exc
    identifier = root.get("doknr", "")
    builddate = root.get("builddate", "")
    _require(builder.dtd_seen and root.tag == "dokumente" and bool(_LAW_ID.fullmatch(identifier))
             and bool(re.fullmatch(r"[0-9]{14}", builddate)), "GII_XML_IDENTITY_REQUIRED")
    try:
        datetime.strptime(builddate, "%Y%m%d%H%M%S")
    except ValueError as exc:
        raise ValueError("GII_XML_INVALID_BUILDDATE") from exc
    norms = root.findall("norm")
    keys = [n.get("doknr", "") for n in norms]
    _require(bool(norms) and len(norms) == len(root) and len(keys) == len(set(keys))
             and keys[0] == identifier
             and all(k.startswith(identifier) and re.fullmatch(r"[A-Z0-9]+", k) for k in keys),
             "GII_XML_NORM_IDENTITY_REQUIRED")
    _require(all(len(n.findall("metadaten")) == 1 and len(n.findall("textdaten")) == 1 for n in norms)
             and bool(norms[0].findtext("metadaten/jurabk")), "GII_XML_NORM_METADATA_REQUIRED")
    return root


def _image_refs(root: ET.Element) -> set[str]:
    result = set()
    for image in root.iter("IMG"):
        name = image.get("SRC", "")
        _require(_safe_name(name) and name.lower().endswith((".jpg", ".jpeg")),
                 "GII_UNSUPPORTED_IMAGE_REFERENCE")
        result.add(name)
    return result


def _load_container(data: bytes, media_type: str) -> _GiiPayload:
    _require(media_type in GII_MEDIA_TYPES, "UNSUPPORTED_SOURCE_MEDIA_TYPE")
    if media_type == GII_XML:
        root = _parse_xml(data)
        _require(not _image_refs(root), "GII_ARCHIVE_REQUIRED_FOR_REFERENCED_ASSETS")
        return _GiiPayload(root, data, root.get("doknr") + ".xml", _sha(data), media_type, ())
    _require(0 < len(data) <= MAX_GII_ZIP_BYTES and data.startswith(b"PK\x03\x04"),
             "GII_ZIP_SIZE_OR_SIGNATURE")
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            _require(0 < len(entries) <= MAX_GII_MEMBERS
                     and sum(i.file_size for i in entries) <= MAX_GII_UNCOMPRESSED_BYTES,
                     "GII_ZIP_MEMBER_OR_SIZE_LIMIT")
            names = set()
            for item in entries:
                name = item.filename
                file_kind = stat.S_IFMT(item.external_attr >> 16)
                _require(item.orig_filename == name and _safe_name(name)
                         and name.casefold() not in names and not item.is_dir()
                         and file_kind in (0, stat.S_IFREG) and not item.flag_bits & 1
                         and item.compress_type in (ZIP_STORED, ZIP_DEFLATED)
                         and 0 <= item.file_size <= MAX_GII_XML_BYTES
                         and (not item.file_size or 0 < item.compress_size
                              and item.file_size <= item.compress_size * 100),
                         "GII_ZIP_UNSAFE_MEMBER")
                names.add(name.casefold())
            xml_entries = [i for i in entries if i.filename.lower().endswith(".xml")]
            _require(len(xml_entries) == 1, "GII_ZIP_EXPECTS_ONE_XML")
            xml_entry = xml_entries[0]
            xml_bytes = archive.read(xml_entry)  # zipfile verifies CRC on bounded read.
            root = _parse_xml(xml_bytes)
            _require(xml_entry.filename == root.get("doknr") + ".xml",
                     "GII_ZIP_XML_MEMBER_IDENTITY")
            assets = []
            for item in entries:
                if item == xml_entry:
                    continue
                payload = archive.read(item)
                _require(item.filename.lower().endswith((".jpg", ".jpeg")) and payload.startswith(b"\xff\xd8"),
                         "GII_ZIP_UNSUPPORTED_ASSET")
                assets.append({"packagePart": item.filename, "mediaType": "image/jpeg",
                               "contentHash": _sha(payload), "byteLength": len(payload),
                               "sourceArchiveHash": _sha(data), "interpretation": "not_interpreted"})
            _require({a["packagePart"] for a in assets} == _image_refs(root),
                     "GII_ZIP_ASSET_REFERENCE_MISMATCH")
    except (BadZipFile, RuntimeError, NotImplementedError, EOFError, ZlibError) as exc:
        raise ValueError("GII_ZIP_MALFORMED") from exc
    return _GiiPayload(root, xml_bytes, xml_entry.filename, _sha(data), media_type, tuple(assets))


def _serialized_charge(value) -> int:
    """Conservative UTF-8 charge before creating a repeated IR record.

    The incumbent persists indented, alias-key JSON. Our preview uses the
    model kwargs (snake_case keys are at least as long) and adds eight bytes
    per line for outer block/map array indentation, commas and separators.
    Each individual preview is bounded by the source and metadata limits.
    """
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)
    return len(text.encode("utf-8")) + 8 * (text.count("\n") + 1) + 4


def _common_metadata(payload: _GiiPayload) -> dict:
    root = payload.root
    first = root.find("norm/metadaten")
    assert first is not None  # enforced by _parse_xml
    common = {
        "giiDocumentId": root.get("doknr"), "giiBuilddate": root.get("builddate"),
        "giiXmlMemberHash": _sha(payload.xml_bytes), "giiLawAbbreviation": first.findtext("jurabk"),
        "giiIssuedDate": first.findtext("ausfertigung-datum"),
        "giiPublicationReference": [
            {"tag": e.tag, "text": "".join(e.itertext())}
            for e in first.findall("fundstelle/*")],
        "giiStand": ["".join(e.itertext()) for e in first.findall("standangabe")],
        "authorityStatus": "unassessed_format_only",
    }

    _require(_serialized_charge(common) <= MAX_GII_COMMON_METADATA_BYTES,
             "GII_COMMON_METADATA_LIMIT")
    return common


def validate_gii_source(data: bytes, *, media_type: str) -> None:
    """Format/size/safety validation only (no law authority or file extraction)."""
    _common_metadata(_load_container(data, media_type))


def adapt_gii_source_bytes(data: bytes, *, source_identity_ref: str,
                           media_type: str) -> CanonicalSourceDocument:
    _require(isinstance(source_identity_ref, str)
             and 0 < len(source_identity_ref) <= MAX_GII_LOCATOR_TEXT_BYTES
             and len(source_identity_ref.encode("utf-8")) <= MAX_GII_LOCATOR_TEXT_BYTES,
             "GII_LOCATOR_TEXT_LIMIT")
    payload = _load_container(data, media_type)
    blocks, mappings = [], []
    root = payload.root
    common = _common_metadata(payload)
    trace = ParserTrace(provider="stdlib-elementtree-gii",
        adapter_version=_ADAPTER, canonical_ir_version="canonical_source_ir.v1",
        warnings=["GII_CONSOLIDATED_FORMAT_ONLY_NOT_LEGAL_AUTHORITY",
                  "GII_HIERARCHICAL_EVIDENCE_OVERLAP_NOT_INDEPENDENT",
                  "GII_TABLE_AND_IMAGE_SUBSTANTIVE_INTERPRETATION_UNQUALIFIED"])
    # Charge the fixed document and assets, including parser trace/defaults.
    # Each later block and mapping is charged at its real serialization shape
    # before Pydantic copies the repeated metadata into a retained record.
    serialized_bytes = _serialized_charge({
        "source_identity_ref": source_identity_ref,
        "blocks": [], "source_map": {"mappings": []},
        "assets": list(payload.assets),
        "parser_trace": trace.model_dump(mode="json", by_alias=False, exclude_none=False),
        "canonical_ir_version": "canonical_source_ir.v1",
    })
    _require(serialized_bytes <= MAX_GII_SERIALIZED_IR_BYTES,
             "GII_SERIALIZED_IR_LIMIT")

    derived_chars = 0

    def add(*, docnr, path, role, block_type, content, parent, node):
        nonlocal derived_chars, serialized_bytes
        derived_chars += len(content) if isinstance(content, str) else len(str(content))
        _require(len(blocks) < MAX_GII_BLOCKS and derived_chars <= MAX_GII_DERIVED_TEXT_CHARS,
                 "GII_DERIVED_SOURCE_LIMIT")
        locator_parts = (docnr, *path)
        _require(sum(len(part) for part in locator_parts) + len(path) <= MAX_GII_LOCATOR_TEXT_BYTES
                 and sum(len(part.encode("utf-8")) for part in locator_parts) + len(path)
                 <= MAX_GII_LOCATOR_TEXT_BYTES,
                 "GII_LOCATOR_TEXT_LIMIT")
        relative_path = "/".join(path)
        # Build only a bounded shallow preview of the exact values used by
        # the existing IR contracts. All hash strings have fixed byte length.
        # Charge block and mapping (including the repeated common metadata,
        # path copies, defaults, escaping and nesting) before constructing or
        # appending any new SourceLocator/SourceBlock/SourceMapping model.
        locator_values = dict(
            source_identity_ref=source_identity_ref, source_hash=payload.source_hash,
            media_type=media_type, native_provider="gii-xml", format="gii-xml",
            package_part=payload.xml_name, native_id=f"{docnr}:{relative_path}",
            ordinal_path=list(path), section_id=docnr,
            paragraph_id=relative_path if path else None, table_id=None, row_id=None, column_id=None,
            native_metadata={**common, "giiXmlRelativePath": relative_path,
                             "giiTag": node.tag, "giiSerializedElementHash": _HASH_SIZE_PLACEHOLDER},
        )
        block_values = dict(
            block_id=_HASH_SIZE_PLACEHOLDER, block_type=block_type, content=content,
            ordinal=len(blocks), parent_block_id=parent,
            structure={"giiTag": node.tag, "giiRole": role, "overlap": "hierarchical"},
            content_hash=_HASH_SIZE_PLACEHOLDER,
        )
        next_bytes = _serialized_charge(block_values) + _serialized_charge({
            "source_locators": [locator_values], "block_ids": [_HASH_SIZE_PLACEHOLDER],
            "transformation": {"kind": "one_to_one", "transform_ref": locator_values["native_id"]},
        })
        _require(serialized_bytes + next_bytes <= MAX_GII_SERIALIZED_IR_BYTES,
                 "GII_SERIALIZED_IR_LIMIT")
        serialized_bytes += next_bytes

        # This is a serialization hash, not the exact original fragment's
        # byte range. The raw input hash and locator remain byte provenance.
        locator_values["native_metadata"]["giiSerializedElementHash"] = _sha(ET.tostring(node, encoding="utf-8"))
        locator = SourceLocator(**locator_values)
        block_id = source_block_identity(payload.source_hash, locator, role)
        block_values["block_id"] = block_id
        block_values["content_hash"] = content_hash(content)
        blocks.append(SourceBlock(**block_values))
        mappings.append(SourceMapping(source_locators=[locator], block_ids=[block_id],
                    transformation=Transformation(kind="one_to_one", transform_ref=locator.native_id)))
        return block_id

    def visit(node, path, docnr, parent):
        if node.tag == "Content" or node.tag in _TEXT_TAGS:
            # Exactly one projected body unit per legal Content. Its nested
            # locatable spans are preserved for precise EvidenceRefs but are
            # not reprojected as independent induction/evidence units. Editorial
            # footnotes are retained separately, not asserted as law text.
            text = "".join(node.itertext())
            if text.strip():
                if node.tag == "Content":
                    _require(len(path) == 3 and path[0] == "textdaten[1]"
                             and (path[1].startswith("text[") or path[1].startswith("fussnoten[")),
                             "GII_UNSUPPORTED_NESTED_CONTENT")
                    block_type = "legal_article" if path[1].startswith("text[") else "gii_footnote"
                else:
                    block_type = "gii_footnote" if node.tag == "fussnoten" else "gii_subspan"
                parent = add(docnr=docnr, path=path, role=f"gii:{node.tag}",
                             block_type=block_type, content=text, parent=parent, node=node)
        siblings = {}
        for child in node:
            siblings[child.tag] = siblings.get(child.tag, 0) + 1
            visit(child, (*path, f"{child.tag}[{siblings[child.tag]}]"), docnr, parent)

    for norm in root.findall("norm"):
        docnr = norm.get("doknr")
        meta = norm.find("metadaten")
        body = norm.find("textdaten")
        # Non-text structural parent retained but excluded by the generic
        # canonical_elements_from_ir textual projection.
        parent = add(docnr=docnr, path=(), role="gii:norm", block_type="section",
                 content={"normId": docnr, "label": meta.findtext("enbez"),
                          "title": meta.findtext("titel")}, parent=None, node=norm)
        if body is not None:
            visit(body, ("textdaten[1]",), docnr, parent)
    _require(len(blocks) == len({b.block_id for b in blocks}), "GII_CANONICAL_ID_COLLISION")
    _require(any(b.block_type == "legal_article" for b in blocks),
             "GII_SOURCE_TEXT_UNAVAILABLE")
    return CanonicalSourceDocument(
        source_identity_ref=source_identity_ref, blocks=blocks, source_map=SourceMap(mappings=mappings),
        assets=list(payload.assets), parser_trace=trace,
    )


__all__ = ["GII_MEDIA_TYPES", "GII_XML", "GII_ZIP", "MAX_GII_XML_BYTES", "MAX_GII_ZIP_BYTES",
           "adapt_gii_source_bytes", "validate_gii_source"]

"""Bounded, opt-in CELLAR English ELI regulation anchor preparation.

This is a registered-source reference profile, not an acquisition provider,
legal authority adjudicator, or activation route.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

from eos.legal_text_normalization import LegalSectionAnchor, _section, normalize_legal_html, normalize_legal_text

CELLAR_ELI_PROFILE = "legal_cellar_eli.v1"
CELLAR_NOTICE_ARTIFACT_KIND = "cellar_notice_metadata"
MAX_XHTML_BYTES = 2 * 1024 * 1024
MAX_NOTICE_BYTES = 4 * 1024 * 1024
MAX_NODES = 50_000
MAX_DEPTH = 64
MAX_ARTICLES = 256
MAX_ARTICLE_TEXT_BYTES = 256 * 1024
MAX_DERIVED_TEXT_BYTES = 2 * 1024 * 1024
_XHTML = "{http://www.w3.org/1999/xhtml}"
_DTD = '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML//EN" "xhtml-strict.dtd">'
_WORK = re.compile(r"3(\d{4})R(\d{4})\Z")
_UUID = r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}"
_LEAF = re.compile(rf"/resource/cellar/({_UUID})\.(\d{{4}})\.(\d{{2}})/DOC_1\Z")
_ID = re.compile(r"art_([1-9]\d{0,3}[a-z]?)\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_ARTICLE_CLASSES = {"oj-ti-art", "title-article-norm"}


@dataclass(frozen=True)
class CellarEliBinding:
    work_celex: str
    edition_celex: str
    source_uri: str
    raw_sha256: str
    notice_uri: str
    notice_sha256: str
    language: str = "ENG"
    edition_notice_uri: str | None = None
    edition_notice_sha256: str | None = None


@dataclass(frozen=True)
class CellarEliDocument:
    anchors: tuple[LegalSectionAnchor, ...]
    normalized_text: str
    edition_kind: str
    manifestation_basis: str
    work_key: str


def _need(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("CELLAR_ELI_" + reason)


class _LimitedTree(ET.TreeBuilder):
    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.nodes = 0

    def start(self, tag, attrs):
        self.depth += 1
        self.nodes += 1
        _need(self.depth <= MAX_DEPTH and self.nodes <= MAX_NODES, "XML_BUDGET")
        return super().start(tag, attrs)

    def end(self, tag):
        self.depth -= 1
        return super().end(tag)


def _parse(raw: bytes, *, xhtml: bool) -> ET.Element:
    limit = MAX_XHTML_BYTES if xhtml else MAX_NOTICE_BYTES
    _need(isinstance(raw, bytes) and 0 < len(raw) <= limit, "BYTE_BUDGET")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise ValueError("CELLAR_ELI_UTF8_REQUIRED") from exc
    _need("\x00" not in text and "\ufffd" not in text, "MALFORMED_TEXT")
    upper = text.upper()
    _need("<!ENTITY" not in upper, "ENTITY_FORBIDDEN")
    # ElementTree does not retrieve external DTDs. Reject every declaration
    # except the one exact XHTML external declaration observed in these sources,
    # and reject internal subsets and XML declarations with alternate encodings.
    if "<!DOCTYPE" in upper:
        _need(xhtml and upper.count("<!DOCTYPE") == 1 and _DTD in text, "DTD_FORBIDDEN")
    enc = re.match(r'\s*<\?xml\b[^?]*\bencoding\s*=\s*["\']([^"\']+)["\']', text, re.I)
    _need(enc is None or enc.group(1).lower() == "utf-8", "UTF8_REQUIRED")
    try:
        parser = ET.XMLParser(target=_LimitedTree())
        root = ET.fromstring(text, parser=parser)
    except ET.ParseError as exc:
        raise ValueError("CELLAR_ELI_XML_INVALID") from exc
    _need(root.tag == (_XHTML + "html" if xhtml else "NOTICE"), "ROOT_MISMATCH")
    if not xhtml:
        _need(root.get("decoding") == "eng" and root.get("type") == "tree", "NOTICE_TYPE")
    return root


def _one(items: list[ET.Element], reason: str) -> ET.Element:
    _need(len(items) == 1, reason)
    return items[0]


def _values(node: ET.Element, path: str) -> list[str]:
    return [str(v.text or "").strip() for v in node.findall(path)]


def _raw_id(node: ET.Element) -> str:
    ids = _values(node, "./URI/IDENTIFIER")
    _need(len(ids) == 1 and 0 < len(ids[0]) < 160, "NOTICE_IDENTITY")
    return ids[0]


def _exact_https(uri: str, *, notice: bool) -> str:
    _need(isinstance(uri, str) and 0 < len(uri) <= 512, "URI")
    u = urlsplit(uri)
    _need(u.scheme == "https" and u.netloc == "publications.europa.eu" and not u.fragment, "URI")
    _need(u.query == ("decoding=en" if notice else ""), "URI")
    _need(uri == "https://publications.europa.eu" + u.path + ("?decoding=en" if notice else ""), "URI")
    return u.path


def _notice_uri_id(node: ET.Element, ident: str, reason: str) -> None:
    _need(_values(node, "./URI/IDENTIFIER") == [ident] and
          _values(node, "./URI/VALUE") == ["http://publications.europa.eu/resource/cellar/" + ident], reason)


def _celex_alias(node: ET.Element, ident: str, reason: str) -> None:
    alias = _one([e for e in node.findall("./SAMEAS")
                  if ident in _values(e, "./URI/IDENTIFIER")], reason)
    _need(_values(alias, "./URI/IDENTIFIER") == [ident] and
          _values(alias, "./URI/VALUE") == ["http://publications.europa.eu/resource/celex/" + ident], reason)


def _verify_manifestation(
    notice: ET.Element, work: ET.Element, *, work_id: str, edition: str,
    expression_number: str, manifestation_number: str, path: str,
) -> None:
    expression_id = f"{work_id}.{expression_number}"
    manifestation_id = f"{expression_id}.{manifestation_number}"
    expr_alias = edition + ".ENG"
    # The observed GPSR original and consolidated editions give exact CELEX
    # language aliases. Other OJ alias schemes are not qualified by this profile.
    work_expr = _one([e for e in work.findall("./WORK_HAS_EXPRESSION")
                      if _values(e, "./URI/IDENTIFIER") == [expression_id]], "NOTICE_EXPRESSION")
    _notice_uri_id(work_expr, expression_id, "NOTICE_EXPRESSION_URI")
    _celex_alias(work_expr, expr_alias, "NOTICE_LANGUAGE")
    expr = _one([e for e in notice.findall("./EXPRESSION")
                 if _values(e, "./URI/IDENTIFIER") == [expression_id]], "NOTICE_EXPRESSION")
    _notice_uri_id(expr, expression_id, "NOTICE_EXPRESSION_URI")
    _celex_alias(expr, expr_alias, "NOTICE_LANGUAGE")
    manifested = _one([e for e in expr.findall("./EXPRESSION_MANIFESTED_BY_MANIFESTATION")
                       if _values(e, "./URI/IDENTIFIER") == [manifestation_id]], "NOTICE_MANIFESTATION")
    _notice_uri_id(manifested, manifestation_id, "NOTICE_MANIFESTATION_URI")
    _celex_alias(manifested, expr_alias + ".xhtml", "NOTICE_XHTML")
    manifest = _one([e for e in notice.findall("./MANIFESTATION")
                     if _values(e, "./URI/IDENTIFIER") == [manifestation_id]], "NOTICE_MANIFESTATION")
    _notice_uri_id(manifest, manifestation_id, "NOTICE_MANIFESTATION_URI")
    _celex_alias(manifest, expr_alias + ".xhtml", "NOTICE_XHTML")
    item_uri = "http://publications.europa.eu" + path
    item = _one([e for e in manifest.findall("./MANIFESTATION_HAS_ITEM")
                 if item_uri in _values(e, "./URI/VALUE")], "NOTICE_ITEM")
    _need(_values(item, "./URI/VALUE") == [item_uri] and
          _values(item, "./URI/IDENTIFIER") == [manifestation_id + ":DOC_1"], "NOTICE_ITEM_ID")
    belongs = _one(item.findall("./ITEM_BELONGS_TO_MANIFESTATION"), "NOTICE_ITEM_MANIFESTATION")
    _notice_uri_id(belongs, manifestation_id, "NOTICE_ITEM_MANIFESTATION")


def _notice_binding(root: ET.Element, binding: CellarEliBinding, edition_notice: ET.Element | None) -> tuple[str, str, str]:
    work_match = _WORK.fullmatch(binding.work_celex)
    _need(work_match is not None and binding.language == "ENG", "UNSUPPORTED_WORK")
    year, number = work_match.groups()
    work_key = f"eli:reg/{year}/{int(number)}"
    work = _one(root.findall("./WORK"), "NOTICE_WORK")
    _need(_values(work, "./ID_CELEX/VALUE") == [binding.work_celex], "FOREIGN_WORK")
    base_id = _raw_id(work)
    _need(re.fullmatch(_UUID, base_id) is not None, "NOTICE_WORK_ID")
    base_uri = "http://publications.europa.eu/resource/cellar/" + base_id
    _need(_values(work, "./URI/VALUE") == [base_uri], "NOTICE_WORK_ID")
    same = _values(work, "./SAMEAS/URI/VALUE")
    base_eli = f"http://publications.europa.eu/resource/eli/reg/{year}/{int(number)}"
    _need(same.count(base_eli + "/oj") == 1 and
          same.count("http://publications.europa.eu/resource/celex/" + binding.work_celex) == 1, "NOTICE_WORK_ALIAS")
    _celex_alias(work, binding.work_celex, "NOTICE_WORK_ALIAS")
    _need(_exact_https(binding.notice_uri, notice=True) == "/resource/cellar/" + base_id + "/xml/tree", "NOTICE_URI")
    path = _exact_https(binding.source_uri, notice=False)
    leaf = _LEAF.fullmatch(path)
    _need(leaf is not None, "LEAF_URI")
    leaf_work, expression_number, manifestation_number = leaf.groups()
    if binding.edition_celex == binding.work_celex:
        _need(leaf_work == base_id, "FOREIGN_LEAF")
        _need(edition_notice is None and binding.edition_notice_uri is None and
              binding.edition_notice_sha256 is None, "UNEXPECTED_EDITION_NOTICE")
        _verify_manifestation(root, work, work_id=base_id, edition=binding.work_celex,
                              expression_number=expression_number, manifestation_number=manifestation_number, path=path)
        return work_key, "OJ_ORIGINAL", "NOTICE_EXPRESSION_MANIFESTATION_ITEM"

    edition = re.fullmatch(r"0" + re.escape(binding.work_celex[1:]) + r"-(\d{8})", binding.edition_celex)
    _need(edition is not None, "UNSUPPORTED_EDITION")
    try:
        date = datetime.strptime(edition.group(1), "%Y%m%d").date()
    except ValueError as exc:
        raise ValueError("CELLAR_ELI_EDITION_DATE") from exc
    relation = _one([
        e for e in work.findall("./RESOURCE_LEGAL_CONSOLIDATED_BY_ACT_CONSOLIDATED")
        if binding.edition_celex in _values(e, "./SAMEAS/URI/IDENTIFIER")
    ], "NOTICE_CONSOLIDATION")
    cons_id = _raw_id(relation)
    _need(cons_id != base_id and re.fullmatch(_UUID, cons_id) is not None and leaf_work == cons_id, "FOREIGN_LEAF")
    _need(_values(relation, "./URI/VALUE") == ["http://publications.europa.eu/resource/cellar/" + cons_id], "NOTICE_CONSOLIDATION")
    cons_alias = _values(relation, "./SAMEAS/URI/VALUE")
    _need(cons_alias.count(base_eli + "/" + date.isoformat()) == 1 and
          cons_alias.count("http://publications.europa.eu/resource/celex/" + binding.edition_celex) == 1, "NOTICE_CONSOLIDATION")
    _celex_alias(relation, binding.edition_celex, "NOTICE_CONSOLIDATION")
    _need(edition_notice is not None and binding.edition_notice_uri is not None, "EDITION_NOTICE_REQUIRED")
    _need(_exact_https(binding.edition_notice_uri, notice=True) == "/resource/cellar/" + cons_id + "/xml/tree",
          "EDITION_NOTICE_URI")
    own = _one(edition_notice.findall("./WORK"), "EDITION_NOTICE_WORK")
    _need(_values(own, "./ID_CELEX/VALUE") == [binding.edition_celex] and _raw_id(own) == cons_id
          and _values(own, "./URI/VALUE") == ["http://publications.europa.eu/resource/cellar/" + cons_id],
          "EDITION_NOTICE_WORK")
    own_alias = _values(own, "./SAMEAS/URI/VALUE")
    _need(own_alias.count(base_eli + "/" + date.isoformat()) == 1 and
          own_alias.count("http://publications.europa.eu/resource/celex/" + binding.edition_celex) == 1,
          "EDITION_NOTICE_ALIAS")
    _celex_alias(own, binding.edition_celex, "EDITION_NOTICE_ALIAS")
    _verify_manifestation(edition_notice, own, work_id=cons_id, edition=binding.edition_celex,
                          expression_number=expression_number, manifestation_number=manifestation_number, path=path)
    # A fully bound consolidated manifestation remains a reference edition;
    # neither its date nor its existence grants OJ enactment/authority.
    return work_key, "CONSOLIDATED_REFERENCE", "NOTICE_CONSOLIDATION_EXPRESSION_MANIFESTATION_ITEM"


def _local_html(node: ET.Element) -> str:
    def clone(item: ET.Element) -> ET.Element:
        _need(isinstance(item.tag, str) and item.tag.startswith(_XHTML), "FOREIGN_MARKUP")
        local = item.tag.removeprefix(_XHTML)
        _need(local not in {"img", "object", "embed", "iframe", "svg", "math"}, "NON_TEXT_ARTICLE")
        c = ET.Element(local)
        c.text = item.text
        c.tail = item.tail
        for child in item:
            c.append(clone(child))
        return c
    return normalize_legal_html(ET.tostring(clone(node), encoding="unicode"))


def _classes(node: ET.Element) -> set[str]:
    return set((node.get("class") or "").split())


def _text(node: ET.Element) -> str:
    return " ".join("".join(node.itertext()).split())


def normalize_cellar_eli(
    raw: bytes, notice_raw: bytes, *, binding: CellarEliBinding,
    edition_notice_raw: bytes | None = None,
) -> CellarEliDocument:
    _need(isinstance(binding, CellarEliBinding), "BINDING")
    _need(isinstance(raw, bytes) and isinstance(notice_raw, bytes) and 0 < len(raw) <= MAX_XHTML_BYTES
          and 0 < len(notice_raw) <= MAX_NOTICE_BYTES, "BYTE_BUDGET")
    _need(_SHA.fullmatch(binding.raw_sha256) is not None and
          _SHA.fullmatch(binding.notice_sha256) is not None, "HASH")
    _need(hashlib.sha256(raw).hexdigest() == binding.raw_sha256 and
          hashlib.sha256(notice_raw).hexdigest() == binding.notice_sha256, "HASH_MISMATCH")
    notice = _parse(notice_raw, xhtml=False)
    root = _parse(raw, xhtml=True)
    edition_notice = None
    if edition_notice_raw is not None:
        _need(isinstance(edition_notice_raw, bytes) and len(edition_notice_raw) <= MAX_NOTICE_BYTES, "BYTE_BUDGET")
        _need(isinstance(binding.edition_notice_sha256, str) and _SHA.fullmatch(binding.edition_notice_sha256) is not None
              and hashlib.sha256(edition_notice_raw).hexdigest() == binding.edition_notice_sha256, "EDITION_NOTICE_HASH_MISMATCH")
        edition_notice = _parse(edition_notice_raw, xhtml=False)
    key, edition_kind, manifestation_basis = _notice_binding(notice, binding, edition_notice)
    year, number = _WORK.fullmatch(binding.work_celex).groups()
    work_title = f"REGULATION (EU) {year}/{int(number)} "
    heading_class = "oj-doc-ti" if edition_kind == "OJ_ORIGINAL" else "title-doc-first"
    titles = [_text(e) for e in root.iter(_XHTML + "p") if heading_class in _classes(e)
              and _text(e).startswith("REGULATION (EU) ")]
    _need(bool(titles) and all(t.startswith(work_title) for t in titles), "FOREIGN_DOCUMENT")
    if edition_kind == "CONSOLIDATED_REFERENCE":
        date = datetime.strptime(binding.edition_celex[-8:], "%Y%m%d").date()
        title = _one(root.findall("./" + _XHTML + "head/" + _XHTML + "title"), "EDITION_TITLE")
        _need(_text(title) == f"Consolidated TEXT: {binding.work_celex} — EN — {date:%d.%m.%Y}", "EDITION_TITLE")
    parent = {child: p for p in root.iter() for child in p}
    candidates = [e for e in root.iter() if _ID.fullmatch(e.get("id", ""))]
    _need(0 < len(candidates) <= MAX_ARTICLES, "ARTICLE_COUNT")
    ids = [e.get("id") for e in candidates]
    _need(len(set(ids)) == len(ids), "DUPLICATE_ARTICLE_ID")
    candidate_set = set(candidates)
    headings = [e for e in root.iter(_XHTML + "p") if _classes(e) & _ARTICLE_CLASSES]
    _need(len(headings) == len(candidates) and all(parent.get(e) in candidate_set for e in headings), "MISSING_ARTICLE_ID")
    expected_class = "oj-ti-art" if edition_kind == "OJ_ORIGINAL" else "title-article-norm"
    anchors = []
    aggregate = 0
    for node in candidates:
        ident = node.get("id")
        ordinal = _ID.fullmatch(ident).group(1)
        _need(node.tag == _XHTML + "div" and "eli-subdivision" in _classes(node), "ARTICLE_CONTAINER")
        ancestor = parent.get(node)
        while ancestor is not None:
            _need(ancestor not in candidate_set, "NESTED_ARTICLE")
            ancestor = parent.get(ancestor)
        head = _one([e for e in node if e.tag == _XHTML + "p" and _classes(e) & _ARTICLE_CLASSES], "ARTICLE_HEADING")
        _need(expected_class in _classes(head) and _text(head) == "Article " + ordinal, "ARTICLE_HEADING")
        title_nodes = [e for e in node if "eli-title" in _classes(e)]
        _need(len(title_nodes) <= 1, "ARTICLE_TITLE")
        title = normalize_legal_text(_text(title_nodes[0])) if title_nodes else None
        body = [e for e in node if e is not head and e not in title_nodes and "modref" not in _classes(e)]
        _need(any(_text(e) for e in body), "EMPTY_ARTICLE_BODY")
        # Preserve the source-visible text conservatively, including editorial
        # marker text. A reviewer must decide which changes are normative.
        text = _local_html(node)
        byte_count = len(text.encode("utf-8"))
        aggregate += byte_count + len(key.encode("utf-8")) + len(ident.encode("utf-8")) + 2
        _need(0 < byte_count <= MAX_ARTICLE_TEXT_BYTES and aggregate <= MAX_DERIVED_TEXT_BYTES, "DERIVED_BUDGET")
        anchors.append(_section(stable_locator=f"{key}#{ident}", section_type="article",
                                ordinal=ordinal, title=title, text=text,
                                anchor={"profile": CELLAR_ELI_PROFILE, "work_celex": binding.work_celex,
                                        "edition_celex": binding.edition_celex, "edition_kind": edition_kind,
                                        "manifestation_basis": manifestation_basis, "xml_id": ident,
                                        "raw_sha256": binding.raw_sha256, "notice_sha256": binding.notice_sha256,
                                        "source_uri": binding.source_uri, "notice_uri": binding.notice_uri,
                                        "language": binding.language, "edition_notice_uri": binding.edition_notice_uri,
                                        "edition_notice_sha256": binding.edition_notice_sha256}))
    normalized = "\n".join(f"{a.stable_locator}\n{a.text}" for a in anchors)
    _need(len(normalized.encode("utf-8")) <= MAX_DERIVED_TEXT_BYTES, "DERIVED_BUDGET")
    return CellarEliDocument(tuple(anchors), normalized, edition_kind, manifestation_basis, key)

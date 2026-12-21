"""Adapt a version-locked, curated source pack to native source and evidence contracts."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from contracts.evidence_location import SourceIdentity
from contracts.ma_due_diligence import pin, question_basis
from plugins.financial_documents.adapters.base import reported_units
from semantier.knowledge_feature_packs.canonical_source_ir_native_adapter import adapt_text_bytes
from semantier.knowledge_feature_packs.evidence_resolver import resolve_pinned_quote
from semantier.knowledge_feature_packs.evidence_selector_builder import (
    build_evidence_selector,
    evidence_ref_for_block,
)

# Source package revision, checked independently of manifest and UI inventory.
PACK = "sha256:c34356f6b4a130bc351a7cc815d710a140b04fbda64522868c26d7c6ce166aa2"
PACK_TIME = datetime.fromisoformat("2026-12-20T19:31:50Z")


def load_pack(root: Path) -> dict:
    """The application adapter supplies its installed plugin root. No request paths."""
    pack = {}
    for name in ("controls", "issuers", "rules", "sources", "room"):
        path = root / f"{name}.json"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 256_000:
            raise ValueError("PACK_SOURCE_UNAVAILABLE")
        pack[name] = json.loads(path.read_bytes())
    if pin(pack) != PACK:
        raise ValueError("PACK_DIGEST_MISMATCH")
    return pack


def _source(
    *,
    organization_id,
    workspace_id,
    entity,
    key,
    title,
    authority,
    date,
    locator,
    note,
    spans,
    url=None,
    upstream=None,
    version=None,
):
    """Pin exact prepared excerpts. An upstream capture hash, where available, is separate."""
    selected = dict(
        entity=entity,
        key=key,
        date=date,
        version=version,
        locator=locator,
        spans=spans,
        url=url,
        upstream=upstream,
        note=note,
    )
    digest = pin(selected)
    source_id = "ma-source:" + digest[7:]
    data = "\n".join(f"{where}\n{text}" for where, text in spans).encode()
    identity = SourceIdentity(
        schema_version="semantier.source_identity.v1",
        source_identity_ref=source_id,
        organization_id=organization_id,
        workspace_id=workspace_id,
        source_hash="sha256:" + sha256(data).hexdigest(),
        media_type="text/plain",
        original_name=key,
        artifact_ref="ma-excerpt:" + digest[7:],
        source_version=version or date,
        supersedes_source_identity_ref=None,
        created_at=PACK_TIME,
    )
    document = adapt_text_bytes(data, source_identity_ref=source_id)
    (block,) = document.blocks
    selector = build_evidence_selector(document, block)
    fragments, offset = [], 0
    for where, text in spans:
        start = offset + len(where) + 1
        end = start + len(text)
        excerpt = selector.model_copy(
            update={
                "exact_quote": text,
                "normalized_quote": " ".join(text.split()).casefold(),
                "structural_path": ["document", str(start), str(end)],
            }
        )
        ref = evidence_ref_for_block(
            document, block, source_identity=identity, selector=excerpt, created_at=PACK_TIME
        )
        ref.provenance.update(start_offset=start, end_offset=end)
        if resolve_pinned_quote(ref, document, quote=text, source_hash=identity.source_hash) is None:
            raise ValueError("SOURCE_SPAN_MISMATCH")
        fragments.append(dict(locator=where, text=text, evidence_ref=ref.evidence_ref, start=start, end=end))
        offset = end + 1
    return dict(
        id=key,
        title=title,
        authority=authority,
        date=date,
        locator=locator,
        note=note,
        pin=digest,
        entity=entity,
        version=version or date,
        upstream=upstream,
        url=url,
        source_hash=identity.source_hash,
        spans=fragments,
    )


def issuer_sources(issuer: dict, **scope) -> tuple[dict[str, int], dict]:
    """Extract reported units from individually identified issuer table cells."""
    account = issuer["accounts"]
    money, spans = {}, []
    for field, (location, row, expression) in account["cells"].items():
        money[field] = reported_units(expression, scale=issuer["scale"], dash_is_zero=field == "current_debt")
        spans.append(
            [
                f"{location} · {row} · {issuer['period']} · {issuer['currency']} × {issuer['scale']}",
                expression,
            ]
        )
    if "debt" not in money:
        money["debt"] = money["long_debt"] + money["current_debt"] + money.get("paper", 0)
    sources = {}
    for key in ("identity", "business", "accounts"):
        if key not in issuer:
            continue
        src = issuer[key]
        sources[key] = _source(
            **scope,
            entity=issuer["identifier"],
            key=key,
            title=src["title"],
            date=src.get("date", issuer["period"]),
            authority=(
                ["Issuer · selected cells", "发行人 · 表格原值"]
                if key == "accounts"
                else ["Issuer · summary", "发行人 · 摘要"]
            ),
            url=src["url"],
            locator=src["locator"],
            note=src["note"],
            spans=spans if key == "accounts" else [[src["locator"], src["note"]]],
        )
    return money, sources


def rule_sources(bundle: dict, **scope) -> dict:
    result = {}
    for key, entry in bundle["sources"].items():
        public = key != "mandate"
        result[key] = _source(
            **scope,
            entity="common",
            key=key,
            title=entry["title"],
            date=entry["date"],
            authority=(
                ["Official text · summary", "官方文本 · 摘要"]
                if public
                else ["Illustrative limits", "假设限制"]
            ),
            version=entry["version"],
            locator=entry["version"],
            url=entry.get("url"),
            note=(
                ["Verify the cited version and intervening changes.", "请核实所引用的版本及其后续变更。"]
                if public
                else ["Hypothetical policy. No activation.", "假设政策，未激活。"]
            ),
            upstream={k: entry[k] for k in ("sha256", "bytes", "captured")} if public else None,
            spans=entry["spans"],
        )
    return result


def _route_document(doc: dict, routes: dict) -> dict:
    """Use the ordered intake tags. An unresolved rank is never an assignment."""
    kind = doc["type"]
    candidates = doc.get("possible", [kind] if kind else [])
    selected = (
        kind
        if (
            kind in candidates
            and kind in routes
            and not doc.get("inaccessible")
            and doc["spans"]
            and doc["scope"] != "unresolved"
        )
        else None
    )
    question, specialty, section = routes[selected] if selected else (None, None, "coverage")
    return dict(
        id=doc["id"],
        ranked_types=candidates,
        selected=selected,
        scope=doc["scope"],
        entities=doc["entities"],
        question=question,
        specialty=specialty,
        section=section,
        date=doc["date"],
        unreadable_pages=doc.get("unreadable_pages", []),
        inaccessible=bool(doc.get("inaccessible")),
    )


def room_evidence(
    room: dict, entity: str, version: str, *, as_of: str = "9999-12-31", **scope
) -> tuple[dict, dict]:
    """Resolve the contract and its exceptions for the selected entity and effective date."""
    documents = room["documents"]
    coverage = {
        "inaccessible": sum(bool(d.get("inaccessible")) for d in documents),
        "unreadable_pages": sum(len(d.get("unreadable_pages", [])) for d in documents),
        "ambiguous": sum(d["type"] is None for d in documents),
        "unresolved": sum(d["scope"] == "unresolved" for d in documents),
        "group": sum(d["scope"] == "group" for d in documents),
    }
    visible = [
        doc
        for doc in documents
        if (doc["scope"] != "named" or entity in doc["entities"])
        and (doc["type"] != "amendment" or version != "base")
    ]
    routing = [_route_document(doc, room["routes"]) for doc in visible]
    named = [(doc, route) for doc, route in zip(visible, routing, strict=True) if route["scope"] == "named"]
    agreements = [doc for doc, route in named if route["selected"] == "agreement" and doc["date"] <= as_of]
    sources, support, missing = {}, [], []
    title = ["Consent terms · hypothetical", "同意条款 · 假设材料"]

    def add(key, doc, signed=True):
        source = _source(
            **scope,
            entity=entity,
            key=key,
            title=title
            if key == "contract"
            else (["Original agreement", "原协议"] if signed else ["Unsigned draft", "未签署草案"]),
            authority=["Hypothetical · signed", "假设材料 · 已签署"]
            if signed
            else ["Hypothetical · draft", "假设材料 · 草案"],
            date=doc["date"],
            version=doc["id"] + ("-signed" if signed else "-draft"),
            locator=doc["spans"][0][0],
            spans=doc["spans"],
            note=["Fictional clauses. No claim about a real company.", "虚构条款，不反映真实企业的合同。"],
        )
        sources[key] = source
        return [span["evidence_ref"] for span in source["spans"]]

    outcome = "unreadable" if any(route["unreadable_pages"] for _, route in named) else "absent_after_search"
    proposal = ["No readable agreement for this entity in this room.", "在本资料室中未找到该实体的可读协议。"]
    reason = ["Request an entity-specific signed agreement.", "请索取对应实体的已签署协议。"]
    if not agreements and any(r["selected"] == "agreement" for _, r in named):
        outcome = "not_applicable"
        proposal = ["These terms had not taken effect on the selected date.", "所选日期早于条款生效日。"]
        reason = ["Obtain the terms in force on that date.", "请索取当日有效的条款。"]
    if len(agreements) == 1:
        (original,) = agreements
        changes = [
            doc
            for doc, route in named
            if route["selected"] == "amendment" and doc.get("supersedes") == original["id"]
        ]
        effective = [doc for doc in changes if version == "signed" and doc["date"] <= as_of]
        if len(effective) > 1:
            outcome = "conflict"
        elif effective:
            (amendment,) = effective
            support = add("contract", amendment) + add("original", original)[1:]
            missing.append(amendment["needs"])
            outcome = "absent_after_search"
            proposal = [
                "Consent now depends on the listed assets. Schedule A is missing.",
                "同意要求现取决于列明的资产，缺少附表 A。",
            ]
            reason = [
                "Recheck consent, timing and integration. This room contains no Schedule A.",
                "需重审同意条件、时间与整合假设。在本资料室中未找到附表 A。",
            ]
        else:
            support = add("contract", original)
            outcome = "unreviewed"
            proposal = [
                "An external transfer of control appears to require written consent.",
                "向外部买方转让控制权可能需要书面同意。",
            ]
            reason = ["Review the clause and its exception together.", "请同时审阅条款及其例外。"]
            if changes and version == "draft":
                add("draft", changes[0], signed=False)
                reason = [
                    "The unsigned amendment leaves the agreement in force.",
                    "未签署的修订不替代原协议。",
                ]
            elif changes:
                add("pending", changes[0])
                sources["pending"]["title"] = ["Future amendment", "待生效修订"]
                reason = [
                    "The signed amendment takes effect after this transaction.",
                    "已签署的修订在本次交易之后生效。",
                ]
        # Both agreements require an exception on another page. Even an
        # exact quote from the operative page alone cannot resolve scope.
        if len(original["spans"]) < 2 or original.get("unreadable_pages"):
            missing.append("exception")
            outcome = "unreadable" if original.get("unreadable_pages") else "absent_after_search"
            proposal = ["The exception is unavailable.", "例外条款缺失。"]
            reason = ["Recover the signed exception page.", "请补全含例外条款的已签署页面。"]
    elif len(agreements) > 1:
        outcome = "conflict"
    if outcome == "conflict":
        proposal = ["Multiple versions could apply.", "存在多个可能适用的版本。"]
        reason = ["Confirm which signed version governs.", "请确认有效的已签署版本。"]
    # Unrelated documents, future clauses and drafts do not reopen a review.
    checks = dict(
        location="exact" if support else "unresolved",
        meaning="partial" if missing else "inferred" if support else "unresolved",
        adequacy=outcome,
    )
    basis = question_basis(entity, room["question"], support, missing, checks, room["routes"]["agreement"])
    return dict(
        question=room["question"],
        proposal=proposal,
        reason=reason,
        basis=basis,
        status="open",
        source="contract" if sources else "identity",
        adequacy=outcome,
        support=support,
        can_review=outcome == "unreviewed",
        missing=missing,
        coverage=coverage,
        route=room["routes"]["agreement"],
        routing=routing,
        checks=checks,
        derivation=checks["meaning"],
        review=None,
    ), sources

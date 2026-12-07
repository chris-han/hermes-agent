"""Exact-source advisory provenance for the reviewed 2017 Tender Law capture."""

from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import re

from agents.wingman_review_output import TENDER_MVL_REVIEW_PROFILE, TENDER_MVL_REVIEW_MAX_TOKENS
from eos.authority_validation import (
    EXPERIMENTAL_TENDER_CAPTURE_SHA256,
    EXPERIMENTAL_TENDER_SOURCE,
    EXPERIMENTAL_TENDER_SOURCE_PROFILE as EXPERIMENTAL_SOURCE_PROFILE,
    EXPERIMENTAL_TENDER_VERSION_STATE,
    experimental_tender_source_selected,
)
from eos.artifact_hashing import content_hash
from prompts.loader import load_repo_prompt
from services.tender_wingman_judge import _resolve_passages, assess_tender_candidate

_PROFILE = "cn_tender_law_2017_source_review.v1"
SOURCE_SHA256 = EXPERIMENTAL_TENDER_CAPTURE_SHA256
SOURCE_URI = "https://zjw.sh.gov.cn/cmsres/65/65a15d30d0474079be69ebe65e081a34/c8cc9a32ac38c09df0a4a7790864c69e.pdf"
_DECISION = "sha256:3b02ee781cd04953248068dbc1175afbac7d8296d6d6372e9b0daed96de37f27"
_HIERARCHY = "sha256:76ec6d2010cafdc80133a503b0bdcd2c6894a0ca95b6c868da8dcc99081a068a"
_OFFICIAL_STATUS = "sha256:ad45a4447c1842e1901592ce4fb788cd4df90d3b111d6e090df4e5dedfd2256e"
_DIMENSION_SOURCES = {"source_authority": _DECISION, "effectivity": _DECISION, "precedence": _HIERARCHY}
_EXPERIMENTAL_DIMENSION_SOURCES = {
    "source_authority": _OFFICIAL_STATUS, "effectivity": _OFFICIAL_STATUS, "precedence": _HIERARCHY,
}
_PDF_LEGAL_HEADING = re.compile(r"^[ \t]*(第[一二三四五六七八九十百零〇\d]+[条章])", re.M)


def _with_article33_native_anchor(section, *, document, artifact):
    """Bind the reviewed section to the unique original text occurrence in the native PDF."""
    from eos.legal_text_normalization import generate_legal_section_anchors
    from semantier.knowledge_feature_packs.canonical_source_ir_adapter import resolve_unique_mapping

    matches = []
    for block in document.blocks:
        if not isinstance(block.content, str):
            continue
        headings = list(_PDF_LEGAL_HEADING.finditer(block.content))
        for index, heading in enumerate(headings):
            if heading[1] != "第三十三条":
                continue
            end = headings[index + 1].start() if index + 1 < len(headings) else len(block.content)
            start = heading.start(1)
            quote = block.content[start:end].rstrip()
            articles = [item for item in generate_legal_section_anchors(quote) if item.section_type == "article"]
            if len(articles) == 1 and articles[0].text == section.text:
                locator = resolve_unique_mapping(document, block.block_id)
                matches.append((locator, start, quote))
    if len(matches) != 1 or not matches[0][0].native_id:
        raise ValueError("unique original Article 33 native anchor required")
    locator, start, quote = matches[0]
    return replace(section, anchor={
        **section.anchor,
        "source_sha256": locator.source_hash,
        "source_version_id": artifact["version_id"],
        "source_artifact_id": artifact["artifact_id"],
        "source_artifact_hash": artifact["content_hash"],
        "native_locator": {"native_id": locator.native_id},
        "start_offset": start,
        "end_offset": start + len(quote),
        "exact_quote": quote,
    })


def _retain_article33_projection(section, *, context, source_store, request, evidence_refs):
    """Project the reviewed article from the same prepared Workbench source."""
    from contracts.canonical_source_ir import content_hash as source_content_hash
    from contracts.evidence_location import EvidenceRef
    from semantier.knowledge_feature_packs.canonical_source_ir_adapter import persist_canonical_source_ir
    from services.law_provision_witness_service import LawProvisionWitnessService

    prepared = {}
    for payload in evidence_refs:
        ref = EvidenceRef.model_validate(payload)
        provenance = ref.provenance
        if provenance.get("source_hash") == SOURCE_SHA256:
            prepared[(ref.source_identity_ref, provenance["canonical_source_ir_ref"],
                      provenance["canonical_source_ir_hash"])] = provenance
    if len(prepared) != 1:
        return None
    (identity_ref, parent_ref, parent_hash), provenance = next(iter(prepared.items()))
    identity, document = source_store.resolve_evidence_source(
        source_identity_ref=identity_ref, canonical_source_ir_ref=parent_ref,
        canonical_source_ir_hash=parent_hash, request=request, evidence_provenance=provenance,
    )
    if (identity.organization_id, identity.workspace_id, identity.source_hash) != (
        context.organization_id, context.workspace_id, SOURCE_SHA256,
    ):
        raise PermissionError("reviewed Article 33 prepared source scope mismatch")
    projected = LawProvisionWitnessService.project_registered_article(
        document, parent_ir_hash=parent_hash, section=section,
    )
    projection_ref = persist_canonical_source_ir(
        projected, context.workspace_root, organization_id=context.organization_id,
        workspace_id=context.workspace_id,
    )
    return {
        "source_identity_ref": identity_ref,
        "section_id": section["section_id"],
        "parent_canonical_source_ir_hash": parent_hash,
        "canonical_source_ir_ref": projection_ref,
        "canonical_source_ir_hash": source_content_hash(projected.model_dump(mode="json", by_alias=True)),
    }


def _validate_source_findings(review, passages, dimension_sources):
    for stage in ("reference", "comparison"):
        findings = {item["facet"]: item for item in review[stage]["findings"]}
        for facet, source_hash in dimension_sources.items():
            finding = findings.get(facet)
            if (finding is None or finding["verdict"] != "SUPPORTED"
                    or passages.get(finding["evidence_ref"], {}).get("source_identity", {})
                    .get("sourceHash") != source_hash):
                raise ValueError(f"unsupported Tender source review dimension: {stage}.{facet}")


def _source_review_approval(report, passages, *, experimental):
    """Distinguish an experimental publication review from ordinary provenance."""
    dimensions = _EXPERIMENTAL_DIMENSION_SOURCES if experimental else _DIMENSION_SOURCES
    _validate_source_findings(report, passages, dimensions)
    reference, comparison = report["reference"], report["comparison"]
    if reference["bot_id"] != comparison["bot_id"]:
        raise ValueError("consistent delegated source reviewer required")
    if experimental and (
        not reference["bot_id"].startswith("bot_")
        or any(stage.get("context_policy") != "ISOLATED_REVIEW"
               or stage.get("wire_receipt", {}).get("max_output_tokens") != TENDER_MVL_REVIEW_MAX_TOKENS
               for stage in (reference, comparison))
    ):
        raise ValueError("isolated delegated source reviewer required")
    return EXPERIMENTAL_SOURCE_PROFILE if experimental else _PROFILE


async def verify_tender_law_2017_source_review(
    context, *, session_key, review_id, source_store, request, evidence_refs, candidate,
    retained_admissions, experimental_mvl=False, formal_reference_challenge=False,
    source_id=EXPERIMENTAL_TENDER_SOURCE,
):
    """Read protected evidence and produce provenance input for this capture only."""
    if experimental_mvl and not experimental_tender_source_selected(
        context.organization_id, context.workspace_id, source_id,
    ):
        raise PermissionError("experimental Tender source review tenant mismatch")
    if formal_reference_challenge and (
        not experimental_mvl
        or set(candidate) != {"protocol", "reference_sha256", "formal_cases"}
        or candidate["protocol"] not in {
            "article33_source_derived_formal_reference.v1",
            "article33_source_derived_formal_reference.v2",
            "article33_source_derived_formal_reference.v3",
        }
        or not isinstance(candidate["reference_sha256"], str)
        or not isinstance(candidate["formal_cases"], str)
        or not candidate["formal_cases"].strip()
        or candidate["reference_sha256"] != "sha256:" + sha256(candidate["formal_cases"].encode()).hexdigest()
    ):
        raise ValueError("exact experimental formal-reference challenge required")
    if retained_admissions == []:
        retained_admissions = None
    passages = _resolve_passages(context, source_store, evidence_refs, request)
    if not any(item["source_identity"]["sourceHash"] == SOURCE_SHA256 for item in passages.values()):
        raise ValueError("2017 Tender Law official source capture required")
    scope = {"purpose": "Tender source and selected-rule advisory review"}
    if experimental_mvl:
        scope["review_profile"] = TENDER_MVL_REVIEW_PROFILE
    if formal_reference_challenge:
        scope["purpose"] = load_repo_prompt(
            "tender/article33_formal_reference_challenge_v1.md", allowed_namespace="tender",
        ).text.strip()
    elif experimental_mvl:
        scope["purpose"] = load_repo_prompt(
            "tender/wingman_statutory_classification_v1.md", allowed_namespace="tender",
        ).text.strip()
    report = await assess_tender_candidate(
        context, session_key=session_key, review_id=review_id, source_store=source_store,
        request=request, evidence_refs=evidence_refs, candidate=candidate,
        scope=scope,
        citation_mode="structured_source_span_v3" if experimental_mvl else "source_span",
        retained_admissions=retained_admissions,
        formal_reference_protocol=int(candidate["protocol"][-1]) if formal_reference_challenge else None,
    )
    if formal_reference_challenge:
        return {
            "scope": "EXPERIMENTAL_FORMAL_REFERENCE_CHALLENGE",
            "reference_sha256": candidate["reference_sha256"],
            "review_hash": "sha256:" + content_hash(report),
            "review": report,
        }
    profile = _source_review_approval(report, passages, experimental=experimental_mvl)
    comparison = report["comparison"]
    provenance = {
        "source_type": profile, "source_ref": SOURCE_URI, "source_hash": SOURCE_SHA256,
        "prepared_by": "user:" + context.user_id, "approved_by": comparison["bot_id"],
        "approved_at": datetime.now(timezone.utc).isoformat(), "reviewer_kind": "delegated_ai",
        "organization_id": context.organization_id, "workspace_id": context.workspace_id,
        "review_hash": "sha256:" + content_hash(report), "review": report,
        "source_review_dimensions": dict(
            _EXPERIMENTAL_DIMENSION_SOURCES if experimental_mvl else _DIMENSION_SOURCES
        ),
    }
    if experimental_mvl:
        provenance["decision"] = "SIMULATED_APPROVAL"
    return provenance


async def register_reviewed_tender_law_2017(
    context, *, legal_store, source_id, original_pdf, retrieved_at, experimental_mvl=False,
    formal_reference_challenge=False, **review_inputs,
):
    """Register the pinned edition through Legal Corpus with owner-verified provenance."""
    import hashlib
    import json
    import pymupdf

    from eos.authority_validation import parse_aware_iso
    from eos.legal_text_normalization import (
        generate_legal_section_anchors,
        normalize_authoritative_pdf_pages,
    )

    if not context.authenticated or context.member_role not in {"owner", "admin"}:
        raise PermissionError("signed tenant source registration authority required")
    if experimental_mvl and not experimental_tender_source_selected(
        context.organization_id, context.workspace_id, source_id,
    ):
        raise PermissionError("experimental Tender source registration scope mismatch")
    source = legal_store.get_source(source_id)
    if (source["organization_id"] != context.organization_id
            or source["workspace_id"] != context.workspace_id
            or source["canonical_title"] != "中华人民共和国招标投标法"
            or source["jurisdiction"] != "CN"):
        raise ValueError("exact scoped Tender Law source required")
    if "sha256:" + hashlib.sha256(original_pdf).hexdigest() != SOURCE_SHA256:
        raise ValueError("2017 Tender Law original capture hash mismatch")
    with pymupdf.open(stream=original_pdf, filetype="pdf") as document:
        text, _ = normalize_authoritative_pdf_pages([{"text": page.get_text()} for page in document])
    text = re.sub(
        r"^第[一二三四五六]章[^\n]*(?:\n(?:总\s*则|招\s*标|投\s*标|开标、评标和中标|法律责任|附\s*则))?$",
        "", text, flags=re.M,
    )
    sections = generate_legal_section_anchors(text)
    articles = [section for section in sections if section.section_type == "article"]
    if len(articles) != 68 or "低于成本的报价竞标" not in "".join(articles[32].text.split()):
        raise ValueError("exact complete Tender Law edition extraction required")
    parse_aware_iso(retrieved_at, field="retrieved_at")
    provenance = await verify_tender_law_2017_source_review(
        context, experimental_mvl=experimental_mvl, source_id=source_id,
        formal_reference_challenge=formal_reference_challenge, **review_inputs,
    )
    if formal_reference_challenge:
        return {"formal_reference_challenge": provenance}
    version_identity = "2017年修正"
    effective_from = "2017-12-27T16:00:00Z"
    try:
        version = legal_store.create_source_version(
            source_id=source_id, version_identity=version_identity, source_hash=SOURCE_SHA256,
            normalized_hash="sha256:" + hashlib.sha256(text.encode()).hexdigest(),
            effective_from=effective_from, source_provenance=provenance,
            lifecycle_state=EXPERIMENTAL_TENDER_VERSION_STATE if experimental_mvl else "REGISTERED",
            allow_experimental_review=experimental_mvl,
        )
    except ValueError as exc:
        if str(exc) != "duplicate or ambiguous legal source version":
            raise
        version = legal_store.get_source_version(
            source_id=source_id, version_identity=version_identity, content_hash=SOURCE_SHA256,
        )
        inventory = legal_store.list_inventory(organization_id=context.organization_id)
        current = next(item for item in inventory["versions"] if item["version_id"] == version.version_id)
        existing = json.loads(current["source_provenance_json"])
        if (existing.get("source_type"), existing.get("review_hash"), current["effective_from"]) != (
            provenance["source_type"], provenance["review_hash"], effective_from,
        ):
            raise ValueError("existing Tender Law source version provenance mismatch") from exc
    artifact = legal_store.preserve_artifact(
        version_id=version.version_id, artifact_kind="official_statute_pdf", uri=SOURCE_URI,
        content=original_pdf, mime_type="application/pdf",
        storage_ref=f"legal/{version.version_id}/tender-law-2017.pdf", retrieved_at=retrieved_at,
    )
    if experimental_mvl:
        from semantier.knowledge_feature_packs.canonical_source_ir_native_adapter import adapt_pdf_bytes

        document = adapt_pdf_bytes(original_pdf, source_identity_ref=SOURCE_URI)
        article = _with_article33_native_anchor(articles[32], document=document, artifact=artifact)
        sections = [article if item.stable_locator == article.stable_locator else item for item in sections]
    section_rows = legal_store.persist_sections(
        version_id=version.version_id, sections=sections, preserve_existing=experimental_mvl,
    )
    result = {"version": version, "artifact": artifact, "sections": section_rows}
    if experimental_mvl:
        (article_row,) = (row for row in section_rows if row["stable_locator"] == article.stable_locator)
        projection = _retain_article33_projection(
            article_row, context=context, source_store=review_inputs["source_store"],
            request=review_inputs["request"], evidence_refs=review_inputs["evidence_refs"],
        )
        if projection is not None:
            result["article33_source_projection"] = projection
    return result

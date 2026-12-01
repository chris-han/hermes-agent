"""Two-stage Tender assessment over native Wingman admissions and original evidence."""

import asyncio
import json
import re

from agents.wingman_chat_context import (
    WINGMAN_REVIEW_MAX_CHARS, read_completed_scoped_wingman_review, submit_scoped_wingman_review,
)
from agents.wingman_review_output import FACETS, SOURCE_SPAN_CONTRACT, source_span_response_format
from contracts.evidence_location import EvidenceRef
from eos.artifact_hashing import canonical_json, content_hash
from prompts.loader import load_repo_prompt
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref
from semantier.knowledge_feature_packs.evidence_selector_builder import verify_version_evidence
from storage.graph_intent_brief_store import SOURCE_VERSION_IR_PREFIX

_FACETS = set(FACETS)
_FIELDS = {"facet", "claim", "verdict", "reason", "missing_dependency", "evidence_ref", "quote"}


def _resolve_passages(context, source_store, evidence_refs, request, policy_refs=()):
    passages = {}
    for raw in evidence_refs:
        evidence = EvidenceRef.model_validate(raw)
        provenance = evidence.provenance
        if (evidence.organization_id != context.organization_id
                or evidence.workspace_id != context.workspace_id
                or evidence.evidence_ref in passages):
            raise ValueError("unique in-scope Judge evidence required")
        ir_ref = provenance["canonical_source_ir_ref"]
        ir_hash = provenance["canonical_source_ir_hash"]
        identity, document = source_store.resolve_evidence_source(
            source_identity_ref=evidence.source_identity_ref, canonical_source_ir_ref=ir_ref,
            canonical_source_ir_hash=ir_hash, request=request, evidence_provenance=provenance,
        )
        if ir_ref.startswith(SOURCE_VERSION_IR_PREFIX):
            verify_version_evidence(evidence, document, identity)
        if provenance.get("source_version", identity.source_version) != identity.source_version:
            raise ValueError("Judge evidence version mismatch")
        resolved = resolve_evidence_ref(evidence, document, artifact_ref=ir_ref,
                                        selector_hash=evidence.selector_hash)
        policy = evidence.evidence_ref in policy_refs
        if (identity.organization_id != context.organization_id or identity.workspace_id != context.workspace_id
                or not identity.source_version
                or resolved.representation_hash != identity.source_hash
                or resolved.status not in {"exact", "relocated_exact"} or not resolved.matched_text):
            raise ValueError("exact versioned Judge evidence required")
        passages[evidence.evidence_ref] = {
            "source_identity": identity.model_dump(mode="json", by_alias=True),
            "source_role": "unadopted_platform_policy" if policy else "reference_for_review",
            "canonical_source_ir_ref": ir_ref,
            "canonical_source_ir_hash": ir_hash, "selector_hash": evidence.selector_hash,
            "locator": resolved.location, "text": resolved.matched_text,
        }
    if not passages:
        raise ValueError("Judge evidence is required")
    return passages


def _original_pdf_quote(text, quote):
    """Resolve CJK PDF spacing variance to a unique verbatim source span."""
    if re.search(r"[A-Za-z]", quote) or not re.search(r"[\u3400-\u9fff]", quote):
        return None
    compact_quote = "".join(quote.split())
    compact_text = "".join(text.split())
    start = compact_text.find(compact_quote)
    if start < 0 or compact_text.find(compact_quote, start + 1) >= 0:
        return None
    offsets = [offset for offset, char in enumerate(text) if not char.isspace()]
    return text[offsets[start]:offsets[start + len(compact_quote) - 1] + 1]


def _source_spans(passages):
    """Offer distinct source slices without duplicating the prompt text."""
    projected, witnesses = {}, {}
    for alias, passage in passages.items():
        text = passage["text"]
        parts = [part for part in re.split(r"(?<=[。；！？;])", text) if part]
        fragments = [part.strip() for part in parts]
        if any(not fragment or text.find(fragment, text.find(fragment) + 1) >= 0 for fragment in fragments):
            parts = [text]
        width = len(str(len(parts)))
        spans = {f"{alias}.{index:0{width}d}": part for index, part in enumerate(parts, 1)}
        projected[alias] = {key: value for key, value in passage.items() if key != "text"}
        projected[alias]["spans"] = spans
        witnesses.update({ref: part.strip() for ref, part in spans.items()})
    return projected, witnesses


def _findings(response, passages, *, witnesses=None, structured=False):
    result = json.loads(response)
    if not isinstance(result, dict) or set(result) != {"findings"} or not isinstance(result["findings"], list):
        raise ValueError("invalid Wingman review result")
    facets = set()
    fields = _FIELDS if witnesses is None else _FIELDS - {"quote"}
    for item in result["findings"]:
        if (not isinstance(item, dict) or set(item) != fields
                or any(not isinstance(value, str) for value in item.values())
                or item["facet"] not in _FACETS or not item["claim"].strip() or not item["reason"].strip()
                or item["verdict"] not in {"SUPPORTED", "CONTRADICTED", "UNRESOLVED"}):
            raise ValueError("invalid Wingman review finding")
        facets.add(item["facet"])
        if witnesses is not None:
            item["quote"] = ""
        if item["verdict"] == "UNRESOLVED":
            if not item["missing_dependency"].strip():
                raise ValueError("unresolved review requires a missing dependency")
            if not item["evidence_ref"] and not item["quote"]:
                continue
        if witnesses is not None:
            quote = witnesses.get(item["evidence_ref"])
            if not quote:
                raise ValueError("Wingman review cited an unverified source span")
            item["quote"] = quote
            continue
        passage = passages.get(item["evidence_ref"])
        quote = item["quote"]
        if not passage or not quote.strip():
            raise ValueError("Wingman review cited an unverified quote")
        text = passage["text"]
        matches = text.count(quote)
        if matches == 0 and r"\n" in quote:
            # A JSON string can carry a literal escape in place of a PDF line break.
            quote = quote.replace(r"\n", "\n")
            matches = text.count(quote)
        if matches == 0 and passage.get("locator", {}).get("page") is not None:
            quote = _original_pdf_quote(text, quote)
            matches = text.count(quote) if quote else 0
        if matches != 1:
            raise ValueError("Wingman review cited an unverified quote")
        item["quote"] = quote
    if facets != _FACETS:
        raise ValueError("Wingman review omitted a required facet")
    if structured and (tuple(item["facet"] for item in result["findings"]) != FACETS
            or any(bool(item["evidence_ref"]) == (item["verdict"] == "UNRESOLVED")
                   or (not item["missing_dependency"].strip() if item["verdict"] == "UNRESOLVED"
                       else item["missing_dependency"] != "")
                   for item in result["findings"])):
        raise ValueError("Wingman review violated the structured output contract")
    return result["findings"]


def _review_evidence(passages):
    sources = {}
    source_keys = {}
    by_alias = {}
    aliases = {}
    for ref, passage in sorted(passages.items()):
        source = {
            "source_identity": {key: passage["source_identity"][key] for key in (
                "sourceIdentityRef", "sourceVersion", "sourceHash", "originalName",
            )},
            "source_role": passage["source_role"],
            "canonical_source_ir_hash": passage["canonical_source_ir_hash"],
        }
        source_key = canonical_json(source)
        if source_key not in source_keys:
            name = f"S{len(sources) + 1}"
            source_keys[source_key] = name
            sources[name] = source
        alias = f"P{len(by_alias) + 1}"
        aliases[ref] = alias
        by_alias[alias] = {
            "source": source_keys[source_key], "text": passage["text"],
            "locator": {key: value for key, value in passage["locator"].items() if key in {
                "kind", "page", "structuralPath", "sheetName", "rowIndex", "columnIndex",
                "nativeTextOrdinal", "startOffset", "endOffset",
            }},
        }
    return sources, by_alias, aliases


def _alias_references(value, aliases):
    if isinstance(value, dict):
        return {key: _alias_references(item, aliases) for key, item in value.items()}
    if isinstance(value, list):
        return [_alias_references(item, aliases) for item in value]
    return aliases.get(value, value) if isinstance(value, str) else value


def _review_candidate(candidate, aliases):
    projected = _alias_references(candidate, aliases)
    if "rule" in projected:
        # The full rule and schema lineage are committed by candidate_hash.
        for key in ("competency_refs", "frame_hash", "ir_node_ref"):
            projected["rule"].pop(key, None)
    for definition in projected.get("fact_definitions", ()):
        definition.pop("schema_object_refs", None)
    return projected


async def assess_tender_candidate(context, *, session_key, review_id, source_store,
                                  evidence_refs, scope, candidate, request=None, policy_refs=(),
                                  citation_mode="exact_quote", retained_admissions: tuple[str, str] | None = None,
                                  formal_reference_protocol=None):
    """Return attributed advisory findings. Admission remains with the domain owner."""
    if retained_admissions is not None and (
        len(retained_admissions) != 2 or retained_admissions[0] == retained_admissions[1]
        or any(not re.fullmatch(r"[a-f0-9]{32}", ref) for ref in retained_admissions)
    ):
        raise ValueError("two distinct retained Wingman review admissions required")
    bounded_projection = citation_mode in {"structured_source_span_v3", "structured_source_span_v4"}
    structured = bounded_projection or citation_mode in {"structured_source_span", "structured_source_span_v2"}
    span_mode = structured or citation_mode == "source_span"
    if citation_mode == "structured_source_span_v4":
        prompt_name = "tender/wingman_judge_structured_span_v4.md"
    elif citation_mode == "structured_source_span_v3":
        prompt_name = "tender/wingman_judge_structured_span_v3.md"
    elif citation_mode == "structured_source_span_v2":
        prompt_name = "tender/wingman_judge_structured_span_v2.md"
    elif structured:
        prompt_name = "tender/wingman_judge_structured_span_v1.md"
    else:
        prompt_name = "tender/wingman_judge_source_span_v1.md" if span_mode else "tender/wingman_judge_v1.md"
    prompt = load_repo_prompt(prompt_name, allowed_namespace="tender")
    # Freeze the caller's inputs before either inference stage.
    candidate_json = canonical_json(candidate)
    scope_json = canonical_json(scope)
    passages = await asyncio.to_thread(_resolve_passages, context, source_store, evidence_refs, request, policy_refs)
    frozen_scope = json.loads(scope_json)
    sources, review_passages, aliases = _review_evidence(passages)
    witnesses = None
    if span_mode:
        review_passages, witnesses = _source_spans(review_passages)
    basis_json = canonical_json({"scope": frozen_scope, "sources": sources, "passages": review_passages})
    identity_fields = [context.organization_id, context.workspace_id, session_key, review_id]
    if span_mode:
        identity_fields.append(citation_mode)
    identity = content_hash(identity_fields)

    async def run(stage, payload):
        stage_prompt = prompt
        if formal_reference_protocol == 3 and stage == "REFERENCE":
            stage_prompt = load_repo_prompt(
                "tender/article33_formal_reference_source_v1.md", allowed_namespace="tender",
            )
        elif formal_reference_protocol in (2, 3) and stage == "COMPARISON":
            stage_prompt = load_repo_prompt(
                "tender/article33_formal_reference_comparison_v1.md", allowed_namespace="tender",
            )
        instruction = {"stage": stage, "data": payload}
        if structured:
            instruction["response_contract"] = SOURCE_SPAN_CONTRACT
        text = stage_prompt.text + "\n\n" + canonical_json(instruction)
        if (bounded_projection and stage == "COMPARISON"
                and len(text) > WINGMAN_REVIEW_MAX_CHARS):
            sealed = payload["sealed_reference"]
            instruction["data"] = {**payload, "sealed_reference": {
                **sealed, "findings": [{key: item[key] for key in ("facet", "verdict", "evidence_ref")}
                                       for item in sealed["findings"]],
            }}
            text = stage_prompt.text + "\n\n" + canonical_json(instruction)
            if len(text) > WINGMAN_REVIEW_MAX_CHARS:
                projected = instruction["data"]["candidate"]
                plan_hash = projected.get("plan_hash", "")
                if (plan_hash.startswith("sha256:")
                        and projected.get("plan_ref") == "compiled-rule-plan:dev-source-local:" + plan_hash[7:]):
                    # The DEV plan reference repeats the retained plan hash.
                    instruction["data"]["candidate"] = {
                        key: value for key, value in projected.items() if key != "plan_ref"
                    }
                    text = stage_prompt.text + "\n\n" + canonical_json(instruction)
            if len(text) > WINGMAN_REVIEW_MAX_CHARS:
                # The sealed reference already binds each locator to its passage.
                # Keep the same source and verbatim spans under the same aliases.
                instruction["data"]["passages"] = {
                    alias: {key: value for key, value in passage.items() if key != "locator"}
                    for alias, passage in payload["passages"].items()
                }
                text = stage_prompt.text + "\n\n" + canonical_json(instruction)
        response_format = source_span_response_format(text) if structured else None
        request_id = f"review-{identity}-{stage.lower()}"
        if retained_admissions is None:
            turn = await submit_scoped_wingman_review(
                context, session_key=session_key, request_id=request_id, text=text,
            )
        else:
            turn = await asyncio.to_thread(
                read_completed_scoped_wingman_review, context, session_key=session_key,
                admission_id=retained_admissions[0 if stage == "REFERENCE" else 1],
                request_id=request_id, text=text,
            )
        receipt = turn["receipt"]
        if receipt["status"] != "terminal" or receipt["outcome"] != "completed" or not turn["result"]:
            raise RuntimeError("Wingman review stage has no committed completion")
        result = turn["result"]["result"]
        response = result["final_response"]
        wire = result.get("winman_review_wire")
        if (not wire or wire.get("messages_hash") != content_hash([{"role": "user", "content": text}])
                or (structured and wire.get("response_format_hash") != content_hash(response_format))):
            raise ValueError("Wingman review has no matching protected wire receipt")
        return {
            "bot_id": turn["bot_id"], "context_policy": turn["context_policy"],
            "model_pin": turn["model_pin"], "native_receipt": receipt, "wire_receipt": wire,
            "prompt_sha256": stage_prompt.sha256, "input_hash": content_hash(text),
            "response_hash": content_hash(response), "usage": turn["result"]["usage"],
            "findings": _findings(response, review_passages, witnesses=witnesses, structured=structured),
        }

    reference = await run("REFERENCE", json.loads(basis_json))
    seal = content_hash({
        "admission_id": reference["native_receipt"]["admission_id"],
        "bot_id": reference["bot_id"], "model_pin": reference["model_pin"],
        "input_hash": reference["input_hash"], "response_hash": reference["response_hash"],
        "wire_receipt": reference["wire_receipt"],
    })
    # The full reference and its exact quotes remain sealed in the receipt.
    # The comparison sees the claims with their citations to the same passages.
    reference_claims = [{key: finding[key] for key in (
        "facet", "claim", "verdict", "missing_dependency", "evidence_ref",
    )} for finding in reference["findings"]]
    comparison = await run("COMPARISON", {
        **json.loads(basis_json), "sealed_reference": {"hash": seal, "findings": reference_claims},
        "candidate": _review_candidate(json.loads(candidate_json), aliases),
    })
    evidence_refs_by_alias = {alias: ref for ref, alias in aliases.items()}
    for stage in (reference, comparison):
        for finding in stage["findings"]:
            if finding["evidence_ref"]:
                alias = finding["evidence_ref"].split(".", 1)[0] if span_mode else finding["evidence_ref"]
                finding["evidence_ref"] = evidence_refs_by_alias[alias]
    return {"reviewer_role": "delegated_ai",
            "basis_hash": content_hash({"scope": frozen_scope, "passages": passages}),
            "candidate_hash": content_hash(json.loads(candidate_json)), "reference_seal": seal,
            "reference": reference, "comparison": comparison}

"""Deterministic provider view; full source/evidence remain in proposal receipts.

Only repeated location/selector envelopes and parser/source-map metadata leave
this view for general production. Exact-source schema production presents the
reviewed legal sections. The complete canonical source remains in the receipt.
"""
from datetime import datetime, time, timedelta
import json
from zoneinfo import ZoneInfo
from hashlib import sha256
from pathlib import Path
from eos.artifact_hashing import canonical_json


def _evidence_view(value):
    if isinstance(value, list):
        return [_evidence_view(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get('schemaVersion') == 'semantier.evidence_ref.v1':
        return {**{key: value[key] for key in ('schemaVersion', 'evidenceRef', 'sourceIdentityRef',
                                              'selectorHash', 'evidenceRole')},
                'selector': {'exactQuote': value.get('selector', {}).get('exactQuote')},
                'provenance': {'source_block_id': value['provenance']['source_block_id']}}
    return {key: _evidence_view(item) for key, item in value.items()}


def registered_calendar_window(dependency):
    """Project UTC instants to dates in the enacted jurisdiction."""
    if dependency["jurisdiction"] != "CN":
        raise ValueError("registered jurisdiction has no supported calendar projection")
    zone = ZoneInfo("Asia/Shanghai")

    def boundary(value, *, exclusive=False):
        if value is None:
            return None
        local = datetime.fromisoformat(value).astimezone(zone)
        if local.time() != time.min:
            raise ValueError("registered effectivity instant requires finer than calendar date precision")
        day = local.date()
        if exclusive:
            day -= timedelta(days=1)
        return day.isoformat()

    return boundary(dependency["effective_from"]), boundary(dependency["effective_to"], exclusive=True)


def _contextual_occurrences(request, authority_ids):
    """Expose exact contextual quotations without assigning any authority role."""
    readings = {row["source_region_ref"]: row for row in request["source_reading_index"]}
    eligibility = request["source_scoped_eligibility"]
    articles = {row["section_id"]: row["stable_locator"] for row in eligibility["pins"]["registration_snapshot"]["sections"]}
    context, keys = [], set()
    for row in eligibility["identity_bridge"]["occurrences"]:
        if row["section_id"] in authority_ids:
            continue
        fragments = []
        for fragment in (row, *row.get("continuations", ())):
            region = fragment["proposal_evidence"]["provenance"]["source_block_id"]
            reading = readings[region]
            start, end = fragment["start_offset"], fragment["end_offset"]
            if reading["text"][start:end] != fragment["exact_quote"]:
                raise ValueError("contextual occurrence no longer matches retained source text")
            keys.add(reading["citation_key"])
            fragments.append(dict(citation_key=reading["citation_key"], source_region_ref=region,
                exact_quote=fragment["exact_quote"]))
        context.append(dict(stable_locator=articles[row["section_id"]], role="contextual_source_evidence",
            fragments=fragments))
    return context, keys


def provider_input_text(full_input_text: str) -> str:
    request = json.loads(full_input_text)
    if request.get("scoped_validation_provider_view_version") == 1:
        full_source = request["source_context"]
        source = json.loads(provider_input_text(canonical_json(full_source)))
        source["competency"] = dict(questions=[
            {key: question[key] for key in ("competency_id", "question", "required_semantic_dimensions",
                 "acceptance_obligations", "review_state", "criticality")}
            for question in full_source["competency"]["questions"]])
        return canonical_json(dict(source_context=source, normative_schema=request["normative_schema"]))
    semantic_version = request.get("scoped_semantic_provider_view_version")
    if semantic_version in (1, 2, 3):
        source = json.loads(provider_input_text(canonical_json(request["source_context"])))
        if semantic_version in (2, 3):
            dependencies = request["source_context"]["legal_source_context"]["authority"]["dependencies"]
            for row, dependency in zip(source["registered_effectivity"], dependencies, strict=True):
                row["effective_from"], row["effective_to"] = registered_calendar_window(dependency)
        schema = request["normative_schema"]
        projected = {key: source[key] for key in (
            "source_reading_index", "source_citation_keys", "legal_sections", "registered_effectivity")}
        if semantic_version == 3:
            projected["competency_questions"] = source["competency_questions"]
        if "contextual_occurrences" in source:
            projected["contextual_occurrences"] = source["contextual_occurrences"]
        return canonical_json(dict(
            source_context=projected,
            normative_schema=dict(fact_definitions=[{key: value for key, value in fact.items()
                if key in {"fact_ref", "value_type", "definition", "allowed_values"}}
                for fact in schema["fact_definitions"]]),
        ))
    if "source_scoped_eligibility_hash" in request:
        sections = request["legal_source_context"]["sections"]
        region_refs = {"legal-section:" + section["section_id"] for section in sections}
        readings = [row for row in request["source_reading_index"] if row["source_region_ref"] in region_refs]
        keys = {row["citation_key"] for row in readings}
        view = dict(
            approved_schema=request["approved_schema"],
            required_dimensions=request["required_dimensions"],
            schema_object_refs=request["schema_object_refs"],
            competency_questions=[{key: question[key] for key in (
                "question", "required_semantic_dimensions", "acceptance_obligations")}
                for question in request["competency"]["questions"]],
            source_citation_keys={key: ref for key, ref in request["source_citation_keys"].items() if key in keys},
            source_reading_index=readings,
            legal_sections=[dict(source_region_ref="legal-section:" + section["section_id"],
                                 dependency_roles=section["dependency_roles"],
                                 stable_locator=section["stable_locator"]) for section in sections],
            project_applicability=request["legal_source_context"]["project_applicability"],
        )
        if request.get("scoped_provider_view_version") in (2, 3):
            authority = request["legal_source_context"]["authority"]
            view["registered_effectivity"] = [
                dict(source_region_refs=["legal-section:" + section["section_id"]
                                         for section in dependency["sections"]],
                     effective_from=dependency["effective_from"], effective_to=dependency["effective_to"])
                for dependency in authority["dependencies"]
            ]
        if request.get("scoped_provider_view_version") == 3:
            context, contextual_keys = _contextual_occurrences(request, {section["section_id"] for section in sections})
            view["contextual_occurrences"] = context
            view["source_citation_keys"].update({key: ref for key, ref in request["source_citation_keys"].items()
                                                 if key in contextual_keys})
        return canonical_json(view)
    source = request.get('source_context', request)
    source.pop('source_scoped_eligibility', None)  # Retained owner evidence is replay input only.
    document = source.get('canonical_source')
    if document is not None:
        # These are provenance envelopes, never the original text or source blocks.
        document.pop('sourceMap', None)
        document.pop('parserTrace', None)
    result = _evidence_view(request)
    return canonical_json(result)


def verify_provider_input(receipt) -> None:
    actual = receipt.provider_input_text
    if actual is not None and actual != provider_input_text(receipt.input_text):
        raise ValueError('normative provider input differs from retained full source view')


PROMPT_VIEW_HASH = sha256(Path(__file__).read_bytes()).hexdigest()

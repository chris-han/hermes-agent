"""Finite output contract for protected, source-span Tender reviews."""

import json
import re

FACETS = (
    "source_authority", "scope", "effectivity", "actor_action", "modality",
    "conditions_exceptions", "precedence", "evidence_closure",
)
SOURCE_SPAN_CONTRACT = "tender-source-span.v1"
TENDER_MVL_REVIEW_PROFILE = "tender-current-cn-law-experimental-mvl.v1"
TENDER_MVL_REVIEW_MAX_TOKENS = 4096


def _structured_review_payload(instruction):
    _, separator, document = instruction.rpartition("\n\n")
    if not separator or not document.startswith("{"):
        return None
    try:
        payload = json.loads(document)
    except ValueError:
        return None
    if not isinstance(payload, dict) or payload.get("response_contract") != SOURCE_SPAN_CONTRACT:
        return None
    return payload


def tender_mvl_review_output_limit(instruction):
    payload = _structured_review_payload(instruction)
    if payload is None:
        return None
    scope = payload["data"].get("scope")
    if isinstance(scope, dict) and scope.get("review_profile") == TENDER_MVL_REVIEW_PROFILE:
        return TENDER_MVL_REVIEW_MAX_TOKENS
    return None


def source_span_response_format(instruction):
    """Derive the schema from the exact admitted instruction, never caller JSON Schema."""
    payload = _structured_review_payload(instruction)
    if payload is None:
        return None

    passages = payload["data"]["passages"]
    spans = sorted({key for alias, item in passages.items()
                    for key in item["spans"] if key.partition(".")[0] == alias})
    if not 1 <= len(spans) <= 64 or any(
        not re.fullmatch(r"P[1-9][0-9]{0,2}\.[0-9]{1,3}", key) for key in spans
    ):
        raise ValueError("bounded isolated Wingman source spans required")

    def branch(facet, verdict, evidence, dependency):
        properties = {
            "facet": {"const": facet}, "verdict": verdict,
            "claim": {"type": "string", "minLength": 1},
            "reason": {"type": "string", "minLength": 1},
            "evidence_ref": evidence, "missing_dependency": dependency,
        }
        return {"type": "object", "additionalProperties": False,
                "properties": properties, "required": list(properties)}

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "tender_source_span_review",
            "strict": True,
            "schema": {
                "type": "object", "additionalProperties": False, "required": ["findings"],
                "properties": {
                    "findings": {
                        "type": "array", "minItems": len(FACETS), "maxItems": len(FACETS),
                        "prefixItems": [{"anyOf": [
                            branch(facet, {"enum": ["SUPPORTED", "CONTRADICTED"]},
                                   {"enum": spans}, {"const": ""}),
                            branch(facet, {"const": "UNRESOLVED"},
                                   {"const": ""}, {"type": "string", "minLength": 1}),
                        ]} for facet in FACETS],
                    },
                },
            },
        },
    }

"""Canonical V2 evidence replay. No provider adapter, price authority or v1 relaxation.

The verifier requires the owner-exported Billing bundle separately. A self-consistent
receipt is not proof of admission: callers must resolve its pinned bundle and scope.
"""

from hashlib import sha256
from importlib.metadata import version
import json
from decimal import Decimal
from pathlib import Path
from typing import Literal

from contracts.runtime_judgment_execution import _Artifact
from contracts.model_gateway import canonical_hash


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def schema_validator(schema):
    """Local validation has no mutable external schema retrieval."""
    from jsonschema import Draft202012Validator
    from referencing import Registry
    from referencing.exceptions import NoSuchResource

    def local_refs(value):
        if isinstance(value, dict):
            for keyword in ("$ref", "$dynamicRef", "$recursiveRef"):
                if keyword in value and not str(value[keyword]).startswith("#"):
                    raise ValueError("CANONICAL_REMOTE_SCHEMA_REFERENCE_FORBIDDEN")
            for child in value.values():
                local_refs(child)
        elif isinstance(value, list):
            for child in value:
                local_refs(child)

    def unavailable(uri):
        raise NoSuchResource(ref=uri)

    local_refs(schema)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, registry=Registry(retrieve=unavailable))


class CanonicalStructuredExecutionV2(_Artifact):
    PREFIX = "canonical-structured-execution:"
    schema_version: Literal["canonical_structured_execution.v2"] = (
        "canonical_structured_execution.v2"
    )
    actor_id: str
    invocation_id: str
    attempt_id: str
    deployment_id: str
    caller_request_hash: str
    caller_request: dict
    material: dict
    material_hash: str
    billing_bundle_hash: str
    supplier_request_hash: str
    supplier_response_hash: str
    supplier_response_wire_hash: str
    response_id: str
    parsed: dict
    producer_hash: str
    assurance: dict[str, str]
    model_metadata: dict
    usage: dict
    financial: dict
    transformation: dict
    schema_validation: dict


def _checked(
    *,
    organization_id,
    workspace_id,
    actor_id,
    request,
    material,
    bundle,
    require_settled=True,
):
    from agents.compatible_model_transport import bind_openai_structured_request

    inv = bundle["invocation"]
    attribution = inv["attribution"]
    if (
        inv["organization_id"],
        attribution["workspace_id"],
        attribution["actor_user_id"],
    ) != (organization_id, workspace_id, actor_id):
        raise ValueError("CANONICAL_SCOPE_MISMATCH")
    if (
        inv["request_hash"] != canonical_hash(request)
        or attribution["requested_alias"] != request["model"]
    ):
        raise ValueError("CANONICAL_CALLER_REQUEST_MISMATCH")
    if (
        inv["execution_state"] != "FINISHED"
        or request.get("stream")
        or request.get("tools")
    ):
        raise ValueError("CANONICAL_COMPLETION_REQUIRED")
    if inv.get("response_cache_hit"):
        raise ValueError("CANONICAL_PHYSICAL_ATTEMPT_REQUIRED")
    if inv["settlement_state"] != "SETTLED" and require_settled:
        raise ValueError("CANONICAL_SETTLEMENT_REQUIRED")
    settled = inv["settlement_state"] == "SETTLED"
    if (
        Decimal(str(inv["max_cost"])) <= 0
        or settled
        and (inv["hold_active"] or not inv.get("settlement_id"))
    ):
        raise ValueError("CANONICAL_FINANCIAL_RECEIPT_REQUIRED")
    if settled and Decimal(str(inv["customer_debit"])) > Decimal(str(inv["max_cost"])):
        raise ValueError("CANONICAL_HOLD_INSUFFICIENT")
    rows = bundle["raw_observations"]
    if len(rows) != 1 or rows[0]["physical_send_count"] != 1:
        raise ValueError("CANONICAL_SINGLE_SEND_REQUIRED")
    row = rows[0]
    provenance = row["provenance"]
    if (
        row["attempt_id"] != inv["attempt_id"]
        or row["provider"] != attribution["provider"]
        or row["completion_state"] != "FINAL"
    ):
        raise ValueError("CANONICAL_ATTEMPT_MISMATCH")
    if provenance.get("capture_failure") or provenance["http_status"] != 200:
        raise ValueError("CANONICAL_NATIVE_CAPTURE_INCOMPLETE")
    wire = provenance.get("structured_wire")
    if not wire or wire.get("protocol") != "openai_chat_completions":
        raise ValueError("CANONICAL_STRUCTURED_WIRE_UNAVAILABLE")
    if (
        digest(wire["request_body"]) != wire["request_sha256"]
        or digest(wire["response_body"]) != wire["response_sha256"]
    ):
        raise ValueError("CANONICAL_WIRE_HASH_MISMATCH")
    if wire["response_sha256"] != provenance["decoded_sha256"]:
        raise ValueError("CANONICAL_RESPONSE_CAPTURE_MISMATCH")
    from agents.model_gateway.physical_binding import verify_native_request
    import httpx

    verify_native_request(
        attribution["physical_binding"],
        attribution["provider"],
        httpx.Request(
            wire["request_method"],
            wire["request_url"],
            content=wire["request_body"].encode(),
        ),
    )
    identity = wire.get("transformation_identity", {})
    if identity.get("engine") != "litellm" or not identity.get("module_sha256"):
        raise ValueError("CANONICAL_TRANSFORMATION_IDENTITY_REQUIRED")
    supplier = json.loads(wire["request_body"])
    response = json.loads(wire["response_body"])
    native_model = attribution["provider_model_id"].split("/", 1)[-1]
    if (
        supplier["model"] != native_model
        or response["model"] != native_model
        or provenance["response_model"] != response["model"]
    ):
        raise ValueError("CANONICAL_NATIVE_MODEL_MISMATCH")
    bind_openai_structured_request(request, **material)
    bind_openai_structured_request(supplier, **material)
    if request["response_format"] != supplier.get("response_format"):
        raise ValueError("CANONICAL_STRUCTURED_MODE_CHANGED")
    choices = response.get("choices", [])
    if (
        len(choices) != 1
        or choices[0].get("finish_reason") != "stop"
        or choices[0]["message"].get("tool_calls")
    ):
        raise ValueError("CANONICAL_STRUCTURED_OUTPUT_INCOMPLETE")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("CANONICAL_DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("CANONICAL_NONFINITE_JSON")

    parsed = json.loads(
        choices[0]["message"]["content"],
        object_pairs_hook=unique_object,
        parse_constant=nonfinite,
    )
    schema = material["json_schema"]

    schema_validator(schema).validate(parsed)
    if (
        not isinstance(parsed, dict)
        or not isinstance(response.get("id"), str)
        or not response["id"]
    ):
        raise ValueError("CANONICAL_STRUCTURED_RESULT_REQUIRED")
    usage = response.get("usage")
    if not usage or usage != row["raw_usage"]:
        raise ValueError("CANONICAL_NATIVE_USAGE_REQUIRED")
    for key in ["prompt_tokens", "completion_tokens", "total_tokens"]:
        if type(usage.get(key)) is not int or usage[key] < 0:
            raise ValueError("CANONICAL_USAGE_INVALID")
    if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
        raise ValueError("CANONICAL_USAGE_CONFLICT")
    reasoning = usage.get("completion_tokens_details", {}).get("reasoning_tokens")
    if reasoning is not None and (
        type(reasoning) is not int or not 0 <= reasoning <= usage["completion_tokens"]
    ):
        raise ValueError("CANONICAL_REASONING_CONFLICT")
    observed = bundle["usage_observations"]
    if (
        len(observed) != 1
        or observed[0]["attempt_id"] != inv["attempt_id"]
        or observed[0]["raw_usage"] != usage
    ):
        raise ValueError("CANONICAL_METERING_LINK_MISMATCH")
    normalized = observed[0]["normalized"]
    if (
        normalized["input_total"],
        normalized["output_total"],
        normalized["completeness"],
    ) != (usage["prompt_tokens"], usage["completion_tokens"], "PROVIDER_REPORTED"):
        raise ValueError("CANONICAL_USAGE_NORMALIZATION_MISMATCH")
    return dict(
        actor_id=actor_id,
        invocation_id=inv["invocation_id"],
        attempt_id=inv["attempt_id"],
        deployment_id=inv["deployment_id"],
        caller_request_hash=canonical_hash(request),
        caller_request=request,
        material=material,
        material_hash=canonical_hash(material),
        billing_bundle_hash=canonical_hash(bundle),
        supplier_request_hash=wire["request_sha256"],
        supplier_response_hash=wire["response_sha256"],
        supplier_response_wire_hash=provenance["wire_sha256"],
        response_id=response["id"],
        parsed=parsed,
        producer_hash="sha256:" + sha256(Path(__file__).read_bytes()).hexdigest(),
        schema_validation={
            "engine": "jsonschema.Draft202012Validator",
            "version": version("jsonschema"),
            "schema_hash": canonical_hash(schema),
            "result": "VALID",
            "external_retrieval": "FORBIDDEN",
        },
        assurance={
            "EVIDENCE_REPLAY": "VERIFIED",
            "LOCAL_SCHEMA_VALIDATION": "VERIFIED",
            "BILLING_SETTLED": "VERIFIED" if settled else "PENDING",
            "PREFLIGHT_CAPACITY": "NOT_ASSESSED",
            "MODEL_REEXECUTION": "NOT_ASSESSED",
            "EXACT_TOKEN_COUNT": "NOT_ASSESSED",
            "OUTPUT_CAP_ENFORCEMENT": "NOT_ASSESSED",
        },
        model_metadata={
            k: attribution.get(k)
            for k in [
                "provider",
                "provider_model_id",
                "model_version",
                "version_status",
                "config_fingerprint",
                "deployment_revision",
                "capability_revision",
            ]
        },
        usage=usage,
        financial={
            k: inv.get(k)
            for k in [
                "account_id",
                "currency",
                "max_cost",
                "hold_active",
                "settlement_state",
                "settlement_id",
                "customer_debit",
            ]
        },
        transformation={
            "engine": "litellm",
            "protocol": wire["protocol"],
            "identity": wire.get("transformation_identity", {}),
        },
    )


def create_receipt(
    *,
    organization_id,
    workspace_id,
    actor_id,
    run_id,
    request,
    material,
    bundle,
    require_settled=True,
):
    from agents.compatible_model_transport import CompatibilityFailure
    from jsonschema import ValidationError, SchemaError

    try:
        payload = _checked(
            organization_id=organization_id,
            workspace_id=workspace_id,
            actor_id=actor_id,
            request=request,
            material=material,
            bundle=bundle,
            require_settled=require_settled,
        )
    except (
        CompatibilityFailure,
        ValidationError,
        SchemaError,
        KeyError,
        TypeError,
    ) as exc:
        raise ValueError("CANONICAL_EVIDENCE_INVALID") from exc
    return CanonicalStructuredExecutionV2.create(
        organization_id=organization_id,
        workspace_id=workspace_id,
        run_id=run_id,
        **payload,
    )


def verify_receipt(
    receipt,
    *,
    organization_id,
    workspace_id,
    actor_id,
    request,
    material,
    bundle,
    require_settled=True,
    expected_producer_hash=None,
):
    receipt = CanonicalStructuredExecutionV2.model_validate(
        receipt.model_dump(mode="json")
    )
    expected = create_receipt(
        organization_id=organization_id,
        workspace_id=workspace_id,
        actor_id=actor_id,
        run_id=receipt.run_id,
        request=request,
        material=material,
        bundle=bundle,
        require_settled=require_settled,
    )
    # Historical producer bytes are pinned by the retained artifact owner. A caller
    # replaying an older producer must explicitly supply that trusted historical pin.
    if expected_producer_hash is not None:
        payload = expected.model_dump(
            mode="json", exclude={"artifact_ref", "artifact_hash"}
        )
        payload["producer_hash"] = expected_producer_hash
        expected = CanonicalStructuredExecutionV2.create(**payload)
    if expected != receipt:
        raise ValueError("CANONICAL_REPLAY_PIN_MISMATCH")
    return receipt


class TenderCanonicalFactObservationV2(_Artifact):
    """DEV-only candidate; never a strict-v1 receipt or normative authority."""

    PREFIX = "tender-canonical-fact-observation:"
    schema_version: Literal["tender_canonical_fact_observation.v2"] = (
        "tender_canonical_fact_observation.v2"
    )
    assurance_level: Literal["DEV_EVIDENCE_REPLAY"] = "DEV_EVIDENCE_REPLAY"
    epistemic_status: Literal["MODEL_OBSERVATION_CANDIDATE"] = (
        "MODEL_OBSERVATION_CANDIDATE"
    )
    fact_ref: str
    sensor_pin: dict
    execution_pin: dict
    source_binding: dict
    citations: tuple[dict, ...]
    semantic_result: Literal["TRUE", "FALSE", "UNKNOWN"]

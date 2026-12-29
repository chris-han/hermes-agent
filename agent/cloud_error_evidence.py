"""Bounded Cloud failure metadata, never supplier text, request bodies or secrets."""
from __future__ import annotations

from collections.abc import Mapping
import json
import re

_CODES = {
    "cloud_supplier_execution_unavailable", "cloud_supplier_auth_rejected",
    "cloud_supplier_rate_limited", "cloud_private_proxy_unavailable",
    "cloud_private_proxy_rejected", "InvalidApiKey", "invalid_api_key",
    "Model.AccessDenied", "AccessDenied", "Forbidden", "Throttling",
    "Throttling.RateQuota", "Throttling.AllocationQuota", "QuotaExceeded",
}
_IDS = ("invocation_id", "attempt_id", "supplier_request_id", "gateway_request_id")
_COUNTS = ("message_count", "tool_count", "multipart_message_count")


def _safe_id(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-fA-F0-9-]{16,64}", value))


def sanitize_cloud_evidence(value):
    """Whitelist again at the durable display surface, even for synthetic results."""
    if not isinstance(value, dict):
        return {}
    result = {}
    for key in ("http_status", "supplier_http_status"):
        code = value.get(key)
        if type(code) is int and 100 <= code <= 599:
            result[key] = code
    for key in ("gateway_code", "supplier_error_code"):
        code = value.get(key)
        if isinstance(code, str) and code in _CODES:
            result[key] = code
    for key in _IDS:
        if _safe_id(value.get(key)):
            result[key] = value[key]
    for key in _COUNTS:
        count = value.get(key)
        if type(count) is int and 0 <= count <= 10000:
            result[key] = count
    if isinstance(value.get("stream"), bool):
        result["stream"] = value["stream"]
    return result


def _request_shape(response):
    try:
        raw = response.request.content
        if not isinstance(raw, bytes) or len(raw) > 1048576:
            return {}
        body = json.loads(raw)
    except (AttributeError, RuntimeError, ValueError):
        return {}
    if not isinstance(body, dict):
        return {}
    shape = {}
    if isinstance(messages := body.get("messages"), list):
        shape["message_count"] = len(messages)
        shape["multipart_message_count"] = sum(
            isinstance(message, dict) and isinstance(message.get("content"), list) for message in messages)
    if isinstance(tools := body.get("tools"), list):
        shape["tool_count"] = len(tools)
    if isinstance(body.get("stream"), bool):
        shape["stream"] = body["stream"]
    return shape


def cloud_error_evidence(error):
    response = getattr(error, "response", None)
    body = getattr(error, "body", None)
    value = {"http_status": getattr(error, "status_code", None)}
    if isinstance(body, dict):
        detail = body.get("detail", body.get("error", body))
        if isinstance(detail, dict):
            value.update(gateway_code=detail.get("code"), supplier_http_status=detail.get("supplier_http_status"),
                         supplier_error_code=detail.get("supplier_error_code"))
            for key in _IDS:
                value[key] = detail.get(key)
    headers = getattr(response, "headers", None)
    for key, header in (("invocation_id", "x-semantier-invocation-id"),
                        ("attempt_id", "x-semantier-attempt-id"),
                        ("gateway_request_id", "x-request-id")):
        if isinstance(headers, Mapping) and not value.get(key):
            value[key] = headers.get(header)
    value.update(_request_shape(response))
    return sanitize_cloud_evidence(value)

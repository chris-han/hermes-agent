"""Only machine metadata survives a real returned Cloud failure."""
from types import SimpleNamespace

import httpx

from agent.cloud_error_evidence import cloud_error_evidence, sanitize_cloud_evidence
from agent.error_surface import build_error_surface_from_result


def test_supplier_401_metadata_preserves_status_and_counts_without_contents():
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions",
        headers={"Authorization": "SECRET_DO_NOT_RETAIN"},
        json={"messages": [{"role": "user", "content": [{"type": "text", "text": "PRIVATE_REQUEST"}]}],
              "tools": [{"type": "function", "function": {"name": "PRIVATE_TOOL"}}], "stream": False})
    response = httpx.Response(502, request=request, headers={
        "x-request-id": "NOT_AN_ALLOWED_ID", "x-semantier-invocation-id": "a" * 32})
    body = {"detail": {"code": "cloud_supplier_auth_rejected", "supplier_http_status": 401,
        "supplier_request_id": "b012f0e7-3886-9294-b98e-9e759415425d",
        "message": "PRIVATE_RESPONSE", "supplier_error_code": "PRIVATE_UNKNOWN_CODE"}}
    evidence = cloud_error_evidence(SimpleNamespace(status_code=502, body=body, response=response))
    assert evidence == {"http_status": 502, "supplier_http_status": 401, "gateway_code": "cloud_supplier_auth_rejected",
        "invocation_id": "a" * 32, "supplier_request_id": "b012f0e7-3886-9294-b98e-9e759415425d",
        "message_count": 1, "multipart_message_count": 1, "tool_count": 1, "stream": False}
    surface = build_error_surface_from_result({"error": "supplier error", "failure_reason": "cloud_request_stopped",
        "failure_retryable": False, "cloud_evidence": {**evidence, "raw_body": "PRIVATE"}}, "custom", "test")
    assert surface["cloud_evidence"] == evidence and not surface["retryable"]
    assert "PRIVATE" not in str(surface) and "SECRET" not in str(surface)


def test_untrusted_malformed_diagnostics_do_not_become_evidence():
    assert sanitize_cloud_evidence({"supplier_http_status": "401", "http_status": True,
        "supplier_request_id": "arbitrary sensitive text", "gateway_code": "secret",
        "message_count": -1, "stream": "true"}) == {}


def test_malformed_request_and_missing_headers_do_not_mask_the_original_error():
    response = SimpleNamespace(headers=None, request=SimpleNamespace(content=b"[" * 4096))
    error = SimpleNamespace(status_code=502, response=response)
    assert cloud_error_evidence(error) == {"http_status": 502}

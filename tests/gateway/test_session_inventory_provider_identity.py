"""Session presentation must retain the actual named model-routing identity."""
from types import SimpleNamespace

import pytest

from gateway.session_local_inventory import agent_inventory
from gateway.session_policy import build_policy


@pytest.mark.parametrize(("provider", "endpoint", "bound_endpoint", "expected"), [
    ("custom", "https://bound.example/v1", "https://bound.example/v1", "semantier-cloud"),
    ("custom", "https://elsewhere.example/v1", "https://bound.example/v1", "custom"),
    ("custom", "https://bound.example/v1", None, "custom"),
    ("openai", "https://bound.example/v1", "https://bound.example/v1", "openai"),
])
def test_actual_model_inventory_keeps_verified_cloud_identity(provider, endpoint, bound_endpoint, expected):
    # Runtime transport may use the generic custom wire class even though the
    # owner successfully bound the managed route. Only an exact bound endpoint
    # can restore that selection's identity in the Composer.
    agent = SimpleNamespace(provider=provider, base_url=endpoint, tools=[],
                            _semantier_cloud_settings=(SimpleNamespace(base_url=bound_endpoint)
                                                       if bound_endpoint else None))
    assert agent_inventory(agent)["provider"] == expected


def test_model_identity_from_inventory_is_the_named_next_session_binding(tmp_path):
    agent = SimpleNamespace(provider="custom", base_url="https://bound.example/v1", tools=[],
                            _semantier_cloud_settings=SimpleNamespace(base_url="https://bound.example/v1"))
    config = {"model": {"default": "qwen3.5-plus", "provider": "semantier-cloud",
                        "base_url": "https://bound.example/v1", "api_mode": "chat_completions"},
              "providers": {"semantier-cloud": {"base_url": "https://bound.example/v1"}}}
    selection = agent_inventory(agent)["provider"]
    policy = build_policy({"source": "gui", "cwd": str(tmp_path), "model": "qwen3.5-plus",
                           "provider": selection, "toolsets": []}, config, profile_terminal=False)
    assert policy.provider == "semantier-cloud"
    assert policy.base_url == "https://bound.example/v1"


def test_failed_route_completion_preserves_nonretryable_actionable_code():
    from gateway.session_settlement_recovery import completion_payload

    row = {"admission_id": "a", "request_id": "r"}
    captured = {"result": {"failed": True, "completed": False, "api_calls": 0,
                           "error": ("provider 'custom' resolved without credentials "
                                     "(no endpoint or API key configured). private diagnostic"),
                           "failure_reason": "auth_permanent", "failure_retryable": False}}
    event = completion_payload(row, {"outcome": "failed"}, "", captured)
    surface = event["error_surface"]
    assert event["status"] == "error" and surface["layer"] == "provider"
    assert surface["code"] == "route_unconfigured" and surface["retryable"] is False
    assert surface["provider"] == "custom"
    assert "Select a configured provider" in surface["message"]
    assert "private diagnostic" not in repr(surface)
    captured["result"]["api_calls"] = 1
    assert "error_surface" not in completion_payload(row, {"outcome": "failed"}, "", captured)

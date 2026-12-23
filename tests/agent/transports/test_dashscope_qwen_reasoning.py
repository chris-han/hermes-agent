"""The native DashScope route must honor explicitly disabled reasoning."""

import pytest

from agent.transports.chat_completions import ChatCompletionsTransport
from providers import get_provider_profile


@pytest.mark.parametrize(("model", "reasoning", "expected"), [
    ("qwen3.8-max", {"enabled": False}, False),
    ("qwen3.8-max-0902", {"enabled": False}, False),
    ("qwen3.8-max", {"enabled": True, "effort": "high"}, None),
    ("qwen3.8-max", None, None),
    ("qwen3.5-plus", {"enabled": False}, False),
    ("qwen3.8-flash", {"enabled": False}, False),
    ("qwen3.7-max", {"enabled": False}, False),
    ("qwen3.7-max-2026-06-08", {"enabled": False}, False),
    ("qwen3.7-plus", {"enabled": False}, False),
    ("qwen3.7-flash-2026-07-15", {"enabled": False}, False),
    ("qwen3.6-plus", {"enabled": False}, False),
    ("qwen3.6-flash-2026-04-16", {"enabled": False}, False),
    ("qwen3.7-plus", None, None),
    ("qwen3.6-plus", {"enabled": True, "effort": "high"}, None),
    ("qwen3.7-max-preview", {"enabled": False}, None),
    ("qwen3.7-max-2026-05-17", {"enabled": False}, None),
    ("qwen3.8-2.4t-a95b", {"enabled": False}, None),
    ("minimax-m4", {"enabled": False}, None),
])
def test_dashscope_enable_thinking_wire_contract(model, reasoning, expected):
    profile = get_provider_profile("alibaba")
    assert profile is not None
    body = ChatCompletionsTransport().build_kwargs(
        model=model, messages=[{"role": "user", "content": "hello"}],
        provider_profile=profile, reasoning_config=reasoning,
    ).get("extra_body", {})
    if expected is None:
        assert "enable_thinking" not in body
    else:
        assert body["enable_thinking"] is expected

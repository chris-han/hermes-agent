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
    ("qwen3.7-max", {"enabled": False}, None),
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

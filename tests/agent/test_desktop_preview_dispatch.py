"""Regression coverage for Desktop pane calls emitted by Chat Completions models."""

import json
from types import SimpleNamespace

import pytest

from agent.chat_completion_helpers import _assistant_tool_call_dict
from agent.desktop_browser_target import BrowserTurnState, repair_deferred_pane_call
from agent.message_sanitization import coalesce_tool_call_id
from agent.tool_executor import _parse_tool_call
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.transports.types import ToolCall
from agent.turn_tool_validation import validate_tool_calls
from run_agent import AIAgent


def _agent(*, desktop=True):
    agent = AIAgent.__new__(AIAgent)
    agent.provider, agent.model, agent.session_id, agent.tools = "custom", "qwen3.5-plus", "s1", []
    agent.platform = "desktop" if desktop else "cli"
    agent.enabled_toolsets = ["desktop_ui", "skills"] if desktop else ["skills"]
    agent.disabled_toolsets = None
    agent.valid_tool_names = {"skill_view", "tool_call", "tool_describe", "tool_search"}
    agent.log_prefix = ""
    agent._invalid_tool_retries = agent._invalid_json_retries = 0
    agent._buffer_vprint = lambda *_: None
    if desktop:
        agent._desktop_browser_turn = BrowserTurnState(
            session_id="s1", generation=1, turn_id="turn", target_kind="VISIBLE_PANE"
        )
    return agent


def _validate(agent, calls, messages=None):
    return validate_tool_calls(
        agent, SimpleNamespace(content="", tool_calls=calls), "tool_calls",
        messages=[] if messages is None else messages, conversation_history=[],
        api_call_count=1, effective_task_id="t1",
    )


@pytest.mark.parametrize("tool, args", [
    ("desktop_preview", {"action": "open", "url": "https://example.test", "label": "Local"}),
    ("drive_preview", {"action": "elements"}),
])
def test_direct_pane_name_routes_through_existing_scoped_bridge(tool, args):
    agent = _agent()
    before = agent.valid_tool_names.copy()
    calls = [ToolCall("call_open", tool, json.dumps(args)), ToolCall("call_skill", "skill_view", '{"name":"browser"}')]
    verdict = _validate(agent, calls)
    assert verdict.action == "ok" and not verdict.mixed_invalid_batch
    assert calls[0].name == "tool_call" and calls[0].id == "call_open"
    assert calls[1].name == "skill_view" and agent.valid_tool_names == before
    parsed = _parse_tool_call(agent, calls[0])
    assert (parsed.name, parsed.args, parsed.scope_block) == (tool, args, None)


@pytest.mark.parametrize("missing", ["desktop", "toolset", "bridge", "turn"])
def test_no_extra_surface_when_pane_is_unavailable(missing):
    agent = _agent(desktop=missing != "desktop")
    if missing == "turn":
        agent._desktop_browser_turn = None
    if missing == "toolset":
        agent.enabled_toolsets = ["skills"]
    if missing == "bridge":
        agent.valid_tool_names.remove("tool_call")
    calls = [ToolCall("x", "desktop_preview", '{"action":"read"}'), ToolCall("y", "skill_view", "{}")]
    verdict = _validate(agent, calls)
    assert verdict.mixed_invalid_batch
    assert calls[0].name == "desktop_preview"


def test_empty_dsml_invocation_stays_structured_and_requires_an_action():
    content = ('Reading the pane.\n\n<｜DSML｜ calls>\n'
               '<｜DSML｜ invoke name="skill_view">\n'
               '<｜DSML｜ parameter name="name" string="true">computer-use</｜DSML｜ parameter>\n'
               '</｜DSML｜ invoke>\n<｜DSML｜ invoke name="desktop_preview">\n\n'
               '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    response = SimpleNamespace(
        model="deepseek-v4.1-flash-1017",
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
    )
    normalized = ChatCompletionsTransport().normalize_response(response)
    assert normalized.content == "Reading the pane."
    assert [tc.name for tc in normalized.tool_calls] == ["skill_view", "desktop_preview"]
    agent = _agent()
    assert _validate(agent, normalized.tool_calls).action == "ok"
    parsed = _parse_tool_call(agent, normalized.tool_calls[1])
    assert json.loads(parsed.scope_block)["code"] == "MISSING_REQUIRED_FIELD"


def test_missing_call_ids_pair_results_with_history_even_when_repeated():
    agent = _agent()
    messages = []
    seen = set()
    for _ in range(2):
        calls = [ToolCall(None, "skill_view", '{"name":"browser"}'), ToolCall(None, "skill_view", "{}")]
        assert _validate(agent, calls, messages).action == "ok"
        stored = [_assistant_tool_call_dict(agent, tc, i) for i, tc in enumerate(calls)]
        ids = [coalesce_tool_call_id(tc) for tc in calls]
        assert ids == [row["id"] for row in stored]
        assert len(set(ids)) == 2 and not seen.intersection(ids)
        seen.update(ids)
        messages.append({"role": "assistant", "tool_calls": stored})


@pytest.mark.parametrize("raw", ['{"action":', '["read"]', 'null'])
def test_malformed_pane_payload_is_never_wrapped(raw):
    call = ToolCall("call_bad", "desktop_preview", raw)
    assert not repair_deferred_pane_call(_agent(), call.function)
    assert (call.name, call.arguments) == ("desktop_preview", raw)


def test_advertised_pane_tool_keeps_its_original_call():
    agent = _agent()
    agent.valid_tool_names.add("desktop_preview")
    call = ToolCall("call_read", "desktop_preview", '{"action":"read"}')
    assert _validate(agent, [call]).action == "ok"
    assert (call.id, call.name, call.arguments) == ("call_read", "desktop_preview", '{"action":"read"}')

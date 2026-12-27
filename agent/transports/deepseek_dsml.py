"""Decode complete DeepSeek V4.1 tool envelopes in Chat Completions content."""

import json
import re

from agent.transports.types import ToolCall

_TOKEN = "｜DSML｜"
_OPEN = f"<{_TOKEN} calls>\n"
_CLOSE = f"</{_TOKEN} calls>"
_INVOKE = re.compile(rf'<{_TOKEN} invoke name="([^"\n]+)">\n')
_INVOKE_END = f"</{_TOKEN} invoke>\n"
_PARAMETER = re.compile(rf'<{_TOKEN} parameter name="([^"\n]*)" string="(true|false)">')
_PARAMETER_END = f"</{_TOKEN} parameter>\n"
_MODEL = re.compile(r"(?:dashscope[-/])?deepseek-v4\.1-flash(?:-1017)?")


def _reject_json_constant(value: str) -> None:
    raise ValueError(value)


def decode_tool_calls(model: str | None, content: str) -> tuple[str, list[ToolCall]] | None:
    """Return the text prefix and calls only when the entire terminal block parses."""
    if not isinstance(model, str) or not _MODEL.fullmatch(model.lower()):
        return None
    if content.startswith(_OPEN):
        prefix, block = "", content[len(_OPEN):]
    else:
        prefix, separator, block = content.partition("\n\n" + _OPEN)
        if not separator or _TOKEN in prefix:
            return None
    if not block.endswith(_CLOSE):
        return None

    calls = []
    cursor = 0
    end = len(block) - len(_CLOSE)
    while cursor < end:
        invocation = _INVOKE.match(block, cursor)
        if invocation is None:
            return None
        cursor = invocation.end()
        arguments = {}
        while parameter := _PARAMETER.match(block, cursor):
            key, is_string = parameter.groups()
            value_end = block.find(_PARAMETER_END, parameter.end())
            if value_end < 0 or key in arguments:
                return None
            value = block[parameter.end():value_end]
            if _TOKEN in value:
                return None
            if is_string == "true":
                value = json.dumps(value, ensure_ascii=False)
            else:
                try:
                    # Validate typed JSON while retaining the original numeric and text lexemes.
                    json.loads(value, parse_constant=_reject_json_constant)
                except (ValueError, RecursionError):
                    return None
            arguments[key] = value
            cursor = value_end + len(_PARAMETER_END)
        # V4.1 sometimes emits an empty parameter line for a no-argument
        # invocation. Require the closing tag immediately after that line.
        if not arguments and block.startswith("\n", cursor):
            cursor += 1
        if not block.startswith(_INVOKE_END, cursor):
            return None
        cursor += len(_INVOKE_END)
        args = ",".join(f"{json.dumps(key, ensure_ascii=False)}:{value}" for key, value in arguments.items())
        calls.append(ToolCall(id=None, name=invocation[1], arguments="{" + args + "}"))
    return (prefix, calls) if cursor == end and calls else None

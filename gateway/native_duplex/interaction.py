"""Experimental native interaction seam; no business or tool execution authority.

The lexical graph and control IDs are from the installed AmphionLive 0.6B
inventory. The local token state is separate from any asynchronous Hermes work.
Integrate only after the graph and physical streaming path are qualified.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

import numpy as np

from .device import floats
from .floor import END, PAD, START
from .speech import trusted_text

VOCAB = 151936
TOOL_OPEN, TOOL_CLOSE = 151657, 151658
# Exact installed tokenizer assistant header, already used by ForcedReply.
HEADER = (START, 77091, 198, 151667, 151668)
_TOOL = re.compile(r"<tool_call>\s*<function=delegate>(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAM = re.compile(r"<parameter=([^<>]+)>(.*?)</parameter>", re.DOTALL)


# Public checkpoint f0784848138923a679e69e060daf8c04f160c51f and serving contract
# 81cb554eac734f47f0b5236f49af46a12a375551; Apache-2.0.
# Render the system/tool subset of checkpoint chat_template.jinja (blob c6a37693).
_DELEGATION_TEXT = {"en":"You run the local full-duplex voice interaction. You talk with the user; a background coding agent does the work in their workspace.\nUse an available frontend tool when it directly and fully satisfies the user's request. Use delegate for workspace tasks, and for looking things up (the web, live or recent information, specific facts, or anything the user asks to search), when the available frontend tools cannot fully handle them. Follow each tool's description and input schema.\nWhen the user says they will send you something, reply briefly and wait for it; call delegate only after it has arrived, and write [paste #n] for typed or pasted text #n.","zh":"你负责本地全双工语音交互和用户对话，后台的编程智能体在用户的工作区里完成实际工作。\n当某个可用的前端工具能直接、完整地满足用户的请求时，使用该工具。可用的前端工具无法完整处理的工作区任务，以及需要查找的信息（网上、实时或最新的信息、具体事实，或用户要求搜索的内容），使用 delegate。按照每个工具的描述和输入 schema 调用。\n用户说要发给你东西时，简短回应并等待；东西到了再调用 delegate，用 [paste #n] 指代第 n 段输入或粘贴的文字。"}
_DELEGATE_SCHEMA = json.loads("{\"type\":\"function\",\"function\":{\"name\":\"delegate\",\"description\":\"Hand the user's request to the background coding agent, which works in the user's workspace and can search the web.\",\"parameters\":{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"text\"],\"properties\":{\"text\":{\"type\":\"string\",\"minLength\":1},\"kind\":{\"type\":\"string\",\"enum\":[\"task\",\"interrupt\",\"cancel\"]}}}}}")


def native_system_prompt(language, persona=""):
    """The actual v5.1 schema, filtered to the single supported frontend tool."""
    if language not in _DELEGATION_TEXT:
        raise ValueError("unsupported language")
    # The checkpoint places the optional tool list in a distinct system turn.
    tool_json = json.dumps(_DELEGATE_SCHEMA, ensure_ascii=False)
    tool_text = "You are provided with the following tools:\n\n<tools>\n" + tool_json + "\n</tools>"
    boundary = (
        "\n\nSpeak directly for ordinary conversation. Delegate complex reasoning, analysis, judgments and "
        "workspace tasks; the background receives the user's actual request. Respond to the current user's words; "
        "if unclear, ask briefly. Do not introduce unrelated product or model information. "
        "After interruption, follow the new request, "
        "not your old reply. Brief acknowledgment is not completion or proof of dispatch."
        if language == "en" else
        "\n\n普通对话直接回答。复杂推理、深入分析、判断和工作区任务必须委派；后台收到用户实际请求。只回应用户当前话语；听不清时简短确认，不主动介绍无关产品或模型信息。"
        "被打断后优先理解新请求，不继续原答案。简短回应不代表已经提交或完成。"
    )
    return ("<|im_start|>system\n" + tool_text + "<|im_end|><|im_start|>system\n"
            + (trusted_text(persona) + "\n\n" if persona else "")
            + _DELEGATION_TEXT[language] + boundary + "<|im_end|>")


@dataclass(frozen=True, slots=True)
class LexicalChoice:
    token: int
    alternate: int
    pad_margin: float


def choose(logits, *, pad_bias=0.0, delegate_enabled=False, require_word=False) -> LexicalChoice:
    """Deterministic model output; no synthetic answer or heuristic intent."""
    raw = np.asarray(logits)
    if raw.shape != (1, VOCAB) or raw.dtype != np.dtype("<u2"):
        raise ValueError("invalid lexical graph result")
    if not np.isfinite(pad_bias):
        raise ValueError("invalid PAD bias")
    values = floats(raw).ravel().copy()
    if not np.isfinite(values).all():
        raise ValueError("non-finite lexical graph result")
    if not delegate_enabled:
        values[TOOL_OPEN] = -np.inf
    values[PAD] += pad_bias
    token = int(values.argmax())
    pad = float(values[PAD])
    values[PAD] = -np.inf
    alternate = int(values.argmax())
    if require_word:
        token = alternate
    return LexicalChoice(token, alternate, pad - float(values[alternate]))


class LexicalHead:
    """Reuse the exact pinned native graph. Instantiation is caller controlled."""
    def __init__(self, device):
        graph = self.graph = device.graph("lexical")
        if (set(graph.i) != {"hidden"} or set(graph.o) != {"logits", "control"}
                or tuple(graph.i["hidden"].shape) != (1, 1, 1024)
                or graph.i["hidden"].dtype != np.dtype("<u2")
                or tuple(graph.o["logits"].shape) != (1, VOCAB)
                or graph.o["logits"].dtype != np.dtype("<u2")
                or tuple(graph.o["control"].shape) != (1, 1, 1)
                or graph.o["control"].dtype != np.dtype("<u2")):
            raise ValueError("unqualified lexical graph boundary")

    def predict(self, hidden, **kwargs):
        self.graph.i["hidden"].copy(hidden)
        self.graph.run()
        return choose(self.graph.o["logits"].get(), **kwargs)


@dataclass(frozen=True, slots=True)
class DelegationProposal:
    """Isolated model proposal, never an executable tool command."""
    text: str
    kind: str


def decode_delegate(envelope: str) -> DelegationProposal:
    """Exact upstream delegate subset: malformed/foreign/duplicate tools reject."""
    if not isinstance(envelope, str) or len(envelope) > 4096:
        raise ValueError("invalid delegate envelope")
    match = _TOOL.fullmatch(envelope)
    if match is None:
        raise ValueError("unsupported native tool")
    body = match.group(1)
    args, last = {}, 0
    for part in _PARAM.finditer(body):
        key, value = part.groups()
        if body[last:part.start()].strip() or key in args or key not in {"text", "kind"}:
            raise ValueError("invalid native delegate parameters")
        args[key] = value.strip()
        last = part.end()
    if body[last:].strip() or "text" not in args:
        raise ValueError("incomplete native delegate parameters")
    # The pinned checkpoint's v5.1 serving override requires text only.
    # Absent kind is a task proposal, never an implicit interrupt/cancellation.
    kind = args.get("kind", "task")
    if (not args["text"] or kind not in {"task", "interrupt", "cancel"}
            or any(mark in args["text"] for mark in ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"))):
        raise ValueError("invalid native delegate proposal")
    return DelegationProposal(args["text"], kind)


@dataclass(frozen=True, slots=True)
class InteractionEvent:
    kind: str
    generation: int
    delta: str = ""
    proposal: DelegationProposal | None = None


class NativeDialogue:
    """Frame-aligned lexical transcript, separate from audio and task owners.

    Call the existing acoustic/yield clock on each microphone frame. On HEADER
    consume the pinned header synchronously and then the genuine first word.
    Model tokens reach this presentation state, not the Hermes tool dispatcher.
    A scoped server witness must independently validate any delegate proposal.
    """
    def __init__(self, decode, *, delegate_enabled=False):
        self.decode = decode
        self.delegate_enabled = delegate_enabled
        self.generation = 0
        self.previous = PAD
        self.yielded = False
        self.reply = None
        self.sent = ""
        self.call = None

    def input(self):
        return self.previous, self.yielded, self.previous == PAD and not self.yielded

    def interrupt(self):
        generation = self.generation
        had_reply = self.reply is not None
        self.reply = self.call = None
        self.sent = ""
        self.previous = PAD
        self.yielded = True
        return InteractionEvent("yield", generation) if had_reply else None

    def consume(self, token: int):
        if type(token) is not int or not 0 <= token < VOCAB:
            raise ValueError("invalid native prediction")
        if self.yielded:
            self.yielded = False
            self.previous = PAD
            return ()
        if self.call is not None:
            if token in (PAD, START, END, TOOL_OPEN) or len(self.call) >= 512:
                self.call = None
                self.previous = PAD
                return (InteractionEvent("delegate_rejected", self.generation),)
            self.call.append(token)
            self.previous = token
            if token == TOOL_CLOSE:
                data, self.call = self.call, None
                try:
                    proposal = decode_delegate(self.decode(data))
                except ValueError:
                    return (InteractionEvent("delegate_rejected", self.generation),)
                return (InteractionEvent("delegate_proposal", self.generation, proposal=proposal),)
            return ()
        self.previous = token
        if token == PAD:
            return ()
        if token == START:
            self.generation += 1
            self.reply = []
            self.sent = ""
            return (InteractionEvent("header", self.generation),)
        if token == TOOL_OPEN:
            if not self.delegate_enabled:
                self.previous = PAD
                return (InteractionEvent("delegate_rejected", self.generation),)
            self.call = [token]
            return (InteractionEvent("tool_started", self.generation),)
        if token == END:
            if self.reply is None:
                return ()
            self.reply = None
            return (InteractionEvent("text_finished", self.generation),)
        if token >= PAD or self.reply is None or len(self.reply) >= 600:
            self.interrupt()
            return (InteractionEvent("invalid_prediction", self.generation),)
        self.reply.append(token)
        # Only append a stable decoded prefix. Never speak a partial UTF-8
        # replacement character or a special model-control sequence.
        text = self.decode(self.reply)
        if text.endswith("\ufffd") or not text.startswith(self.sent):
            return ()
        if any(mark in text for mark in ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")):
            self.interrupt()
            return (InteractionEvent("invalid_prediction", self.generation),)
        delta, self.sent = text[len(self.sent):], text
        return (InteractionEvent("reply_text", self.generation, delta=delta),) if delta else ()


def witnessed_task(proposal: DelegationProposal, words: str):
    """A native model may propose task routing, never the authorized task text.

    The caller consumes the exact current acoustic origin and scoped lease.
    Independent ASR determines the user input; punctuation or paraphrase in
    the local proposal cannot alter it. Cancel/interrupt retain their owner.
    """
    if proposal.kind != "task":
        return None
    try:
        return trusted_text(words)
    except ValueError:
        return None

"""Model decisions and lexical state on the isolated native audio clock."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import re

import numpy as np

from .device import floats
from .floor import END, PAD, START
from .speech import task_text, trusted_text

VOCAB = 151936
TOOL_OPEN, TOOL_CLOSE = 151657, 151658
# Exact installed tokenizer assistant header, already used by ForcedReply.
HEADER = (START, 77091, 198, 151667, 151668)
_TOOL = re.compile(r"<tool_call>\s*<function=delegate>(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAM = re.compile(r"<parameter=([^<>]+)>(.*?)</parameter>", re.DOTALL)


# Public checkpoint 5fc370e99a6cec1a69800f2159b5104b9fb4f3d6 and serving contract
# 81cb554eac734f47f0b5236f49af46a12a375551; Apache-2.0.
# Render the system/tool subset of checkpoint chat_template.jinja (blob c6a37693).
@lru_cache(maxsize=1)
def prompts():
    source = Path(__file__).resolve().parents[2] / "semantier-runtime/src/prompts/chat/native-duplex-interaction.json"
    return json.loads(source.read_text(encoding="utf-8-sig"))


def native_system_prompt(language, persona=""):
    """Render the checkpoint tool turn separately from the selected language."""
    prompt = prompts()
    if language not in prompt["languages"]:
        raise ValueError("unsupported language")
    tool = json.dumps(prompt["tool"], ensure_ascii=False)
    return ("<|im_start|>system\n" + prompt["tools_header"] + "\n\n<tools>\n" + tool
            + "\n</tools><|im_end|><|im_start|>system\n"
            + (trusted_text(persona) + "\n\n" if persona else "")
            + prompt["languages"][language]["instruction"] + "<|im_end|>")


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
        projection = device.parameters("projection")
        graph = self.graph = device.graph("lexical", projection)
        expected = {"model.embed_tokens.weight", "model.embed_tokens.weight.scale"}
        if (set(projection) != expected or set(graph.i) != {"hidden", *expected}
                or set(graph.o) != {"logits"}
                or tuple(graph.i["hidden"].shape) != (1, 1, 2560)
                or graph.i["hidden"].dtype != np.dtype("<u2")
                or tuple(graph.o["logits"].shape) != (1, VOCAB)
                or graph.o["logits"].dtype != np.dtype("<u2")):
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
    text = task_text(args["text"]) if kind == "task" else trusted_text(args["text"])
    if kind not in {"task", "interrupt", "cancel"} or text.startswith(("/", "／")):
        raise ValueError("invalid native delegate proposal")
    return DelegationProposal(text, kind)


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
    Only a scoped, current acoustic turn can carry the proposal to admission.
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

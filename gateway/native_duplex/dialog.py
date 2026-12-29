"""Single-row AmphionLive state, shared text prefill and continuous physical frame decode."""
from __future__ import annotations

import json

import numpy as np

from .device import bf16, floats
from .floor import END, PAD
from .interaction import HEADER, TOOL_CLOSE, TOOL_OPEN, LexicalHead, native_system_prompt

_CONTEXT = 1536
_BATCH = 32
_HIDDEN = 2560
_ROW_BYTES = _HIDDEN * 2
_LAYERS = 36
_FLAGS = tuple(np.full((1, 1, 1), flag, np.bool_) for flag in (False, True))
_SCENE_SEPARATOR = (271, 60313, 17501, 510)


def _validity(count):
    pad = 36 - count
    mask = np.zeros((1, 1, 37, 40), dtype="<u2")
    mask[:, :, pad:, :pad] = 0xff80
    return mask


class TextProjection:
    """Use the real prompt length for the learned causal window, including short languages."""

    def __init__(self, device, spec, weights, name):
        self.net = device._session(name)
        self.io = self.net.io_binding()
        self.options = device.ort.RunOptions()
        self.history = device.allocate([1, 36, 1024])
        self.fused = device.allocate([1, 64, _HIDDEN])
        self.rows = device.allocate([1, 64, 1024])
        self.tokens = device.allocate([1, 64, _HIDDEN])
        self.bias = {k: (np.asarray(v, "<u2"), device.allocate([1, 8, 136, 136]))
                     for k, v in spec["biases"].items()}
        self.prefix = 36 if name == "first" else 72
        if self.prefix == 72:
            self._bind("history", self.history, self.history.shape)
        for key in spec["banks"][name]:
            self._bind(key, weights[key], weights[key].shape)

    def _bind(self, name, data, shape, output=False):
        if np.prod(shape) * data.dtype.itemsize > data.size:
            raise ValueError("oversize prompt binding")
        method = self.io.bind_output if output else self.io.bind_input
        method(name, "cuda", 0, data.number, list(shape), data.ptr)

    def run(self, text, history):
        n = len(text)
        if not 1 <= n <= 64:
            raise ValueError("invalid native prefill length")
        self.history.copy(history)
        values = np.zeros(self.tokens.shape, "<u2")
        values[0, :n] = text
        self.tokens.put(values)
        shape = (1, n, _HIDDEN)
        self._bind("text", self.tokens, shape)
        self._bind("fused", self.fused, shape, True)
        self._bind("history_rows", self.rows, (1, n, 1024), True)
        width = self.prefix + n
        pitch = (width + 7) // 8 * 8
        distance = np.arange(width)[:, None] - np.arange(pitch)[None, :]
        for key, (table, dest) in self.bias.items():
            mask = np.full(dest.shape, 0xff80, np.uint16)
            live = mask.reshape(-1)[:8 * width * pitch].reshape(8, width, pitch)
            valid = (distance >= 0) & (distance < table.shape[1])
            live[:, valid] = table[:, distance[valid]]
            dest.put(mask)
            self._bind(key, dest, (1, 8, width, pitch))
        self.net.run_with_iobinding(self.io, self.options)
        # Only unpadded positions are retained.
        if n < 36:
            history.copy(self.history, offset=n * 2048, size=(36 - n) * 2048)
        history.copy(self.rows, dst=max(0, 36 - n) * 2048,
                     offset=max(0, n - 36) * 2048, size=min(n, 36) * 2048)
        return self.fused


class Thinker:
    """Packed causal attention. Inserted text and interruption replay do not advance time."""

    def __init__(self, device, tokenizer):
        self.device = device
        self.tokenizer = tokenizer
        spec = json.loads(device.files["dialog"].read_bytes())
        self.languages = spec["prefix"]
        banks = spec["banks"]
        self.control = np.asarray(spec["controls"], "<u2").reshape(1, 1, _HIDDEN)
        self.embed = np.memmap(device.files["embedding"], "<u2", "r", shape=(151936, _HIDDEN))
        self.valid = [_validity(i) for i in range(37)]
        self.zeros = np.zeros((1, 1, 1024), "<f4")
        weights = device.parameters("transformer")
        self.single = device.graph("decode", weights)
        self.past = self.single.i["past"]
        self.batch = device.graph("batch", {**weights, "past": self.past})
        self.scratch = device.allocate([2, 8, 768, 128])
        self.freq = np.float32(1.) / np.float32(1e6) ** (np.arange(64, dtype="<f4") / 64)
        weights = device.parameters("fusion", banks["fusion"])
        self.fusion = device.graph("fusion", weights)
        self.tool_history = device.allocate(self.fusion.i["history"].shape)
        self.tool_start = None
        self.text = [TextProjection(device, spec, weights, k) for k in ("message", "first")]
        self.yield_head = device.graph("auxiliary")
        self.lexical = None
        self.position = self.physical = self.keep = self.offset = 0

    def encode(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if any(x < 0 or x >= PAD for x in ids):
            raise ValueError("control token in lexical content")
        return ids

    def decode_interaction(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def start(self, language, history="", persona=""):
        if language not in ("zh", "en"):
            raise ValueError("unsupported language")
        if getattr(self, 'delegation', False):
            ids = self.tokenizer.encode(native_system_prompt(language, persona), add_special_tokens=False).ids
            if not ids or ids[0] != HEADER[0] or ids[-1] != END or len(ids) > 640:
                raise ValueError("invalid native delegation prompt")
        else:
            ids = list(self.languages[language])
        if history:
            scene = self.encode(history)
            ids = [*ids[:-1], *_SCENE_SEPARATOR, *scene[-256:], END]
        self.progress_slots = []
        self.control_origin = None
        self.keep = len(ids)
        self.utterance_start = self.withdrawn = None
        self.tool_start = None
        self.position = self.physical = self.offset = 0
        self.past.zero()
        self.fusion.i["history"].zero()
        self.yield_head.i["history"].zero()
        self._prefill(ids)
        self.device.sync()

    def begin_utterance(self, withdrawn_frames):
        """Keep ordinary listening intact when an unspoken draft loses the floor."""
        here = self.position + self.offset
        # Only a contiguous acoustic span can be attributed to the withdrawn
        # input. Never infer positions across inserted tool or assistant text.
        if withdrawn_frames and self.utterance_start == here - withdrawn_frames:
            first = self.withdrawn[0] if self.withdrawn else self.utterance_start
            self.withdrawn = first, here
        else:
            self.withdrawn = None
        self.utterance_start = here

    def _interaction_event(self, body):
        rendered = "<|im_start|>tool\n" + body + "<|im_end|>"
        ids = self.tokenizer.encode(rendered, add_special_tokens=False).ids
        if not ids or ids[0] != HEADER[0] or ids[-1] != END:
            raise ValueError("invalid native result role")
        self._prefill(ids)

    def interaction_progress(self, origin):
        """Keep a silent submission marker for one correlated control decision."""
        # A normal tool message makes short questions sound like a request to
        # answer the previous task. Reuse the now idle speculative tool buffer.
        self.control_origin = None
        start = self.position + self.offset
        self.tool_history.copy(self.fusion.i["history"])
        self._interaction_event("progress\nsubmitted")
        self.fusion.i["history"].copy(self.tool_history)
        self.progress_slots.append((origin, start, self.position + self.offset))

    def _mask_progress(self, mask):
        # Absolute intervals slide with the existing KV window. A partial
        # marker stays hidden even if its original task is still active.
        first = self.keep + self.offset
        for origin, start, end in self.progress_slots:
            if origin != self.control_origin or start < first:
                mask[..., max(first, start) - self.offset:end - self.offset] = -np.inf

    def interaction_result(self, spoken, status):
        """Insert the checkpoint's real tool-result role, not a forced spoken answer."""
        if status not in ("done", "failed", "stopped"):
            raise ValueError("invalid native result control")
        self.control_origin = None
        self._interaction_event("result " + status + "\n" + spoken)
        return self.encode(spoken)

    def _room(self, n=1):
        if self.position + n <= _CONTEXT:
            return
        # Upstream sliding eviction preserves the prompt and recent rotated keys.
        count = min(768, _CONTEXT - self.keep - max(n, 64))
        old = self.position - count
        for layer in range(_LAYERS):
            pair = self.past.view((2, 8, _CONTEXT, 128), layer * 2 * 8 * _CONTEXT * 128 * 2)
            self.scratch.insert(pair, 0, count, skip=old)
            pair.insert(self.scratch, self.keep, count)
        self.offset += old - self.keep
        self.position = self.keep + count
        self.progress_slots = [slot for slot in self.progress_slots if slot[2] > self.keep + self.offset]

    def _prefill(self, ids):
        for start in range(0, len(ids), 64):
            current = ids[start:start + 64]
            source = self.text[int(self.position == 0)]
            fused = source.run(self.embed[current], self.fusion.i["history"])
            self._room(len(current))
            for off in range(0, len(current), _BATCH):
                self._forward(self.batch, fused, min(_BATCH, len(current) - off), off)

    def _forward(self, net, x, n, off=0):
        """Attend over live history plus a causal block. Never commit padding to KV."""
        width = net.i["x"].shape[1]
        start = self.position + self.offset
        pos = np.arange(start, start + width, dtype="<f4")
        phase = pos[:, None] * self.freq[None, :]
        angle = np.concatenate((phase, phase), axis=1)[:, None, :]
        mask = np.full((1, 1, width, _CONTEXT + width), -np.inf, "<f4")
        mask[:, :, :, :self.position] = 0.
        if self.progress_slots:
            self._mask_progress(mask)
        # Only the non-acoustic proposal body excludes a superseded request.
        # The prompt, current input and subsequent recall retain their slots.
        if self.tool_start is not None and self.withdrawn is not None:
            left, right = self.withdrawn
            mask[..., max(self.keep, left - self.offset):max(self.keep, right - self.offset)] = -np.inf
        mask[:, :, :, _CONTEXT:] = np.triu(np.full((width, width), -np.inf, "<f4"), k=1)
        net.feed(sin=bf16(np.sin(angle)), cos=bf16(np.cos(angle)), mask=mask)
        net.i["x"].copy(x, offset=off * _ROW_BYTES, size=width * _ROW_BYTES)
        net.run()
        self.past.insert(net.o["delta"], self.position, n)
        self.position += n
        return net.o["hidden"]

    def listening_point(self):
        """Keep the prefix and live histories while preparing at most six ticks."""
        # No eviction inside a reversible suffix. The causal mask already
        # excludes KV positions beyond the restored position.
        if self.position + len(HEADER) + 6 > _CONTEXT or self.tool_start is not None:
            return None
        return (self.position, self.offset, self.physical, self.fusion.i["history"].get(),
                self.yield_head.i["history"].get())

    def restore_listening(self, point, frames):
        position, offset, physical, fusion, yielded = point
        if (self.offset != offset or not self.keep <= position <= self.position
                or self.physical != physical + len(frames) or len(frames) > 5):
            raise RuntimeError("invalid listening prefix")
        self.position, self.physical = position, physical
        self.fusion.i["history"].put(fusion)
        self.yield_head.i["history"].put(yielded)
        self.tool_start = self.control_origin = None
        for dense in frames:
            self.step(PAD, False, True, dense)

    def _advance(self, token, yielded, closed, dense):
        self._room()
        acoustic = dense is not None
        f = self.fusion
        text = self.control if yielded else self.embed[token].reshape(1, 1, _HIDDEN)
        f.feed(text=text, dense=dense.reshape(1, 1, 1024) if acoustic else self.zeros,
               has=_FLAGS[acoustic], closed=_FLAGS[closed])
        f.run()
        f.i["history"].copy(f.o["new_history"])
        return self._forward(self.single, f.o["fused"], 1)

    def header(self, tokens):
        """Consume the exact forced prefix. There is no choice of token here.

        Preserve every fusion/KV transition. No one consumes the diagnostic
        vocabulary projection at these non-acoustic positions.
        """
        for token in tokens:
            self._advance(token, False, False, None)
        # Output remains fenced on successful native insertion.
        self.device.sync()

    def enable_interaction(self, *, delegate_enabled=False):
        """Load the existing lexical graph only inside the model owner."""
        self.delegation = delegate_enabled
        if self.lexical is None:
            self.lexical = LexicalHead(self.device)

    def interaction_header(self, *, delegate_enabled=False, tool_only=False):
        """The trained assistant prefix is non-acoustic; choose its real first word."""
        if self.lexical is None:
            raise RuntimeError("native interaction not enabled")
        # A tool-only message is a proposal to Chat. Leaving its non-acoustic
        # suffix in the listening context makes the model wait for a result
        # through the next user turn. Preserve the live state on device.
        start = None
        if delegate_enabled:
            self.tool_history.copy(self.fusion.i["history"])
            start = self.position + self.offset
        for token in HEADER:
            x = self._advance(token, False, False, None)
        choice = self.lexical.predict(x, delegate_enabled=delegate_enabled, require_word=True)
        self.tool_start = None
        if start is not None and (tool_only or choice.token == TOOL_OPEN):
            self.tool_start = (start, True)
            if choice.token != TOOL_OPEN:
                # A speculative follow-up must not write an invisible assistant turn.
                self.discard_tool()
        return choice

    def interaction_tool_step(self, token):
        """Generated tool body occupies nonacoustic slots as upstream v5.1."""
        if self.lexical is None:
            raise RuntimeError("native interaction not enabled")
        if token == TOOL_OPEN and self.tool_start is None:
            # A direct call has no separate assistant header. Preserve its
            # preceding physical input if the caller interrupts the tool body.
            self.tool_history.copy(self.fusion.i["history"])
            self.tool_start = (self.position + self.offset, False)
        return self.lexical.predict(self._advance(token, False, False, None), delegate_enabled=True)

    def finish_tool(self):
        """Return the next physical input after a complete, decoded proposal."""
        if self.tool_start is None or not self.tool_start[1]:
            # Inline calls belong to an already spoken response.
            self.tool_start = None
            self._advance(TOOL_CLOSE, False, False, None)
            return END
        self.discard_tool()
        return PAD

    def discard_tool(self):
        """Forget an uncommitted non-acoustic suffix before any new physical input."""
        saved, self.tool_start = self.tool_start, None
        if saved is None:
            return
        start, _ = saved
        # _room may have slid the KV window during the bounded tool decode.
        # Truncating its visible length masks discarded slots until overwritten.
        position = start - self.offset
        if not self.keep <= position <= self.position:
            raise RuntimeError("native tool prefix outside retained context")
        self.position = position
        self.fusion.i["history"].copy(self.tool_history)

    def interaction_step(self, token, yielded, closed, dense, *, pad_bias=0.0, delegate_enabled=False,
                         control_origin=None):
        """One physical native frame, genuine lexical and independent yield outputs."""
        if self.lexical is None or dense is None:
            raise RuntimeError("native interaction not enabled")
        self.control_origin = control_origin
        self.tool_start = None
        x = self._advance(token, yielded, closed, dense)
        score = self._observe_yield(x, closed)
        choice = self.lexical.predict(x, pad_bias=pad_bias, delegate_enabled=delegate_enabled)
        return choice, score

    def step(self, token, yielded, closed, dense):
        """Advance the acoustic clock during correlated, verbatim result speech."""
        if dense is None:
            raise ValueError("missing native acoustic position")
        # A yield or deferred physical input makes an interrupted call final.
        self.control_origin = self.tool_start = None
        return self._observe_yield(self._advance(token, yielded, closed, dense), closed)

    def _observe_yield(self, x, closed):
        y = self.yield_head
        y.i["dense"].copy(self.fusion.i["dense"])
        y.i["hidden"].copy(x)
        y.feed(text=_FLAGS[not closed], valid=self.valid[min(self.physical, 36)])
        y.run()
        y.i["history"].copy(y.o["next_history"])
        self.physical += 1
        value = floats(y.o["selected"].get()) + floats(y.o["delta"].get())
        return (1 / (1 + np.exp(-value))).item()

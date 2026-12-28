"""Single-row AmphionLive state, shared text prefill and continuous physical frame decode."""
from __future__ import annotations

import json

import numpy as np

from .device import floats
from .floor import END, PAD
from .interaction import HEADER, LexicalHead, native_system_prompt

_CONTEXT = 1536
_BATCH = 32
_FLAGS = tuple(np.full((1, 1, 1), flag, np.bool_) for flag in (False, True))
_RESULT_HEADER = (151644, 14172, 198, 1382, 2814, 198)
_SCENE_SEPARATOR = (271, 60313, 17501, 510)


def _validity(count):
    pad = 36 - count
    mask = np.zeros((1, 1, 37, 40), dtype="<u2")
    mask[:, :, pad:, :pad] = 0xff80
    return mask


def _parameters(device, stem, blocks):
    bank = {}
    with device.files[stem + "_weights"].open("rb") as stream:
        for k, v in blocks.items():
            stream.seek(v["start"])
            value = device.allocate(v["shape"], {16: "bfloat16", 1: "float"}[v["type"]])
            array = np.frombuffer(stream.read(v["size"]), value.dtype)
            value.put(array.reshape(value.shape))
            bank[k] = value
            if len(bank) % 8 == 0:
                device.sync()
    device.sync()
    return bank


class TextProjection:
    """Use the real prompt length for the learned causal window, including short languages."""

    def __init__(self, device, spec, weights, name):
        self.net = device._session(name)
        self.io = self.net.io_binding()
        self.options = device.ort.RunOptions()
        self.history = device.allocate([1, 36, 1024])
        self.fused = device.allocate([1, 64, 1024])
        self.rows = device.allocate([1, 64, 1024])
        self.tokens = device.allocate([1, 64, 1024])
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
        shape = (1, n, 1024)
        self._bind("text", self.tokens, shape)
        self._bind("fused", self.fused, shape, True)
        self._bind("history_rows", self.rows, shape, True)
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
        self.control = np.array(spec["controls"], "<u2").reshape(1, 1, 1024)
        self.embed = np.memmap(device.files["lexical_weights"], "<u2", "r",
                                 offset=banks["embed"]["start"], shape=(151936, 1024))
        self.valid = [_validity(i) for i in range(37)]
        self.zeros = np.zeros((1, 1, 1024), "<f4")
        self.batch = device.graph("batch")
        self.stacks = []
        self.layers = []
        self.blocks = []
        for start in (0, 14):
            key = "blk" + str(start)
            net = device.graph(key, _parameters(device, key, banks[key]))
            self.blocks.append(net)
            bank = {"past": net.i["past"]}
            for i in range(14):
                prefix = f"model.layers.{start + i}."
                weights = {k: net.i[prefix + k] for k in self.batch.i if k.endswith(".weight")}
                if len(weights) != 11 or any(
                    buf.shape != self.batch.i[name].shape or buf.dtype != self.batch.i[name].dtype
                    for name, buf in weights.items()
                ):
                    raise ValueError("invalid attention block")
                self.layers.append((net.i["past"], i, weights))
                bank.update({f"model.layers.{i}.{k}": v for k, v in weights.items()})
            self.stacks.append(device.graph("insert", bank, bounds={"length": _CONTEXT, "count": 64}))
        weights = _parameters(device, "fusion", banks["fusion"])
        self.fusion = device.graph("fusion", weights)
        self.text = [TextProjection(device, spec, weights, k) for k in ("message", "first")]
        self.yield_head = device.graph("auxiliary")
        # Qualification explicitly enables the reused existing lexical graph.
        # The incumbent protected forced-reply path remains unchanged.
        self.lexical = None
        self.mask = np.empty((1, 1, _CONTEXT), "<f4")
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
        self.keep = len(ids)
        self.position = self.physical = self.offset = 0
        self.mask.fill(-np.inf)
        self.fusion.i["history"].zero()
        self.yield_head.i["history"].zero()
        for block in self.blocks:
            block.i["past"].zero()
        self._prefill(ids)
        self.device.sync()

    def result(self, spoken):
        words = self.encode(spoken)
        if not words:
            raise ValueError("empty speech")
        self._prefill([*_RESULT_HEADER, *words, END])
        return words

    def interaction_user(self, words):
        """Restore the independently witnessed correction after acoustic yield."""
        header = self.tokenizer.encode("<|im_start|>user\n", add_special_tokens=False).ids
        if not header or header[0] != HEADER[0]:
            raise ValueError("invalid native user role")
        self._prefill([*header, *self.encode(words), END])

    def interaction_result(self, spoken, status):
        """Insert the checkpoint's real tool-result role, not a forced spoken answer."""
        if status not in ("done", "failed", "stopped"):
            raise ValueError("invalid native result control")
        rendered = "<|im_start|>tool\nresult " + status + "\n" + spoken + "<|im_end|>"
        ids = self.tokenizer.encode(rendered, add_special_tokens=False).ids
        if not ids or ids[0] != HEADER[0] or ids[-1] != END:
            raise ValueError("invalid native result role")
        self._prefill(ids)

    def _room(self, n=1):
        if self.position + n <= _CONTEXT:
            return
        # Upstream sliding eviction preserves the prompt and recent rotated keys.
        count = 768
        old = self.position - count
        scratch = self.batch.i["past"]
        for cache, layer, _ in self.layers:
            scratch.copy(cache, offset=layer * scratch.size, size=scratch.size)
            cache.insert(scratch, self.keep, count, layer=layer, skip=old)
        self.offset += old - self.keep
        self.position = self.keep + count
        self.mask[:, :, self.position:] = -np.inf

    def _prefill(self, ids):
        for start in range(0, len(ids), 64):
            current = ids[start:start + 64]
            source = self.text[int(self.position == 0)]
            fused = source.run(self.embed[current], self.fusion.i["history"])
            if self.position:
                self._room(len(current))
                self._message(fused, len(current))
            else:
                for off in range(0, len(current), _BATCH):
                    self._extend(fused, min(_BATCH, len(current) - off), off)

    def _message(self, x, n):
        """Native input-dependent attention length and RMS reduction for result text."""
        end = self.position + n
        pos = np.arange(self.position, end, dtype="<f4")
        mask = np.where(np.arange(end)[None, :] <= pos[:, None], 0., -np.inf)
        # Each half reads its own resident, strided KV bank in the ORT CUDA
        # stream. Only the exact unpadded rows are visible to the projection.
        for stack in self.stacks:
            stack.resize(length=end, count=n)
            stack.feed(rotary=(pos + self.offset).reshape(1, 1, n, 1), mask=mask.astype("<f4")[None])
            stack.i["x"].copy(x, size=n * 2048)
            stack.run()
            stack.i["past"].insert(stack.o["delta"], self.position, n)
            x = stack.o["hidden"].view((1, n, 1024), 13 * n * 2048)
        self.mask[:, :, self.position:end] = 0
        self.position = end

    def _extend(self, x, n, off=0):
        pos = np.arange(self.position, self.position + _BATCH, dtype="<i8")
        mask = np.where(np.arange(_CONTEXT)[None, :] <= pos[:, None], 0., -np.inf)
        a = self.batch
        a.feed(write=pos.reshape(1, 1, _BATCH, 1),
               rotary=(pos + self.offset).astype("<f4").reshape(1, 1, _BATCH, 1),
               mask=mask.astype("<f4")[None])
        tmp = a.i["past"]
        for cache, layer, weights in self.layers:
            for name, src in weights.items():
                a.i[name].copy(src)
            tmp.copy(cache, offset=layer * tmp.size, size=tmp.size)
            if x is a.o["hidden"]:
                a.i["x"].copy(x)
            else:
                a.i["x"].copy(x, offset=off * 2048, size=_BATCH * 2048)
            a.run()
            cache.insert(a.o["delta"], self.position, n, layer=layer)
            x = a.o["hidden"]
        self.mask[:, :, self.position:self.position + n] = 0
        self.position += n

    def _advance(self, token, yielded, closed, dense):
        self._room()
        acoustic = dense is not None
        f = self.fusion
        slot = self.position
        text = self.control if yielded else self.embed[token].reshape(1, 1, 1024)
        f.feed(text=text, dense=dense.reshape(1, 1, 1024) if acoustic else self.zeros,
               has=_FLAGS[acoustic], closed=_FLAGS[closed])
        f.run()
        f.i["history"].copy(f.o["new_history"])
        self.mask[:, :, slot] = 0
        x = f.o["fused"]
        write = np.array([slot], "<i8")
        rotary = np.array([slot + self.offset], "<f4")
        for net in self.blocks:
            net.i["x"].copy(x)
            net.feed(write=write, rotary=rotary, mask=self.mask)
            net.run()
            net.i["past"].insert(net.o["delta"], slot)
            x = net.o["hidden"]
        self.position += 1
        return x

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

    def interaction_header(self, *, delegate_enabled=False):
        """The trained assistant prefix is non-acoustic; choose its real first word."""
        if self.lexical is None:
            raise RuntimeError("native interaction not enabled")
        for token in HEADER:
            x = self._advance(token, False, False, None)
        return self.lexical.predict(x, delegate_enabled=delegate_enabled, require_word=True)

    def interaction_tool_step(self, token):
        """Generated tool body occupies nonacoustic slots as upstream v5.1."""
        if self.lexical is None:
            raise RuntimeError("native interaction not enabled")
        return self.lexical.predict(self._advance(token, False, False, None), delegate_enabled=True)

    def interaction_step(self, token, yielded, closed, dense, *, pad_bias=0.0, delegate_enabled=False):
        """One physical native frame, genuine lexical and independent yield outputs."""
        if self.lexical is None or dense is None:
            raise RuntimeError("native interaction not enabled")
        x = self._advance(token, yielded, closed, dense)
        score = self._observe_yield(x, closed)
        choice = self.lexical.predict(x, pad_bias=pad_bias, delegate_enabled=delegate_enabled)
        return choice, score

    def step(self, token, yielded, closed, dense):
        """Compatibility of existing terminal-answer qualification; no lexical proposal."""
        if dense is None:
            raise ValueError("missing native acoustic position")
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

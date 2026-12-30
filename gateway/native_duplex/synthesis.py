"""Stream AmphionLive's native Talker, feedback, ten flow steps and cached vocoder.

Only already-authorized lexical tokens are supplied. Audio patches are generated
incrementally and fed back into the model. No playback or network is opened here.
"""
from __future__ import annotations

import json
from collections import deque
from itertools import pairwise
from time import perf_counter

import numpy as np

from .device import Device, bf16, floats
from .speech import ACOUSTIC_END, SpeechChunk, WAIT


def _attention_mask(valid, capacity, previous, current):
    if not 0 <= valid <= capacity:
        raise ValueError("invalid acoustic history")
    n = previous + current
    result = np.full((1, 1, n, (capacity + n + 7) // 8 * 8), 0xff80, np.uint16)
    result[:, :, :, :valid] = 0
    for i in range(previous):
        result[:, :, i, capacity:capacity+i+1] = 0
    result[:, :, previous:, capacity:capacity+n] = 0
    return result


def _bank(device, plan):
    """Keep one packed, GPU-resident copy for both batch prefill and vector decode."""
    result = {}
    with device.files["talker_weights"].open("rb") as stream:
        for name, item in plan.items():
            size = item["size"]
            stream.seek(item["start"])
            arr = np.frombuffer(stream.read(size), np.uint8)
            buf = device.allocate([size], "uint8")
            buf.put(arr)
            result[name] = buf
            if len(result) % 7 == 0:
                device.sync()
    if len(result) != 28 * 7:
        raise ValueError("incomplete Talker layers")
    return result


def _flow_layers(device, layout):
    result = {}
    with device.files["flow_weights"].open("rb") as stream:
        for key, value in layout.items():
            stream.seek(value["start"])
            tensor = device.allocate(value["shape"])
            x = np.frombuffer(stream.read(value["size"]), tensor.dtype)
            tensor.put(x.reshape(tensor.shape))
            result[key] = tensor
            if len(result) % 8 == 0:
                device.sync()
    device.sync()
    return result


class AcousticFlow:
    """The ten ODE evaluations each have their own causal KV state."""

    def __init__(self, device, control):
        weights = _flow_layers(device, json.loads(device.files["flow_layout"].read_bytes()))
        device.mark("weights", "flow")
        self.short = device.graph("step128", weights)
        self.long = device.graph("step640", weights)
        self.graph = self.short
        self.projector = device.graph("cond")
        self.device = device
        self.pages = []
        self._extend()
        device.mark("cache", "flow")
        self.modulation = device.allocate([10, 2, 110, 1024])
        self.modulation.put(control["mods"])
        self.null = device.allocate([1, 1, 1024])
        self.null.put(control["null"])
        self.rotation = {k: control[k] for k in ("sin", "cos")}

    def _extend(self):
        # Keep even the first 180 MiB page in pinned RAM. Only valid KV
        # positions cross PCIe and the graph still binds device buffers.
        if len(self.pages) >= 5:
            raise MemoryError("flow context exhausted")
        if not self.pages and self.device.free() < 2560 * 1024**2:
            raise MemoryError("insufficient cache reserve")
        self.pages.append([self.device.pinned([72, 16, 128, 64]) for _ in range(10)])

    def release_tail(self):
        """Reuse one pinned page and release additional history on drain."""
        if len(self.pages) > 1:
            self.device.release_pinned(buf for page in self.pages[1:] for buf in page)
            del self.pages[1:]

    def _project(self, hidden, first):
        p = self.projector
        p.i["hidden"].copy(hidden)
        p.run()
        current = self.graph.i["current"]
        current.copy(p.o["cond"])
        if first:
            current.copy(self.null, self.null.size)

    def start(self, hidden):
        # Every valid page position is overwritten before it is read. Old pages
        # have zero valid length at start, and the bound device inputs are cleared.
        self.graph = self.short
        self.short.i["cache"].zero()
        self.long.i["cache"].zero()
        self._project(hidden, True)

    def advance(self, index, hidden, history, noise):
        if not 1 <= index < 128:
            raise RuntimeError("native patch limit exceeded")
        offset = (index - 1) * 5
        if offset > 128 and self.graph is self.short:
            self.long.i["current"].copy(self.short.i["current"])
            self.graph = self.long
        src, dst = self.graph.i, self.graph.o
        for row in range(2):
            src["prev"].copy(src["current"], row * 10240, row * 2048, 2048)
            src["prev"].copy(history, row * 10240 + 2048)
        self._project(hidden, False)
        self.graph.feed(
            z=noise, bias=_attention_mask(offset, src["cache"].shape[-2], 5, 5),
            **{k: v[:, offset:offset+10].reshape(1, 1, 10, 64) for k, v in self.rotation.items()},
        )
        if offset + 5 > len(self.pages) * 128:
            self._extend()
        for i in range(10):
            modulation = src["mods"]
            modulation.copy(self.modulation, offset=i * modulation.size, size=modulation.size)
            for index in range((offset + 127) // 128):
                start = index * 128
                src["cache"].insert(self.pages[index][i], start, min(128, offset - start))
            self.graph.run()
            index, start = divmod(offset, 128)
            count = min(128 - start, 5)
            self.pages[index][i].insert(dst["update"], start, count)
            if count < 5:
                self.pages[index + 1][i].insert(dst["update"], 0, 5 - count, skip=count)
            if i < 9:
                src["z"].copy(dst["result"])
        return dst["result"]


class Vocoder:
    def __init__(self, device, assets):
        self.front = device.graph("front")
        self.wave = device.graph("wave")
        self.reset_state = {k: assets[k] for k in ("h", "c", "past")}

    def start(self):
        self.front.feed(h=self.reset_state["h"], c=self.reset_state["c"])
        self.wave.feed(past=self.reset_state["past"])

    def decode(self, audio):
        a, b = self.front, self.wave
        a.feed(audio=audio)
        a.run()
        b.i["frames"].copy(a.o["frames"])
        b.run()
        a.i["h"].copy(a.o["h_next"])
        a.i["c"].copy(a.o["c_next"])
        b.i["past"].copy(b.o["next"])
        samples = floats(b.o["samples"].get().reshape(-1))
        if len(samples) != 7680 or not np.isfinite(samples).all() or np.abs(samples).max() > 1:
            raise RuntimeError("invalid native audio")
        return np.rint(samples * 32767).astype("<i2").tobytes()


class Talker:
    """Generate at most one cancelable 160 ms patch per call."""

    def __init__(self, device: Device, recipe, vocoder, random=None):
        self.device = device
        self.random = random if random is not None else np.random.default_rng()
        self.embedding = np.memmap(device.files["talker_embed"], "<u2", "r", shape=(151672, 1536))
        self.prompt = recipe["prefix"]
        bank = _bank(device, recipe["bank"])
        device.mark("weights", "talker")
        self.initial = device.graph("initial", bank)
        self.initial.feed(pos=np.arange(7, dtype="i8")[None])
        self.decoder = device.graph("llm", bank)
        self.feedback = device.graph("feedback")
        self.eos = device.graph("eos")
        with np.load(device.files["speaker"], allow_pickle=False) as control:
            self.flow = AcousticFlow(device, control)
            self.vocoder = vocoder
            self.feedback.feed(scale=control["scale"], shift=control["shift"])
            self.silence = control["silence"]
        self.last_timings = ()
        self.queue = deque()
        self.cancel()
        self._prime_silence()
        device.sync()

    def condition(self, data: bytes | None) -> None:
        """Replace the conditional half on the synthesis thread, between turns."""
        if self.tokens or self.queue or self.streaming:
            raise RuntimeError("speech in progress")
        if data is not None and (not isinstance(data, bytes) or len(data) != 10 * 110 * 1024 * 2):
            raise ValueError("invalid speaker tensor")
        with np.load(self.device.files["speaker"], allow_pickle=False) as controls:
            mods = controls["mods"]
        if data is not None:
            mods[:, 0] = np.frombuffer(data, dtype="<u2").reshape(10, 110, 1024)
        self.cancel()
        for prefix in self.flow.pages[0]:
            prefix.zero()
        for graph in (self.flow.short, self.flow.long):
            graph.i["cache"].zero()
            graph.i["mods"].zero()
        self.flow.modulation.put(mods)
        self.device.sync()

    def cancel(self):
        self.flow.release_tail()
        self.queue.clear()
        self.tokens = ()
        self.streaming = False
        self.index = 0
        self.pos = 0
        self.hidden = None

    def start(self, chunks):
        self.cancel()
        self.queue.extend(chunks)
        if not self.queue:
            raise ValueError("empty native speech")

    def start_stream(self, chunks):
        self.start(chunks)
        self.streaming = True

    def append_stream(self, chunks, *, final=False):
        if not self.streaming:
            raise ValueError("native text stream closed")
        self.queue.extend(chunks)
        if final:
            self.streaming = False

    def _begin(self, chunk: SpeechChunk):
        self.tokens = chunk.tokens
        if not 2 <= len(self.tokens) <= 49 or self.tokens[-1] != ACOUSTIC_END:
            raise ValueError("invalid native sequence")
        if any(t < 0 or t >= 151643 for t in self.tokens[:-1]):
            raise ValueError("invalid lexical token")
        self._prime(self.tokens[0])

    def _prime(self, token):
        # The seven-token graph shares the 196 packed projections with
        # single-row decoding. Each layer expands only its live matrices.
        self.initial.feed(hidden=self.embedding[[*self.prompt, token]][None])
        self.initial.run()
        self.decoder.i["past"].zero()
        self.decoder.i["past"].insert(self.initial.o["past7"])
        self.flow.start(self.initial.o["final_output"])
        self._seed()
        self.vocoder.start()
        self.pos = 7
        self.index = 0
        self._decode()

    def _prime_silence(self):
        """Compute the fixed empty-context feedback once, before receiving any speech."""
        fb = self.feedback
        fb.i["cache"].zero()
        fb.i["prev_tail"].zero()
        fb.feed(patch=self.silence, attn_bias=_attention_mask(0, 256, 2, 0))
        fb.run()
        self.seed = {}
        for name in ("current", "tail", "embedding", "history"):
            target = self.device.allocate(fb.o[name].shape)
            target.copy(fb.o[name])
            self.seed[name] = target

    def _seed(self):
        fb = self.feedback
        fb.i["cache"].zero()
        fb.i["cache"].insert(self.seed["current"], 0)
        fb.i["prev_tail"].copy(self.seed["tail"])
        fb.o["history"].copy(self.seed["history"])
        self.decoder.i["hidden"].copy(self.seed["embedding"])

    def _decode(self):
        n = self.decoder
        n.feed(pos=np.array([[self.pos]], "i8"))
        n.run()
        n.i["past"].insert(n.o["add_kv"], self.pos)
        self.pos += 1
        self.hidden = n.o["final_output"]

    def _return_patch(self):
        fb = self.feedback
        fb.feed(attn_bias=_attention_mask(2 * self.index, 256, 2, 0))
        fb.run()
        fb.i["cache"].insert(fb.o["current"], 2 * self.index)
        fb.i["prev_tail"].copy(fb.o["tail"])
        self.decoder.i["hidden"].copy(fb.o["embedding"])

    def _finished(self):
        if self.index < len(self.tokens) - 1:
            return False
        self.eos.i["hidden"].copy(self.hidden)
        self.eos.run()
        p = self.eos.o["probability"].get().ravel()
        if not np.isfinite(p).all() or abs(float(p.sum()) - 1.0) > 1e-5:
            raise RuntimeError("invalid acoustic stop probability")
        return p[1] > 0.8

    def step(self):
        start = perf_counter()
        if not self.tokens:
            if not self.queue:
                self.flow.release_tail()
                return WAIT if self.streaming else None
            self._begin(self.queue.popleft())
        elif self.index:
            # The next token consumes the feedback. The preceding audio
            # did not depend on its decode and could reach the device first.
            self._decode()
        self.index += 1
        if self.index < len(self.tokens):
            entry = self.embedding[self.tokens[self.index]]
            self.decoder.feed(hidden=entry.reshape(1, 1, 1536))
            self._decode()
        stop = self._finished()
        after_token = perf_counter()
        noise = bf16(self.random.standard_normal((1, 4, 128), dtype=np.float32))
        patch = self.flow.advance(self.index, self.hidden, self.feedback.o["history"], noise)
        after_flow = perf_counter()
        self.feedback.i["patch"].copy(patch)
        self._return_patch()
        if stop:
            self._decode()
        after_feedback = perf_counter()
        pcm = self.vocoder.decode(self.feedback.o["audio"])
        elapsed = (start, after_token, after_flow, after_feedback)
        self.last_timings = tuple(round(1000 * (y - x), 4) for x, y in pairwise(elapsed))
        if stop:
            self.tokens = ()
        return pcm

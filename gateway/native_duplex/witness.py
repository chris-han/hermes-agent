"""Ephemeral, parallel CPU evidence. Only the closed utterance can leave this owner."""
from __future__ import annotations

import asyncio
import inspect
import re
from array import array
from dataclasses import dataclass
from pathlib import Path

from .speech import FRAME_BYTES, trusted_text


@dataclass(frozen=True, slots=True)
class Reading:
    text: str
    confirm: bool


def open_witness():
    """Use only the registered, bundled SenseVoice backend for the authorized profile."""
    from agent.transcription_registry import get_provider
    from hermes_cli.plugins import _ensure_plugins_discovered
    from pm.paths import repo_root

    _ensure_plugins_discovered()
    provider = get_provider("sensevoice")
    package = repo_root().resolve()
    expected = package / "plugins/sensevoice_stt/provider.py"
    if (not provider or Path(inspect.getfile(type(provider))).resolve() != expected
            or expected.resolve() != expected or not provider.is_available()):
        raise RuntimeError("bundled local speech witness unavailable")
    with provider._lock:
        recognizer = provider._recognizer(duplex=True)

    def listen(pcm):
        import numpy as np

        with provider._lock:
            if recognizer is not provider._recognizer(duplex=True):
                raise RuntimeError("local speech assets changed")
            stream = recognizer.create_stream()
            stream.accept_waveform(16000, np.frombuffer(pcm, "<i2").astype("f4") / 32768)
            recognizer.decode_stream(stream)
            return stream.result.text

    return listen


# Orthography only. Do not infer a task, replace a value, or use model proposals.
_INITIALS = ("ONNX", "CUDA", "GPU", "CPU", "NPU", "TPU", "VRAM", "RAM", "USB",
             "API", "CLI", "HTTP", "HTTPS", "JSON", "SQL", "PDF", "URL", "AI")
_ACRONYMS = [(re.compile(r"(?<![a-z])" + r"\s*".join(word) + r"(?![a-z])", re.IGNORECASE), word)
             for word in _INITIALS]
_UNIT = re.compile(r"(?<=[0-9零〇一二两三四五六七八九十百千万])级(?=字节)")
_MONTH = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+([1-9]|[12]\d|3[01])((?:19|20|21)\d\d)\b", re.IGNORECASE,
)
_ZH = re.compile(r"[\u3400-\u9fff]")


def spelling(value):
    value = trusted_text(value)
    if value.startswith(("/", "／")):
        raise ValueError("speech is not a command line")
    for pattern, replacement in _ACRONYMS:
        value = pattern.sub(replacement, value)
    value = re.sub(r"ONNX\s*run\s*time\b", "ONNX Runtime", value, flags=re.IGNORECASE)
    value = _MONTH.sub(r"\1 \2 \3", value)
    value = _UNIT.sub("吉", value)
    # Non-unique speech forms are suggestions. Always require the speaker to
    # verify a change to a product name, addressee or ambiguous wording.
    candidate = re.sub(r"(?i)\bkuda\b|\bkua(?=\s+GPU\b)", "CUDA", value)
    candidate = re.sub(r"(?<=给)思绪(?=$|[\s，,。])", "司序", candidate)
    candidate = re.sub(r"(?<=(?:中文|英文))复[数属]$|(?<=只)复数$", "复述", candidate)
    return candidate, candidate != value


def _join(parts):
    text = ""
    confirm = False
    for item in parts:
        words, uncertain = spelling(item)
        if text:
            text += "，" if _ZH.search(text[-1] + words[0]) else ", "
        text += words
        confirm |= uncertain
    return Reading(trusted_text(text), confirm)



def _mixed_pair(left, right):
    return (bool(re.fullmatch("[a-zA-Z ]+", left)) and len(left.split()) > 2
            and _ZH.search(right) and not re.search("[a-zA-Z]", right))


def _contextual(left, right, joined):
    """Offer a mixed-language reading only if both sides are acoustically witnessed.

    Keep all numbers, negations and recognizable Latin suffixes. This is an
    editable suggestion, never a new authority for an ambiguous interpretation.
    """
    parts = joined.split()
    if len(parts) < 3 or not _ZH.search(parts[0]) or not _ZH.search(parts[-1]):
        return None
    tail = " ".join(parts[1:-1])
    if len(tail) < 3 or not left.endswith(" " + tail):
        return None
    facts = r"[0-9零〇一二两三四五六七八九十百千万亿点不未无勿禁止别]"
    if re.findall(facts, right) != re.findall(facts, joined):
        return None
    return (" ".join(parts[:-1]), parts[-1])


class Evidence:
    """One private witness for the current acoustic start, with contiguous PCM checks."""

    def __init__(self, decode):
        self.decode = decode
        self.start = self.last = None
        self.prefix = b""
        self.parts = []
        self.closed = False
        self.early = None
        self.previous = None

    @staticmethod
    def _span(stamp, pcm, delay):
        start, last, cut = stamp
        if (not all(type(n) is int for n in stamp) or not 0 <= start <= last
                or cut - last != delay or len(pcm) > 750 * FRAME_BYTES
                or len(pcm) != (cut + 1 - max(0, start - 5)) * FRAME_BYTES):
            raise ValueError("invalid acoustic span")
        return start, last

    def _read(self, start, last, pcm, segment):
        if self.early:
            origin, end, packet, task = self.early
            self.early = None
            # No provisional word is authoritative. A continuation or even
            # low energy in the additional context requires a fresh full read.
            if ((origin, end) == (start, last) and pcm.startswith(packet)
                    and max(map(abs, array("h", pcm[len(packet):]))) <= 128):
                return task
            self._discard(task)
        return asyncio.create_task(asyncio.to_thread(self.decode, segment))

    def preview(self, stamp, pcm):
        if (not self.closed and self.start is None and self.early is None
                and stamp[2] - stamp[1] == 2):
            start, last = self._span(stamp, pcm, 2)
            if last - start < 40:
                raise ValueError("invalid provisional span")
            task = asyncio.create_task(asyncio.to_thread(self.decode, pcm))
            self.early = start, last, pcm, task
            return
        start, last = self._span(stamp, pcm, 5)
        if (self.closed or (self.start is not None and (start != self.start or last <= self.last))
                or not pcm.startswith(self.prefix)):
            raise ValueError("unrelated acoustic segment")
        # Five quiet frames confirm the boundary. Account for each inter-word
        # silence once, except for two quiet frames of overlapping context.
        left = max(0, len(self.prefix) - 3 * FRAME_BYTES)
        segment = pcm[left:-FRAME_BYTES]
        self.start, self.last, self.prefix = start, last, pcm
        task = self._read(start, last, pcm, segment)
        combined = None
        if self.previous is not None:
            prior, before = self.previous
            if len(pcm) - before <= 71 * FRAME_BYTES:
                # Retain only the small, bounded overlap until the adjacent
                # readings are known, even on very long dictations.
                pair = pcm[before:-FRAME_BYTES]
                combined = asyncio.create_task(self._compare(prior, task, pair))
        self.parts.append((task, combined))
        self.previous = task, left

    async def _compare(self, prior, current, pair):
        left, right = await asyncio.gather(prior, current)
        if _mixed_pair(left, right):
            return _contextual(left, right, await asyncio.to_thread(self.decode, pair))
        return None

    async def finish(self, stamp, pcm):
        if self.closed:
            raise ValueError("spent utterance")
        try:
            if (self._span(stamp, pcm, 13) != (self.start, self.last)
                    or not self.parts or not pcm.startswith(self.prefix)):
                raise ValueError("no matching full microphone evidence")
            self.closed = True
            parts = [await task for task, _ in self.parts]
            uncertain = False
            for index, (_, pair) in enumerate(self.parts):
                alternative = await pair if pair else None
                if alternative:
                    parts[index - 1:index + 1] = alternative
                    uncertain = True
            value = _join(parts)
            return Reading(value.text, uncertain or value.confirm)
        finally:
            self.cancel()

    @staticmethod
    def _discard(task):
        if not task.done():
            task.cancel()
        elif not task.cancelled():
            task.exception()

    def cancel(self):
        self.closed = True
        if self.early:
            self._discard(self.early[-1])
            self.early = None
        self.previous = None
        for calls in self.parts:
            for task in calls:
                if task is not None:
                    self._discard(task)
        self.parts.clear()
        self.prefix = b""

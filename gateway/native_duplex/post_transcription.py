"""Volatile, scoped End-only transcription of native PCM, never recording files."""
from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from sys import byteorder
from threading import Event

from .speech import FRAME_BYTES

_MAX_BYTES = 24 * 1024 * 1024
_CHUNK_SAMPLES = 16000 * 15
_MAX_CHARS = 24000


def _samples(raw):
    values = array("h")
    values.frombytes(raw)
    if byteorder != "little":
        values.byteswap()
    return values


def _lead(raw):
    # Exact renderer native-duplex-contract.playbackLead, in signed PCM units.
    quiet = 0
    for sample in _samples(raw):
        if abs(sample) > 16:
            break
        quiet += 1
    return max(0, quiet - 2880)


def _downsample(raw):
    values = _samples(raw)
    data = array("h", (sum(values[i:i + 3]) // 3 for i in range(0, len(values), 3)))
    if byteorder != "little":
        data.byteswap()
    return bytearray(data.tobytes())


def _erase(buffer):
    # Release the only owned, mutable retained PCM. This is not a guarantee of
    # secure physical RAM erasure (audio/device/model libraries own their copies).
    zero = b"\0" * 65536
    for pos in range(0, len(buffer), len(zero)):
        buffer[pos:pos + len(zero)] = zero[:min(len(zero), len(buffer) - pos)]
    buffer.clear()


@dataclass
class _Reply:
    frame: int
    lead: int
    pcm: bytearray = field(default_factory=bytearray)
    played: int = 0
    complete: bool = False


class PostCapture:
    """Independent bounded local buffer; never blocks or feeds the live model."""

    def __init__(self, epoch, limit=_MAX_BYTES):
        self.epoch, self.limit = epoch, limit
        self.microphone = bytearray()
        self.replies = {}
        self.bytes = 0
        self.partial = self.capped = False
        self.cancelled = Event()

    def _extend(self, target, block):
        if self.capped:
            return
        if self.bytes + len(block) > self.limit:
            self.partial = self.capped = True
            return
        try:
            target.extend(block)
        except MemoryError:
            self.partial = self.capped = True
            return
        self.bytes += len(block)

    def mic(self, frame, block):
        if frame * FRAME_BYTES != len(self.microphone):
            self.partial = True
            return
        self._extend(self.microphone, block)

    def output(self, generation, index, frame, block):
        if self.capped:
            return
        if index == 0:
            self.replies[generation] = _Reply(frame, _lead(block))
        reply = self.replies.get(generation)
        if reply is None or len(reply.pcm) != index * len(block):
            self.partial = True
            return
        self._extend(reply.pcm, block)

    def presentation(self, playback):
        reply = self.replies.get(playback.generation)
        if reply is None:
            return
        if playback.clock:
            reply.played = max(reply.played, playback.played)
            reply.complete = playback.state in ("drained", "interrupted")

    def clear(self):
        _erase(self.microphone)
        for reply in self.replies.values():
            _erase(reply.pcm)
        self.replies.clear()
        self.bytes = 0

    def _chunks(self):
        width = _CHUNK_SAMPLES * 2
        for start in range(0, len(self.microphone), width):
            yield start // 32, "microphone", bytearray(self.microphone[start:start + width]), True
        for reply in self.replies.values():
            # Played samples exclude the renderer's trimmed quiet lead. Never
            # transcribe queued-but-unplayed samples. Unknown cursor => no claim.
            start = reply.lead * 2
            end = start + reply.played * 2
            known_end = min(len(reply.pcm), end)
            if not reply.complete or known_end != end:
                self.partial = True
            if known_end <= start:
                continue
            chunk_bytes = _CHUNK_SAMPLES * 6
            for pos in range(start, known_end, chunk_bytes):
                timestamp = reply.frame * 80 + (pos - start) // 96
                yield timestamp, "assistant_playback", _downsample(reply.pcm[pos:min(pos + chunk_bytes, known_end)]), reply.complete

    def transcribe(self, route):
        """Worker owns retained PCM until its finally; no file or cloud route."""
        segments = []
        chars = failures = 0
        try:
            if route is None:
                return {"status": "unavailable", "segments": [], "partial": True}
            for start, channel, pcm, known in self._chunks():
                try:
                    if self.cancelled.is_set():
                        return {"status": "cancelled", "segments": [], "partial": True}
                    if not any(pcm):
                        continue
                    try:
                        result = route.provider.transcribe_pcm(pcm, model=route.model, language=route.language)
                    except Exception:  # Provider boundary: do not log or disclose raw audio/text on failure.
                        result = None
                    if not isinstance(result, dict) or not result.get("success") or not isinstance(result.get("transcript"), str):
                        failures += 1
                        self.partial = True
                        continue
                    text = result["transcript"].strip()
                    if not text:
                        continue
                    if chars + len(text) > _MAX_CHARS or len(segments) >= 2048:
                        self.partial = True
                        break
                    chars += len(text)
                    segments.append({"offset_ms": start, "channel": channel, "text": text,
                                     "boundary_known": known})
                finally:
                    _erase(pcm)
            if self.cancelled.is_set():
                return {"status": "cancelled", "segments": [], "partial": True}
            return {"status": "failed" if failures and not segments else "partial" if self.partial else "completed",
                    "segments": sorted(segments, key=lambda part: part["offset_ms"]),
                    "partial": self.partial, "provider": route.provider.name, "model": route.model}
        finally:
            self.clear()

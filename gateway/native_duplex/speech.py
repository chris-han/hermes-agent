"""Lexical and PCM boundaries, independent of the GPU host and the gateway."""
from __future__ import annotations

import re
import unicodedata
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterator

FRAME_BYTES = 1280 * 2  # 80 ms at 16 kHz, mono, signed little-endian PCM.
PLAY_BYTES = 7680 * 2  # 160 ms at 48 kHz.
FAST_BYTES = 6400 * 2  # Exactly 5/6 of one patch, at the same rate.
DEFAULT_RATE = PLAY_BYTES / FAST_BYTES
ACOUSTIC_END = 151671
# Internal worker-only marker: wait for more local text, not a PCM block.
WAIT = object()
_CONTROL = re.compile(r"<\s*(?:\||/?(?:tool(?:_call|_response)?|function|parameter|agent_event|think)\b)", re.IGNORECASE)
_BOUNDARY = re.compile(r"(?:[。！？；!?;]|\.(?!\d))(?:[”’\"]|\s)*")


def trusted_text(value: object) -> str:
    """Validate form only. Callers must authenticate and consume the matching admission first."""
    if not isinstance(value, str) or not value.strip() or len(value) > 600 or _CONTROL.search(value):
        raise ValueError("invalid voice text")
    if any(unicodedata.category(c) in ("Cc", "Cs", "Cf") and c not in "\r\n\t" for c in value):
        raise ValueError("non-printable voice text")
    return value.strip()


# A tool prediction can reproduce an explicit request to wait, stop, or
# withhold action. Reject those proposals before admission. A trailing limit
# on an affirmative task (e.g. read only, do not send) stays attached to it.
_WITHHELD = re.compile(
    r"^(?:(?:好的?|那个|嗯|麻烦|请|你|先|暂时|现在|还是|就|再|给我)[，, ]*)*"
    r"(?:不要|别|不用|不必|无需|不能|不允许|不需要|请勿|勿|取消|停(?:下|止|一停)|等等|等一?[下会]|稍等)"
    r"|^(?:please\s+)?(?:don['’]t|do\s+not|never|no\s+need|wait|hold\s+on|stop|cancel|pause)\b"
    r"|(?:我)?(?:还)?(?:没|没有)(?:说|讲|问|输入|发)完"
    r"|\bi(?:['’]m| am)\s+not\s+(?:done|finished)\b", re.IGNORECASE,
)


# A turn can begin with a request to pause and then replace it explicitly.
# Check the replacement clause for a withheld request too. Never rewrite
# what the model proposed or drop any constraints from the actual admission.
_CORRECTION = re.compile(
    r"^(?:(?:等等|等一?[下会]|稍等)\s*[,。.!]\s*我改(?:变)?主意了"
    r"|(?:wait|hold on)\s*[,!.]\s*i(?:'ve| have)? changed my mind)"
    r"\s*[,。.!]\s*(?:请|麻烦|只(?!是)|改[成为]|(?:please|just|only)\b)[,\s]*", re.IGNORECASE,
)


def task_text(value: object) -> str:
    text = trusted_text(value)
    normalized = unicodedata.normalize("NFKC", text).lstrip(" ，,。.!！?？")
    normalized = _CORRECTION.sub("", normalized, count=1)
    if not normalized.strip(" ,。.!?") or normalized.startswith("/") or _WITHHELD.search(normalized):
        raise ValueError("withheld or incomplete voice request")
    return text


def ready_sentence(value: str) -> tuple[str, str]:
    """Flush only a stable phrase boundary, never a partial decimal or word."""
    end = 0
    for boundary in _BOUNDARY.finditer(value):
        punctuation = value[boundary.start()]
        if punctuation == "." and (boundary.end() == len(value) or not value[boundary.start()+1].isspace()):
            continue
        end = boundary.end()
    return value[:end], value[end:]


# Only a complete numeric utterance can use this Talker spelling. Preserve
# prose, identifiers, versions, dates and the exact Thinker / Chat receipt.
_DECIMAL = r"-?[0-9]+(?:\.[0-9]+)?"
_ARITHMETIC = re.compile(rf"{_DECIMAL}(?:\s*(?:加|减|乘以?|除以|等于)\s*{_DECIMAL})*[。！？!?]?")
_DIGITS = str.maketrans("0123456789", "零一二三四五六七八九")


def _four_places(group: str) -> str:
    spoken = ""
    for digit, unit in zip(group.zfill(4), ("千", "百", "十", "")):
        if digit != "0":
            spoken += digit.translate(_DIGITS) + unit
        elif spoken and not spoken.endswith("零"):
            spoken += "零"
    return spoken.rstrip("零")


def _whole_number(digits: str) -> str:
    if digits.startswith("0") or len(digits) > 8:
        return digits.translate(_DIGITS)
    high, low = digits[:-4], digits[-4:]
    spoken = _four_places(low)
    if high:
        gap = "零" if spoken and low.startswith("0") else ""
        spoken = _four_places(high) + "万" + gap + spoken
    return spoken[1:] if spoken.startswith("一十") else spoken


def _pronounce_decimal(match: re.Match) -> str:
    value = match.group()
    sign = "负" if value.startswith("-") else ""
    integer, _, fraction = value.removeprefix("-").partition(".")
    suffix = "点" + fraction.translate(_DIGITS) if fraction else ""
    return sign + _whole_number(integer) + suffix


def mandarin_model_label(label: str) -> str:
    """Spell version digits in verified labels without treating '-' as a minus."""
    if not re.search(r"[0-9]", label):
        return label
    label = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[0-9])(?=[A-Za-z])", " ", label)
    label = re.sub(r"(?<=[0-9])\.(?=[0-9])", "点", label)
    label = re.sub(r"(?<=[A-Za-z])-(?=[0-9])|(?<=[0-9])-(?=[A-Za-z])", " ", label)
    return label.translate(_DIGITS)


def _mandarin_numbers(text: str) -> str:
    if len(text) > 64 or not _ARITHMETIC.fullmatch(text):
        return text
    spoken = re.sub(_DECIMAL, _pronounce_decimal, text)
    return spoken if spoken.endswith(("。", "！", "？", "!", "?")) else spoken + "。"


@dataclass(frozen=True)
class SpeechChunk:
    text: str
    tokens: tuple[int, ...]


_CLAUSE = re.compile(r"(?:[，：]|[,:](?!\d))\s*")
_PHRASE_TOKENS = 22


def _phrase_length(text, encode):
    """Limit repeated acoustic history transfers, preferring complete sentences."""
    nearby = []
    for pattern in (_BOUNDARY, _CLAUSE):
        best = 0
        for match in pattern.finditer(text):
            end = match.end()
            count = len(encode(text[:end]))
            if count > _PHRASE_TOKENS:
                # Allow a little extra context to keep a phrase intact.
                if count <= 28:
                    nearby.append(end)
                break
            best = end
        if best:
            return best
    if nearby:
        return min(nearby)
    limit = min(48, len(text))
    while limit and len(encode(text[:limit])) > _PHRASE_TOKENS:
        limit -= 1
    if not limit:
        raise ValueError("unencodable voice text")
    split = text.rfind(" ", 0, limit)
    return split + 1 if split > limit // 2 else limit


def speech_chunks(
    text: str, encode: Callable[[str], list[int]], *, language: str | None = None
) -> Iterator[SpeechChunk]:
    """Bound acoustic state while retaining the entire authorized answer, including punctuation."""
    rest = trusted_text(text)
    if language == "zh":
        rest = _mandarin_numbers(rest)
    result = []
    while rest:
        ids = encode(rest)
        limit = len(rest)
        if len(ids) > _PHRASE_TOKENS:
            limit = _phrase_length(rest, encode)
            ids = encode(rest[:limit])
        if not ids or any(type(i) is not int or not 0 <= i < 151643 for i in ids):
            raise ValueError("reserved or invalid speech token")
        result.append(SpeechChunk(rest[:limit], (*ids, ACOUSTIC_END)))
        rest = rest[limit:]
    yield from result


def speech_rate(value: object) -> float:
    """Only the two patch clocks supported end to end by Talker and Desktop."""
    if type(value) not in (int, float) or value not in (1.0, DEFAULT_RATE):
        raise ValueError("unsupported Live speech rate")
    return float(value)


def next_patch(index, play_bytes):
    """Express the delivery clock in 80 ms microphone ticks without drift."""
    if play_bytes == PLAY_BYTES:
        return 1 if index == 1 else 2
    if play_bytes == FAST_BYTES:
        return 1 if index % 3 == 1 else 2
    raise ValueError("invalid voice rate")


class SpeechQueue:
    """Single-loop playback fence. Cancellation discards all buffered blocks for this reply."""

    def __init__(self, play_bytes=PLAY_BYTES) -> None:
        if play_bytes not in (PLAY_BYTES, FAST_BYTES):
            raise ValueError("invalid voice rate")
        self.play_bytes = play_bytes
        self.generation = 0
        self._next = 0
        self._active = False
        self._ready: deque[tuple[int, int, bytes]] = deque()

    def open(self) -> int:
        self.cancel()
        self.generation += 1
        self._active = True
        self._next = 0
        return self.generation

    def cancel(self) -> None:
        self._active = False
        self._ready.clear()

    def push(self, generation: int, index: int, pcm: bytes) -> bool:
        if not self._active or generation != self.generation:
            return False
        if index != self._next or len(pcm) != self.play_bytes:
            raise ValueError("out of order or malformed PCM block")
        if len(self._ready) >= 2:
            raise BufferError("playback lag")
        self._ready.append((generation, index, pcm))
        self._next += 1
        return True

    def pop(self) -> tuple[int, int, bytes] | None:
        return self._ready.popleft() if self._ready else None

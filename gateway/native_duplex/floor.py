"""Physical frame decisions and the only permitted native lexical queue."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

PAD, START, END = 151643, 151644, 151645
_HEADER = (START, 77091, 198, 151667, 151668)


@dataclass(frozen=True, slots=True)
class VoiceBlock:
    probability: float
    rms: float

    def __post_init__(self):
        if not (0 <= self.probability <= 1 and 0 <= self.rms <= 1):
            raise ValueError("invalid microphone features")

    @property
    def audible(self):
        return self.probability >= 0.5 and self.rms >= 0.01

    @property
    def overlap(self):
        return self.probability >= 0.5 and self.rms >= 0.02


class Floor:
    """v4.1 model yield, acoustic confirmation and the native 320 ms talk-over limit."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.source = ""
        self.recent = deque(maxlen=3)
        self.pending = False
        self.confirmed_age = 4
        self.run = self.talking = self.quiet = 0

    def update(self, evidence: VoiceBlock, probability: float, *, playing: bool) -> bool:
        if not 0 <= probability <= 1:
            raise ValueError("invalid yield probability")
        if not playing:
            self.clear()
            return False
        self.recent.append(probability)
        high = 1 - math.prod(1 - v for v in self.recent) >= 0.005
        if evidence.overlap:
            self.run += 1
            self.talking += 1
            self.quiet = 0
        else:
            self.quiet += 1
            if self.quiet > 1:
                self.run = 0
            if self.quiet > 3:
                self.talking = self.quiet = 0
        self.confirmed_age = 0 if self.run >= 3 else self.confirmed_age + 1
        confirmed = self.run >= 3 or (high and self.confirmed_age <= 3)
        fires = confirmed and (high or self.pending)
        self.pending = not fires and (high or self.pending) and self.run > 0
        if fires or self.talking >= 4:
            self.source = "model_yield" if fires else "user_talk_over"
            return True
        return False


class ForcedReply:
    """While listening, acoustic frames continue with the native pad carrier.

    Lexical output originates solely in an already admitted terminal result.
    Model predictions (including tool tokens) have no API into this queue.
    """

    def __init__(self):
        self._tokens = deque()
        self._word = PAD
        self._yield = False

    def input(self):
        return self._word, self._yield, self._word == PAD and not self._yield

    def prepare(self, tokens):
        if self._tokens or self._word != PAD or self._yield:
            raise ValueError("reply already active")
        if not tokens or any(type(t) is not int or not 0 <= t < PAD for t in tokens):
            raise ValueError("non-lexical voice text")
        self._tokens.extend((START, *tokens, END))

    def advance(self):
        self._yield = False
        self._word = self._tokens.popleft() if self._tokens else PAD
        if self._word == START:
            self._word = self._tokens.popleft()
            return _HEADER
        return ()

    def cancel(self):
        self._tokens.clear()
        self._yield = True
        self._word = PAD

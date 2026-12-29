"""Bounded, inaudible preparation on the existing native listening clock."""
from __future__ import annotations

from .floor import PAD, START
from .interaction import NativeDialogue


class ReplyPreparation:
    """Keep only reversible lexical work. No playback, tools or history writes."""

    def __init__(self, thinker):
        self.thinker = thinker
        self.point = None
        self.last = None
        self.frames = []
        self.events = []
        self.dialogue = None

    def discard(self):
        if self.point is not None:
            self.thinker.restore_listening(self.point, self.frames)
        self.point = self.dialogue = None
        self.frames.clear()
        self.events.clear()

    def _word(self, token):
        # An early end, padding or a control token falls back to the normal
        # opening opportunity. Never decode a speculative tool body.
        if token < PAD:
            self.events.extend(self.dialogue.consume(token))
            if self.dialogue.reply is not None:
                return
        self.discard()

    def _begin(self, current, last):
        self.last = last
        self.point = self.thinker.listening_point()
        if self.point is None:
            return
        self.dialogue = NativeDialogue(current.decode, delegate_enabled=True)
        self.dialogue.generation = current.generation
        self.events.extend(self.dialogue.consume(START))
        first = self.thinker.interaction_header(delegate_enabled=True)
        self._word(first.token)

    def listen(self, sequence, dense, turn, current):
        """Return a yield score only when this physical tick has been consumed."""
        if self.point is not None:
            self.frames.append(dense.copy())
            choice, score = self.thinker.interaction_step(*self.dialogue.input(), dense, delegate_enabled=True)
            self._word(choice.token)
            return score
        if (turn.active and turn.voiced >= 8 and 8 <= sequence - turn.last <= 12
                and turn.last != self.last and current.input() == (PAD, False, True)):
            choice, score = self.thinker.interaction_step(*current.input(), dense,
                                                          delegate_enabled=True, pad_bias=-1.5)
            if choice.token == START:
                self._begin(current, turn.last)
            return score
        return None

    def release(self):
        dialogue, events = self.dialogue, self.events
        self.point = self.dialogue = None
        self.frames.clear()
        self.events = []
        return dialogue, events

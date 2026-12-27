"""Native duplex clock. Never opens a device, contacts an agent or executes a proposal."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .acoustic import Completed, EchoGuard, Utterance
from .floor import Floor, ForcedReply
from .speech import FRAME_BYTES, SpeechQueue, speech_chunks, trusted_text


@dataclass(frozen=True, slots=True)
class Frame:
    complete: Completed | None = None
    audio: tuple[int, int, bytes] | None = None
    interrupted: tuple[int, str] | None = None
    finished: int | None = None
    onset: bool = False
    echo: bool = False
    probability: float = 0.
    preview: Completed | None = None


class Conversation:
    """One explicitly started epoch on an exclusive worker lease.

    Physical frames always advance the native state, including during generation
    and while a result is pending. Only the parent's authenticated terminal path
    can supply words. Model text and control proposals never leave this process.
    """

    def __init__(self, listener, detector, thinker, talker, encode):
        self.listener = listener
        self.detector = detector
        self.thinker = thinker
        self.talker = talker
        self.encode = encode
        self.active = False
        self.output = SpeechQueue()
        self.features = deque()

    def start(self, language, history):
        if self.active or language not in ("zh", "en"):
            raise ValueError("invalid voice start")
        self.features.clear()
        self.listener.reset()
        self.detector.reset()
        self.thinker.start(language, history)
        self.turn = Utterance()
        self.unconfirmed = False
        self.floor = Floor()
        self.words = ForcedReply()
        self.echo = EchoGuard()
        self.candidate = self.origin = self.playing = self.next_audio = None
        self.generation = self.index = 0
        self.pending = ()
        self.output = SpeechQueue()
        self.active = True

    def end(self):
        self.active = False
        self.abort()
        self.features.clear()
        self.turn = self.echo = self.words = None
        self.listener.reset()
        self.detector.reset()

    def resolve_candidate(self, origin, accepted):
        """Only a verified utterance supersedes the preceding answer slot."""
        if (not self.active or self.turn.active or type(origin) is not int
                or origin != self.candidate or type(accepted) is not bool):
            return False
        self.candidate = None
        if accepted:
            self.origin = origin
        return True

    def answer(self, generation, origin, text):
        """Consume the exact one-shot physical origin delivered to the Gateway."""
        if (not self.active or self.playing is not None or self.turn.active
                or self.candidate is not None or type(origin) is not int or self.origin != origin
                or type(generation) is not int or generation != self.generation + 1):
            return False
        self.origin = None
        value = trusted_text(text)
        self.pending = tuple(speech_chunks(value, self.encode))
        # Identical trusted text drives both native streams. No sample is
        # released until its insertion and forced header have both succeeded.
        self.talker.start(self.pending)
        self.words.prepare(self.thinker.result(value))
        self.generation = self.playing = self.output.open()
        self.index = 0
        self.next_audio = None
        return True

    def abort(self):
        # Keep the frame clock continuous but discard the interrupted audio.
        # The Gateway has already withdrawn its decoder for this utterance.
        if self.turn.active:
            self.unconfirmed = True
        self.candidate = self.origin = self.next_audio = None
        self.pending = ()
        self.talker.cancel()
        self.output.cancel()
        if self.playing is not None:
            self.words.cancel()
        self.playing = None
        return True

    def drained(self, generation):
        if self.playing != generation or self.pending or self.next_audio is not None:
            return False
        self.playing = None
        self.output.cancel()
        return True

    def ingest(self, sequence, packet):
        if not self.active:
            raise RuntimeError("inactive epoch")
        if (type(sequence) is not int or sequence != self.turn.sequence
                or len(packet) != FRAME_BYTES):
            raise ValueError("microphone discontinuity")
        samples = np.frombuffer(packet, "<i2").astype(np.float32) / 32768
        echo = self.echo.replayed(samples)
        evidence = self.detector.measure(np.zeros_like(samples) if echo else samples)
        onset = not self.turn.active and evidence.audible and not echo
        if onset:
            # Hold the confirmed origin across noise and a possible correction.
            self.candidate = None
            self.unconfirmed = self.playing is not None
        complete = self.turn.observe(sequence, bytes(FRAME_BYTES) if echo else packet, evidence)

        self.features.extend(self.listener.push(packet))
        if len(self.features) not in (1, 2):
            raise RuntimeError("invalid native input clock")
        score = self.thinker.step(*self.words.input(), self.features.popleft())
        interrupted = None
        if self.floor.update(evidence, score, playing=self.playing is not None):
            interrupted = (self.playing, self.floor.source)
            self.abort()
            self.unconfirmed = False
            self.floor.clear()
        else:
            header = self.words.advance()
            if header:
                self.thinker.header(header)
                self.pending = ()
                self.next_audio = sequence

        if complete is not None:
            # Unconfirmed fragments during playback cannot acquire a result slot.
            if self.playing is None and not self.unconfirmed:
                self.candidate = complete.completed
            else:
                complete = None
        finished = None
        if sequence == self.next_audio:
            pcm = self.talker.step()
            if pcm is None:
                finished = self.playing
                self.next_audio = None
            else:
                self.output.push(self.playing, self.index, pcm)
                self.echo.rendered(pcm)
                self.index += 1
                # The precomputed second block can follow on the next input
                # tick. Then resume the 160 ms native sample cadence.
                self.next_audio = sequence + (1 if self.index == 1 else 2)
        preview = None if self.unconfirmed or self.playing else self.turn.preview()
        return Frame(complete, self.output.pop(), interrupted, finished, onset, echo, score, preview)

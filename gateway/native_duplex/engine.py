"""Native duplex clock. Never opens a device, contacts an agent or executes a proposal."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .acoustic import Completed, EchoGuard, Utterance
from .floor import END, PAD, Floor, ForcedReply
from .interaction import InteractionEvent, NativeDialogue, witnessed_task
from .speech import FRAME_BYTES, WAIT, SpeechQueue, ready_sentence, speech_chunks, trusted_text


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
    interaction: tuple[InteractionEvent, ...] = ()
    started: int | None = None


class Conversation:
    """One explicitly started epoch on an exclusive worker lease.

    Physical frames always advance the native state, including during generation
    and while a result is pending. Only the parent's authenticated terminal path
    can supply words. Model text and control proposals never leave this process.
    """

    def __init__(self, listener, detector, thinker, talker, encode, *, direct=False, delegate_enabled=False):
        self.listener = listener
        self.detector = detector
        self.thinker = thinker
        self.talker = talker
        self.encode = encode
        self.direct = direct
        self.delegate_enabled = delegate_enabled
        self.dialogue = None
        self.direct_text = ""
        self.active = False
        self.output = SpeechQueue()
        self.features = deque()

    def start(self, language, history, persona=""):
        if self.active or language not in ("zh", "en"):
            raise ValueError("invalid voice start")
        self.features.clear()
        self.listener.reset()
        self.detector.reset()
        if self.direct:
            self.thinker.enable_interaction(delegate_enabled=self.delegate_enabled)
        if persona:
            self.thinker.start(language, history, persona)
        else:
            self.thinker.start(language, history)
        self.turn = Utterance()
        self.unconfirmed = False
        self.floor = Floor()
        self.words = ForcedReply()
        self.direct_text = ""
        self.direct_stream = False
        # A new epoch may carry read-only history, never an instruction to
        # speak it. The same current-user witness gate as barge-in applies
        # before the first lexical output of every epoch.
        self.reorient = self.direct
        self.delegate_proposal = self.delegate_origin = self.delegate_result = None
        if self.direct:
            self.dialogue = NativeDialogue(self.thinker.decode_interaction, delegate_enabled=self.delegate_enabled)
        else:
            self.dialogue = None
        self.echo = EchoGuard()
        self.candidate = self.origin = self.playing = self.next_audio = None
        self.generation = self.index = 0
        self.pending = ()
        self.output = SpeechQueue()
        self.active = True

    def end(self):
        self.active = False
        self.abort()
        # A new session must not inherit a retiring synthesis future. Cuts
        # during a live conversation remain asynchronous; ending the epoch is
        # the hard boundary before another lease can reuse this worker.
        self.talker.synchronize()
        self.features.clear()
        self.turn = self.echo = self.words = self.dialogue = None
        self.delegate_proposal = self.delegate_origin = self.delegate_result = None
        self.listener.reset()
        self.detector.reset()

    def resolve_candidate(self, origin, accepted, *, words=None):
        """Only a verified utterance supersedes the preceding answer slot."""
        if (not self.active or self.turn.active or type(origin) is not int
                or origin != self.candidate or type(accepted) is not bool):
            return False
        if self.direct and self.reorient and accepted:
            try:
                self.thinker.interaction_user(trusted_text(words))
            except ValueError:
                return False
        self.candidate = None
        if accepted:
            self.reorient = False
            self.origin = origin
        return True

    def answer(self, generation, origin, text):
        """Consume the exact one-shot physical origin delivered to the Gateway."""
        if (self.direct or not self.active or self.playing is not None or self.turn.active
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
        self.reorient = self.direct and self.active
        self.talker.cancel()
        self.output.cancel()
        if self.playing is not None:
            self.words.cancel()
        self.playing = None
        if self.dialogue is not None:
            self.dialogue.interrupt()
            self.direct_text = ""
            self.direct_stream = False
            self.delegate_proposal = None
        return True

    def drained(self, generation):
        if self.playing != generation or self.pending or self.next_audio is not None:
            return False
        self.playing = None
        self.output.cancel()
        return True

    def take_delegate(self, origin, words):
        """Only a current, complete spoken witness may consume a model proposal."""
        if (not self.direct or not self.active or self.turn.active
                or self.delegate_origin is not None or type(origin) is not int or origin != self.origin
                or self.delegate_proposal is None or self.delegate_proposal[0] != self.turn.start):
            return False
        _, proposal = self.delegate_proposal
        self.delegate_proposal = None
        if witnessed_task(proposal, words) is None:
            return False
        self.origin = None
        self.delegate_origin = origin
        return True

    def receive_delegate_result(self, origin, text, status="done"):
        """Keep a matching task result pending; never force it into spoken audio."""
        if (not self.direct or not self.active or type(origin) is not int
                or origin != self.delegate_origin or self.delegate_result is not None):
            return False
        if status not in ("done", "failed", "stopped"):
            return False
        self.delegate_result = (trusted_text(text), status)
        return True

    def _refresh_context(self):
        # A completed result may arrive while the user is talking. Consume only
        # at an idle native lexical boundary, never block the microphone loop.
        if (self.delegate_result is not None and not self.turn.active and self.candidate is None
                and self.playing is None and self.dialogue.reply is None and self.dialogue.call is None):
            self.thinker.interaction_result(*self.delegate_result)
            self.delegate_result = self.delegate_origin = None

    def _speak_local(self, value, sequence, *, final):
        chunks = tuple(speech_chunks(value, self.encode)) if value.strip() else ()
        if self.direct_stream:
            self.talker.append_stream(chunks, final=final)
            if final:
                self.direct_stream = False
            return None
        if not chunks or self.playing is not None:
            return None
        if final:
            self.talker.start(chunks)
        else:
            self.talker.start_stream(chunks)
            self.direct_stream = True
        self.generation = self.playing = self.output.open()
        self.index = 0
        self.next_audio = sequence + 1
        return self.generation

    def _local_reply_text(self, event, sequence):
        self.direct_text += event.delta
        value, remainder = ready_sentence(self.direct_text)
        if value and (self.playing is None or self.direct_stream):
            self.direct_text = remainder
            return self._speak_local(value, sequence, final=False)
        return None

    def _local_reply_close(self, _event, sequence):
        # Speak emitted model acknowledgment or completed local text, not tool JSON.
        value, self.direct_text = self.direct_text, ""
        return self._speak_local(value, sequence, final=True)

    def _local_delegate(self, event, _sequence):
        self.delegate_proposal = (self.turn.start, event.proposal)

    def _local_rejected(self, _event, sequence):
        self.direct_text = ""
        if self.direct_stream:
            self._speak_local("", sequence, final=True)

    def _interact(self, choice, sequence):
        dialogue = self.dialogue
        events = list(dialogue.consume(choice.token))
        if events and events[-1].kind == "header":
            self.direct_text = ""
            # The fixed assistant header is not an additional microphone tick.
            first = self.thinker.interaction_header(delegate_enabled=self.delegate_enabled)
            events.extend(dialogue.consume(first.token))
        # The pinned model writes a complete tool body in nonacoustic slots.
        # The next physical frame still advances exactly once; parser bounds
        # every request and a foreign/malformed call has no execution authority.
        if dialogue.call is not None:
            while dialogue.call is not None:
                next_choice = self.thinker.interaction_tool_step(dialogue.previous)
                events.extend(dialogue.consume(next_choice.token))
            if events[-1].kind == "delegate_proposal":
                # The v5.1 fused call-after-reply contract consumes closing tool
                # marker before the next frame's END input.
                self.thinker.interaction_tool_step(dialogue.previous)
                dialogue.previous = END
                dialogue.reply = None
        started = None
        handlers = {
            "reply_text": self._local_reply_text,
            "tool_started": self._local_reply_close,
            "delegate_proposal": self._local_delegate,
            "invalid_prediction": self._local_rejected,
            "yield": self._local_rejected,
            "text_finished": self._local_reply_close,
        }
        for event in events:
            handler = handlers.get(event.kind)
            if handler is None:
                continue
            try:
                started = handler(event, sequence) or started
            except ValueError:
                self._local_rejected(event, sequence)
                events.append(InteractionEvent("invalid_prediction", dialogue.generation))
        return tuple(events), started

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
            if self.direct:
                self.delegate_proposal = None
            self.unconfirmed = self.playing is not None
        complete = self.turn.observe(sequence, bytes(FRAME_BYTES) if echo else packet, evidence)

        self.features.extend(self.listener.push(packet))
        if len(self.features) not in (1, 2):
            raise RuntimeError("invalid native input clock")
        dense = self.features.popleft()
        direct_events, started = (), None
        if self.dialogue is None:
            score = self.thinker.step(*self.words.input(), dense)
        else:
            self._refresh_context()
            choice, score = self.thinker.interaction_step(
                *self.dialogue.input(), dense, delegate_enabled=self.delegate_enabled)
        interrupted = None
        writing = bool(self.dialogue and self.dialogue.reply is not None and self.dialogue.sent)
        if self.floor.update(evidence, score, playing=self.playing is not None or writing):
            if self.playing is not None:
                interrupted = (self.playing, self.floor.source)
            self.abort()
            self.unconfirmed = False
            self.floor.clear()
        elif self.dialogue is not None:
            if self.reorient:
                # Keep acoustic frames live but never resume a cut reply before
                # the new complete utterance has an independent witness.
                self.dialogue.consume(PAD)
            else:
                direct_events, started = self._interact(choice, sequence)
        else:
            header = self.words.advance()
            if header:
                self.thinker.header(header)
                self.pending = ()
                self.next_audio = sequence

        if complete is not None:
            # Unconfirmed fragments during playback cannot acquire a result slot.
            if (self.direct or self.playing is None) and not self.unconfirmed:
                self.candidate = complete.completed
            else:
                complete = None
        finished = None
        if sequence == self.next_audio:
            pcm = self.talker.step()
            if pcm is None:
                finished = self.playing
                self.next_audio = None
            elif pcm is WAIT:
                self.next_audio = sequence + 1
            else:
                self.output.push(self.playing, self.index, pcm)
                self.echo.rendered(pcm)
                self.index += 1
                # The precomputed second block can follow on the next input
                # tick. Then resume the 160 ms native sample cadence.
                self.next_audio = sequence + (1 if self.index == 1 else 2)
        preview = None if self.unconfirmed or (self.playing and not self.direct) else self.turn.preview()
        return Frame(complete, self.output.pop(), interrupted, finished, onset, echo, score, preview,
                     direct_events, started)

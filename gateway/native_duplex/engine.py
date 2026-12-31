"""Native duplex clock. Never opens a device, contacts an agent or executes a proposal."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .acoustic import Completed, EchoGuard, Utterance
from .floor import END, PAD, START, Floor, ForcedReply
from .interaction import TOOL_OPEN, InteractionEvent, NativeDialogue
from .preparation import ReplyPreparation
from .presentation import LocalSpeech, repeats_playback
from .speech import FAST_BYTES, FRAME_BYTES, PLAY_BYTES, WAIT, SpeechQueue, next_patch, ready_sentence, speech_chunks, trusted_text
from .tempo import compress


# At 80 ms per frame, a new voice onset after three quiet seconds
# starts from the qualified acoustic prime. Conversation state stays live.
_REPRIME_GAP = 38


@dataclass(frozen=True, slots=True)
class Frame:
    complete: Completed | None = None
    audio: tuple[int, int, bytes] | None = None
    interrupted: tuple[int, str] | None = None
    finished: int | None = None
    onset: bool = False
    echo: bool = False
    probability: float = 0.
    interaction: tuple[InteractionEvent, ...] = ()
    started: int | None = None
    result_origin: int | None = None
    short: bool = False


class Conversation:
    """One explicitly started epoch on an exclusive worker lease.

    Physical frames always advance, including during synthesis and background
    work. Only the scoped Gateway can send a correlated terminal result.
    """

    def __init__(self, listener, detector, thinker, talker, encode):
        self.play_bytes = PLAY_BYTES
        self.listener = listener
        self.detector = detector
        self.thinker = thinker
        self.talker = talker
        self.encode = encode
        self.active = False
        self.features = deque()
        self.deferred = deque()

    def start(self, language, history, persona="", *, backend=""):
        if self.active or language not in ("zh", "en"):
            raise ValueError("invalid voice start")
        self.features.clear()
        self.listener.reset()
        self.detector.reset()
        self.thinker.enable_interaction(delegate_enabled=True)
        self.speech = LocalSpeech(language, backend)
        # Present the verified model labels at the output boundary. Provider
        # metadata in the acoustic prompt displaced language preferences.
        if persona:
            self.thinker.start(language, history, persona)
        else:
            self.thinker.start(language, history)
        self.turn = Utterance()
        self.preparation = ReplyPreparation(self.thinker)
        self.prepared_events = []
        self.review_origin = None
        self.floor = Floor()
        self.echo = EchoGuard()
        self.dialogue = NativeDialogue(self.thinker.decode_interaction, delegate_enabled=True)
        self.words = None
        self.direct_text = ""
        self.direct_stream = self.suppressed = self.resuming = False
        self.progress_origin = self.resumed_origin = None
        self.origin = self.delegate_proposal = self.delegate_origin = self.delegate_result = None
        self.playing = self.next_audio = None
        self.generation = self.index = 0
        self.audible = None
        self.playback_opening = self.overlap_opening = ""
        self.pending_at_onset = False
        self.output = SpeechQueue(self.play_bytes)
        self.active = True

    def end(self):
        self.active = False
        self.abort()
        self.talker.synchronize()
        self.features.clear()
        self.deferred.clear()
        self.turn = self.echo = self.dialogue = self.speech = None
        self.listener.reset()
        self.detector.reset()

    def abort(self, *, barge=False):
        # An acoustic cut preserves the incoming correction. An explicit Stop
        # also withdraws the fragment already in the microphone queue.
        self.preparation.discard()
        self.prepared_events.clear()
        self.playback_opening = ""
        if not barge:
            self.overlap_opening = ""
            self.pending_at_onset = False
            self.review_origin = None
        self.suppressed = self.turn.active and not barge
        self.progress_origin = self.resumed_origin = None
        self.resuming = barge and (self.resuming or self.delegate_origin is not None)
        self.origin = self.delegate_proposal = self.delegate_origin = self.delegate_result = None
        self.talker.cancel()
        self.output.cancel()
        if self.dialogue.call is not None:
            self.thinker.discard_tool()
        self.dialogue.interrupt()
        self.speech.reset(interrupted=barge and self.playing is not None and self.audible == self.playing)
        self.floor.clear()
        self.direct_text = ""
        self.direct_stream = False
        self.playing = self.next_audio = self.words = None
        return True

    def presented(self, generation):
        if type(generation) is not int or self.playing != generation or not self.index:
            return False
        self.audible = generation
        return True

    def drained(self, generation):
        if self.playing != generation or self.next_audio is not None:
            return False
        self.playing = None
        self.output.cancel()
        return True

    def take_delegate(self, origin, frame):
        """Register the one proposal emitted at this frame, never client text."""
        if (not self.active or self.turn.active or self.delegate_origin is not None
                or type(origin) is not int or type(frame) is not int
                or self.delegate_proposal != (origin, frame)
                or frame != self.turn.sequence - 1):
            return False
        # A playback cut can revoke delivery without cancelling work in Chat.
        self.delegate_origin = self.review_origin = origin
        return True

    def receive_delegate_progress(self, origin):
        """Bind one Chat admission to the exact model proposal before any new onset."""
        proposal = self.delegate_proposal
        if (not self.active or self.turn.active or type(origin) is not int or origin != self.delegate_origin
                or proposal is None or proposal[0] != origin or self.delegate_result is not None):
            return False
        self.delegate_proposal = None
        self.thinker.interaction_progress(origin)
        self.progress_origin = origin
        return True

    def receive_delegate_result(self, origin, text, status="done"):
        if not self.active or type(origin) is not int or status not in ("done", "failed", "stopped"):
            return False
        # A new utterance can defer the result to Chat before settlement.
        if origin == self.review_origin:
            self.review_origin = None
        if origin == self.progress_origin:
            self.progress_origin = None
        if origin != self.delegate_origin or self.delegate_result is not None:
            return False
        self.delegate_result = (trusted_text(text), status)
        self.delegate_proposal = None
        return True

    def _refresh_context(self, sequence):
        if (self.delegate_result is None or self.turn.active or self.playing is not None
                or self.dialogue.reply is not None or self.dialogue.call is not None):
            return None
        # Feed the checkpoint's terminal tool role. Only authenticated short
        # conclusions enter its verbatim speech carrier. No rewritten outcome.
        text, status = self.delegate_result
        tokens = self.thinker.interaction_result(text, status)
        self.delegate_result = self.delegate_origin = None
        self.resuming = True
        if status != "done":
            return None
        self.words = ForcedReply()
        self.words.prepare(tokens)
        self.thinker.header(self.words.advance())
        return self._speak_local(text, sequence, final=True)

    def _speak_local(self, value, sequence, *, final):
        chunks = tuple(speech_chunks(value, self.encode, language=self.speech.language)) if value.strip() else ()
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
        self.playback_opening = value[:256]
        self.generation = self.playing = self.output.open()
        self.index = 0
        self.next_audio = sequence + 1
        return self.generation

    def _local_reply_text(self, event, sequence):
        self.direct_text += self.speech.for_talker(event.delta)
        if event.delta == self.speech.identity:
            # A verified declaration may include a second sentence about Chat.
            # Keep it intact and retire the follow-up tool slot for this turn.
            self.origin = None
            value, remainder = self.direct_text, ""
        else:
            value, remainder = ready_sentence(self.direct_text)
        if value and (self.playing is None or self.direct_stream):
            self.direct_text = remainder
            return self._speak_local(value, sequence, final=False)
        return None

    def _local_reply_close(self, _event, sequence):
        # Speak emitted model acknowledgment or completed local text, not tool JSON.
        value, self.direct_text = self.direct_text, ""
        return self._speak_local(self.speech.for_talker(value), sequence, final=True)

    def _local_delegate(self, event, sequence):
        if event.proposal.kind == "task":
            self.delegate_proposal = (self.origin.completed, sequence)

    def _local_rejected(self, _event, sequence):
        self.direct_text = ""
        if self.direct_stream:
            self._speak_local("", sequence, final=True)

    def _interact(self, token, sequence):
        dialogue = self.dialogue
        # In v5.1 a brief spoken acknowledgment may be followed immediately
        # by a separate tool-only message while its audio is still playing.
        follow_up = self.origin is not None and dialogue.previous == END
        # A brief sound while Chat is working may request a review. It is
        # insufficient evidence to announce a new answer about that task.
        brief = self.pending_at_onset and self.origin is not None and self.origin.voiced < 8
        if (follow_up or brief) and token == START:
            first = self.thinker.interaction_header(delegate_enabled=True, tool_only=True)
            # The native tool-only path rolls back an unspoken lexical prefix.
            # Retire its opening so a later quiet tick cannot retry it.
            token = TOOL_OPEN if first.token == TOOL_OPEN else PAD
            if brief and token == PAD:
                self.origin = None
        events, self.prepared_events = self.prepared_events, []
        current = dialogue.consume(token) if token is not None else ()
        events.extend(current)
        # A prepared header already entered the model, even if its first
        # UTF-8 character is still incomplete at release.
        if current and current[-1].kind == "header":
            self.direct_text = ""
            # The fixed assistant header is not an additional microphone tick.
            first = self.thinker.interaction_header(delegate_enabled=True)
            events.extend(dialogue.consume(first.token))
        if dialogue.call is not None:
            events.extend(self._tool_slots())
        started = None
        events = list(self.speech.present(events, allow_follow_up=self.origin is not None))
        handlers = {
            "reply_text": self._local_reply_text,
            "tool_started": self._local_reply_close,
            "delegate_proposal": self._local_delegate,
            "invalid_prediction": self._local_rejected,
            "yield": self._local_rejected,
            "text_finished": self._local_reply_close,
        }
        for i, event in enumerate(events):
            if event.kind == "delegate_proposal" and not self._can_propose(event.proposal):
                event = events[i] = InteractionEvent("delegate_rejected", event.generation)
            handler = handlers.get(event.kind)
            if handler is None:
                continue
            try:
                started = handler(event, sequence) or started
            except ValueError:
                self._local_rejected(event, sequence)
                events.append(InteractionEvent("invalid_prediction", dialogue.generation))
        if (follow_up and dialogue.call is None) or any(e.kind in ("invalid_prediction", "delegate_proposal",
                                       "delegate_rejected", "yield") for e in events):
            self.origin = None
        return tuple(events), started

    def _can_propose(self, proposal):
        if self.origin is None or self.turn.active:
            return False
        if proposal.kind == "task" and repeats_playback(proposal.text, self.overlap_opening, self.speech):
            return False
        # A short correction cannot admit work. Only a model-proposed cancel
        # for a live Chat task can be offered for explicit Desktop review.
        return self.origin.voiced >= 8 or (
            self.origin.voiced >= 4 and proposal.kind == "cancel" and self.review_origin is not None)

    def _tool_slots(self):
        """Amortize native non-acoustic slots without stalling capture or playback."""
        dialogue = self.dialogue
        if len(self.deferred) >= 32:
            self.thinker.discard_tool()
            dialogue.interrupt()
            return (InteractionEvent("delegate_rejected", dialogue.generation),)
        for _ in range(3):
            choice = self.thinker.interaction_tool_step(dialogue.previous)
            events = dialogue.consume(choice.token)
            if dialogue.call is None:
                if events[-1].kind == "delegate_proposal":
                    dialogue.previous = self.thinker.finish_tool()
                else:
                    self.thinker.discard_tool()
                dialogue.reply = None
                return events
        return ()

    def _defer(self, dense):
        # v5.1 tool slots are contiguous in the model context. Keep the actual
        # dense frames in order, bounded by the call limit. VAD, echo rejection,
        # overlap detection and PCM output run on every real microphone tick.
        if self.dialogue.call is None:
            for _ in range(min(2, len(self.deferred))):
                self.thinker.step(*self.dialogue.input(), self.deferred.popleft())
                self.dialogue.consume(PAD)
            if not self.deferred:
                return False
        self.deferred.append(dense)
        return True

    def _prepare(self, sequence, dense):
        draft = self.preparation
        if draft.point is not None and self.turn.last != draft.last:
            draft.discard()
        if (self.suppressed or self.review_origin is not None or self.resuming
                or self.delegate_proposal or self.delegate_result or self.playing is not None
                or self.dialogue.reply is not None or self.dialogue.call is not None):
            draft.discard()
            return None
        if self.origin is not None:
            if (draft.point is not None and self.origin.last == draft.last
                    and self.origin.completed == sequence - 1 and not self.turn.active):
                self.dialogue, self.prepared_events = draft.release()
                self.direct_text = ""
            else:
                draft.discard()
            return None
        return draft.listen(sequence, dense, self.turn, self.dialogue)

    def _think(self, sequence, dense):
        if self._defer(dense):
            return None, 0., None
        started = self._refresh_context(sequence)
        if self.words is None:
            score = self._prepare(sequence, dense)
            if score is not None:
                return PAD, score, None
            token, score = self._prediction(sequence, dense, self.dialogue.reply is not None)
            return token, score, started
        score = self.thinker.step(*self.words.input(), dense)
        self.words.advance()
        if self.words.input()[0] == PAD:
            self.words = None
        return PAD, score, started

    def _onset(self, sequence):
        heard = self.playing is not None and self.audible == self.playing
        self.overlap_opening = self.playback_opening if heard else ""
        # A terminal race may remove permission, never expand a short review into an answer.
        self.pending_at_onset = self.review_origin is not None
        self.resumed_origin = None
        if self.delegate_origin is None:
            self.progress_origin = None
        if sequence - self.turn.last >= _REPRIME_GAP:
            self.listener.reprime()
        if self.dialogue.call is not None:
            self.resuming = True
            # _defer can start feeding queued audio on this very tick.
            self.thinker.discard_tool()
            self.dialogue.interrupt()
        withdrawn = 0
        if (self.origin is not None and self.origin.completed + 1 == sequence
                and self.preparation.point is not None and self.origin.last == self.preparation.last):
            # Restore the physical suffix before recording the next onset.
            self.preparation.discard()
            withdrawn = sequence - self.origin.start
        self.thinker.begin_utterance(withdrawn)
        self.origin = self.delegate_proposal = None
        self.suppressed = False

    def ingest(self, sequence, packet):
        if not self.active:
            raise RuntimeError("inactive epoch")
        if (type(sequence) is not int or sequence != self.turn.sequence
                or len(packet) != FRAME_BYTES):
            raise ValueError("microphone discontinuity")
        packet, samples, echo = self.echo.condition(packet)
        evidence = self.detector.measure(samples)
        onset = not self.turn.active and evidence.audible and not echo
        if onset:
            self._onset(sequence)
        was_active = self.turn.active
        complete = self.turn.observe(sequence, packet, evidence)
        short = was_active and not self.turn.active and 2 <= self.turn.voiced <= 8 and not self.suppressed
        if self.turn.active and self.turn.voiced >= 8:
            # A substantial new voice turn defers the previous result to Chat.
            if self.delegate_origin is not None:
                self.resuming = True
                self.delegate_result = self.delegate_origin = None
        self.features.extend(self.listener.push(packet))
        if len(self.features) not in (1, 2):
            raise RuntimeError("invalid native input clock")
        dense = self.features.popleft()
        interrupted, direct_events = None, ()
        delegated = self.delegate_origin
        token, score, started = self._think(sequence, dense)
        result_origin = delegated if started is not None else None
        writing = self.dialogue.reply is not None
        if self.floor.update(evidence, score, playing=self.playing is not None or writing):
            if self.playing is not None:
                interrupted = (self.playing, self.floor.source)
            self.abort(barge=True)
        elif self.words is None and started is None:
            direct_events, started = self._interact(token, sequence)

        if complete is not None:
            if self.suppressed or self.playing is not None or self.dialogue.reply is not None:
                complete = None
            else:
                self.origin = complete
        finished = None
        if sequence == self.next_audio:
            pcm = self.talker.step()
            if pcm is None:
                finished = self.playing
                self.next_audio = None
            elif pcm is WAIT:
                self.next_audio = sequence + 1
            else:
                if self.play_bytes == FAST_BYTES:
                    pcm = compress(pcm)
                self.output.push(self.playing, self.index, pcm)
                self.echo.rendered(pcm)
                self.index += 1
                self.next_audio = sequence + next_patch(self.index, self.play_bytes)
        return Frame(complete, self.output.pop(), interrupted, finished, onset, echo, score,
                     direct_events, started, result_origin, short)

    def _prediction(self, sequence, dense, writing):
        # A pause alone cannot start a reply. Only the checkpoint can open
        # one, on a completed turn or its single post-acknowledgment slot.
        follow_up = self.origin is not None and self.dialogue.previous == END
        opening = self.origin is not None and self.playing is None and not writing and not follow_up
        quiet = sequence - self.turn.last
        # Resume only a substantial new turn after a background request.
        # Bias against PAD, never force a token or retry an expired origin.
        resume = opening and self.resuming and self.origin.voiced >= 8
        # The checkpoint can split an acknowledgment and tool message. Give only
        # the same resumed turn's single follow-up the normal opening bias.
        continuation = follow_up and self.resumed_origin == self.origin.completed
        in_window = 10 <= quiet <= 38
        control = self.progress_origin if continuation and in_window else None
        if follow_up or (opening and quiet > 38):
            self.progress_origin = None
        bias = -3.5 if resume or control is not None else -1.5
        choice, score = self.thinker.interaction_step(
            *self.dialogue.input(), dense, delegate_enabled=True, control_origin=control,
            pad_bias=bias if (opening or continuation) and in_window else 0.)
        token = choice.token
        if not writing:
            if not (opening or follow_up) or token not in (START, TOOL_OPEN):
                token = PAD
            if follow_up or opening:
                self.resumed_origin = self.origin.completed if resume and token == START else None
            if opening and (quiet > 38 or token != PAD):
                self.resuming = False
            if quiet > 38 and not follow_up:
                self.origin = None
                token = PAD
        elif token == START:
            token = PAD
        return token, score

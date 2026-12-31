"""One microphone epoch. The socket can send audio and presentation controls only."""
from __future__ import annotations

import asyncio
import logging
import struct
import time
import uuid
from dataclasses import dataclass
from time import perf_counter_ns

from .live_guide import offers_live_settings
from .playback import Playback, ReceiptWriter
from .speech import FAST_BYTES, FRAME_BYTES, PLAY_BYTES
from .speech import task_text, trusted_text
from .voices import DEFAULT

_INPUT = struct.Struct("<I")
_OUTPUT = struct.Struct("<II")


@dataclass(frozen=True, slots=True)
class _Review:
    target: int
    stamp: tuple[int, int, int] | None
    frame: int
    words: str | None
    command: str
    snapshot: object


class VoiceStream:
    def __init__(self, ws, service, chat, client, scope):
        self.ws, self.service, self.chat = ws, service, chat
        self.client, self.scope = client, scope
        self.voice = DEFAULT
        self.language = self.epoch = self.stamp = self.review = self.response = None
        self.delegation_counts = dict(proposals=0, delegateSubmitted=0, delegateRejected=0, delegateBusy=0)
        self.writer = ReceiptWriter(chat)
        self.capture = None
        self.capture_state = None
        self.started_at = self.started_tick = None
        self.ended_at = self.ended_tick = None
        self.terminal = self.playback = self.history_origin = None
        self.play_bytes = None
        self.offer_after = self.control_hint = None
        self._settlement = asyncio.Lock()
        self.terminal_at = 0
        self.history_reply = ""
        self.delegated_origin = self.submitted_origin = None
        self.used = False
        self.generation = self.sequence = self.index = 0
        self.last_onset = -1
        self.playing = self.finished = False

    async def event(self, kind, **fields):
        if kind in self.delegation_counts:
            self.delegation_counts[kind] += 1
        await self.ws.send_json({"type": "voice." + kind, **self.scope, **fields})

    @property
    def pending(self):
        return self.response

    async def _discard(self):
        self._retire_hint()
        self.review = self.delegated_origin = self.submitted_origin = None
        self.terminal = None
        self.chat.invalidate()
        if self.response:
            self.response.cancel()
            await asyncio.gather(self.response, return_exceptions=True)
            self.response = None

    def _stage_history(self, *, close=False):
        # Preserve generated text independently of how much of the audio was
        # actually presented. A terminal result already belongs to Chat.
        playback = self.playback
        text = self.history_reply.strip() or None
        if playback or (text and self.history_origin is not None):
            origin = playback.origin if playback else self.history_origin
            receipt = playback.snapshot(self.epoch) if playback else None
            self.writer.stage(origin, text, receipt, close=close)
        if close:
            self.playback = self.history_origin = None
            self.history_reply = ""

    def _cut(self, *, remote=False):
        if playback := self.playback:
            playback.cut = True
            # The renderer can drain after receiving finished but before seeing
            # the yield. Do not persist a conflicting terminal receipt in between.
            playback.drain_pending = remote and self.finished and self.index > 0
            if playback.state in ("drained", "interrupted"):
                self._stage_history(close=True)
            elif not playback.drain_pending:
                self._stage_history()
        elif self.history_reply:
            self._stage_history(close=True)

    async def _presentation(self, msg):
        generation = msg["generation"]
        if type(generation) is not int or not 0 < generation <= self.generation:
            raise ValueError("invalid native generation")
        playback = self.playback
        if not playback or playback.generation != generation:
            return
        if playback.cut and msg["state"] != "interrupted" and not (
                playback.drain_pending and msg["state"] == "drained"):
            return
        first = playback.observe(msg, sent=self.index, finished=self.finished)
        if self.capture:
            self.capture.presentation(playback)
        if first:
            await self.service.call(self.client, "presented", generation=generation)
        self._stage_history(close=playback.cut)

    async def stop(self):
        try:
            if self.chat.active():
                if self.playback and self.playback.state != "drained":
                    self.playback.cut = True
                self._stage_history(close=True)
            await self.writer.join()
        finally:
            if self.capture:
                self.capture.clear()
                self.capture = None
            if self.epoch is not None:
                logging.getLogger(__name__).info("Local voice delegation counts %s", self.delegation_counts)
            self.epoch = None
            self.chat.end()
            await self._discard()
            await self.service.end(self.client)

    async def _start(self, language):
        if self.used or language not in ("zh", "en") or self.service.status(self.client) != "ready":
            raise PermissionError("native voice unavailable")
        self.used = True
        started = perf_counter_ns()
        logging.getLogger(__name__).info("Native voice scoped start accepted")
        epoch = uuid.uuid4().hex
        await self.chat.project_dialogue()
        history = self.chat.history()
        persona = await asyncio.to_thread(self.chat.persona)
        backend = await asyncio.to_thread(self.chat.backend_model)
        identity = {"persona": persona} if persona else {}
        if backend:
            identity["backend"] = backend
        if self.voice is None:
            raise PermissionError("no admitted Live voice")
        if not await self.service.start(self.client, epoch, language, history, voice=self.voice, **identity):
            raise PermissionError("voice already in use")
        self.chat.start(epoch, language)
        self.epoch, self.language = epoch, language
        # A config read only; no loading or availability check of any STT model
        # can make native conversation startup depend on transcription.
        self.started_at, self.started_tick = time.time(), perf_counter_ns()
        from .post_route import capture_policy
        self.capture_state = await asyncio.to_thread(capture_policy)
        if self.capture_state == "capture":
            from .post_transcription import PostCapture
            self.capture = PostCapture(epoch)
        logging.getLogger(__name__).info("Native voice epoch ready duration_ms=%d", (perf_counter_ns() - started) // 1000000)
        await self.event("started", language=language)

    def _require_live(self):
        if self.epoch is None or self.service.status(self.client) != "ready":
            raise PermissionError("inactive microphone")
        self.chat.verify()

    async def control(self, msg, language):
        if not isinstance(msg, dict) or any(msg.get(key) != val for key, val in self.scope.items()):
            raise PermissionError("wrong voice scope")
        op = msg.get("type")
        extra = set(msg) - self.scope.keys() - {"type"}
        if op == "voice.start" and not extra:
            return await self._start(language)
        self._require_live()
        if op == "voice.end" and not extra:
            self.ended_at, self.ended_tick = time.time(), perf_counter_ns()
            capture, self.capture = self.capture, None
            try:
                await self.stop()
            except BaseException:
                if capture:
                    capture.clear()
                raise
            return capture
        if extra == {"frame"}:
            if op == "voice.reviewCancel":
                return await self._review_cancel(msg["frame"])
            if op in ("voice.confirm", "voice.reject"):
                return await self._decide(op, msg["frame"], manual=True)
        if op in ("voice.confirm", "voice.reject", "voice.steer") and extra == {"origin"}:
            return await self._decide(op, msg["origin"])
        if op == "voice.presentation" and extra == {
                "generation", "queuedSamples", "playedSamples", "deviceClock", "audible", "state"}:
            return await self._presentation(msg)
        if op == "voice.abort" and not extra:
            self._cut()
            in_chat = self.response is not None or self.terminal is not None
            await self._discard()
            await self.service.call(self.client, "abort")
            self.playing = self.finished = False
            return await self._yield("stopped", in_chat=in_chat)
        if op == "voice.drained" and extra == {"generation"}:
            if self.finished and type(msg["generation"]) is int and msg["generation"] == self.generation:
                meta, _ = await self.service.call(self.client, "drained", generation=self.generation)
                if meta["accepted"]:
                    self._stage_history(close=True)
                    self.playing = self.finished = False
                    await self._present_review_or_listen()
                    await self._offer_follow_up()
            return
        raise ValueError("unknown voice command")

    def _pending_target(self, target):
        return (target is not None and target == self.delegated_origin
                and self.response is not None and not self.response.done())

    async def _offer_controls(self, frame):
        # A brief sound (including a backchannel) is never a control proposal.
        # Its actual end tick can address a UI choice even without a Completed.
        if self.review is None and self._pending_target(self.delegated_origin):
            self.control_hint = (self.delegated_origin, frame)
            await self.event("controlHint", frame=frame)

    async def _offer_follow_up(self):
        if self.offer_after is None or self.playing or self.sequence <= self.offer_after:
            return
        self.offer_after = None
        if (self.stamp and not self.control_hint and self.delegated_origin is not None
                and self.delegated_origin < self.stamp[0]):
            await self._offer_controls(self.stamp[2])

    def _retire_hint(self):
        # A proposal pending at settlement still belongs to that task, even if
        # its spoken acknowledgement has not drained. Never admit it as new work.
        self.offer_after = self.control_hint = self.stamp = None

    async def _review_cancel(self, frame):
        hint = self.control_hint
        if not hint or type(frame) is not int or frame != hint[1] or self.review:
            return
        self._retire_hint()
        target = hint[0]
        if not self._pending_target(target):
            return await self.event("inChat")
        snapshot = await self.chat.control_snapshot(target)
        if snapshot is None or not self._pending_target(target):
            return await self.event("inChat")
        self.review = _Review(target, None, frame, None, "voice.confirm", snapshot)
        if not self.playing:
            await self._present_review_or_listen()

    def _current_review(self):
        return self.review is not None and self._pending_target(self.review.target)

    async def _present_review_or_listen(self):
        # Desktop clears prior controls when playback drains. Offer the live
        # decision after that boundary, never underneath its spoken reply.
        if self._current_review():
            review = self.review
            if review.stamp is None:
                return await self.event("cancelReview", frame=review.frame)
            event = "steerReview" if review.command == "voice.steer" else "review"
            return await self.event(event, origin=review.stamp[2], text=review.words)
        self.review = None
        await self.event("listening")

    async def _decide(self, op, key, *, manual=False):
        from hermes_state_runtime import RuntimeStoreError
        review = self.review
        if (self.playing or not self._current_review() or type(key) is not int
                or manual != (review.stamp is None) or op not in ("voice.reject", review.command)):
            return
        if key != (review.frame if manual else review.stamp[2]):
            return
        self.review = None
        if op == "voice.reject":
            return await self.event("listening")
        if op == "voice.confirm":
            return await self._cancel_task(review.snapshot)
        try:
            sent = await self.chat.steer(review.target, review.stamp, review.words, frame=review.frame,
                                         snapshot=review.snapshot)
        except (RuntimeStoreError, ValueError):
            sent = False
        await self.event("steerQueued" if sent else "steerUnavailable")

    async def _cancel_task(self, snapshot):
        from hermes_state_runtime import RuntimeStoreError
        # A settled answer already owns this turn. Never queue a decision
        # behind its history read or apply it to the next admission.
        if self._settlement.locked():
            return await self.event("inChat")
        async with self._settlement:
            try:
                cancelled = await self.chat.cancel(snapshot)
            except RuntimeStoreError:
                cancelled = False
        if cancelled not in ("cancelled", "interrupt_requested"):
            return await self.event("inChat")
        if cancelled == "cancelled":
            # Cancel the awakened observer immediately; join it outside the lock.
            await self._discard()
        await self.service.call(self.client, "abort")
        self.playing = self.finished = False
        await self._yield("stopped", in_chat=cancelled == "interrupt_requested")

    async def _yield(self, reason, *, in_chat):
        fields = {"taskInChat": True} if in_chat else {}
        await self.event("yield", generation=self.generation, reason=reason, **fields)

    async def _delegate(self, proposal, frame):
        self.delegation_counts["proposals"] += 1
        stamp, self.stamp = self.stamp, None
        if stamp is None or not isinstance(proposal, dict) or set(proposal) != {"text", "kind"}:
            return await self.event("delegateRejected")
        self._require_live()
        try:
            kind = proposal["kind"]
            words = trusted_text(proposal["text"]) if kind == "cancel" else task_text(proposal["text"])
        except ValueError:
            return await self.event("delegateRejected")
        if kind not in ("task", "cancel", "interrupt") or words.startswith(("/", "／")):
            return await self.event("delegateRejected")
        if self.response is not None:
            # The native model can describe a correction as a follow-up task.
            # Let the user decide whether to send it to this exact execution.
            if self.delegated_origin is None or self.delegated_origin >= stamp[0] or self.response.done():
                return await self.event("delegateBusy")
            # A delayed tool message must not replace an explicit choice.
            if self.review is not None:
                return
            self.control_hint = None
            command = "voice.confirm" if kind == "cancel" else "voice.steer"
            snapshot = await self.chat.control_snapshot(self.delegated_origin)
            if snapshot is None or self.response.done():
                return await self.event("inChat" if kind == "cancel" else "steerUnavailable")
            self.review = _Review(self.delegated_origin, tuple(stamp), frame, words, command, snapshot)
            if not self.playing:
                await self._present_review_or_listen()
            return
        if kind != "task":
            return await self.event("delegateRejected")
        meta, _ = await self.service.call(self.client, "delegate", origin=stamp[2], frame=frame)
        if not meta["accepted"]:
            return await self.event("delegateRejected")
        self.delegated_origin = stamp[2]
        self.response = asyncio.create_task(self._terminal(stamp, words, frame))

    async def _terminal(self, stamp, words, frame):
        turn = await self.chat.submit(stamp, words, frame=frame)
        if turn.origin != stamp[2] or self.delegated_origin != turn.origin:
            raise PermissionError("foreign voice admission")
        self.submitted_origin = turn.origin
        await self.event("delegateSubmitted")
        await self.chat.wait(turn)
        self.submitted_origin = None
        self.terminal_at = perf_counter_ns()
        # cancel_queued publishes before returning. Its own receipt must be
        # checked before this observer can retire the current voice Turn.
        async with self._settlement:
            answer = await self.chat.answer(turn)
            return turn, answer, offers_live_settings(words, answer)

    async def flush(self):
        # Process an already queued stop/disconnect before releasing settlement.
        task = self.response
        if not task:
            return
        # Serialize worker I/O with the microphone loop. A queued submission is
        # progress only. The authenticated terminal result always takes priority.
        if not task.done():
            if self.submitted_origin is not None:
                self._require_live()
                origin, self.submitted_origin = self.submitted_origin, None
                await self.service.call(self.client, "interaction_progress", origin=origin)
            return
        self._require_live()
        if self.review or self.control_hint:
            await self.event("controlClosed")
        self._retire_hint()
        self.response = self.review = self.submitted_origin = None
        origin, self.delegated_origin = self.delegated_origin, None
        try:
            turn, words, guide = task.result()
            if turn.origin != origin:
                raise PermissionError("foreign voice response")
            if words and not await self.chat.answer_current(turn):
                words = None
        except PermissionError:
            raise
        except (OSError, ValueError):
            self.chat.invalidate()
            words = None
        if not words:
            from .interaction import prompts
            text = prompts()["languages"][self.language]["unavailable"]
        else:
            text = words
        meta, _ = await self.service.call(self.client, "interaction_result", origin=origin,
                                          text=text, status="done" if words else "failed")
        if meta["accepted"] and words:
            self.terminal = (origin, self.terminal_at, turn, guide)
        else:
            await self.event("inChat")
        self.writer.project()

    async def audio(self, packet):
        self._require_live()
        if len(packet) != _INPUT.size + FRAME_BYTES or _INPUT.unpack_from(packet)[0] != self.sequence:
            raise ValueError("discontinuous microphone")
        result, block = await self.service.call(self.client, "listen", packet[4:], frame=self.sequence)
        if result["frame"] != self.sequence:
            raise ValueError("foreign microphone response")
        if self.capture:
            self.capture.mic(self.sequence, packet[4:])
        self.sequence += 1
        if self.sequence == 1:
            logging.getLogger(__name__).info("Native voice first microphone frame processed")
        # The renderer measures end-to-end queueing on its own monotonic
        # clock. Only relative durations cross the loopback boundary.
        await self.event(
            "clock", frame=result["frame"], onset=result["onset"], end="complete" in result,
            echo=result["echo"], processingUs=result["processing_us"],
            synthesisUs=result.get("synthesis_us", 0), first="audio" in result and result["audio"][1] == 0,
        )
        if result["onset"]:
            self.last_onset = result["frame"]
            self._retire_hint()
            self.review = None
            if not self.playing:
                await self.event("listening")
        if result["interrupted"]:
            generation, reason = result["interrupted"]
            if self.playing and generation == self.generation:
                self._cut(remote=True)
                self.review = None
                self.playing = self.finished = False
                in_chat = self.response is not None or self.terminal is not None
                self.terminal = None
                await self._yield(reason, in_chat=in_chat)
        if "complete" in result:
            stamp = result["complete"]
            if (len(stamp) != 3 or any(type(v) is not int for v in stamp)
                    or not 0 <= stamp[0] <= stamp[1] or stamp[1] + 13 != stamp[2]
                    or stamp[2] != result["frame"]):
                raise ValueError("invalid acoustic origin")
            if not self.playing:
                self._stage_history(close=True)
            self.stamp, self.history_origin = stamp, stamp[2]
        if result.get("short"):
            await self._offer_controls(result["frame"])
        if "audio" not in result and block:
            raise ValueError("invalid native duplex packet length")
        if not await self._direct_interaction(result):
            return
        if "audio" in result:
            await self._output(result["audio"], block)
        if self.playing and result["finished"] == self.generation:
            self.finished = True
            await self.event("finished", generation=self.generation)
        await self._offer_follow_up()
        await self.flush()

    async def _begin_reply(self, result):
        preparation = 0
        offer = {}
        if "result_origin" in result:
            if not self.terminal or result["result_origin"] != self.terminal[0]:
                raise ValueError("unbound native terminal playback")
            origin, received, turn, guide = self.terminal
            self.terminal = None
            released = await self.chat.release_answer(turn)
            if not released:
                # The worker allocated a generation while waiting for an ACK
                # to drain. Retire it on both ends without releasing any PCM.
                await self.service.call(self.client, "abort")
                self.playing = self.finished = False
                await self.event("reply", generation=self.generation, origin=origin,
                                 replyKind="unavailable", preparationUs=0)
                await self._yield("stopped", in_chat=True)
                await self.event("inChat")
                return False
            preparation = (perf_counter_ns() - received) // 1000
            kind = "result"
            if released.assistant_row_id is not None:
                offer["assistantRowId"] = released.assistant_row_id
            if guide and self.last_onset < origin:
                offer["guide"] = {"target": "voice.live", "speechEpoch": self.epoch}
            self._stage_history(close=True)
        else:
            origin = self.history_origin
            if origin is None:
                raise ValueError("native speech without acoustic origin")
            kinds = {event["kind"] for event in result.get("interaction", ())}
            kind = "progress" if kinds & {"tool_started", "delegate_proposal"} else "direct"
        self.playback = Playback(origin, self.generation, kind)
        await self.event("reply", generation=self.generation, origin=origin, replyKind=kind, preparationUs=preparation,
                         **offer)
        return True

    async def _progress(self):
        # The model can emit a separate tool-only message one or more
        # acoustic ticks after its ACK started. Never open a second reply.
        playback = self.playback
        if (playback and playback.kind == "direct" and self.stamp
                and self.stamp[2] == playback.origin and playback.generation == self.generation):
            playback.kind = "progress"
            await self.event("progress", generation=playback.generation, origin=playback.origin)
            self._stage_history()

    async def _direct_interaction(self, result):
        if "started" in result:
            if self.playing or result["started"] != self.generation + 1:
                raise ValueError("unexpected native local generation")
            self.generation += 1
            self.playing, self.finished, self.index = True, False, 0
            if not await self._begin_reply(result):
                return False
        for interaction in result.get("interaction", ()):
            kind = interaction.get("kind")
            if kind == "reply_text":
                self.history_reply += interaction.get("delta", "")
                continue
            if kind in ("tool_started", "delegate_proposal"):
                self.offer_after = None
                await self._progress()
            elif kind == "text_finished" and self.playing and self.playback.kind == "direct":
                # Preserve the model's one post-acknowledgement tool slot.
                self.offer_after = result["frame"] + 1
            elif kind == "delegate_rejected":
                self.offer_after = result["frame"]
            if kind in ("tool_started", "text_finished"):
                self._stage_history()
            elif kind == "delegate_proposal":
                await self._delegate(interaction.get("proposal"), result["frame"])
            elif kind == "delegate_rejected":
                await self.event("delegateRejected")
        return True

    async def _output(self, pair, block):
        if (not self.playing or pair != [self.generation, self.index] or not self.playback
                or len(block) not in (PLAY_BYTES, FAST_BYTES) or self.play_bytes not in (None, len(block))):
            raise ValueError("unexpected native playback")
        # The private worker validates the active rate. Never accept a rate
        # switch on an open epoch, including between two replies.
        self.play_bytes = len(block)
        self.playback.patch_samples = self.play_bytes // 2
        await self.ws.send_bytes(_OUTPUT.pack(*pair) + block)
        if self.capture:
            self.capture.output(self.generation, self.index, self.sequence, block)
        self.index += 1

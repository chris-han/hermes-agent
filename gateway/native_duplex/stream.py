"""One microphone epoch. The socket can send audio and presentation controls only."""
from __future__ import annotations

import asyncio
import logging
import struct
import uuid
from dataclasses import dataclass
from time import perf_counter_ns

from .speech import FRAME_BYTES, PLAY_BYTES
from .speech import task_text, trusted_text

_INPUT = struct.Struct("<I")
_OUTPUT = struct.Struct("<II")


@dataclass(frozen=True, slots=True)
class _Review:
    target: int
    stamp: tuple[int, int, int]
    frame: int
    words: str
    command: str


class VoiceStream:
    def __init__(self, ws, service, chat, client, scope):
        self.ws, self.service, self.chat = ws, service, chat
        self.client, self.scope = client, scope
        self.language = self.epoch = self.stamp = self.review = self.response = None
        self.delegation_counts = dict(proposals=0, delegateSubmitted=0, delegateRejected=0, delegateBusy=0)
        self.history_origin = None
        self.history_reply = ""
        self.delegated_origin = self.submitted_origin = None
        self.used = False
        self.generation = self.sequence = self.index = 0
        self.playing = self.finished = False

    async def event(self, kind, **fields):
        if kind in self.delegation_counts:
            self.delegation_counts[kind] += 1
        await self.ws.send_json({"type": "voice." + kind, **self.scope, **fields})

    @property
    def pending(self):
        return self.response

    async def _discard(self):
        self.stamp = self.review = self.delegated_origin = self.submitted_origin = None
        self.chat.invalidate()
        if self.response:
            self.response.cancel()
            await asyncio.gather(self.response, return_exceptions=True)
            self.response = None

    async def _stage_history(self, *, close=False):
        # The local model has no transcript head. Persist actual assistant
        # words only. Admitted task text is recorded by Chat, never fabricated.
        if self.history_origin is None:
            return
        value = self.history_reply.strip()
        if value:
            await self.chat.stage_dialogue(self.history_origin, assistant=value, close=close)
        if close:
            self.history_origin = None
            self.history_reply = ""
            await self.chat.project_dialogue()

    async def stop(self):
        try:
            if self.history_origin is not None and self.chat.active():
                await self._stage_history(close=True)
        finally:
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
        if not await self.service.start(self.client, epoch, language, history, **identity):
            raise PermissionError("voice already in use")
        self.chat.start(epoch, language)
        self.epoch, self.language = epoch, language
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
        if op in ("voice.confirm", "voice.reject", "voice.steer") and extra == {"origin"}:
            return await self._decide(op, msg["origin"])
        if op == "voice.abort" and not extra:
            await self._discard()
            await self.service.call(self.client, "abort")
            self.playing = self.finished = False
            return await self.event("yield", generation=self.generation, reason="stopped")
        if op == "voice.drained" and extra == {"generation"}:
            if self.finished and type(msg["generation"]) is int and msg["generation"] == self.generation:
                meta, _ = await self.service.call(self.client, "drained", generation=self.generation)
                if meta["accepted"]:
                    self.playing = self.finished = False
                    await self._present_review_or_listen()
            return
        raise ValueError("unknown voice command")

    def _current_review(self):
        return (self.review is not None and self.review.target == self.delegated_origin
                and self.response is not None and not self.response.done())

    async def _present_review_or_listen(self):
        # Desktop clears prior controls when playback drains. Offer the live
        # decision after that boundary, never underneath its spoken reply.
        if self._current_review():
            review = self.review
            event = "steerReview" if review.command == "voice.steer" else "review"
            return await self.event(event, origin=review.stamp[2], text=review.words)
        self.review = None
        await self.event("listening")

    async def _decide(self, op, origin):
        from hermes_state_runtime import RuntimeStoreError
        review = self.review
        if (self.playing or not self._current_review() or type(origin) is not int
                or origin != review.stamp[2] or op not in ("voice.reject", review.command)):
            return
        self.review = None
        if op == "voice.reject":
            return await self.event("listening")
        if op == "voice.confirm":
            return await self._cancel_task()
        try:
            sent = await self.chat.steer(review.target, review.stamp, review.words, frame=review.frame)
        except (RuntimeStoreError, ValueError):
            sent = False
        await self.event("steerQueued" if sent else "steerUnavailable")

    async def _cancel_task(self):
        from hermes_state_runtime import RuntimeStoreError
        try:
            cancelled = await self.chat.cancel()
        except RuntimeStoreError:
            cancelled = False
        if not cancelled:
            return await self.event("inChat")
        await self._discard()
        await self.service.call(self.client, "abort")
        self.playing = self.finished = False
        await self.event("yield", generation=self.generation, reason="stopped")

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
            command = "voice.confirm" if kind == "cancel" else "voice.steer"
            self.review = _Review(self.delegated_origin, tuple(stamp), frame, words, command)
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
        return turn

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
        self.response = self.review = self.submitted_origin = None
        origin, self.delegated_origin = self.delegated_origin, None
        try:
            turn = task.result()
            if turn.origin != origin:
                raise PermissionError("foreign voice response")
            words = await self.chat.answer(turn)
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
        if not meta["accepted"] or not words:
            await self.event("inChat")
        await self.chat.project_dialogue()

    async def audio(self, packet):
        self._require_live()
        if len(packet) != _INPUT.size + FRAME_BYTES or _INPUT.unpack_from(packet)[0] != self.sequence:
            raise ValueError("discontinuous microphone")
        result, block = await self.service.call(self.client, "listen", packet[4:], frame=self.sequence)
        if result["frame"] != self.sequence:
            raise ValueError("foreign microphone response")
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
            await self._stage_history(close=True)
            self.stamp = self.review = None
            if not self.playing:
                await self.event("listening")
        if result["interrupted"]:
            generation, reason = result["interrupted"]
            if self.playing and generation == self.generation:
                self.review = None
                self.playing = self.finished = False
                await self.event("yield", generation=generation, reason=reason)
        if "complete" in result:
            stamp = result["complete"]
            if (len(stamp) != 3 or any(type(v) is not int for v in stamp)
                    or not 0 <= stamp[0] <= stamp[1] or stamp[1] + 13 != stamp[2]
                    or stamp[2] != result["frame"]):
                raise ValueError("invalid acoustic origin")
            self.stamp, self.history_origin = stamp, stamp[2]
        if len(block) != (PLAY_BYTES if "audio" in result else 0):
            raise ValueError("invalid native duplex packet length")
        await self._direct_interaction(result)
        if "audio" in result:
            await self._output(result["audio"], block)
        if self.playing and result["finished"] == self.generation:
            self.finished = True
            await self.event("finished", generation=self.generation)
        await self.flush()

    async def _direct_interaction(self, result):
        if "started" in result:
            if self.playing or result["started"] != self.generation + 1:
                raise ValueError("unexpected native local generation")
            self.generation += 1
            self.playing, self.finished, self.index = True, False, 0
            await self.event("reply", generation=self.generation, preparationUs=0)
        for interaction in result.get("interaction", ()):
            kind = interaction.get("kind")
            if kind == "reply_text":
                self.history_reply += interaction.get("delta", "")
                continue
            if kind in ("tool_started", "text_finished"):
                await self._stage_history()
            elif kind == "delegate_proposal":
                await self._delegate(interaction.get("proposal"), result["frame"])
            elif kind == "delegate_rejected":
                await self.event("delegateRejected")

    async def _output(self, pair, block):
        if not self.playing or pair != [self.generation, self.index] or len(block) != PLAY_BYTES:
            raise ValueError("unexpected native playback")
        await self.ws.send_bytes(_OUTPUT.pack(*pair) + block)
        self.index += 1

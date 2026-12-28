"""One microphone epoch. The socket can send audio and presentation controls only."""
from __future__ import annotations

import asyncio
import logging
import struct
import uuid
from time import perf_counter_ns

from .speech import FRAME_BYTES, PLAY_BYTES
from .witness import Evidence

_INPUT = struct.Struct("<I")
_OUTPUT = struct.Struct("<II")


class VoiceStream:
    def __init__(self, ws, service, chat, client, scope, decode, *, direct=False):
        self.ws, self.service, self.chat = ws, service, chat
        self.client, self.scope, self.decode = client, scope, decode
        self.direct = direct
        self.witnessed = None
        self.proposal_seen = False
        self.delegation_counts = dict(proposals=0, delegateSubmitted=0, delegateRejected=0, delegateBusy=0)
        self.history_origin = None
        self.history_reply = ""
        self.history_written = False
        self.delegated_origin = None
        self.epoch = self.evidence = self.review = self.stamp = None
        self.recognition = self.response = None
        self.used = False
        self.generation = self.sequence = self.index = 0
        self.playing = self.finished = False

    async def event(self, kind, **fields):
        if kind in self.delegation_counts:
            self.delegation_counts[kind] += 1
        await self.ws.send_json({"type": "voice." + kind, **self.scope, **fields})

    @property
    def pending(self):
        # While a candidate is being captured or reviewed, keep waiting for
        # Chat in the background. A settled task must not spin the socket loop.
        return self.recognition if self.evidence else self.response

    async def _discard_candidate(self):
        if self.evidence:
            self.evidence.cancel()
        if self.recognition:
            self.recognition.cancel()
            await asyncio.gather(self.recognition, return_exceptions=True)
        self.evidence = self.recognition = self.review = self.stamp = None
        self.witnessed = None
        self.proposal_seen = False

    async def _discard_response(self):
        self.chat.invalidate()
        if self.response:
            self.response.cancel()
            await asyncio.gather(self.response, return_exceptions=True)
            self.response = None

    async def _discard(self):
        await self._discard_candidate()
        await self._discard_response()

    async def _stage_history(self, *, close=False):
        if not self.direct or self.history_origin is None:
            return
        value = self.history_reply.strip()
        await self.chat.stage_dialogue(self.history_origin, assistant=value or None, close=close)
        if close:
            self.history_origin = None
            self.history_reply = ""
            self.history_written = False
            await self.chat.project_dialogue()

    async def stop(self):
        if self.direct and self.history_origin is not None and self.chat.active():
            await self._stage_history(close=True)
        if self.direct and self.epoch is not None:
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
        if self.direct:
            await self.chat.project_dialogue()
        history = self.chat.history()
        persona = await asyncio.to_thread(self.chat.persona) if self.direct else ""
        identity = {"persona": persona} if persona else {}
        if not await self.service.start(self.client, epoch, language, history, **identity):
            raise PermissionError("voice already in use")
        self.chat.start(epoch, language)
        self.epoch = epoch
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
        if op in ("voice.confirm", "voice.reject") and extra == {"origin"}:
            if self.review and type(msg["origin"]) is int and msg["origin"] == self.stamp[2]:
                await self._resolve(self.review if op == "voice.confirm" else None)
            return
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
                    await self.event("listening")
            return
        raise ValueError("unknown voice command")

    async def _resolve(self, words, *, rejected="listening"):
        self._require_live()
        stamp = self.stamp
        proposed = self.proposal_seen
        extra = {"words": words} if self.direct else {}
        meta, _ = await self.service.call(self.client, "resolve", origin=stamp[2],
                                          accepted=words is not None, **extra)
        if not meta["accepted"]:
            raise PermissionError("expired microphone candidate")
        await self._discard_candidate()
        if self.direct:
            # Normal local speech remains in the interaction model. A complete
            # witness is a prerequisite, never automatically a Hermes input.
            self.witnessed = (stamp, words) if words is not None else None
            if words is not None:
                self.history_origin = stamp[2]
                await self.chat.stage_dialogue(stamp[2], user=words)
                if self.history_written:
                    await self._stage_history()
            if not self.playing:
                await self.event("listening" if words is not None else rejected)
            if words is None and proposed:
                await self.event("delegateRejected")
            else:
                await self._maybe_delegate(proposed=proposed)
            return
        if words is not None:
            await self._discard_response()
            self.response = asyncio.create_task(self._terminal(stamp, words))
        await self.event("thinking" if self.response else rejected)

    async def _maybe_delegate(self, *, proposed=False):
        if not self.direct:
            return
        if self.response is not None:
            if proposed:
                await self.event("delegateBusy")
            return
        if self.witnessed is None:
            return
        stamp, words = self.witnessed
        self._require_live()
        meta, _ = await self.service.call(self.client, "delegate", origin=stamp[2], words=words)
        if not meta["accepted"]:
            if proposed:
                await self.event("delegateRejected")
            return
        self.witnessed = None
        self.delegated_origin = stamp[2]
        # The existing owner still admits/verifies the exact witnessed text.
        # This task is independent of native audio and lexical progression.
        self.response = asyncio.create_task(self._terminal(stamp, words))

    async def _terminal(self, stamp, words):
        turn = await self.chat.submit(stamp, words)
        if self.direct:
            # Only the actual canonical owner receipt proves submission, not
            # the local model's spoken acknowledgement.
            await self.event("delegateSubmitted")
        await self.chat.wait(turn)
        return turn

    async def flush(self):
        # Only the receiving loop may release a reply, after any pending
        # microphone onset, stop or disconnect. Recheck Chat at that instant.
        task = self.pending
        if not task or not task.done():
            return
        self._require_live()
        if task is self.response:
            self.response = None
            try:
                turn = task.result()
            except ValueError:
                self.chat.invalidate()
                if self.direct and self.delegated_origin is not None:
                    await self._answer(self.delegated_origin, None)
                await self.event("unclear")
                return
            await self._answer(turn.origin, await self.chat.answer(turn))
            if self.direct:
                await self.chat.project_dialogue()
            return
        self.recognition = None
        try:
            reading = task.result()
        except ValueError:
            await self._resolve(None, rejected="unclear")
            return
        if reading.confirm:
            self.review = reading.text
            await self.event("review", origin=self.stamp[2], text=reading.text)
        else:
            await self._resolve(reading.text)

    async def _answer(self, origin, words):
        if self.direct:
            status = "done" if words else "failed"
            text = words or "The background result is unavailable to voice. Check the chat for its actual outcome."
            meta, _ = await self.service.call(self.client, "interaction_result", origin=origin, text=text, status=status)
            self.delegated_origin = None
            if (not meta["accepted"] or not words) and not self.playing:
                await self.event("inChat")
            return
        if not words:
            await self.event("inChat")
            return
        started = perf_counter_ns()
        meta, _ = await self.service.call(self.client, "answer", text=words,
                                          origin=origin, generation=self.generation + 1)
        if not meta["accepted"]:
            await self.event("inChat")
            return
        self.generation += 1
        self.playing, self.finished, self.index = True, False, 0
        await self.event("reply", generation=self.generation,
                         preparationUs=(perf_counter_ns() - started) // 1000)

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
            if self.direct:
                await self._stage_history(close=True)
                self.history_reply = ""
                self.history_written = False
            await self._discard_candidate()
            self.evidence = Evidence(self.decode)
            if not self.playing:
                await self.event("listening")
        if result["interrupted"]:
            generation, reason = result["interrupted"]
            if self.playing and generation == self.generation:
                self.playing = self.finished = False
                await self.event("yield", generation=generation, reason=reason)
        witness = result.get("complete", result.get("preview"))
        # Utterance retains up to five pre-onset acoustic frames for witness.
        witness_bytes = (witness[2] - witness[0] + 1 + min(witness[0], 5)) * FRAME_BYTES if witness else 0
        expected = witness_bytes + (PLAY_BYTES if "audio" in result else 0)
        if witness_bytes < 0 or len(block) != expected:
            raise ValueError("invalid native duplex packet length")
        if "preview" in result:
            self.evidence.preview(result["preview"], block[:witness_bytes])
        if "complete" in result:
            self.stamp = result["complete"]
            self.recognition = asyncio.create_task(self.evidence.finish(self.stamp, block[:witness_bytes]))
            await self.event("checking")
        if self.direct:
            await self._direct_interaction(result)
        if "audio" in result:
            await self._output(result["audio"], block[witness_bytes:])
        if self.playing and result["finished"] == self.generation:
            self.finished = True
            await self.event("finished", generation=self.generation)
        await self.flush()

    async def _direct_interaction(self, result):
        for interaction in result.get("interaction", ()):
            if interaction.get("kind") == "reply_text":
                self.history_reply += interaction.get("delta", "")
            elif interaction.get("kind") in ("tool_started", "text_finished"):
                self.history_written = True
                await self._stage_history()
        if any(e.get("kind") == "delegate_proposal" for e in result.get("interaction", ())):
            self.proposal_seen = True
            self.delegation_counts["proposals"] += 1
            await self._maybe_delegate(proposed=True)
        if any(e.get("kind") == "delegate_rejected" for e in result.get("interaction", ())):
            await self.event("delegateRejected")
        if "started" in result:
            if self.playing or result["started"] != self.generation + 1:
                raise ValueError("unexpected native local generation")
            self.generation += 1
            self.playing, self.finished, self.index = True, False, 0
            await self.event("reply", generation=self.generation, preparationUs=0)

    async def _output(self, pair, block):
        if not self.playing or pair != [self.generation, self.index] or len(block) != PLAY_BYTES:
            raise ValueError("unexpected native playback")
        await self.ws.send_bytes(_OUTPUT.pack(*pair) + block)
        self.index += 1

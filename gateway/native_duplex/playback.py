"""Scoped, bounded device observations and ordered native dialogue writes.

A device cursor is presentation evidence only. It cannot create a task, update a
Chat result, or say which words the user heard. Never store PCM or wall clocks.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass

from .speech import PLAY_BYTES


@dataclass(slots=True)
class Playback:
    origin: int
    generation: int
    kind: str
    queued: int = 0
    played: int = 0
    clock: bool = False
    audible: bool = False
    state: str = "unknown"
    cut: bool = False
    drain_pending: bool = False
    patch_samples: int = PLAY_BYTES // 2

    def observe(self, msg, *, sent, finished):
        queued, played = msg["queuedSamples"], msg["playedSamples"]
        state, clock, audible = msg["state"], msg["deviceClock"], msg["audible"]
        if (type(queued) is not int or type(played) is not int or type(clock) is not bool
                or not self.queued <= queued <= sent * self.patch_samples
                or not self.played <= played <= queued
                or type(audible) is not bool or (audible and played < 480)
                or (self.audible and not audible)
                or state not in ("playing", "drained", "interrupted")
                or (state == "drained" and (not (finished or self.drain_pending)
                                            or not queued or queued != sent * self.patch_samples))):
            raise ValueError("invalid native presentation feedback")
        if self.state in ("drained", "interrupted"):
            return False
        # A device cursor can advance through leading silence. Only the
        # renderer knows whether a full 10 ms voiced window has played.
        first = audible and not self.audible and not self.cut
        self.audible = audible
        self.queued, self.played, self.clock, self.state = queued, played, clock, state
        return first

    def snapshot(self, epoch):
        return dict(epoch=epoch, origin=self.origin, generation=self.generation, kind=self.kind,
                    queued_samples=self.queued, played_samples=self.played, sample_rate=48000,
                    device_clock=self.clock, audible=self.audible,
                    state="interrupted" if self.cut and self.state != "drained" else self.state)


class ReceiptWriter:
    """Serialize snapshots, fence retirement and coalesce unsent cursor updates.

    At most one SessionDB operation runs per stream. Backpressure is explicit
    if a stuck writer cannot even keep up with *distinct* voice turns.
    """

    def __init__(self, chat):
        self.chat = chat
        self.queue = deque()
        self.task = None

    def reap(self):
        if self.task and self.task.done():
            self.task.result()
            self.task = None

    def stage(self, origin, text, playback, *, close):
        self.reap()
        identity = (origin, (playback or {}).get("generation"))
        if self.queue and self.queue[-1][0] == identity and not self.queue[-1][-1]:
            self.queue.pop()
        if len(self.queue) >= 32:
            raise BufferError("native history writer stalled")
        self.queue.append((identity, text, playback, close))
        if self.task is None:
            self.task = asyncio.create_task(self._run())

    def project(self):
        self.stage(None, None, None, close=True)

    async def _run(self):
        while self.queue:
            (origin, _), text, playback, close = self.queue.popleft()
            if origin is not None:
                await self.chat.stage_dialogue(origin, assistant=text, playback=playback, close=close)
            if close:
                await self.chat.project_dialogue()

    async def join(self):
        if self.task:
            await asyncio.shield(self.task)
            self.reap()

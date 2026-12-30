"""Bounded FIFO for accepted Live buffers. No device, websocket or audio files."""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field

from gateway.session_authorities import owner_scope
from gateway.session_runtime_workers import track_mutation, tracked_write
from hermes_state_runtime import RuntimeStoreError

from . import post_route
from .history import DialogueHistory
from .post_transcription import PostCapture

log = logging.getLogger(__name__)


def status_only(status):
    return {"status": status, "segments": [], "partial": status in {"cancelled", "unavailable", "failed"}}


@dataclass(eq=False)
class _Job:
    history: DialogueHistory
    capture: PostCapture
    ended_at: float
    timing: dict
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    committed: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())

    @property
    def key(self):
        return self.history.post_prefix + self.capture.epoch

    async def save(self, result, expected=None):
        def write():
            return self.history.save_transcript(self.capture.epoch, self.ended_at, result,
                                                expected_status=expected, **self.timing)
        return await tracked_write(self.history.chat.owner, write)


class PostQueue:
    """One decoder per service. Each job runs under its submitting profile."""

    def __init__(self, max_jobs=4, max_bytes=72 * 1024 * 1024):
        self.jobs = deque()
        self.max_jobs, self.max_bytes = max_jobs, max_bytes
        self.closed = False
        self._idle = asyncio.Event()
        self._idle.set()

    def active(self, key):
        return any(job.key == key for job in self.jobs)

    async def submit(self, history, capture, ended_at, **timing):
        job = _Job(history, capture, ended_at, timing)
        for other in self.jobs:
            if other.key == job.key:
                if other.capture is not capture:
                    capture.clear()
                return await asyncio.shield(other.committed)
        if (self.closed or len(self.jobs) >= self.max_jobs
                or sum(j.capture.bytes for j in self.jobs) + capture.bytes > self.max_bytes):
            capture.clear()
            status = "cancelled" if self.closed else "busy"
            await job.save(status_only(status))
            return status
        self._idle.clear()
        self.jobs.append(job)
        if len(self.jobs) == 1:
            job.ready.set()
        # A disconnected observer must not cancel the accepted receipt or decoder.
        track_mutation(history.chat.owner, self._process(job))
        return await asyncio.shield(job.committed)

    async def _process(self, job):
        try:
            with owner_scope(job.history.chat.owner):
                initial = await job.save(status_only("queued"))
                job.committed.set_result(initial["status"])
                if initial["status"] != "queued":
                    return
                await job.ready.wait()
                if job.capture.cancelled.is_set():
                    await job.save(status_only("cancelled"), "queued")
                    return
                started = await job.save(status_only("transcribing"), "queued")
                if started["status"] == "transcribing":
                    await job.save(await self._decode(job), "transcribing")
        except (PermissionError, RuntimeStoreError, OSError, ValueError) as exc:
            log.warning("Live record owner unavailable (%s)", type(exc).__name__)
        finally:
            job.capture.clear()
            self.jobs.remove(job)
            if self.jobs:
                self.jobs[0].ready.set()
            else:
                self._idle.set()
            if not job.committed.done():
                job.committed.set_result("failed")

    async def _decode(self, job):
        try:
            _, route = await asyncio.to_thread(post_route.configured)
            job.history.chat.verify()
            if job.capture.cancelled.is_set():
                return status_only("cancelled")
            worker = asyncio.create_task(asyncio.to_thread(job.capture.transcribe, route))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                job.capture.cancelled.set()
                await asyncio.gather(worker, return_exceptions=True)
                raise
        except (PermissionError, RuntimeStoreError):
            raise
        except Exception as exc:  # health: allow BLE001 -- Decoder errors can contain private text. Fail the job without logging the payload.
            log.warning("Local Live transcription failed (%s)", type(exc).__name__)
            return status_only("failed")

    async def join(self):
        await self._idle.wait()

    async def close(self):
        self.closed = True
        for job in self.jobs:
            job.capture.cancelled.set()
        await self.join()

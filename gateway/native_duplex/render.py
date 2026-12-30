"""One Talker on its own ordered CUDA stream, with bounded lookahead."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from .speech import WAIT


class WaveQueue:
    """A single causal vocoder stream, fed only by completed acoustic patches.

    Rendering owns the lookahead and waits on every submitted output, including
    superseded results. Only a private feature tensor crosses the stream fence.
    """

    def __init__(self, create, release):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-wave")
        self._release = release
        self._reset = False
        try:
            self._vocoder = self._pool.submit(create).result()
        except BaseException:
            self._pool.shutdown()
            raise

    def start(self):
        self._reset = True

    def decode(self, audio):
        start = perf_counter()
        # Snapshot before the Talker reuses its fixed feedback binding.
        frozen = audio.get()
        reset, self._reset = self._reset, False
        return self._pool.submit(self._decode, frozen, reset, start)

    def _decode(self, frozen, reset, start):
        if reset:
            self._vocoder.start()
        pcm = self._vocoder.decode(frozen)
        return pcm, round(1000 * (perf_counter() - start), 4)

    def _close(self):
        del self._vocoder
        self._release()

    def close(self):
        try:
            self._pool.submit(self._close).result()
        finally:
            self._pool.shutdown()



class Rendering:
    """An accepted reply can begin synthesis while the listener incorporates its text.

    The reader is the sole owner of the presentation sequence. Superseding a
    generation drops the outstanding future, never renumbers its samples and
    never waits for the GPU to silence the old playback.
    """

    def __init__(self, create, release):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-synthesis")
        self._release = release
        self._pending = deque()
        self._retiring = None
        self._streaming = False
        self._append_jobs = []
        self.last_timings = ()
        try:
            self._voice = self._pool.submit(create).result()
        except BaseException:
            self._pool.shutdown()
            raise

    def initialize(self, setup):
        if self._pending:
            raise RuntimeError("cannot initialize while speaking")
        self.synchronize()
        self._pool.submit(setup, self._voice).result()

    def _produce(self, chunks=None):
        if chunks is not None:
            self._voice.start(chunks)
        data = self._voice.step()
        return data, self._voice.last_timings

    def start(self, chunks):
        if self._pending or self._streaming:
            raise RuntimeError("native reply in progress")
        self.synchronize()
        self._pending.append(self._pool.submit(self._produce, chunks))
        self._fill()

    def _begin_stream(self, chunks):
        self._voice.start_stream(chunks)
        return self._produce()

    def start_stream(self, chunks):
        if self._pending or self._streaming:
            raise RuntimeError("native reply in progress")
        self.synchronize()
        self._streaming = True
        self._pending.append(self._pool.submit(self._begin_stream, chunks))
        self._fill()

    def append_stream(self, chunks, *, final=False):
        if not self._streaming:
            raise RuntimeError("native text stream closed")
        self._append_jobs.append(self._pool.submit(self._voice.append_stream, chunks, final=final))

    def _check_appends(self, *, wait=False):
        while self._append_jobs and (wait or self._append_jobs[0].done()):
            self._append_jobs.pop(0).result()

    def _fill(self):
        # Four unconsumed blocks cover a prompt change without letting a
        # long answer delay interruption. Only this one thread runs CUDA.
        while len(self._pending) < 4:
            previous = self._pending[-1] if self._pending else None
            self._pending.append(self._pool.submit(self._following, previous))

    def _following(self, previous):
        if previous is not None:
            data, _ = previous.result()
            if data is None or data is WAIT:
                return data, ()
        return self._produce()

    @staticmethod
    def _read(job):
        audio, stages = job.result()
        if audio is None or audio is WAIT:
            return audio, stages
        pcm, latency = audio.result()
        return pcm, (*stages, latency)

    def step(self):
        if not self._pending:
            if not self._streaming:
                raise RuntimeError("inactive native reply")
            self._fill()
        block, self.last_timings = self._read(self._pending.popleft())
        self._check_appends()
        if block is None or block is WAIT:
            # Successors propagated the same sentinel without stepping.
            self._pending.clear()
            if block is None:
                self._streaming = False
        else:
            self._fill()
        return block

    def _discard(self, appends, *outstanding):
        try:
            # Preserve a real synthesis fault even if its PCM is no longer wanted.
            for job in outstanding:
                if job is not None and not job.cancelled():
                    self._read(job)
            for job in appends:
                job.result()
        finally:
            self._voice.cancel()

    def cancel(self):
        outstanding, self._pending = self._pending, deque()
        appends, self._append_jobs = self._append_jobs, []
        if outstanding or self._streaming or appends:
            self._streaming = False
            for job in reversed(outstanding):
                job.cancel()
            self._retiring = self._pool.submit(self._discard, appends, *outstanding)

    def synchronize(self):
        if self._retiring is not None:
            retired, self._retiring = self._retiring, None
            retired.result()
        for job in self._pending:
            self._read(job)
        self._check_appends(wait=True)

    def _close(self):
        del self._voice
        self._release()

    def close(self):
        try:
            self.cancel()
            self.synchronize()
        finally:
            try:
                self._pool.submit(self._close).result()
            finally:
                self._pool.shutdown()

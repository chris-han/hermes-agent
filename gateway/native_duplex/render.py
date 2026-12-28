"""One Talker on its own ordered CUDA stream, advanced at most one patch ahead."""
from __future__ import annotations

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
        self._first = self._pending = None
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
        if self._pending is not None:
            raise RuntimeError("cannot initialize while speaking")
        self.synchronize()
        self._pool.submit(setup, self._voice).result()

    def _produce(self, chunks=None):
        if chunks is not None:
            self._voice.start(chunks)
        data = self._voice.step()
        return data, self._voice.last_timings

    def start(self, chunks):
        if self._pending is not None or self._streaming:
            raise RuntimeError("native reply in progress")
        self.synchronize()
        # The first block is held at the result-insertion fence. Start its
        # single successor as soon as possible on the same CUDA stream.
        self._first = self._pool.submit(self._produce, chunks)
        self._pending = self._pool.submit(self._following, self._first)

    def _begin_stream(self, chunks):
        self._voice.start_stream(chunks)
        return self._produce()

    def start_stream(self, chunks):
        if self._pending is not None or self._streaming:
            raise RuntimeError("native reply in progress")
        self.synchronize()
        self._streaming = True
        self._first = self._pool.submit(self._begin_stream, chunks)
        self._pending = self._pool.submit(self._following, self._first)

    def append_stream(self, chunks, *, final=False):
        if not self._streaming:
            raise RuntimeError("native text stream closed")
        self._append_jobs.append(self._pool.submit(self._voice.append_stream, chunks, final=final))

    def _check_appends(self, *, wait=False):
        while self._append_jobs and (wait or self._append_jobs[0].done()):
            self._append_jobs.pop(0).result()

    def _following(self, first):
        if first.result()[0] is None:
            return None, ()
        return self._produce()

    @staticmethod
    def _read(job):
        audio, stages = job.result()
        if audio is None or audio is WAIT:
            return audio, stages
        pcm, latency = audio.result()
        return pcm, (*stages, latency)

    def step(self):
        if self._first is not None:
            first, self._first = self._first, None
            block, self.last_timings = self._read(first)
            if block is None:
                self._read(self._pending)
                self._pending = None
                self._streaming = False
            self._check_appends()
            return block
        current = self._pending
        if current is None:
            if not self._streaming:
                raise RuntimeError("inactive native reply")
            current = self._pool.submit(self._produce)
        self._pending = None
        block, self.last_timings = self._read(current)
        self._check_appends()
        if block is None:
            self._streaming = False
        elif block is not WAIT:
            self._pending = self._pool.submit(self._produce)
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
        first, current = self._first, self._pending
        self._first = self._pending = None
        appends, self._append_jobs = self._append_jobs, []
        if current is not None or self._streaming or appends:
            self._streaming = False
            if current is not None:
                current.cancel()
            if first is not None:
                first.cancel()
            self._retiring = self._pool.submit(self._discard, appends, first, current)

    def synchronize(self):
        if self._retiring is not None:
            retired, self._retiring = self._retiring, None
            retired.result()
        if self._first is not None:
            self._read(self._first)
        if self._pending is not None:
            self._read(self._pending)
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

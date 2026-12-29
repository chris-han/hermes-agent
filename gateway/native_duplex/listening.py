"""Nemotron 16 kHz mono input, causal cached steps and two 80 ms frames per step."""
from __future__ import annotations

import numpy as np

from .speech import FRAME_BYTES


class MelStream:
    """The private 76-frame silence prime never advances the public frame clock."""

    def __init__(self, audio, mel, window, filters):
        if (audio.shape != (1760,) or mel.shape != (128, 9)
                or window.shape != (512,) or filters.shape != (128, 257)):
            raise ValueError("invalid preprocessor")
        self.audio = np.pad(audio, (0, 1280))  # The native one-frame user lag.
        self.mel, self.window, self.filters = mel, window, filters
        self.reset()

    def reset(self):
        self.tail = self.audio
        self.history = self.mel

    def push(self, pcm: bytes):
        if len(pcm) != FRAME_BYTES:
            raise ValueError("invalid microphone packet")
        block = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        self.tail = np.concatenate((self.tail, block))
        # Four hops of history, sixteen new frames, a centered half-window.
        end = 19 * 160 + 256
        if self.tail.size < end:
            return None
        segment = self.tail[:end].copy()
        self.tail = self.tail[2560:].copy()
        segment[1:] -= segment[:-1] * np.float32(0.97)
        windows = np.lib.stride_tricks.sliding_window_view(segment, 512)[384::160]
        power = np.abs(np.fft.rfft(windows * self.window)) ** 2
        new = np.log(self.filters @ power.astype(np.float32).T + np.float32(2 ** -24))
        result = np.concatenate((self.history, new), axis=1)[None]
        self.history = new[:, -9:]
        return result


class Listener:
    """The constant lengths (25, 56) and two outputs are fixed by the steady graph."""

    def __init__(self, device):
        self.encoder = device.graph("ear")
        with (np.load(device.files["ear_prime"], allow_pickle=False) as p,
              np.load(device.files["mel"], allow_pickle=False) as f):
            if p["cache_last_channel_len"].tolist() != [56]:
                raise ValueError("invalid acoustic prime")
            self.prime = {k: p[k] for k in ("cache_last_channel", "cache_last_time")}
            self.mel = MelStream(p["audio_tail"], p["mel_tail"], f["window"], f["fb"])
        self.reset()

    def reset(self):
        self.reprime()
        self.mel.reset()

    def reprime(self):
        """Restore only the encoder cache. Keep the live mel tail and two-frame phase."""
        self.encoder.feed(**self.prime)

    def push(self, packet):
        signal = self.mel.push(packet)
        if signal is None:
            return ()
        n = self.encoder
        n.feed(processed_signal=signal)
        n.run()
        for name in self.prime:
            n.i[name].copy(n.o[name + "_next"])
        features = n.o["encoded"].get()[0].T
        if features.shape != (2, 1024) or not np.isfinite(features).all():
            raise RuntimeError("invalid acoustic features")
        return features[0], features[1]

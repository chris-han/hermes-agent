"""Local speech evidence for the same blocks that enter the native listener."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .floor import VoiceBlock
from .speech import FRAME_BYTES, PLAY_BYTES


class VoiceDetector:
    """Silero, one CPU thread. The native 80 ms decision includes every completed 512-sample window."""

    def __init__(self, device):
        ort = device.ort
        options = ort.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1

        def load(key):
            session = ort.InferenceSession(str(device.files[key]), options,
                                           providers=["CPUExecutionProvider"], enable_fallback=0)
            if session.get_providers() != ["CPUExecutionProvider"]:
                raise RuntimeError("invalid speech detector")
            return session

        self.encoder = load("vad_encoder")
        self.decoder = load("vad_decoder")
        self.reset()

    def reset(self):
        self.previous = np.zeros((1, 64), np.float32)
        self.state = np.zeros((2, 1, 128), np.float32)
        self.tail = np.empty(0, np.float32)

    def measure(self, samples):
        if samples.shape != (1280,) or samples.dtype != np.float32:
            raise ValueError("invalid detector frame")
        self.tail = np.concatenate((self.tail, samples))
        peak = 0.
        while self.tail.size >= 512:
            current = np.concatenate((self.previous, self.tail[None, :512]), axis=1)
            features = self.encoder.run(None, {"input": current})[0]
            p, self.state = self.decoder.run(None, {
                "input": features.reshape(1, 128), "state": self.state,
            })
            if not 0 <= p.item() <= 1:
                raise RuntimeError("invalid speech detection")
            peak = max(peak, p.item())
            self.previous = self.tail[None, 448:512]
            self.tail = self.tail[512:]
        return VoiceBlock(peak, float(np.sqrt(np.mean(samples * samples))))


class EchoGuard:
    """After device AEC, reject isolated copies of recently rendered PCM.

    The voiced residual must also be small. Correlation alone could suppress a
    real user talking over the speaker. The original microphone clock never stops.
    """

    # The device can resample through an anti-alias filter. The box average
    # alone misses fricatives and is one 48 kHz sample out of phase with a
    # zero-delay microphone clock. Keep both references, never relax either
    # the correlation or the near-end residual threshold.
    _lowpass = np.sinc(np.arange(-32, 33) / 3) * np.hamming(65)
    _lowpass = (_lowpass / _lowpass.sum()).astype(np.float32)

    def __init__(self):
        self.reference = np.empty(0, np.float32)
        self.filtered = np.empty(0, np.float32)
        self.age = 0

    def rendered(self, output: bytes):
        if len(output) != PLAY_BYTES:
            raise ValueError("invalid playback reference")
        pcm = np.frombuffer(output, "<i2").astype(np.float32) / 32768
        reference = pcm.reshape(-1, 3).mean(axis=1)
        filtered = np.convolve(pcm, self._lowpass, "same")[::3]
        self.reference = np.concatenate((self.reference, reference))[-16000:]
        self.filtered = np.concatenate((self.filtered, filtered))[-16000:]
        self.age = 0

    def replayed(self, samples):
        self.age += 1
        if self.age == 13:
            self.reference = self.filtered = np.empty(0, np.float32)
        energy = float(samples @ samples)
        if len(self.reference) < samples.size or energy < samples.size * .01 ** 2:
            return False
        return any(self._isolated(ref, samples, energy) for ref in (self.reference, self.filtered))

    @staticmethod
    def _isolated(ref, samples, energy):
        count = samples.size
        dots = np.correlate(ref, samples, "valid")
        power = np.concatenate(([0.], np.cumsum(ref * ref, dtype=np.float64)))
        weight = power[count:] - power[:-count]
        score = dots ** 2 / np.maximum(1.e-8, energy * weight)
        index = int(score.argmax())
        if score[index] < .65 or weight[index] < 1.e-8:
            return False
        residual = samples - ref[index:index + count] * (dots[index] / weight[index])
        return float(residual @ residual) < count * .01 ** 2


@dataclass(frozen=True, slots=True)
class Completed:
    start: int
    last: int
    completed: int
    pcm: bytes


class Utterance:
    """Keep onset context and tolerate up to twelve quiet frames inside one turn."""

    def preview(self):
        # The parallel CPU witness may use an interior pause. Only a complete
        # endpoint can authorize reading the assembled evidence.
        quiet = self.sequence - 1 - self.last
        if not self.active:
            return None
        # For a long first phrase, overlap one local read with silence.
        # Still require the full five-frame preview and thirteen-frame end.
        if quiet == 5 or (quiet == 2 and not self.offered and self.last - self.start >= 40):
            self.offered = True
            return Completed(self.start, self.last, self.sequence - 1, b"".join(self.packets))
        return None

    def __init__(self):
        self.sequence = 0
        self.prefix = deque(maxlen=5)
        self.offered = False
        self.active = False
        self.last = self.start = 0
        self.packets = []

    def observe(self, sequence, packet, evidence: VoiceBlock):
        if sequence != self.sequence or len(packet) != FRAME_BYTES:
            raise ValueError("microphone discontinuity")
        self.sequence += 1
        if evidence.audible:
            if not self.active:
                self.start = sequence
                self.offered = False
                self.packets = list(self.prefix)
                self.active = True
            self.last = sequence
        self.prefix.append(packet)
        if not self.active:
            return None
        self.packets.append(packet)
        if len(self.packets) > 750:
            raise BufferError("utterance too long to submit intact")
        if sequence - self.last < 13:
            return None
        self.active = False
        audio = b"".join(self.packets)
        self.packets.clear()
        return Completed(self.start, self.last, sequence, audio)

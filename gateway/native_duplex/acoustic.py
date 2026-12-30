"""Local speech evidence for the same blocks that enter the native listener."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .floor import VoiceBlock
from .speech import FAST_BYTES, FRAME_BYTES, PLAY_BYTES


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
        self.speaker = self.remainder = b""
        self.age = self.tick = self.rendered_samples = 0
        self.path = None

    def rendered(self, output: bytes):
        if len(output) not in (PLAY_BYTES, FAST_BYTES):
            raise ValueError("invalid playback reference")
        # 6400 samples are not divisible by three. Preserve the decimator
        # phase so speaker references and the 16 kHz near-end clock agree.
        output = self.remainder + output
        end = len(output) // 6 * 6
        output, self.remainder = output[:end], output[end:]
        pcm = np.frombuffer(output, "<i2").astype(np.float32) / 32768
        reference = pcm.reshape(-1, 3).mean(axis=1)
        filtered = np.convolve(pcm, self._lowpass, "same")[::3]
        self.speaker = (self.speaker + output)[-96000:]
        self.rendered_samples += reference.size
        self.reference = np.concatenate((self.reference, reference))[-16000:]
        self.filtered = np.concatenate((self.filtered, filtered))[-16000:]
        self.age = 0

    def condition(self, packet):
        """Silero and the listener receive the same quantized near signal."""
        samples = np.frombuffer(packet, "<i2").astype(np.float32) / 32768
        near = self.near_end(samples)
        if near is None:
            return bytes(FRAME_BYTES), np.zeros_like(samples), True
        if near is not samples:
            packet = np.rint(near * 32768).clip(-32768, 32767).astype("<i2").tobytes()
            samples = np.frombuffer(packet, "<i2").astype(np.float32) / 32768
        return packet, samples, False

    def near_end(self, samples):
        """Return the near signal, or None for isolated speaker playback."""
        self.age += 1
        self.tick += 1
        if self.age == 13:
            self.reference = self.filtered = np.empty(0, np.float32)
            self.speaker = self.remainder = b""
            self.path = None
        energy = float(samples @ samples)
        if len(self.reference) < samples.size or energy < samples.size * .01 ** 2:
            return samples
        clean = samples
        for channel, ref in enumerate((self.reference, self.filtered)):
            fit = self._fit(ref, samples, energy)
            if fit is None:
                continue
            index, score, gain = fit
            block = ref[index:index + samples.size]
            location = self.rendered_samples - ref.size + index
            residual = samples - block * gain
            if float(residual @ residual) < samples.size * .01 ** 2:
                if score >= .96:
                    phase, prior = self._calibrate(samples, channel, index, score, gain)
                    self.path = (channel, self.tick, location, phase, prior)
                return None
            if self._aligned(channel, location, gain, samples.size):
                # Never fit subtraction to the user's voice. Use only the gain
                # measured on an earlier isolated copy at this exact delay.
                clean = self._subtract(block, samples, energy, index)
        return clean

    def _subtract(self, block, samples, energy, index):
        phase, prior = self.path[-2:]
        if phase:
            block = self._shift(index, samples.size, phase)
            # Clock drift or a discontinuity can leave only the unshifted
            # group aligned. Verify the exact samples we would subtract.
            fit = self._fit(block, samples, energy) if block is not None else None
            if fit is None or abs(fit[2] - prior) > .1 * abs(prior):
                return samples
        return samples - block * prior

    def _shift(self, index, count, phase):
        start = 3 * index + phase
        if start < 0 or start + 3 * count > len(self.speaker) // 2:
            return None
        raw = np.frombuffer(self.speaker, "<i2", count * 3, offset=2 * start)
        return raw.astype(np.float32).reshape(-1, 3).mean(axis=1) / 32768

    def _calibrate(self, samples, channel, index, score, gain):
        # At 48 -> 16 kHz the device can start on either side of the
        # three-sample box. Refine only on already isolated playback.
        phase = 0
        if channel == 0 and score < .99999:
            energy = float(samples @ samples)
            for shift in (-1, 1):
                block = self._shift(index, samples.size, shift)
                if block is None:
                    continue
                dot, weight = float(block @ samples), float(block @ block)
                trial = dot * dot / max(1.e-8, energy * weight)
                if trial > score and weight >= 1.e-8:
                    phase, score, gain = shift, trial, dot / weight
        return phase, float(gain)

    def _aligned(self, channel, location, gain, size):
        if self.path is None:
            return False
        source, tick, offset, _, prior = self.path
        elapsed = self.tick - tick
        return (source == channel and 0 < elapsed <= 8 and location == offset + elapsed * size
                and abs(gain - prior) <= .1 * abs(prior))

    @staticmethod
    def _fit(ref, samples, energy):
        count = samples.size
        dots = np.correlate(ref, samples, "valid")
        power = np.concatenate(([0.], np.cumsum(ref * ref, dtype=np.float64)))
        weight = power[count:] - power[:-count]
        score = dots ** 2 / np.maximum(1.e-8, energy * weight)
        index = int(score.argmax())
        if score[index] < .65 or weight[index] < 1.e-8:
            return None
        return index, score[index], dots[index] / weight[index]


@dataclass(frozen=True, slots=True)
class Completed:
    start: int
    last: int
    completed: int
    voiced: int


class Utterance:
    """Monotonic on-device evidence, without a transcript or a second PCM buffer."""

    def __init__(self):
        self.sequence = 0
        self.active = False
        self.last = self.start = self.voiced = 0

    def observe(self, sequence, packet, evidence: VoiceBlock):
        if sequence != self.sequence or len(packet) != FRAME_BYTES:
            raise ValueError("microphone discontinuity")
        self.sequence += 1
        if evidence.audible:
            if not self.active:
                self.start, self.voiced = sequence, 0
                self.active = True
            self.voiced += 1
            self.last = sequence
        if not self.active:
            return None
        if sequence - self.start >= 750:
            raise BufferError("utterance too long to submit intact")
        if sequence - self.last < 13:
            return None
        self.active = False
        if self.voiced >= 3:
            return Completed(self.start, self.last, sequence, self.voiced)

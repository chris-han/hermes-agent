"""Bounded waveform-similarity overlap-add for one 48 kHz patch.

The first and last hops are unchanged. Adjacent patches therefore join at
the original samples and a cut never has a delayed tail from another reply.
No resampling or playback clock adjustment is involved.
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np

from .speech import DEFAULT_RATE, FAST_BYTES, PLAY_BYTES, speech_rate

_HOP = 640
_FADE = np.sin(np.linspace(0, np.pi / 2, _HOP, dtype=np.float32)) ** 2


def _transition(left, right, step):
    advance = right[None, :] - left[:, None]
    cost = .02 * ((advance - step) / step) ** 2
    cost[(advance < 0) | (advance > 560)] = np.inf
    return cost


def _plan(input_bytes, output_bytes):
    # Keep both edge hops. Search within 6.67 ms of each nominal splice.
    steps = output_bytes // (2 * _HOP) - 2
    delta = (input_bytes - output_bytes) // 2
    step = abs(delta) // steps
    positions = [np.array([0]), *(
        np.arange(max(0, i * step - 320), min(abs(delta), i * step + 320) + 1, 8)
        for i in range(1, steps)
    ), np.array([abs(delta)])]
    transitions = tuple(_transition(a, b, step) for a, b in pairwise(positions))
    if delta < 0:
        positions = [-p for p in positions]
    return positions, transitions


_COMPRESS = _plan(PLAY_BYTES, FAST_BYTES)
_EXPAND = _plan(FAST_BYTES, PLAY_BYTES)


def _offsets(pcm, positions, transitions):
    # Minimise normalised overlap error across the *whole* patch. Greedy
    # selection at the left edge otherwise forces a bad seam at the right.
    # Every candidate hop is four-sample aligned, so each 12 kHz comparison
    # sample is computed exactly once. Mixing stays at the original 48 kHz.
    reduced = pcm.reshape(-1, 4).mean(axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(reduced, _HOP // 4)
    previous = []
    cost = np.zeros(1, np.float32)
    for i, penalty in enumerate(transitions):
        start = (i + 1) * (_HOP // 4)
        a = windows[start + positions[i] // 4]
        b = windows[start + positions[i + 1] // 4]
        energy = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :]
        mismatch = (energy - 2 * (a @ b.T)) / (energy + 160 * 16**2)
        scores = cost[:, None] + mismatch + penalty
        previous.append(scores.argmin(0))
        cost = scores.min(0)
    path, index = [positions[-1][0]], 0
    for choices, candidates in zip(reversed(previous), reversed(positions[:-1]), strict=True):
        index = choices[index]
        path.append(candidates[index])
    return path[::-1]


def _transform(patch, plan):
    pcm = np.frombuffer(patch, "<i2").astype(np.float32)
    offsets = _offsets(pcm, *plan)
    output = np.empty((len(offsets) + 1) * _HOP, np.float32)
    output[:_HOP], output[-_HOP:] = pcm[:_HOP], pcm[-_HOP:]
    for index, (a, b) in enumerate(pairwise(offsets), 1):
        start = index * _HOP
        left = pcm[start + a:start + a + _HOP]
        right = pcm[start + b:start + b + _HOP]
        output[start:start + _HOP] = left + _FADE * (right - left)
    return np.rint(output).clip(-32768, 32767).astype("<i2").tobytes()


def compress(patch: bytes) -> bytes:
    if len(patch) != PLAY_BYTES:
        raise ValueError("invalid time-scale input")
    return _transform(patch, _COMPRESS)


def preview_pcm(clip: bytes, rate: float) -> bytes:
    """Signed clips already use the default tempo. Expand only for natural speed."""
    if speech_rate(rate) == DEFAULT_RATE:
        return clip
    if not clip or len(clip) % FAST_BYTES or len(clip) // FAST_BYTES * PLAY_BYTES > 8 * 48000 * 2:
        raise ValueError("invalid Live preview duration")
    return b"".join(_transform(clip[i:i + FAST_BYTES], _EXPAND)
                    for i in range(0, len(clip), FAST_BYTES))

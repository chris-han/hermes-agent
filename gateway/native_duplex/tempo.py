"""Bounded waveform-similarity overlap-add for one 48 kHz vocoder patch.

The first and last hops are unchanged. Adjacent patches therefore join at
the original samples and a cut never has a delayed tail from another reply.
No resampling or playback clock adjustment is involved.
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np

from .speech import PLAY_BYTES

_HOP = 640
_FADE = np.sin(np.linspace(0, np.pi / 2, _HOP, dtype=np.float32)) ** 2
# Nine 1280-sample windows spaced by 640 samples at synthesis. Locate
# similar waveforms within 6.67 ms of the nominal 800-sample analysis hop.
_OFFSETS = [np.array([0]), *(
    np.arange(max(0, i * 160 - 320), min(1280, i * 160 + 320) + 1, 8)
    for i in range(1, 8)
), np.array([1280])]


def _transition(left, right):
    advance = right[None, :] - left[:, None]
    cost = .02 * ((advance - 160) / 160) ** 2
    cost[(advance < 0) | (advance > 560)] = np.inf
    return cost


_TRANSITIONS = tuple(_transition(a, b) for a, b in pairwise(_OFFSETS))


def _offsets(pcm):
    # Minimise normalised overlap error across the *whole* patch. Greedy
    # selection at the left edge otherwise forces a bad seam at the right.
    # Every candidate hop is four-sample aligned, so each 12 kHz comparison
    # sample is computed exactly once. Mixing stays at the original 48 kHz.
    reduced = pcm.reshape(-1, 4).mean(axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(reduced, _HOP // 4)
    previous = []
    cost = np.zeros(1, np.float32)
    for i, penalty in enumerate(_TRANSITIONS):
        start = (i + 1) * (_HOP // 4)
        a = windows[start + _OFFSETS[i] // 4]
        b = windows[start + _OFFSETS[i + 1] // 4]
        energy = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :]
        mismatch = (energy - 2 * (a @ b.T)) / (energy + 160 * 16**2)
        scores = cost[:, None] + mismatch + penalty
        previous.append(scores.argmin(0))
        cost = scores.min(0)
    path, index = [1280], 0
    for choices, positions in zip(reversed(previous), reversed(_OFFSETS[:-1]), strict=True):
        index = choices[index]
        path.append(positions[index])
    return path[::-1]


def compress(patch: bytes) -> bytes:
    if len(patch) != PLAY_BYTES:
        raise ValueError("invalid time-scale input")
    pcm = np.frombuffer(patch, "<i2").astype(np.float32)
    offsets = _offsets(pcm)
    output = np.empty(6400, np.float32)
    output[:_HOP], output[-_HOP:] = pcm[:_HOP], pcm[-_HOP:]
    for index, (a, b) in enumerate(pairwise(offsets), 1):
        start = index * _HOP
        left = pcm[start + a:start + a + _HOP]
        right = pcm[start + b:start + b + _HOP]
        output[start:start + _HOP] = left + _FADE * (right - left)
    return np.rint(output).clip(-32768, 32767).astype("<i2").tobytes()

"""Native microphone evidence remains continuous while echo and stale turns are excluded."""
import numpy as np
import pytest

from gateway.native_duplex.acoustic import EchoGuard, Utterance
from gateway.native_duplex.floor import VoiceBlock

VOICE = VoiceBlock(.8, .08)
QUIET = VoiceBlock(0., .001)


def test_aligned_playback_match_requires_residual_check_and_expires():
    rng = np.random.default_rng(20)
    src = rng.normal(0, .13, 2560).astype('f4')
    pcm = np.rint(np.repeat(src, 3) * 32768).astype('<i2').tobytes()
    echo = EchoGuard()
    echo.rendered(pcm)
    assert echo.replayed(src[123:1403] * .4)
    assert not echo.replayed(src[:1280] * .4 + rng.normal(0., .07, 1280).astype('f4'))
    assert not echo.replayed(np.zeros(1280, 'f4'))
    for _ in range(28):
        echo.replayed(np.zeros(1280, 'f4'))
    assert not echo.replayed(src[:1280] * .4)


def test_band_limited_device_resampling_rejects_sibilant_echo_but_preserves_overlap():
    # Independent device clock and anti-alias filter. A single box average
    # aliases the high band and misaligns the higher speech frequencies.
    def band(t):
        return .09 * np.sin(2*np.pi*1350*t) + .12 * np.sin(2*np.pi*6950*t)
    speaker = np.arange(7680, dtype="f8") / 48000
    full = band(speaker) + .2 * np.sin(2*np.pi*12180*speaker)
    echo = EchoGuard()
    echo.rendered(np.rint(full * 32768).astype("<i2").tobytes())
    mic = (np.arange(1280, dtype="f8") + 81) / 16000
    feedback = (.25 * band(mic)).astype("f4")
    assert echo.replayed(feedback)
    mixed = feedback + (.022 * np.sin(2*np.pi*320*mic)).astype("f4")
    assert not echo.replayed(mixed)


def test_endpoint_keeps_short_pause_and_both_boundaries():
    capture = Utterance()
    events = []
    source = [QUIET] * 7 + [VOICE] * 4 + [QUIET] * 12 + [VOICE] * 3 + [QUIET] * 14
    for i, frame in enumerate(source):
        result = capture.observe(i, bytes([i]) * 2560, frame)
        if result:
            events.append(result)
    assert len(events) == 1
    utterance = events[0]
    assert utterance.start == 7 and utterance.last == 25 and utterance.completed == 38
    assert bytes([7]) * 2560 in utterance.pcm and bytes([25]) * 2560 in utterance.pcm
    assert utterance.pcm.endswith(bytes([38]) * 2560)
    assert not capture.active
    with pytest.raises(ValueError):
        capture.observe(41, bytes(2560), QUIET)


def test_no_truncation_when_turn_exceeds_limit():
    capture = Utterance()
    with pytest.raises(BufferError):
        for i in range(800):
            capture.observe(i, bytes(2560), VOICE)


def test_long_clause_exposes_one_early_read_only_copy_and_the_same_complete_endpoint():
    capture = Utterance()
    previews = []
    finishes = []
    source = [VOICE] * 45 + [QUIET] * 2 + [VOICE] * 10 + [QUIET] * 13
    for i, frame in enumerate(source):
        result = capture.observe(i, bytes(2560), frame)
        peek = capture.preview()
        if peek:
            previews.append((peek.last, peek.completed, len(peek.pcm)))
        if result:
            finishes.append(result.completed)
    assert previews == [(44, 46, 47 * 2560), (56, 61, 62 * 2560)]
    assert finishes == [69]

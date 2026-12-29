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
    assert echo.near_end(src[123:1403] * .4) is None
    assert echo.near_end(src[:1280] * .4 + rng.normal(0., .07, 1280).astype('f4')) is not None
    assert echo.near_end(np.zeros(1280, 'f4')) is not None
    for _ in range(28):
        echo.near_end(np.zeros(1280, 'f4'))
    assert echo.near_end(src[:1280] * .4) is not None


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
    assert echo.near_end(feedback) is None
    mixed = feedback + (.022 * np.sin(2*np.pi*320*mic)).astype("f4")
    assert echo.near_end(mixed) is not None


@pytest.mark.parametrize("phase", [-1, 1])
def test_offset_inside_one_device_sample_is_measured_on_isolated_playback(phase):
    rng = np.random.default_rng(87)
    signal = np.convolve(rng.normal(size=15360), np.hanning(39), "same")
    pcm = np.rint(signal * 1000).astype("<i2")
    echo = EchoGuard()
    for chunk in np.split(pcm, 2):
        echo.rendered(chunk.tobytes())
    at = 300 + phase
    # The microphone starts between the normal three-sample groups.
    down = pcm[at:at + 7680].astype("f4").reshape(-1, 3).mean(axis=1) / 32768
    early, later = np.split(down * .55, 2)
    near = rng.normal(0, .025, 1280).astype("f4")
    assert echo.near_end(early) is None
    np.testing.assert_allclose(echo.near_end(later + near), near, atol=1 / 32768)


def test_a_stale_fractional_delay_must_not_change_overlapping_speech():
    rng = np.random.default_rng(52)
    first = np.rint(np.convolve(rng.normal(size=3840), np.hanning(39), "same") * 1000)
    second = rng.integers(-10000, 10001, 3840)
    pcm = np.concatenate((first, second)).astype("<i2")
    echo = EchoGuard()
    echo.rendered(pcm.tobytes())
    echo.rendered(np.zeros_like(pcm).tobytes())
    isolated = pcm[1:3841].astype("f4").reshape(-1, 3).mean(axis=1) / 65536
    assert echo.near_end(isolated) is None
    # A one-sample shift back to the regular device clock. The unshifted
    # reference is still strong, the calibrated phase no longer matches.
    feedback = second.astype("f4").reshape(-1, 3).mean(axis=1) / 65536
    mixed = feedback + rng.normal(0, .02, 1280).astype("f4")
    assert echo.near_end(mixed) is mixed


def test_weak_reference_never_calibrates_the_overlap_filter():
    rng = np.random.default_rng(291)
    src = rng.normal(0, .055, 2560).astype("f4")
    echo = EchoGuard()
    echo.rendered(np.rint(np.repeat(src, 3) * 32768).astype("<i2").tobytes())
    first, last = np.split(src * .5, 2)
    assert echo.near_end(first + rng.normal(0, .008, 1280).astype("f4")) is None
    mixed = last + rng.normal(0, .014, 1280).astype("f4")
    assert echo.near_end(mixed) is mixed


def test_band_limited_continuous_echo_does_not_subtract_near_speech():
    rng = np.random.default_rng(89)
    pcm = rng.integers(-9000, 9001, 7680, dtype=np.int16)
    echo = EchoGuard()
    echo.rendered(pcm.astype("<i2").tobytes())
    kernel = np.sinc(np.arange(-32, 33) / 3) * np.hamming(65)
    far = np.convolve(pcm / 32768, kernel / kernel.sum(), "same")[::3].astype("f4")
    first, last = np.split(far * .7, 2)
    assert echo.near_end(first) is None
    near = rng.normal(0, .025, 1280).astype("f4")
    np.testing.assert_allclose(echo.near_end(last + near), near, atol=1 / 32768)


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
    assert utterance.voiced == 7 and not hasattr(utterance, "pcm")
    assert not capture.active
    with pytest.raises(ValueError):
        capture.observe(41, bytes(2560), QUIET)


def test_no_truncation_when_turn_exceeds_limit():
    capture = Utterance()
    with pytest.raises(BufferError):
        for i in range(800):
            capture.observe(i, bytes(2560), VOICE)


def test_real_speech_required_and_silence_never_opens_a_turn():
    capture = Utterance()
    for i, block in enumerate([VOICE] * 2 + [QUIET] * 20):
        assert capture.observe(i, bytes(2560), block) is None
    assert not capture.active
    source = [VOICE] * 45 + [QUIET] * 2 + [VOICE] * 10 + [QUIET] * 13
    completed = [v for i, block in enumerate(source, 22)
                 if (v := capture.observe(i, bytes(2560), block)) is not None]
    assert [(v.start, v.last, v.completed, v.voiced) for v in completed] == [(22, 78, 91, 55)]

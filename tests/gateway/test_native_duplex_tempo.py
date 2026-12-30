"""Use periodic calibration pulses, independent of any speech model or sound device."""
import numpy as np
import pytest

from gateway.native_duplex.acoustic import EchoGuard
from gateway.native_duplex.playback import Playback
from gateway.native_duplex.speech import FAST_BYTES, PLAY_BYTES, SpeechQueue, next_patch
from gateway.native_duplex.tempo import compress


@pytest.mark.parametrize("frequency", [110, 170, 234, 350])
def test_pitch_and_time_are_independent_and_patch_edges_are_retained(frequency):
    phase = np.arange(7680 * 9) * (2 * np.pi * frequency / 48000)
    source = np.rint((np.sin(phase) + .25 * np.sin(2 * phase)) * 16000).astype("<i2")
    patches = [compress(row.tobytes()) for row in source.reshape(-1, 7680)]
    result = np.frombuffer(b"".join(patches), dtype="<i2")
    assert len(result) * 6 == len(source) * 5
    for raw, changed in zip(source.reshape(-1, 7680), result.reshape(-1, 6400), strict=True):
        np.testing.assert_array_equal(raw[:320], changed[:320])
        np.testing.assert_array_equal(raw[-320:], changed[-320:])
    power = abs(np.fft.rfft(result * np.hanning(len(result))))
    fundamental = power.argmax() * 48000 / len(result)
    assert abs(fundamental / frequency - 1) < .03
    assert np.linalg.norm(result.astype(float)) / np.linalg.norm(source.astype(float)) > .80


def test_no_cross_epoch_audio_or_malformed_source():
    compress(b"\x00\x40" * 7680)
    assert compress(bytes(PLAY_BYTES)) == bytes(FAST_BYTES)
    for n in (0, 12800, PLAY_BYTES - 2, PLAY_BYTES + 2):
        with pytest.raises(ValueError):
            compress(bytes(n))


@pytest.mark.parametrize("frequency", [110, 170, 234, 350])
def test_preview_uses_verified_fast_pcm_without_pitch_shift(frequency):
    from gateway.native_duplex.tempo import preview_pcm

    phase = np.arange(6400 * 9) * (2 * np.pi * frequency / 48000)
    clip = np.rint((np.sin(phase) + .25 * np.sin(2 * phase)) * 16000).astype("<i2")
    assert preview_pcm(clip.tobytes(), 1.2) == clip.tobytes()
    output = np.frombuffer(preview_pcm(clip.tobytes(), 1.0), dtype="<i2")
    assert len(output) * 5 == len(clip) * 6
    for pcm, slower in zip(clip.reshape(-1, 6400), output.reshape(-1, 7680), strict=True):
        np.testing.assert_array_equal(pcm[:640], slower[:640])
        np.testing.assert_array_equal(pcm[-640:], slower[-640:])
    spectrum = abs(np.fft.rfft(output * np.hanning(len(output))))
    assert abs(spectrum.argmax() * 48000 / len(output) / frequency - 1) < .03
    with pytest.raises(ValueError):
        preview_pcm(clip.tobytes()[:-2], 1.0)
    with pytest.raises(ValueError):
        preview_pcm(clip.tobytes(), True)


def test_audio_cadence_does_not_round_away_fractional_capture_ticks():
    assert [next_patch(i, PLAY_BYTES) for i in range(1, 5)] == [1, 2, 2, 2]
    ticks = [next_patch(i, FAST_BYTES) for i in range(1, 301)]
    assert ticks[:4] == [1, 2, 2, 1]
    assert sum(ticks) * 1280 * 3 == 300 * (FAST_BYTES // 2)


def test_reference_resampling_preserves_phase_over_uneven_48khz_patches():
    guard = EchoGuard()
    block = np.arange(19200, dtype="<i2")
    for pcm in block.reshape(3, -1):
        guard.rendered(pcm.tobytes())
    assert guard.rendered_samples == 6400
    np.testing.assert_allclose(guard.reference, block.reshape(-1, 3).mean(axis=1) / 32768)
    assert guard.filtered.shape == guard.reference.shape


def test_played_cursor_and_queue_use_the_selected_voice_duration():
    queue = SpeechQueue(FAST_BYTES)
    generation = queue.open()
    assert queue.push(generation, 0, bytes(FAST_BYTES))
    with pytest.raises(ValueError):
        queue.push(generation, 1, bytes(PLAY_BYTES))
    queue.cancel()
    assert queue.pop() is None
    observed = Playback(0, generation, "direct", patch_samples=6400)
    def receipt(n):
        return {"queuedSamples": n, "playedSamples": n, "deviceClock": True,
                "audible": True, "state": "drained"}
    with pytest.raises(ValueError):
        observed.observe(receipt(7680), sent=1, finished=True)
    assert observed.observe(receipt(6400), sent=1, finished=True)
    assert observed.snapshot("epoch")["played_samples"] == 6400

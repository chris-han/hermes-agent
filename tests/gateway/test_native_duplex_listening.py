"""The microphone and the native model share one continuous physical clock."""
import numpy as np
import pytest

from gateway.native_duplex.listening import Listener, MelStream


def stream():
    return MelStream(
        np.zeros(1760, np.float32), np.full((128, 9), -1, np.float32),
        np.ones(512, np.float32), np.ones((128, 257), np.float32),
    )


def test_prime_hidden_and_chunk_cache_on_physical_clock():
    s = stream()
    packet = np.full(1280, 123, '<i2').tobytes()
    first = s.push(packet)
    assert first.shape == (1, 128, 25) and first.dtype == np.float32
    assert np.all(first[:, :, :9] == -1)
    assert np.all(first[:, :, 9:22] == np.float32(np.log(2**-24)))
    assert (first[:, :, -1] > first[:, :, 9]).all()
    assert s.push(bytes(2560)) is None
    second = s.push(bytes(2560))
    np.testing.assert_array_equal(first[:, :, -9:], second[:, :, :9])
    for i in range(39):
        assert (s.push(bytes(2560)) is None) == (i % 2 == 0)
        assert s.tail.size <= 3040


def test_frame_alignment_and_utterance_reset():
    s = stream()
    before = s.push(bytes(2560))
    with pytest.raises(ValueError):
        s.push(bytes(2558))
    s.reset()
    np.testing.assert_array_equal(s.push(bytes(2560)), before)

@pytest.mark.parametrize("tail_frames", [1, 2])
def test_encoder_reprime_preserves_the_next_mel_window_and_frame_phase(tail_frames):
    from unittest.mock import Mock

    listener = Listener.__new__(Listener)
    listener.encoder = Mock()
    listener.prime = {"cache_last_channel": object(), "cache_last_time": object()}
    listener.mel = stream()
    reference = stream()
    packet = np.arange(1280, dtype="<i2").tobytes()
    for _ in range(tail_frames):
        reference.push(packet)
        listener.mel.push(packet)
    listener.reprime()
    listener.encoder.feed.assert_called_once_with(**listener.prime)
    for _ in range(4):
        expected = reference.push(packet)
        actual = listener.mel.push(packet)
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_array_equal(actual, expected)

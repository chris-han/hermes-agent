"""Cover physical vs inserted slots, yield confirmation and silence/echo negatives."""
import pytest

from gateway.native_duplex.floor import END, PAD, Floor, ForcedReply, VoiceBlock


def test_energy_or_model_alone_cannot_interrupt():
    floor = Floor()
    for p, rms in [(1, 0), (0, .05), (.8, .0199), (.499, .05)]:
        for _ in range(10):
            assert not floor.update(VoiceBlock(p, rms), .7, playing=True)
    # Three real speech blocks are required in addition to the native evidence.
    assert not floor.update(VoiceBlock(.5, .02), .006, playing=True)
    assert not floor.update(VoiceBlock(.5, .02), 0., playing=True)
    assert floor.update(VoiceBlock(.5, .02), 0., playing=True)
    assert not floor.update(VoiceBlock(.5, .02), .99, playing=False)


def test_no_stale_confirmation_or_proposal_can_change_playback():
    floor = Floor()
    for _ in range(3):
        assert not floor.update(VoiceBlock(.9, .2), .000001, playing=True)
    floor.clear()
    assert not floor.update(VoiceBlock(.9, .2), .98, playing=True)
    with pytest.raises(ValueError):
        floor.update(VoiceBlock(.9, .2), float("nan"), playing=True)
    q = ForcedReply()
    assert q.input() == (PAD, False, True)
    assert q.advance() == ()
    with pytest.raises(ValueError):
        q.prepare([151657])
    q.prepare([123, 456])
    assert q.advance() == (151644, 77091, 198, 151667, 151668)
    assert q.input() == (123, False, False)
    q.advance()
    assert q.input() == (456, False, False)
    q.advance()
    assert q.input() == (END, False, False)
    q.advance()
    assert q.input() == (PAD, False, True)
    q.prepare([312])
    q.advance()
    q.cancel()
    assert q.input() == (PAD, True, False)
    q.advance()
    assert q.input() == (PAD, False, True)


def test_playback_uses_native_speech_grace_and_force_limit():
    floor = Floor()
    for _ in range(3):
        assert not floor.update(VoiceBlock(.99, .04), 0., playing=True)
    assert floor.update(VoiceBlock(.99, .04), 0., playing=True)
    floor.clear()
    for _ in range(3):
        assert not floor.update(VoiceBlock(.8, .03), 0., playing=True)
    assert not floor.update(VoiceBlock(0., 0.), 0., playing=True)
    assert floor.update(VoiceBlock(0., 0.), .008, playing=True)

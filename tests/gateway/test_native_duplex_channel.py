"""Private worker framing, epoch and resource ownership. No microphone or CUDA."""
import io
from types import SimpleNamespace

import pytest

from gateway.native_duplex.channel import exchange_frame, receive, send


def test_framing_rejects_unknown_length_and_truncation():
    wire = io.BytesIO()
    send(wire, {"op": "listen", "epoch": "one"}, bytes(2560))
    buf = wire.getvalue()
    assert receive(io.BytesIO(buf))[1] == bytes(2560)
    for value in (buf[:-1], b"", b"\xff"*8):
        with pytest.raises((ValueError, EOFError)):
            receive(io.BytesIO(value))
    with pytest.raises(ValueError):
        send(wire, {}, bytes(750*2560+1))


def test_no_public_model_commands_and_no_epoch_reentry():
    class Clock:
        active = False

        def start(self, language, history):
            self.active = True

        def end(self):
            self.active = False

    selected = []
    state = SimpleNamespace(conversation=Clock(), epoch=None,
                            select_voice=lambda name, rate: selected.append((name, rate)))
    start = {"op": "start", "epoch": "a", "language": "zh", "history": "", "voice": "clara", "rate": 1.0}
    assert exchange_frame(state, start, b"")[0]["op"] == "started"
    assert selected == [("clara", 1.0)]
    for request in ({**start, "voice": "adrian"}, start, {"op": "tool", "epoch": "a"},
                    {"op": "listen", "epoch": "other", "frame": 0},
                    {"op": "end", "epoch": "other"}):
        with pytest.raises(ValueError):
            exchange_frame(state, request, b"")
    assert selected == [("clara", 1.0)]
    assert exchange_frame(state, {"op": "end", "epoch": "a"}, b"")[0]["op"] == "ended"
    with pytest.raises(ValueError):
        exchange_frame(state, {"op": "answer", "epoch": "a"}, b"")

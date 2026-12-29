"""Use the actual Thinker position and history owners without any GPU dependency."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
from gateway.native_duplex.dialog import Thinker
from gateway.native_duplex.floor import PAD


def test_retract_resets_fusion_and_yield_and_advances_only_real_frames():
    t = Thinker.__new__(Thinker)
    t.keep, t.position, t.offset, t.physical = 237, 512, 78, 31

    class History:
        def __init__(self, value):
            self.value = value

        def get(self):
            return np.array([self.value])

        def put(self, array):
            self.value = int(array.item())

    fusion, yielding = History(17), History(53)
    t.fusion = SimpleNamespace(i={"history": fusion})
    t.yield_head = SimpleNamespace(i={"history": yielding})
    t.tool_start = None
    mark = t.listening_point()
    t.position, t.physical = 519, 33
    t.tool_start = (590, True)
    fusion.value, yielding.value = 901, 902
    seen = []

    def advance(token, yielded, closed, dense):
        seen.append((t.position, t.physical, fusion.value, yielding.value, token, yielded, closed, dense))
        t.position += 1
        t.physical += 1

    t.step = advance
    t.restore_listening(mark, [77, 78])
    assert seen == [(512, 31, 17, 53, PAD, False, True, 77), (513, 32, 17, 53, PAD, False, True, 78)]
    assert t.tool_start is None
    t.position = 1531
    assert t.listening_point() is None
    t.offset += 4
    with pytest.raises(RuntimeError):
        t.restore_listening(mark, [])

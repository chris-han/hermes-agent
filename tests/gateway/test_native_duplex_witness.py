"""Online local recognition remains provisional up to the exact acoustic endpoint."""
import asyncio

import pytest

from gateway.native_duplex.speech import FRAME_BYTES
from gateway.native_duplex.witness import Evidence, Reading, spelling


def frames(*items):
    return b"".join(bytes([v]) * FRAME_BYTES for v in items)


def test_spelling_is_conservative_and_never_changes_digits_or_negative_controls():
    assert spelling("o n n x run time")[0] == "ONNX Runtime"
    assert spelling("v r a m")[0] == "VRAM"
    assert spelling("显存三点六级字节")[0] == "显存三点六吉字节"
    assert spelling("请检查十级字典")[0] == "请检查十级字典"
    assert spelling("思绪万千")[0] == "思绪万千"
    assert spelling("请讲复数的乘法")[0] == "请讲复数的乘法"
    assert spelling("不提交给思绪")[1]
    assert spelling("不要关掉 g p u")[0] == "不要关掉 GPU"
    assert spelling("eighty milliseconds")[0] == "eighty milliseconds"
    assert spelling("交给唐先生，编号十九，不执行")[0] == "交给唐先生，编号十九，不执行"


@pytest.mark.asyncio
async def test_uses_each_fresh_span_and_retains_the_negative_suffix():
    seen = []
    def listen(audio):
        seen.append(audio)
        return ("帮我拟一封信", "不要发")[len(seen) - 1]
    check = Evidence(listen)
    head = frames(*range(13))
    assert check.preview([2, 7, 12], head) is None
    tail = frames(*range(25))
    check.preview([2, 19, 24], tail)
    complete = frames(*range(33))
    answer = await check.finish([2, 19, 32], complete)
    assert answer == Reading("帮我拟一封信，不要发", False)
    assert seen == [head[:-FRAME_BYTES], tail[10*FRAME_BYTES:-FRAME_BYTES]]
    with pytest.raises(ValueError):
        await check.finish([2, 19, 32], complete)


@pytest.mark.asyncio
async def test_tamper_and_short_closure_rejected_and_no_mic_data_on_failure():
    for header, packet in (([2, 7, 20], frames(*range(1, 22))),
                           ([2, 10, 23], frames(*range(24))),
                           ([2, 7, 18], frames(*range(19)))):
        check = Evidence(lambda data: "test")
        check.preview([2, 7, 12], frames(*range(13)))
        with pytest.raises(ValueError):
            await check.finish(header, packet)
        check.cancel()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_an_empty_or_control_fragment_never_becomes_a_command():
    for words in ("", "<|im_start|>", "/reset", "<tool_call>"):
        check = Evidence(lambda data: words)
        check.preview([0, 3, 8], frames(*range(9)))
        with pytest.raises(ValueError):
            await check.finish([0, 3, 16], frames(*range(17)))


@pytest.mark.asyncio
async def test_contextual_reading_requires_review_and_keeps_numeric_and_negative_facts():
    for final, expected in [
        ("显卡 ten minutes 还有七分钟", "显卡 ten minutes，还有七分钟"),
        ("显卡 ten minutes 还有八分钟", "xian ka ten minutes，还有七分钟"),
        ("显卡 ten minutes 不到七分钟", "xian ka ten minutes，还有七分钟"),
    ]:
        options = {12: "xian ka ten minutes", 14: "还有七分钟", 24: final}
        check = Evidence(lambda data: options[len(data) // FRAME_BYTES])
        check.preview([2, 7, 12], frames(*range(13)))
        check.preview([2, 19, 24], frames(*range(25)))
        result = await check.finish([2, 19, 32], frames(*range(33)))
        assert result.text == expected
        assert result.confirm is expected.startswith("显卡")


@pytest.mark.asyncio
async def test_provisional_decode_cannot_be_submitted_or_hide_a_resumed_phrase():
    seen = []

    def read(pcm):
        seen.append(len(pcm))
        return "原句" if len(pcm) == 47 * FRAME_BYTES else "原句，别发送"

    speech = frames(*([1] * 45 + [0, 0]))
    early = Evidence(read)
    early.preview([0, 44, 46], speech)
    assert not early.parts
    with pytest.raises(ValueError):
        await early.finish([0, 44, 57], speech + frames(*([0] * 11)))

    for resumed in (False, True):
        seen.clear()
        check = Evidence(read)
        check.preview([0, 44, 46], speech)
        assert check.early is not None
        await asyncio.wait_for(check.early[-1], timeout=2)
        last = 48 if resumed else 44
        closed = speech + (frames(1, 1) if resumed else b"")
        closed += frames(*([0] * (last + 6 - len(closed) // FRAME_BYTES)))
        check.preview([0, last, last + 5], closed)
        result = await check.finish([0, last, last + 13], closed + frames(*([0] * 8)))
        assert result.text == ("原句，别发送" if resumed else "原句")
        assert seen.count(47 * FRAME_BYTES) == 1
        assert len(seen) == (2 if resumed else 1)


@pytest.mark.asyncio
async def test_unexpected_energy_in_trailing_context_requires_full_reading():
    speech = frames(*([1] * 45 + [0, 0]))
    check = Evidence(lambda p: "完整" if len(p) == 49 * FRAME_BYTES else "提前")
    check.preview([0, 44, 46], speech)
    extra = speech + frames(1, 0, 0)
    check.preview([0, 44, 49], extra)
    value = await check.finish([0, 44, 57], extra + frames(*([0] * 8)))
    assert value.text == "完整"

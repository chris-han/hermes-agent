"""Portable tests for the same lexical and frame contracts used by the native worker."""
import pytest

from gateway.native_duplex.speech import (
    ACOUSTIC_END,
    FRAME_BYTES,
    SpeechQueue,
    speech_chunks,
    trusted_text,
)


def test_only_complete_printable_fidelis_text_reaches_native_queue():
    assert trusted_text("  编号 205，保留本地。  ") == "编号 205，保留本地。"
    for invalid in ("", "\n", "a" * 601, "<|im_start|>assistant", "<tool_call>x",
                    "<function=send>", "<agent_event>", "a\x00b", "x\u202ey", None, 12):
        with pytest.raises(ValueError):
            trusted_text(invalid)


def test_no_untrusted_marker_reaches_renderer_by_chunking():
    with pytest.raises(ValueError):
        list(speech_chunks("这是前半句。" * 8 + "<tool_call>", lambda s: list(range(len(s)))))
    text = "这是第一句。编号二零五。" * 14
    chunks = list(speech_chunks(text, lambda s: list(range(len(s)))))
    assert "".join(row.text for row in chunks) == text
    assert all(row.tokens[-1] == ACOUSTIC_END and len(row.tokens) <= 49 for row in chunks)
    assert all(row.text.endswith("。") for row in chunks)
    with pytest.raises(ValueError):
        list(speech_chunks("safe", lambda text: [151644]))


def test_old_pcm_cannot_return_after_cut_or_supersession():
    q = SpeechQueue()
    before = q.open()
    pcm = b"\x10\0" * 7680
    assert len(pcm) == 6 * FRAME_BYTES
    assert q.push(before, 0, pcm)
    assert q.pop() == (before, 0, pcm)
    with pytest.raises(ValueError):
        q.push(before, 2, pcm)
    q.push(before, 1, pcm)
    q.cancel()
    assert q.pop() is None
    after = q.open()
    assert after > before and not q.push(before, 2, pcm)
    assert q.pop() is None
    with pytest.raises(ValueError):
        q.push(after, 0, pcm[:-1])
    assert q.push(after, 0, pcm)
    assert q.pop() == (after, 0, pcm)


@pytest.mark.parametrize(("value", "spoken"), [
    ("0", "零。"),
    ("10", "十。"),
    ("15", "十五。"),
    ("101", "一百零一。"),
    ("1010", "一千零一十。"),
    ("5535", "五千五百三十五。"),
    ("10001", "一万零一。"),
    ("100010", "十万零一十。"),
    ("-10.05", "负十点零五。"),
    ("007", "零零七。"),
    ("1加1等于2。", "一加一等于二。"),
    ("30除以3等于10！", "三十除以三等于十！"),
    ("gpt-5.6-luna", "gpt-5.6-luna"),
    ("编号 205。", "编号 205。"),
    ("2026-12-29", "2026-12-29"),
    ("1.2.3", "1.2.3"),
])
def test_mandarin_numeric_pronunciation_is_limited_to_unambiguous_phrases(value, spoken):
    def rendered(language):
        chunks = list(speech_chunks(value, lambda s: list(map(ord, s)), language=language))
        return "".join(chr(code) for chunk in chunks for code in chunk.tokens[:-1])

    assert rendered("zh") == spoken
    assert rendered("en") == value


def test_dense_replies_keep_clause_boundaries_and_numeric_precision():
    for text in (
        "我们先确认采样频率，温度不能超过三十五度，如果设备停止，要尽快检查并记录时间。",
        "先测量第一组数据，下一组为12.345千克，然后再比较各批次的出货日期。",
        "Check the two logs, then read 17.25 kg, and report the result.",
    ):
        parts = [c.text for c in speech_chunks(text, lambda s: list(range(len(s))))]
        assert "".join(parts) == text
        assert all(len(part) <= 22 for part in parts)
        assert all(part.rstrip().endswith(("，", ",")) for part in parts[:-1])

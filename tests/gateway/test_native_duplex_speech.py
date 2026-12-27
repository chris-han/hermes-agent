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

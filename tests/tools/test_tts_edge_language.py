from unittest.mock import AsyncMock, Mock

import pytest

from tools.tts_text_normalize import _strip_markdown_for_tts
from tools.tts_tool_providers import _generate_edge_tts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "configured_voice", "expected_voice"),
    [
        (
            "1. 首先核对招标文件。\n2. 接着检查评分标准。\n3. 最后确认原始依据。",
            "en-US-AriaNeural",
            "zh-CN-XiaoxiaoNeural",
        ),
        ("Review the tender documents.", None, "en-US-AriaNeural"),
        ("まず仕様書を確認します。", None, "en-US-AriaNeural"),
        ("首先核对招标文件。", "zh-TW-HsiaoChenNeural", "zh-TW-HsiaoChenNeural"),
    ],
)
async def test_edge_passes_reply_text_and_resolves_stock_voice(monkeypatch, tmp_path, text, configured_voice, expected_voice):
    edge = Mock()
    save = edge.Communicate.return_value.save = AsyncMock()
    monkeypatch.setattr("tools.tts_tool._import_edge_tts", lambda: edge)
    cleaned = _strip_markdown_for_tts(text)
    path = str(tmp_path / "reply.mp3")
    config = {"edge": {"voice": configured_voice}} if configured_voice else {}

    await _generate_edge_tts(cleaned, path, config)

    edge.Communicate.assert_called_once_with(cleaned, voice=expected_voice)
    save.assert_awaited_once_with(path)
    if text.startswith("1."):
        assert all(line[3:] in cleaned for line in text.splitlines())

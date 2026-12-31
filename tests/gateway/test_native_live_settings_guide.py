"""Only a current answer to a single navigation question can offer this UI aid."""
from unittest.mock import AsyncMock

import pytest

from gateway.native_duplex.authority import ReleasedAnswer
from tests.gateway.test_native_duplex_transport import command, create, packet


REQUEST = "请帮我打开语音设置，让我看看实时语音。"
ANSWER = "在设置中选择语音，然后选择实时语音。"


@pytest.mark.parametrize("question,answer,eligible", [
    (REQUEST, ANSWER, True),
    ("请让后台帮我打开语音设置里的实时语音。", ANSWER, True),
    ("请让后台不要帮我打开语音设置里的实时语音。", ANSWER, False),
    ("请让后台打开语音设置里的实时语音并启用它。", ANSWER, False),
    ("请帮我打开 Voice 设置里的 Live 页面。", ANSWER, True),
    ("请帮我打开 Voice 设置里的 Live 面。", ANSWER, False),
    ("Please show me Live voice settings.", "Go to Settings, then Voice, then Live.", True),
    ("不要打开语音设置，让我看看实时语音。", ANSWER, False),
    ("请打开语音设置或模型设置。", ANSWER, False),
    ("打开语音设置，开启实时语音。", ANSWER, False),
    ("打开语音设置，让我看看实时语音，然后下载音色。", ANSWER, False),
    ("How do I buy a train ticket?", "Go to Settings, then Voice, then Live.", False),
    ("Please open Voice or Model settings in Live.", "Go to Settings, then Voice, then Live.", False),
    (REQUEST, "我已打开设置中的语音和实时语音。", False),
    (REQUEST, "在设置中打开模型。", False),
    (REQUEST, "我不知道。", False),
    (REQUEST, None, False),
])
def test_only_a_bounded_live_settings_offer(question, answer, eligible):
    from gateway.native_duplex.live_guide import offers_live_settings

    assert offers_live_settings(question, answer) is eligible


@pytest.mark.asyncio
@pytest.mark.parametrize("current,onset", [(True, False), (False, False), (True, True)])
async def test_offer_waits_for_the_authorized_terminal_generation(current, onset):
    host, stream = create()
    host.frames[24][0]["interaction"][0]["proposal"]["text"] = REQUEST
    host.answer = AsyncMock(return_value=ANSWER)
    host.release_answer = AsyncMock(return_value=ReleasedAnswer(171) if current else None)
    try:
        await stream.control(command("start"), "zh")
        for frame in range(25):
            await stream.audio(packet(frame))
        await stream.pending
        await stream.flush()
        assert host.requests == [([2, 10, 23], REQUEST, 24)]
        assert not any("guide" in event for event in host.sent if isinstance(event, dict))
        host.frames[25][0].update(started=1, result_origin=23, onset=onset)
        await stream.audio(packet(25))
        offers = [event for event in host.sent if isinstance(event, dict) and "guide" in event]
        assert len(offers) == int(current and not onset)
        if offers:
            assert offers[0] == command("reply", origin=23, generation=1, replyKind="result",
                                        preparationUs=offers[0]["preparationUs"], assistantRowId=171,
                                        guide={"target": "voice.live", "speechEpoch": stream.epoch})
        host.release_answer.assert_awaited_once()
    finally:
        await stream.stop()

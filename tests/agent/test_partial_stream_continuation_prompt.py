"""After a mid-stream transport cut the continuation must keep tools on the table (#74990)."""
import subprocess
import sys
from pathlib import Path

import pytest

from agent import conversation_loop as cl
from agent.context_compressor import ContextCompressor
from agent.turn_recovery_messages import _LEGACY_LENGTH_CONTINUATION_NETWORK_STUB


@pytest.mark.parametrize("dropped", [None, ["write_file"]])
def test_partial_stub_continuation_says_tools_remain_available(dropped):
    prompt = cl._get_continuation_prompt(True, dropped).lower()
    assert "tools" in prompt and "available" in prompt
    assert "finish the answer directly" not in prompt


@pytest.mark.parametrize("dropped", [None, ["write_file"]])
def test_new_and_legacy_stub_nudges_are_recognized_as_synthetic(dropped):
    for text in (cl._get_continuation_prompt(True, dropped), _LEGACY_LENGTH_CONTINUATION_NETWORK_STUB):
        assert ContextCompressor._is_synthetic_compression_user_turn({"role": "user", "content": text})


def test_transcript_projection_does_not_start_agent_process_bootstrap():
    subprocess.run(
        [sys.executable, "-c", '''
import sys
from agent.context_compressor import split_user_originated_turn
from agent.managed_worker import encode_frame, read_frame
from agent.turn_recovery_messages import _LENGTH_CONTINUATION_NETWORK_STUB

before = list(sys.path)
from io import BytesIO
assert read_frame(BytesIO(encode_frame({"event": "hello"}))) == {"event": "hello"}
human = {"role": "user", "content": "Retained user question"}
assert split_user_originated_turn(human) == (None, human)
assert split_user_originated_turn(
    {"role": "user", "content": _LENGTH_CONTINUATION_NETWORK_STUB}
) == (None, None)
assert sys.path == before
assert "agent.conversation_loop" not in sys.modules
assert "hermes_bootstrap" not in sys.modules
'''],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )

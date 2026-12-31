"""Eligibility for one optional, actor-initiated Settings explanation.

Only a single navigation question paired with matching spoken directions can
offer the aid. Neither field is an action, a route argument or user consent.
"""
from __future__ import annotations

import re
import unicodedata


_REQUEST = re.compile(
    r"(?:请)?(?:你|让后台)?(?:帮我|给我|带我)?(?:打开|展示|进入|看看?|找到)"
    r"(?:(?:语音|voice)设置(?:里|中)?(?:的|让我看看?)?(?:实时语音|live)(?:页(?:面)?)?"
    r"|(?:设置|settings)(?:中|里)?(?:的)?(?:语音|voice)(?:中|里)?(?:的)?(?:实时语音|live))"
    r"|(?:please)?(?:showme|open|takemeto|where(?:are|canifind)(?:the)?)"
    r"(?:livevoicesettings|voice(?:settings)?live|settingsvoicelive)"
)
_DIRECTIONS = re.compile(
    r"(?:请)?(?:在|从|进入|打开)?(?:设置|settings)(?:中|里)?(?:点击|选择|打开|进入)?"
    r"(?:语音|voice)(?:然后|再|下的)?(?:点击|查看|选择|打开|进入)?(?:实时语音|live)"
    r"|(?:please)?(?:goto|open|choose|select)?settings(?:then)?(?:choose|select|open)?"
    r"voice(?:then)?(?:choose|select|open)?live"
)


def _label(value: str) -> str:
    return re.sub(r"[\s,。.!?>→]+", "", unicodedata.normalize("NFKC", value).casefold())


def offers_live_settings(question: str, answer: str | None) -> bool:
    if not answer or len(question) > 128 or len(answer) > 128:
        return False
    return bool(_REQUEST.fullmatch(_label(question)) and _DIRECTIONS.fullmatch(_label(answer)))

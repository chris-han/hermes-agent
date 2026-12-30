"""Approved native voice release bound by the Windows package signature.

The common prefix and the unconditional half of every modulation tensor
remain in the original 4B inventory. Only the named BF16 conditional half
is transferred. Clips are signed mono s16le at 48000 Hz, at the live tempo.
"""
from __future__ import annotations

from dataclasses import dataclass

from .assets import MODEL_ID

SOURCE = "81cb554eac734f47f0b5236f49af46a12a375551"
LICENSE = "Apache-2.0"
INVENTORY = "5ddb1997cb6bd430a380294487fcb0b8154d92f280e6e500df7393d5c976e179"
PREFIX = "a7bd231be4b29f57540bc922026851d8f15e64e0f46c0d6e479295ae1f26f077"
ENCODER = "1cf3861c9dee79e4db34bd0b8a4155e68bed27a7c6274e168bb6ee4fed191c85"
TALKER = "3bfd7e5396016c01cc4bf4d0b1687011a9bd101af2b97523d01e3499009f8efa"


@dataclass(frozen=True)
class Voice:
    label: str
    style_en: str
    style_zh: str
    reference: str
    digest: str
    zh: tuple[int, str]
    en: tuple[int, str]


# Removing an entry retires it even if its old local file is still present.
VOICES = {
    "clara": Voice(
        "Clara",
        "Clear · Composed · Even pace",
        "清晰 · 从容 · 节奏平稳",
        "8f30a788d446e082587fede4ad041d189a936ea34e536f587855da7e74ce5272",
        "5d43852abbc61934e4acf0a3b8802dbab81b03f0c67a67aef0afd7fd527aa0d3",
        (358400, "77a7fd126ee4f23a8440f6a8e84f41496964c25d4b5bb20e33f84ec6dc9188d8"),
        (307200, "33363d9df524abb851ea0ba2819ff0fff99358de477c807775243deb34e7eb4d"),
    ),
    "elise": Voice(
        "Elise",
        "Bright · Lively · Varied pitch",
        "明亮 · 活泼 · 抑扬分明",
        "7f895f1f73c50af7545510297af18e46901d53d249e13906d75643a669095e4f",
        "9f0eac11da5704ac25e5c477ec726102b64e5613fa315d3643cb69e7b883c618",
        (371200, "3f5ba8783ba28c70a60de97ac8f02437834ea1a673d352d627e841441e00bfbc"),
        (332800, "23b66766015f229de2649ce7636fceb31288eba7754d9c6f9aee126c5a6b2058"),
    ),
    "adrian": Voice(
        "Adrian",
        "Low · Warm · Firm emphasis",
        "低沉 · 温暖 · 重音分明",
        "78fe182c0ba6b0a63be626e04c5129745de4e5fecf8bf7733acf0fcf6f97f36e",
        "e5ae6e18b95ee26b5793cd671bb9aee6b9eab1f5f638c0c96f6be605a5a3c781",
        (384000, "458e64ceef33fc40dcd330a73957a734aa9d2fb459195a02e8e03854cd4d2352"),
        (294400, "4948450b66c93898197a54331aea2c22c6efb0fba54f70728d96ff4932fa8406"),
    ),
    "nora": Voice(
        "Nora",
        "Soft · Restrained · Brisk",
        "轻柔 · 内敛 · 节奏轻快",
        "bf87f7ebb142df918a44167caccead21777874fe97a3a016fa654b882afaf1d8",
        "ca2e12ac29e57cb55cffd0ffc7dbffc766368a55a7c7aa43c87b711bcc9ec8c3",
        (345600, "032a1d4b5bcc4d18e6b9141ba486704c4e080895076357d0075598b46023a620"),
        (294400, "aec2d2dc91220c8cd04a61380741868125e172e74a6d9f0af2171afd7d909eae"),
    ),
    "iris": Voice(
        "Iris",
        "Airy · Expressive · Longer pauses",
        "轻盈 · 生动 · 停顿舒展",
        "5540f6c0dcace6046b9a7496abeb71a3da80a1b94ad88f581ba0ba4a1ca8743c",
        "1dbfa94307067c14af74478804ed80e1661a5fc58e54af618318e765da8ce2ce",
        (435200, "f43ff4c0355a07918de71b5561b15bac98da7db4f555c728f393aedef59ff186"),
        (345600, "eab11d5196155ad522c88df002a04bced3475190e02d4490069b269192ed4460"),
    ),
} if MODEL_ID == INVENTORY else {}

"""One recorded SDK import, bound to the original Agent and packaged upstream trees."""
from collections import Counter
import re

from . import gitio

ANCHOR = "e096fb8e1310e47739c080b6edccb4016121793e"
ANCHOR_TREE = "38145f1a2a44cbb4f63cc0ac5c8327787bcb22d6"
WORKER = "semantier-runtime/src/agents/hermes_sdk_worker.py"
BLOB = "2db9eaeb09ae2c1b9ad1ad7590951a5bf5c472d5"
PIN = "semantier-runtime/src/agents/hermes_upstream.py"
WITNESS = "d0d4e557b741325306a6fa154ead30dccefe743d"
UPSTREAM = "26ba38a098d8a68c5a260133bcf858a444d0b1b5"
UPSTREAM_TREE = "5f62d8d02aaef557ce5637631023e3196a715f6d"
FACADE = "b738469c81615aa214f9f5eba2a409629e4ad734"
OPERATIONS = "4524afd495aa9cd9fc68745ea89c83f120d826fd"
PRIVATE = "4d78c69e021137733c51af0babf1ece6167a441d"
HIT = (WORKER, "TID251", (36, "main", "dispatch"), "from pm._uv import _toolchain",
       13, "`pm._uv` is banned: Tool acquisition is private to PM.")


def prove(repo, base):
    """Require actual local Git evidence. Never substitute the fork PM for the external pin."""
    gitio.git(repo, "merge-base", "--is-ancestor", ANCHOR, base)
    for ref, expected in (
        (ANCHOR + "^{tree}", ANCHOR_TREE),
        (UPSTREAM + "^{tree}", UPSTREAM_TREE),
        (UPSTREAM + ":pm/__init__.py", FACADE),
        (UPSTREAM + ":pm/operations.py", OPERATIONS),
        (UPSTREAM + ":pm/_uv.py", PRIVATE),
    ):
        if gitio.git(repo, "rev-parse", "--verify", ref).strip() != expected:
            raise RuntimeError(f"historical SDK evidence mismatch: {ref}")
        gitio.git(repo, "cat-file", "-e", expected)


def blockers(entries, findings):
    """Keep the exact occurrence in the ledger. No rename, count or replacement credit."""
    if (entries.get(WORKER) != BLOB or entries.get(PIN) != WITNESS
            or list(entries.values()).count(BLOB) != 1 or findings.get(HIT) != 1):
        raise RuntimeError("SDK debt changed: review upstream and retire the exception explicitly")
    return Counter({key: n for key, n in findings.items()
                    if key != HIT and re.match(r"(TID|S)\d", key[1])})

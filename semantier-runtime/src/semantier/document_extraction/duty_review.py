"""Inspect explicit duties in named Word bodies alongside the author's selections.

A selection is evidence about a particular occurrence. A wording alert or a
possible companion passage still needs the reader's judgment about scope.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from . import clause_review as clauses, party_review
from .clause_review import Passage, WordBody


_MODAL = re.compile(
    r"\b(?P<subject>no\s+(?:party|person|one|member)\s+)?"
    r"(?P<modal>must|shall|may|will|cannot|can\s+not|(?:is|are)\s+"
    r"(?:(?:prohibited|forbidden)\s+from|(?:not\s+)?(?:permitted|required)\s+to))\s+"
    r"(?:(?:each|both|also)\s+)?"
    r"(?P<negative>(?:not|never|refrain\s+from)\s+)?"
    r"(?:(?:directly\s+or\s+indirectly|promptly|immediately|directly|indirectly|"
    r"jointly|separately|individually|materially|knowingly|each|also)\s+)?(?:be\s+)?"
    r"(?P<verb>[a-z][a-z-]*)\b",
    re.I,
)
_DESTINATION = re.compile(
    r"(?P<object>.+?)\s+to\s+(?P<recipient>.+?)"
    r"(?P<when>\s+(?:on|at|before|after|by|within|until|upon|if|when|unless|"
    r"provided|subject\s+to|following|once|during|except|while)\s+.*)?$",
    re.I,
)
# Preserve "Willow Ltd. by Friday" but stop at "Willow Ltd. Agent must sign".
_BREAK = re.compile(
    r"[;!?\n]|(?<!\bLtd)(?<!\bCorp)(?<!\bCo)(?<!\bInc)\.(?=\s)|\.(?=\s+(?-i:[A-Z]))",
    re.I,
)
_CONDITION = re.compile(
    r"\b(?:if|unless|except|until|after|before|once|when|upon|during|subject to|only)\b",
    re.I,
)


@dataclass(frozen=True)
class _Action:
    file: str
    digest: str
    passage: Passage
    start: int
    verb_start: int
    end: int
    direction: str
    scope: tuple[str, str]
    # Only used to suggest another passage when the author supplied no link.
    signature: tuple[str, ...] | None
    recipient: str | None

    @property
    def verb(self) -> str:
        return self.passage.text[self.verb_start : self.end].casefold()

    def evidence(self) -> dict:
        p = self.passage
        result = dict(
            file=self.file,
            sha256=self.digest,
            element=p.element,
            text=p.text,
            start=self.start,
            phrase=p.text[self.start : self.end],
            direction=self.direction,
        )
        if p.row:
            result["row"] = list(p.row)
        if self.recipient:
            result["recipient"] = self.recipient
        return result


def _context(
    actor: str, verb: str, tail: str
) -> tuple[tuple[str, ...] | None, str | None]:
    """Suggest a link only with a shared subject, verb, object and qualifiers."""
    if not actor or not tail:
        return None, None
    key = (actor.casefold(), verb)
    if verb in {"send", "deliver", "transmit", "submit", "provide"}:
        dest = _DESTINATION.fullmatch(tail)
        if (
            dest
            and dest["recipient"][0].isupper()
            and not re.search(r"\s+to\s+", dest["recipient"], re.I)
        ):
            return (
                *key,
                dest["object"].casefold(),
                (dest["when"] or "").casefold(),
            ), dest["recipient"]
    return (*key, tail.casefold()), None


def _direction(match: re.Match) -> str:
    cue = " ".join(match["modal"].lower().split())
    prohibitions = sum(
        (
            bool(match["subject"]),
            bool(match["negative"]),
            bool(re.search(r"cannot|can not|prohibited|forbidden|not permitted", cue)),
        )
    )
    if "not required" in cue or prohibitions > 1:
        return "qualified"
    if prohibitions:
        # A time bound, double negative or release from a requirement is not
        # reliable evidence that the operative act itself is forbidden.
        if match["verb"].lower() in {
            "later",
            "earlier",
            "only",
            "required",
            "obliged",
            "obligated",
            "fail",
            "prohibited",
            "forbidden",
            "permitted",
            "less",
            "more",
            "before",
            "after",
        }:
            return "qualified"
        return "negative"
    return "permission" if cue == "may" or "permitted" in cue else "affirmative"


def _actions(doc: WordBody) -> Iterator[_Action]:
    for p in doc.passages:
        matches = list(_MODAL.finditer(p.text))
        for i, match in enumerate(matches):
            stop = matches[i + 1].start() if i + 1 < len(matches) else len(p.text)
            actor = _BREAK.split(p.text[: match.start("modal")])[-1].strip()
            tail, *rest = _BREAK.split(p.text[match.end() : stop], 1)
            tail = tail.strip().removesuffix(".")
            if not rest and i + 1 < len(matches):
                # In "to Willow and Agent must sign", the recipient and the next
                # subject cannot be separated reliably by the next modal alone.
                signature, recipient = None, None
            else:
                signature, recipient = _context(actor, match["verb"].casefold(), tail)
            qualification = actor.casefold() if _CONDITION.search(actor) else ""
            yield _Action(
                doc.name,
                doc.digest,
                p,
                match.start(),
                match.start("verb"),
                match.end(),
                _direction(match),
                (qualification, tail.casefold()),
                signature,
                recipient,
            )


def _selected(doc, ref, index) -> tuple[_Action | None, str | None]:
    if not ref:
        return None, "absent"
    if not doc:
        return None, "missing_file"
    location = doc.locate(ref)
    if location["status"] != "located":
        return None, location["status"]
    text, quote, action = location["text"], ref["quote"], ref["action"]
    if not action or not clauses._literal(action, quote):
        return None, "unsupported_action"
    if quote.find(action) != quote.rfind(action):
        return None, "ambiguous_action"
    start = text.index(quote) + quote.index(action)
    anchors = [
        a
        for a in index[doc.name, location["element"]]
        if start <= a.verb_start and a.end <= start + len(action)
    ]
    if not anchors:
        return None, "outside_pattern"
    if len(anchors) > 1:
        return None, "ambiguous_action"
    return anchors[0], None


def _same_verb(a: str, b: str) -> bool:
    """Include regular forms such as 'forbidden from paying' vs 'must pay'."""
    short, long = sorted((a, b), key=len)
    return a == b or long == short.removesuffix("e") + "ing"


def _link(source: _Action, memo: _Action, checks: list[int]) -> dict:
    alerts = []
    directions = {source.direction, memo.direction}
    if "negative" in directions:
        if (
            "qualified" in directions
            or not _same_verb(source.verb, memo.verb)
            or source.scope != memo.scope
        ):
            alerts.append("scope")
        elif len(directions) == 2:
            alerts.append("polarity")
    elif len(directions) == 2 and _same_verb(source.verb, memo.verb):
        # Permission, an affirmative duty and a release from a requirement
        # can share a verb without being interchangeable.
        alerts.append("scope")
    if (
        not checks
        and source.signature == memo.signature
        and source.recipient
        and memo.recipient
        and source.recipient.casefold() != memo.recipient.casefold()
    ):
        alerts.append("recipient")
    return dict(
        via="selection" if checks else "candidate",
        checks=checks,
        memo=memo.evidence(),
        alerts=alerts,
    )


def _inventory(
    draft: WordBody, sources: Mapping[str, WordBody], checks: list[dict], summary: bool
) -> dict:
    source_actions = [a for d in sources.values() for a in _actions(d)]
    memo_actions = list(_actions(draft))
    indexes = {}
    by_signature = {}
    for side, actions in (("source", source_actions), ("memo", memo_actions)):
        indexes[side] = defaultdict(list)
        by_signature[side] = defaultdict(list)
        for a in actions:
            indexes[side][a.file, a.passage.element].append(a)
            if a.signature:
                by_signature[side][a.signature].append(a)
    selected = defaultdict(list)
    linked = defaultdict(lambda: defaultdict(list))
    used = set()
    unresolved = []
    for number, check in enumerate(checks, 1):
        ref = check["source"]
        source, problem = _selected(
            sources.get(ref["file"]) if ref else None, ref, indexes["source"]
        )
        memo, other = _selected(draft, check["memo"], indexes["memo"])
        if memo:
            used.add(memo)
        if not source:
            unresolved.append(dict(check=number, side="source", reason=problem))
            continue
        selected[source].append(number)
        if memo:
            linked[source][memo].append(number)
        else:
            unresolved.append(dict(check=number, side="memo", reason=other))

    items = []
    for source in source_actions:
        links = [
            _link(source, memo, numbers) for memo, numbers in linked[source].items()
        ]
        if source.direction == "permission" and not selected[source]:
            continue
        status = (
            "selected" if links else "source_only" if selected[source] else "unselected"
        )
        if summary and links and not any(link["alerts"] for link in links):
            continue
        item = dict(
            source=source.evidence(),
            status=status,
            checks=selected[source],
            links=links,
        )
        if status == "unselected":
            key = source.signature
            candidates = by_signature["memo"].get(key, [])
            if candidates:
                if (
                    len(candidates) == len(by_signature["source"][key]) == 1
                    and candidates[0] not in used
                ):
                    links.append(_link(source, candidates[0], []))
                else:
                    item["ambiguous"] = True
        items.append(item)
    # Include permissions in the fixed number of cues scanned. A standalone
    # permission is never reported as an unselected duty.
    return dict(candidates=len(source_actions), items=items, unresolved=unresolved)


def review(
    draft: WordBody,
    sources: Mapping[str, WordBody],
    checks: list[dict],
    *,
    summary: bool = False,
) -> dict:
    """Keep original comparisons intact. With no selections, return only the inventory."""
    if not sources or any(k != v.name for k, v in sources.items()):
        raise ValueError("Supply named source documents")
    if checks == []:
        result = dict(
            draft_sha256=draft.digest, checks_sha256=sha256(b"[]").hexdigest()
        )
    else:
        result = party_review.review(draft, sources, checks, summary=summary)
    result["source_hashes"] = {name: doc.digest for name, doc in sources.items()}
    result["duties"] = _inventory(draft, sources, checks, summary)
    return result


def duty_page(report: dict, number: int, *, size: int = 10) -> dict:
    """Page the duty observations, retaining evidence and all input identities."""
    if any(type(v) is not int or v < 1 for v in (number, size)):
        raise ValueError("Page number and size must be positive integers")
    duties = report["duties"]

    # Keep one entry per source occurrence even with several links or alerts.
    # Ties preserve the order of the original files and Word passages.
    groups = {
        name: []
        for name in (
            "polarity",
            "recipient",
            "scope",
            "source_only",
            "unselected",
            "unresolved",
        )
    }
    groups["unresolved"].extend(duties["unresolved"])
    for item in duties["items"]:
        alerts = {a for link in item["links"] for a in link["alerts"]}
        if item["status"] == "selected" and not alerts:
            continue
        priority = next((key for key in groups if key in alerts), item["status"])
        groups[priority].append(item)
    total = sum(map(len, groups.values()))
    pages = max(1, (total + size - 1) // size)
    if number > pages:
        raise ValueError(f"Only {pages} page(s) of duty observations")
    offset = (number - 1) * size
    items, unresolved = [], []
    for name, entries in groups.items():
        target = unresolved if name == "unresolved" else items
        target.extend(entries[max(0, offset) : max(0, offset + size)])
        offset -= len(entries)
    return dict(
        draft_sha256=report["draft_sha256"],
        checks_sha256=report["checks_sha256"],
        source_hashes=report["source_hashes"],
        page=dict(
            number=number,
            size=size,
            pages=pages,
            observations=total,
            next=number + 1 if number < pages else None,
            by_priority={name: len(entries) for name, entries in groups.items()},
        ),
        duties=dict(
            candidates=duties["candidates"], items=items, unresolved=unresolved
        ),
    )


def run(
    root: Path,
    draft: str,
    selections: str,
    *,
    sources: Sequence[str] = (),
    summary: bool = False,
) -> dict:
    """With --source, restrict the entire comparison to the explicit file list."""
    docs = root / "documents"
    if docs.is_symlink() or not docs.is_dir():
        raise ValueError("Missing task documents directory")
    checks = json.loads(clauses._local(root, selections, ".json").read_bytes())
    if not isinstance(checks, list) or not all(isinstance(c, dict) for c in checks):
        raise ValueError("Expected a list of comparisons")
    names = list(sources)
    for check in checks:
        clock = check.get("clock")
        event = clock.get("event") if isinstance(clock, dict) else None
        for ref in (check.get("source"), event):
            if isinstance(ref, dict) and "file" in ref and ref["file"] not in names:
                if sources:
                    raise ValueError("Reference outside the named sources")
                names.append(ref["file"])
    path = clauses._local(root, draft, ".docx")
    memo = WordBody.read(draft, path.read_bytes())
    files = {}
    for name in names:
        source = clauses._local(docs, name, ".docx")
        if source.samefile(path):
            raise ValueError("The draft cannot be its own source")
        if name not in files:
            files[name] = WordBody.read(name, source.read_bytes())
    return review(memo, files, checks, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft")
    parser.add_argument("selections")
    parser.add_argument(
        "--source", action="append", default=[], help="Name each in-scope Word file"
    )
    parser.add_argument(
        "--summary", action="store_true", help="Omit paired actions without new alerts"
    )
    parser.add_argument(
        "--page", type=int, help="Show a page of duty observations only, starting at 1"
    )
    parser.add_argument(
        "--page-size", type=int, help="Number of duty observations per page, default 10"
    )
    args = parser.parse_args()
    if args.page_size is not None and args.page is None:
        parser.error("Provide --page with --page-size")
    try:
        report = run(
            Path.cwd(),
            args.draft,
            args.selections,
            sources=args.source,
            summary=args.summary or args.page is not None,
        )
        if args.page is not None:
            report = duty_page(
                report, args.page, size=10 if args.page_size is None else args.page_size
            )
        print(json.dumps(report, ensure_ascii=False))
    except (OSError, ValueError, KeyError, BadZipFile, ParseError) as exc:
        parser.error(str(exc))

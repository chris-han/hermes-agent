"""Compare author-selected language in source and draft Word bodies.

Literal correspondence is advisory. The author owns legal interpretation and
coverage, including references, modifications and parts outside the Word body.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from .parsers.ooxml import parse_bytes_bound

FIELDS = ("actor", "action", "recipient", "scope", "trigger", "period")
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@dataclass(frozen=True)
class Passage:
    element: str
    text: str
    row: tuple[str, ...] = ()


@dataclass(frozen=True)
class WordBody:
    name: str
    digest: str
    passages: tuple[Passage, ...]

    @classmethod
    def read(cls, name: str, raw: bytes) -> WordBody:
        digest = sha256(raw).hexdigest()
        doc = parse_bytes_bound(
            raw,
            artifact_ref=name,
            source_sha256="sha256:" + digest,
            media_type=DOCX,
            byte_length=len(raw),
            execution_scope_ref="local",
            source_name=name,
        )
        passages = []
        for part in doc["elements"]:
            if part["kind"] == "paragraph":
                passages.append(Passage(part["id"], part["text"]))
            elif part["kind"] == "table":
                for row in part["rows"]:
                    cells = row["cells"]
                    texts = tuple(c["text"] for c in cells)
                    passages.extend(
                        Passage(c["element_id"], c["text"], texts) for c in cells
                    )
        return cls(name, digest, tuple(passages))

    def locate(self, ref: dict) -> dict:
        result = {"file": self.name, "sha256": self.digest}
        if ref.get("sha256", self.digest) != self.digest:
            return dict(result, status="stale")
        quote = ref["quote"]
        matches = [
            p
            for p in self.passages
            if quote in p.text and ("element" not in ref or ref["element"] == p.element)
        ]
        if not matches:
            return dict(result, status="missing")
        if len(matches) > 1 or matches[0].text.find(quote) != matches[0].text.rfind(
            quote
        ):
            return dict(
                result, status="ambiguous", candidates=[p.element for p in matches]
            )
        p = matches[0]
        if p.row:
            result["row"] = list(p.row)
        return dict(result, status="located", element=p.element, text=p.text)


def _check_ref(ref: dict, *, source: bool) -> None:
    allowed = {"quote", "element", "sha256", *FIELDS}
    required = {"quote", "actor", "action"}
    if source:
        required.add("file")
        allowed.add("file")
    else:
        allowed.add("due")
    if not isinstance(ref, dict) or not required <= ref.keys() <= allowed:
        raise ValueError(
            "Expected one excerpt with quote, actor, action and a source filename"
        )
    for key, value in ref.items():
        if value is None and (key in FIELDS or key == "due"):
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid excerpt field: {key}")


def _literal(phrase: str, quote: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", quote))


def _day(value: str) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Expected an ISO date")
    return date.fromisoformat(value)


def count_days(
    start: date,
    *,
    days: int,
    direction: str,
    include_event: bool,
    unit: str,
    weekdays: list[int] | None = None,
    holidays: list[str] | None = None,
) -> date:
    """Apply explicit counting assumptions. Weekdays use ISO numbering."""
    if type(days) is not int or days < 1 or type(include_event) is not bool:
        raise ValueError(
            "Specify positive whole days and whether to count the event day"
        )
    if direction not in ("before", "after"):
        raise ValueError("Specify before or after")
    step = timedelta(days=1 if direction == "after" else -1)
    if unit == "calendar" and weekdays is None and holidays is None:
        return start + step * (days - int(include_event))
    if (
        unit != "business"
        or not isinstance(weekdays, list)
        or not weekdays
        or any(type(d) is not int or d not in range(1, 8) for d in weekdays)
        or not isinstance(holidays, list)
    ):
        raise ValueError("Business days require explicit working weekdays and holidays")
    excluded = {_day(day) for day in holidays}
    working = set(weekdays)
    current = start if include_event else start + step
    while True:
        if current.isoweekday() in working and current not in excluded:
            days -= 1
            if not days:
                return current
        current += step


def _clock(
    rule: dict, source: dict | None, located: dict, sources: Mapping[str, WordBody]
) -> dict:
    """Bind arithmetic to an explicit source period and one dated event."""
    if not isinstance(rule, dict) or rule.keys() - {
        "event",
        "days",
        "unit",
        "direction",
        "include_event",
        "weekdays",
        "holidays",
    }:
        raise ValueError("Invalid clock")
    if (
        not source
        or located["status"] != "located"
        or any(
            not source.get(k) or not _literal(source[k], source["quote"])
            for k in ("actor", "action", "trigger", "period")
        )
    ):
        return dict(status="open", reason="Unverified source duty or clock")
    event = rule.get("event")
    if (
        not isinstance(event, dict)
        or not {"file", "quote", "date"}
        <= event.keys()
        <= {"file", "quote", "date", "element", "sha256"}
        or not all(isinstance(v, str) and v.strip() for v in event.values())
    ):
        return dict(status="open", reason="Missing dated event")
    document = sources.get(event["file"])
    evidence = document.locate(event) if document else {"status": "missing_file"}
    if (
        evidence["status"] != "located"
        or not _literal(source["trigger"].casefold(), event["quote"].casefold())
        or re.findall(r"\b\d{4}-\d{2}-\d{2}\b", event["quote"]) != [event["date"]]
    ):
        return dict(status="open", reason="Verify event and date", event=evidence)
    matches = re.fullmatch(
        r"(?:within )?([1-9][0-9]*) (calendar|business) days? (before|after)",
        source["period"],
        flags=re.I,
    )
    if not matches or tuple(s.lower() for s in matches.groups()) != (
        str(rule.get("days")),
        rule.get("unit"),
        rule.get("direction"),
    ):
        return dict(status="open", reason="Verify count, units and direction")
    assumptions = {k: v for k, v in rule.items() if k != "event"}
    if "include_event" not in assumptions:
        return dict(status="open", reason="Specify whether to count the event day")
    try:
        end = count_days(_day(event["date"]), **assumptions)
    except (ValueError, OverflowError) as exc:
        return dict(status="open", reason=str(exc))
    return dict(
        status="calculated",
        date=end.isoformat(),
        event=evidence,
        assumptions=assumptions,
    )


def compare(draft: WordBody, sources: Mapping[str, WordBody], check: dict) -> dict:
    """Compare one duty. Missing evidence never turns into a positive match."""
    if not isinstance(check, dict) or not {"source", "memo"} <= check.keys() <= {
        "source",
        "memo",
        "clock",
    }:
        raise ValueError("Expected source and memo")
    result: dict[str, Any] = {"changed": [], "open": [], "unsupported": []}
    left, right = check["source"], check["memo"]
    if left is None and right is None:
        raise ValueError("Supply at least one excerpt")
    for side, ref in (("source", left), ("memo", right)):
        if ref is None:
            result[side] = {"status": "absent"}
        else:
            _check_ref(ref, source=side == "source")
            doc = sources.get(ref["file"]) if side == "source" else draft
            result[side] = doc.locate(ref) if doc else {"status": "missing_file"}
        if result[side]["status"] != "located":
            result["open"].append(side)
    if not result["open"]:
        for field in FIELDS:
            if field not in left and field not in right:
                continue
            a, b = left.get(field), right.get(field)
            if a is None or b is None:
                result["open"].append(field)
            elif not _literal(a, left["quote"]) or not _literal(b, right["quote"]):
                result["unsupported"].append(field)
            elif a != b:
                result["changed"].append(field)
    if "clock" in check:
        result["clock"] = _clock(check["clock"], left, result["source"], sources)
        if result["clock"]["status"] == "open":
            result["open"].append("clock")
    if right is not None and "due" in right:
        due = right["due"]
        expected = result.get("clock", {}).get("date")
        if due is None or not expected or result["memo"]["status"] != "located":
            result["open"].append("due")
        elif not _literal(due, right["quote"]):
            result["unsupported"].append("due")
        else:
            try:
                stated = _day(due)
            except ValueError:
                result["open"].append("due")
            else:
                result["clock"]["stated"] = stated.isoformat()
                if stated.isoformat() != expected:
                    result["changed"].append("due")
    if result["open"] or result["unsupported"]:
        result["status"] = "open"
    elif result["changed"]:
        result["status"] = "changed"
    elif (
        result["source"]["text"] != result["memo"]["text"]
        or result["source"].get("row") != result["memo"].get("row")
        or left["quote"] != right["quote"]
    ):
        result["status"] = "review"
    else:
        result["status"] = "literal"
    return result


def review(
    draft: WordBody, sources: Mapping[str, WordBody], checks: Sequence[dict]
) -> dict:
    if not checks or not isinstance(checks, (list, tuple)):
        raise ValueError("Expected a nonempty list of comparisons")
    if any(k != v.name for k, v in sources.items()):
        raise ValueError("Source name mismatch")
    payload = json.dumps(
        checks, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return {
        "draft_sha256": draft.digest,
        "checks_sha256": sha256(payload.encode()).hexdigest(),
        "checks": [compare(draft, sources, c) for c in checks],
    }


def _local(root: Path, name: str, suffix: str) -> Path:
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or Path(name).suffix.lower() != suffix
    ):
        raise ValueError("Use a local filename with suffix " + suffix)
    target = root / name
    if target.is_symlink() or not target.is_file():
        raise ValueError("Expected a regular task file")
    return target


def _summary(report: dict, selections: list[dict]) -> dict:
    """Group blank-on-both-side fields without suppressing gaps or a changed value."""
    result: dict[str, Any] = {
        "draft_sha256": report["draft_sha256"],
        "checks_sha256": report["checks_sha256"],
        "changes": [],
        "open": [],
        "calculated": [],
        "review": [],
        "literal": [],
        "blank_both": {},
    }
    changes: dict[tuple[str, str, str, str], list[int]] = {}
    for index, (row, selected) in enumerate(
        zip(report["checks"], selections, strict=True), 1
    ):
        left, right = selected["source"], selected["memo"]
        clock = row.get("clock", {})
        if "date" in clock:
            result["calculated"].append(dict(check=index, date=clock["date"]))
        for field in row["changed"]:
            expected = clock["date"] if field == "due" else left[field]
            key = (left["file"], field, expected, right[field])
            changes.setdefault(key, []).append(index)
        for field in row["open"]:
            item = dict(check=index, field=field)
            if field in ("source", "memo"):
                item["reason"] = row[field]["status"]
            elif field == "clock":
                item["reason"] = clock["reason"]
            elif field == "due":
                item["reason"] = "Verify the stated date and counting rule"
            elif left.get(field) is None and right.get(field) is None:
                result["blank_both"].setdefault(field, []).append(index)
                continue
            else:
                item["side"] = "memo" if right.get(field) is None else "source"
            result["open"].append(item)
        for field in row["unsupported"]:
            result["open"].append(dict(check=index, field=field, reason="unsupported"))
        if row["status"] in ("review", "literal"):
            result[row["status"]].append(index)
    result["changes"] = [
        dict(checks=indices, file=file, field=field, source=source, memo=memo)
        for (file, field, source, memo), indices in changes.items()
    ]
    return result


def run(root: Path, draft: str, selections: str, *, summary: bool = False) -> dict:
    """Read the task-local draft, selections and referenced input files only."""
    docs = root / "documents"
    if docs.is_symlink() or not docs.is_dir():
        raise ValueError("Missing task documents directory")
    checks = json.loads(_local(root, selections, ".json").read_bytes())
    if not isinstance(checks, list):
        raise ValueError("Expected a list")
    sources = {}
    for check in checks:
        if not isinstance(check, dict):
            raise ValueError("Expected a comparison")
        if check.get("source") is not None:
            _check_ref(check["source"], source=True)
        clock = check.get("clock")
        for ref in (
            check.get("source"),
            clock.get("event") if isinstance(clock, dict) else None,
        ):
            if not isinstance(ref, dict) or "file" not in ref:
                continue
            name = ref["file"]
            if not isinstance(name, str):
                raise ValueError("Invalid source name")
            if name not in sources:
                sources[name] = WordBody.read(
                    name, _local(docs, name, ".docx").read_bytes()
                )
    report = review(
        WordBody.read(draft, _local(root, draft, ".docx").read_bytes()), sources, checks
    )
    return _summary(report, checks) if summary else report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft")
    parser.add_argument("selections")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Group differences, dates and open fields by comparison number",
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                run(Path.cwd(), args.draft, args.selections, summary=args.summary),
                ensure_ascii=False,
            )
        )
    except (OSError, ValueError, KeyError, BadZipFile, ParseError) as exc:
        parser.error(str(exc))

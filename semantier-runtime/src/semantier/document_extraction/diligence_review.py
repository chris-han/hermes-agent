"""Optional, local DOCX source review. Findings are candidates for human or agent review."""

from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

from .parsers.ooxml import parse_bytes_bound

_MONEY = re.compile(
    r"(?<![\w.])([$€£])\s*([0-9][0-9,]*(?:\.\d+)?)(?:\s*(thousand|million|billion|bn|mm|[kmb])\b)?",
    re.I,
)
_PERCENT = re.compile(r"(?<![\w.])([0-9]+(?:\.\d+)?)\s*%")
_SCALE = {
    "thousand": 3,
    "k": 3,
    "million": 6,
    "mm": 6,
    "m": 6,
    "billion": 9,
    "bn": 9,
    "b": 9,
}
_NAME = re.compile(r"\b[A-Z][\w&'-]+(?:[ \t]+[A-Z][\w&'-]+){1,4}\b")
_UNIT = re.compile(r"([$€£]?)\s*(\d+(?:,\d{3})*(?:\.\d+)?)")
_MEAN = re.compile(r"\s*\((?:weighted\s+average|wtd\.?\s*avg\.?)\)\s*$", re.I)


def _parse(source: str, data: bytes) -> dict:
    return parse_bytes_bound(
        data,
        artifact_ref=source,
        source_sha256="sha256:" + sha256(data).hexdigest(),
        byte_length=len(data),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        execution_scope_ref="local",
        source_name=source,
    )


def _values(text: str):
    for symbol, raw, scale in _MONEY.findall(text):
        n = Decimal(raw.replace(",", "")) * 10 ** _SCALE.get(scale.lower(), 0)
        yield symbol + format(n.normalize(), "f")
    for raw in _PERCENT.findall(text):
        yield format(Decimal(raw).normalize(), "f") + "%"


def _checks(rows: list[list[str]]) -> list[dict]:
    """Only check explicit last-row totals or labelled weighted averages with complete columns."""
    results = []
    if len(rows) < 4 or len(set(map(len, rows))) != 1:
        return results
    totals = bool(re.fullmatch(r"(?:grand\s+)?totals?:?", rows[-1][0].strip(), re.I))
    weights = [
        i
        for i, name in enumerate(rows[0])
        if re.fullmatch(r"(?:number of )?(?:shares|units|quantity)", name.strip(), re.I)
    ]
    for i in range(1, len(rows[0])):
        final = rows[-1][i].strip()
        weighted = bool(_MEAN.search(final))
        if not (weighted or totals):
            continue
        matches = [_UNIT.fullmatch(x[i].strip()) for x in rows[1:-1]] + [
            _UNIT.fullmatch(_MEAN.sub("", final))
        ]
        if not all(matches) or len({m[1] for m in matches}) != 1:
            continue
        *values, reported = [Decimal(m[2].replace(",", "")) for m in matches]
        if weighted:
            if len(weights) != 1 or i == weights[0]:
                continue
            ws = [_UNIT.fullmatch(x[weights[0]].strip()) for x in rows[1:-1]]
            if any(not w or w[1] for w in ws):
                continue
            amounts = [Decimal(w[2].replace(",", "")) for w in ws]
            if not sum(amounts):
                continue
            computed = sum(a * b for a, b in zip(amounts, values, strict=True)) / sum(
                amounts
            )
        else:
            computed = sum(values)
        if computed.quantize(reported) != reported:
            results.append(
                {
                    "operation": "weighted_mean" if weighted else "sum",
                    "column": i + 1,
                    "unit": matches[-1][1],
                    "reported": str(reported),
                    "computed": str(computed),
                }
            )
    return results


def review_sources(documents: dict[str, bytes]) -> dict:
    """Preserve native locations. Link repeated name candidates, without merging entities."""
    names = defaultdict(lambda: defaultdict(list))
    values = defaultdict(list)
    texts = {}
    checks = []
    hashes = {}
    for name, raw in sorted(documents.items()):
        parsed = _parse(name, raw)
        hashes[name] = parsed["source"]["source_sha256"]
        parts = {}
        for item in parsed["elements"]:
            if item["kind"] == "paragraph":
                parts[f"P{item['paragraph_index']}"] = item["text"]
            else:
                ref = f"T{item['table_index']}"
                rows = [[c["text"] for c in row["cells"]] for row in item["rows"]]
                for n, row in enumerate(rows, 1):
                    parts[f"{ref}/R{n}"] = row
                if not any(c["structure"] for r in item["rows"] for c in r["cells"]):
                    checks.extend(
                        {**f, "document": name, "table": ref} for f in _checks(rows)
                    )
        texts[name] = parts
        for loc, content in parts.items():
            for line in [content] if isinstance(content, str) else content:
                for hit in sorted(set(_NAME.findall(line))):
                    names[hit][name].append(loc)
                for value in sorted(set(_values(line))):
                    values[value].append([name, loc])
    return {
        "documents": texts,
        "source_hashes": hashes,
        "checks": checks,
        "mentions": {k: dict(v) for k, v in names.items() if len(v) > 1},
        "values": dict(values),
    }


def audit_report(view: dict, report: bytes) -> dict:
    """Surface literal coverage differences. A difference alone does not establish an error."""
    parsed = _parse("draft.docx", report)
    full = "\n".join(e["text"] for e in parsed["elements"])
    seen = set(_values(full))
    known = set(view["values"])
    missing = sorted(known - seen)
    return {
        "draft_sha256": sha256(report).hexdigest(),
        "unmatched_source_values": {v: view["values"][v] for v in missing},
        "unmatched_report_values": sorted(seen - known),
        "unmentioned_shared_phrases": [
            k for k in view["mentions"] if k.casefold() not in full.casefold()
        ],
        "checks": view["checks"],
    }


def main():
    """Run inside the isolated document task directory with relative, bound inputs only."""
    parser = argparse.ArgumentParser()
    parser.add_argument("draft", type=Path)
    args = parser.parse_args()
    wd = Path.cwd().resolve()
    docs = wd / "documents"
    draft = args.draft.resolve(strict=True)
    if (
        not draft.is_relative_to(wd)
        or draft.suffix.lower() != ".docx"
        or docs.is_symlink()
        or not docs.is_dir()
    ):
        parser.error("Expected a draft and a documents directory inside this task.")
    files = {
        p.name: p.read_bytes()
        for p in docs.glob("*.docx")
        if p.is_file() and not p.is_symlink()
    }
    if not files:
        parser.error("No input documents")
    print(
        json.dumps(
            audit_report(review_sources(files), draft.read_bytes()),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

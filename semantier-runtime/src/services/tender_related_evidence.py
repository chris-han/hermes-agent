"""Bounded same-document dependencies for an explicitly selected DOCX requirement."""

from __future__ import annotations

import re
from dataclasses import dataclass
from collections import Counter
from eos.artifact_hashing import content_hash


@dataclass(frozen=True)
class Passage:
    position: int
    text: str
    row: tuple[int, int] | None = None
    cell: str | None = None
    lot: str = ""


_LOT = re.compile(
    r"^(?:第[一二三四五六七八九十0-9]+(?:标段|包)|(?:采购包|合同包|标包)\s*[一二三四五六七八九十0-9]+)(?=\s|[：:、.]|$)"
)
_NUMBERED = re.compile(r"^[0-9]+[、.．]")
_CUE = re.compile(r"^[★▲◆※]|须提供|必须提供|检测报告|资格条件[：:]")
_ROLES = (
    (
        "资格条件",
        r"^(?:[一二三四五六七八九十]+、)?(?:合格投标人的资格要求(?:$|[：:])|符合《中华人民共和国政府采购法》第二十二条|(?:供应商|投标人)(?:的)?特定条件[：:]|资格条件[：:])",
    ),
    (
        "无效投标",
        r"^(?:（.{1,3}）)?投标无效的情形$|▲[^“”]{0,80}(?:投标无效|废标)(?!的情形)|重大偏离.*▲",
    ),
    (
        "评分规则",
        r"^(?:技术评分|评分标准)[：:]|[★▲◆※].{0,80}(?:不扣分|(?:扣|得)\s*[0-9]+(?:\.\d+)?分)",
    ),
    ("采购需求", r"^(?:项目需求|采购需求|性能要求)[：:]"),
)
_PATTERNS = tuple((key, re.compile(pattern)) for key, pattern in _ROLES)


def passages(document, positions) -> list[Passage]:
    blocks = {b.block_id: b for b in document.blocks}
    result = []
    for row in positions:
        block = blocks.get(row["block_ref"])
        if (
            row["empty"]
            or row["has_graphics"]
            or not block
            or not isinstance(block.content, str)
        ):
            continue
        text = block.content[row["start_offset"] : row["end_offset"]]
        if not text.strip():
            continue
        cell = block.block_id if block.block_type == "cell" else None
        address = (
            (block.structure["tableOrdinal"], block.structure["rowOrdinal"])
            if cell
            else None
        )
        result.append(Passage(row["position"], text, address, cell))
    return result


def has_requirement_cue(text: str) -> bool:
    return any(_CUE.search(line.strip()) for line in text.splitlines())


def candidate_paragraphs(rows: list[Passage]) -> set[int]:
    """Keep numbered cell clauses selectable independently of the suggestion cues."""
    return {
        p.position for p in rows
        if p.cell and (_NUMBERED.match(p.text.strip()) or _CUE.search(p.text.strip()))
    }


def related(
    rows: list[Passage], target: int
) -> tuple[list[tuple[Passage, str]], list[str]]:
    """Collect only explicit source cues. Missing or competing cues stay unresolved."""
    lot = ""
    groups = {}
    for p in rows:
        heading = _LOT.match(p.text.strip())
        if heading:
            lot = heading[0]
        groups[p.position] = p.lot or lot
    if target not in groups or len(groups) != len(rows):
        raise ValueError("AMBIGUOUS_NATIVE_SELECTION")
    selected = next(p for p in rows if p.position == target)
    scope = groups[target]
    rows = [p for p in rows if groups[p.position] == scope]
    found = {}
    gaps = []

    def add(p, role):
        if p.position != target:
            found.setdefault(p.position, (p, role))

    for p in rows:
        for role, pattern in _PATTERNS:
            if pattern.search(p.text.strip()):
                add(p, role)
                break
    # Retain split native table headings as context for their own scoring cells.
    for p, role in tuple(found.values()):
        if role != "评分规则" or not p.row:
            continue
        headers = []
        for header in rows:
            if (
                header.row
                and header.row[0] == p.row[0]
                and header.row[1] < p.row[1]
                and header.text.strip() in ("技术", "评分标准", "评分项目", "技术评分")
            ):
                headers.append(header)
        if len({header.text.strip() for header in headers}) > 1:
            for header in headers:
                add(header, "评分表头")
    # Match demonstration headings by the equipment name in the selected table row.
    names = {
        p.text.strip()
        for p in rows
        if selected.row
        and p.row == selected.row
        and p.cell != selected.cell
        and len(p.text.strip()) > 1
    }
    if selected.cell:
        for p in rows:
            if (
                p.cell == selected.cell
                and p.position < target
                and _NUMBERED.match(p.text.strip())
                and re.search("整体|接口|结构|性能", p.text)
            ):
                add(p, "性能要求")
    if "演示" in selected.text or any("演示" in p.text for p, _ in found.values()):
        for i, p in enumerate(rows):
            if p.text.strip() in ("演示要求：", "演示要求:", "演示要求"):
                start = i + 1
                if start < len(rows) and _NUMBERED.match(rows[start].text.strip()):
                    add(p, "演示范围")
                    for entry in rows[start:]:
                        if not _NUMBERED.match(entry.text.strip()):
                            break
                        add(entry, "演示项目")
            if p.text.strip().rstrip("：:") in names and p.text.strip().endswith(
                ("：", ":")
            ):
                header = next(
                    (
                        h
                        for h in reversed(rows[:i])
                        if h.text.strip() in ("演示要求：", "演示要求:")
                    ),
                    None,
                )
                if not header:
                    continue
                add(header, "演示范围")
                add(p, "演示对象")
                for entry in rows[i + 1 :]:
                    if not _NUMBERED.match(entry.text.strip()):
                        break
                    add(entry, "演示项目")
        if not any(role == "演示项目" for _, role in found.values()):
            gaps.append("缺少对应的演示清单，无法确认例外。")
    # Follow literal numbered references with exact heading matches and cycle protection.
    queue = [selected] + [p for p, _ in found.values()]
    seen = set()
    while queue:
        current = queue.pop()
        if current.position in seen:
            continue
        seen.add(current.position)
        for ref in re.findall(
            r"(?:详见|参见|见本文件)\s*(第[一二三四五六七八九十0-9]+节|附件[一二三四五六七八九十0-9]+)",
            current.text,
        ):
            matches = [
                p
                for p in rows
                if re.match(re.escape(ref) + r"(?:[：:、\s]|$)", p.text.strip())
            ]
            if len(matches) != 1:
                gaps.append(ref + "未定位或存在多个版本。")
            else:
                add(matches[0], "交叉引用")
                queue.append(matches[0])
    counts = Counter(role for _, role in found.values())
    for role, _ in _ROLES:
        if not counts[role]:
            gaps.append(role + "未能定位。")
    if counts["评分规则"] > 1:
        gaps.append("存在多条评分规则，请核实是否冲突。")
    if not scope and any(groups.values()):
        gaps.append("无法确定所属采购包，未合并分包条款。")
    gaps.append("请核实适用法域、审查时点及有效条文。")
    links = list(found.values())
    if len(links) > 16 or sum(len(x.text.encode()) for x, _ in links) > 5500:
        return [], ["相关条款超出上限，请缩小审查范围。", *gaps]
    return links, list(dict.fromkeys(gaps))


def preview(rows, pos, preparation):
    links, missing = related(rows, pos)
    values = [
        dict(id=p.position, location=f"段落 {p.position}", role=role, quote=p.text)
        for p, role in links
    ]
    pin = content_hash(
        [
            preparation.artifact_hash,
            pos,
            next(p.text for p in rows if p.position == pos),
            values,
            missing,
        ]
    )
    return dict(pin="sha256:" + pin, links=values, missing=missing)


ROLE_IDS = {
    "资格条件": "eligibility",
    "评分规则": "scoring",
    "无效投标": "invalidity",
    "采购需求": "need",
    "评分表头": "scoring_header",
    "性能要求": "performance",
    "演示范围": "demonstration_scope",
    "演示项目": "demonstration_item",
    "演示对象": "demonstration_subject",
    "交叉引用": "reference",
}


def check_claims(answer: str, required: dict[str, str]):
    """Compare frozen occurrence text. Matching words alone do not validate reasoning."""
    import json
    from contracts.tender_review import TenderClaimChecksV1, TenderClaimLinkV1

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)

    def field(obj, key):
        value = obj.get(key)
        return value if isinstance(value, str) and value.strip() else ""

    try:
        value = json.loads(answer, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        value = None
    data = value if isinstance(value, dict) else {}
    claims = data.get("claims")
    indexed = {}
    issues = []
    if not isinstance(claims, list):
        issues.append("未能核实建议的引用格式。")
        claims = []
    for claim in claims:
        key = field(claim, "id") if isinstance(claim, dict) else ""
        if key not in required or key in indexed:
            issues.append("有范围外或重复的引用。")
            continue
        indexed[key] = claim
    links = []
    for key, quote in required.items():
        claim = indexed.get(key, {})
        reason = field(claim, "reason")
        status = (
            "MISSING"
            if not reason
            else "EXACT"
            if field(claim, "quote") == quote
            else "MISMATCH"
        )
        links.append(
            TenderClaimLinkV1(
                assertion_id=key, quote=quote, status=status, reason=reason
            )
        )
    if any(item.status != "EXACT" for item in links):
        issues.append("有漏引或引文不符，请对照原文。")
    exc = data.get("exception")
    if not isinstance(exc, dict):
        exc = {}
    reason = field(exc, "reason")
    status = field(exc, "status")
    ids = exc.get("ids")
    exact = {item.assertion_id for item in links if item.status == "EXACT"}
    demos = {key for key in required if key.startswith("related:demonstration_item:")}
    checked = bool(
        reason
        and status in ("APPLIES", "DOES_NOT_APPLY", "UNKNOWN")
        and isinstance(ids, list)
        and ids
        and all(isinstance(k, str) and k in exact for k in ids)
        and demos.issubset(ids)
        and (demos or status == "UNKNOWN")
    )
    if not checked:
        issues.append("例外依据或理由不完整，适用性待核。")
    questions = data.get("open")
    if not isinstance(questions, list) or not all(
        isinstance(q, str) and q.strip() for q in questions
    ):
        issues.append("待核实事项未明确。")
        questions = []
    if not field(data, "effect") or not field(data, "suggestion"):
        issues.append("影响或修改建议不完整。")
    return TenderClaimChecksV1(
        effect=field(data, "effect"),
        suggestion=field(data, "suggestion"),
        links=tuple(links),
        exception_checked=checked,
        exception_status=status if checked else "UNKNOWN",
        exception_reason=reason,
        questions=tuple(questions),
        issues=tuple(dict.fromkeys(issues)),
    )

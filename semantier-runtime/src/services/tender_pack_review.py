"""Scoped Tender advisory review and working-copy tools for the Flyfish selection.

Cues ask questions. A legal risk also needs a qualification barrier, the
applicable provision, an affirmative case answer and a matched law plan.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import re

from services.tender_pack_compiler import NOTICE, digest, evaluate, verify_standard
from services.tender_pack_docx import (
    annotate,
    change_text,
    parse_document,
    supplemental_text,
)

# These are grammatical forms for the supported qualification facts. Policy
# terms are always read from the versioned source, including summary-only cues.
_NUMBER = r"[0-9０-９一二三四五六七八九十百千万两点.]+"
_LIMIT = (
    r"(?:须|应|需|达到|满|不少于|不低于|不得低于|至少|为|大于|超过|在|已|必须|于|\s)*"
)
_AGE = re.compile(
    r"(?:成立(?:时间|年限)?|连续经营|经营年限|注册年限)" + _LIMIT + _NUMBER + r"\s*年"
)
_LOCAL = re.compile(
    r"(?:仅限|限于|只允许|只接受|须为|应为|必须为|要求是|限定为)(?:在)?(?:本[市省地县区]|当地|本行政区域)(?:范围内|辖区内)?(?:注册|登记|的|企业|供应商)"
    r"|(?:须|应|必须|限|要求)(?:为)?在(?:本[市省地县区]|当地)(?:范围内|辖区内)?(?:注册|登记)"
    r"|(?:注册地|注册地点|注册地址)(?:必须|须|应|限定|仅限|为|位于|在)+(?:本[市省地县区]|当地)"
    r"|(?:非本[市地省]|外[地省市])(?:企业|供应商|投标人)(?:不得|不予|不接受|禁止)"
)
_CAPITAL = re.compile(
    r"(?:注册资本|实缴资本|注册资金|净资产)"
    + _LIMIT
    + r"(?:人民币\s*)?"
    + _NUMBER
    + r"\s*[万亿]?元"
)
_NEGATIVE = re.compile(
    r"(?:不要求|不得要求|不限制|不得限定|禁止限定|无需|不得设置|取消|不得以|不得仅限)"
)
_FAMILIES = (
    (
        "age",
        "成立年限",
        _AGE,
        re.compile(r"(?:成立满|成立时间|成立年限|经营年限|连续经营|注册年限)"),
    ),
    (
        "local",
        "注册地",
        _LOCAL,
        re.compile(r"(?:本[市省地](?:企业|服务商)?$|注册地限定|非本地企业)"),
    ),
    (
        "capital",
        "资本门槛",
        _CAPITAL,
        re.compile(r"^(?:注册资本|注册资金|实缴资本|净资产)"),
    ),
)
_NUMERIC_CUE = re.compile("X{1,8}", re.IGNORECASE)


def _cues(pack):
    patterns = []
    for row in pack["policy"]["cells"]:
        for cue in row["cues"]:
            pieces = _NUMERIC_CUE.split(cue)
            # X inside an English product name is literal. Only numeric slots
            # followed by a unit, or repeated placeholder letters, expand.
            if not re.search(r"XX|X(?:年|万|元|人|倍|项|家|个|%|％)", cue):
                pieces = [cue]
            pattern = ("(?:" + _NUMBER + r"\s*)").join(re.escape(p) for p in pieces)
            patterns.append((row, cue, re.compile(pattern, re.IGNORECASE)))
    return patterns


_CLAUSE_BREAK = re.compile(r"[，,]|但是|然而|但|另须|同时|而且|并且")
_PROHIBITION = re.compile(r"(?:不得|禁止|无需|不)\s*$")


def _negated(phrase, start):
    """Bind exceptions to the actual occurrence, even if the verb begins the match."""
    before = _CLAUSE_BREAK.split(phrase[:start])[-1]
    return _NEGATIVE.search(before) or _PROHIBITION.search(before)


def _locations(doc, pack):
    patterns = _cues(pack)
    for clause in doc["clauses"]:
        text = clause["text"]
        for part in re.finditer(r"[^。！？；;\n]+[。！？；;]?", text):
            phrase = part.group()
            matches = defaultdict(set)
            cues = defaultdict(set)
            for row, cue, pattern in patterns:
                for hit in pattern.finditer(phrase):
                    matches[hit.span()].add(row["id"])
                    cues[hit.span()].add(cue)
            for family, label, pattern, category in _FAMILIES:
                barrier = next(
                    (
                        hit
                        for hit in pattern.finditer(phrase)
                        if not _negated(phrase, hit.start())
                    ),
                    None,
                )
                if not barrier:
                    continue
                # An eligibility barrier is not evidence of preferential scoring.
                # Scoring cues still execute literally against scoring language.
                relevant = {
                    row["id"]
                    for row, cue, _ in patterns
                    if category.search(cue)
                    and not re.search(r"加分|得分|评分|优先", cue)
                }
                # Merge the exact detail/example and its summary match, never
                # discard unrelated internal signals in the same paragraph.
                for span in list(matches):
                    if (span[0] < barrier.end() and span[1] > barrier.start()) or any(
                        category.search(cue) for cue in cues[span]
                    ):
                        cells = matches.pop(span)
                        # Generic limiting language in a brand/product rule does
                        # not make a bidder qualification a brand restriction.
                        for row in pack["policy"]["cells"]:
                            if row["id"] not in cells:
                                continue
                            if (
                                re.search(r"品牌|产品倾向", row["scenario"])
                                and cues[span]
                                <= {"仅限", "必须", "限定", "只能", "指定"}
                                and not re.search(r"品牌|原厂|产品|型号", phrase)
                            ):
                                continue
                            relevant.add(row["id"])
                yield clause, part.start(), phrase, family, label, relevant
            for (lo, hi), cells in matches.items():
                yield clause, part.start() + lo, phrase[lo:hi], "cue", "政策提示", cells


def _explain(text, quote, facts, offset):
    # A supported obligation and an unrelated "必须" can share a sentence.
    # Only excuse the exact fire-standard cue with an affirmative equivalence option.
    tail = text[offset:]
    if (
        quote == "必须"
        and facts["safety"]
        and re.match(
            r"必须(?:满足|符合|遵守|执行)[^，,必须]{0,32}消防(?:安全)?标准"
            r"[，,]?(?:可(?:以)?提交|允许(?:提供|提交)?|接受)[^，,必须不拒]{0,20}等效",
            tail,
        )
    ):
        return (
            "supported",
            "消防安全要求",
            "已确认安全与服务必要性，原文允许等效证明，保留标准和履约要求。",
        )
    if (
        quote in ("注册资本", "注册资金", "净资产")
        and re.match(re.escape(quote) + r"\s*[:：]\s*_{2,}", tail)
        and not _CAPITAL.search(text)
    ):
        return "supported", "信息填报", "仅为填报项，未设置最低金额。"
    if _negated(text, offset) and not any(
        p.search(text) for p in (_AGE, _LOCAL, _CAPITAL)
    ):
        return "supported", "否定表述", "该处明确否定限制条件。"
    return (
        "policy",
        "政策提示 · " + quote,
        "政策表中存在此提示。请核对必要性、适用范围与替代方式，不能据此认定违法。",
    )


def _assessment(law_outcome, facts, family, label):
    if facts["regime"] == "outside":
        return "outside", "所选法规不适用，政策提示单独保留。请另选适用制度。", ""
    if law_outcome is None:
        return "policy", "仅适用政策提示，未选择法规版本。", ""
    if facts["regime"] != "applies":
        return "unknown", "本项目是否适用所选招标投标法规？", ""
    if facts["justification"] != "unrelated":
        return (
            "unknown",
            "请说明该资格条件与合同履行的具体关系，以及是否有特殊依据。",
            "",
        )
    if law_outcome != "MATCH":
        return "unknown", "未能核实适用规则，需重新检查来源。", ""
    suggestion = {
        "age": "允许以履约方案或等效材料说明能力。",
        "local": "改为按实际服务能力和履约要求参与投标。",
        "capital": "采用与合同履行直接相关的能力证明。",
    }[family]
    return (
        "risk",
        label
        + "条件限制潜在投标人。根据本案已确认事实，该门槛与履约无关，可能违反实施条例第三十二条第（二）项。",
        suggestion,
    )


def inspect_document(raw, pack, facts):
    verify_standard(pack)
    doc = parse_document(raw)
    locations = list(_locations(doc, pack))
    instant = datetime.now(timezone.utc)
    source = digest(raw)
    references = tuple(
        "occurrence:" + digest([source, c["ordinal"], c["text"]])
        for c in doc["clauses"]
    )
    selected = {cell for *_, cells in locations for cell in cells}
    observed = {
        "screen." + cell["id"]: cell["id"] in selected
        for cell in pack["policy"]["cells"]
    }
    law_facts = {
        "law.qualification_barrier": any(f != "cue" for _, _, _, f, _, _ in locations)
    }
    if facts["regime"] != "unknown":
        law_facts["law.applies"] = facts["regime"] == "applies"
    if facts["justification"] == "unrelated":
        law_facts["law.unrelated"] = True
    outcomes = {}
    evaluations = []
    for bundle in pack["plans"]:
        inputs = law_facts if bundle["role"] == "law" else observed
        result, proof = evaluate(bundle, inputs, references, instant)
        outcomes.update(result)
        evaluations.append(
            dict(
                role=bundle["role"],
                plan_hash=bundle["plan"]["plan_hash"],
                digest=proof,
                inputs=inputs,
            )
        )
    if set(outcomes) != {r["id"] for r in pack["rules"]}:
        raise ValueError("INCOMPLETE_PACK")
    findings = []
    for clause, start, quote, family, label, cells in locations:
        rules = [
            r["id"]
            for r in pack["rules"]
            if r["cell"] in cells and outcomes[r["id"]] == "MATCH"
        ]
        if len(rules) != len(cells):
            raise ValueError("INCOMPLETE_PACK")
        if family == "cue":
            sentence = next(
                m
                for m in re.finditer(r"[^。！？；;\n]+[。！？；;]?", clause["text"])
                if m.start() <= start < m.end()
            )
            status, title, why = _explain(
                sentence.group(), quote, facts, start - sentence.start()
            )
            suggestion = ""
        else:
            title = label + "限制"
            status, why, suggestion = _assessment(
                outcomes.get("law:qualification"), facts, family, label
            )
            if pack["law"]:
                rules.append("law:qualification")
        identity = digest([source, pack["id"], clause["ordinal"], start, quote, family])
        findings.append(
            dict(
                id="finding:" + identity,
                ordinal=clause["ordinal"],
                start=start,
                quote=quote,
                title=title,
                status=status,
                reason=why,
                suggestion=suggestion,
                rules=rules,
                family=family,
            )
        )
    blockers = list(doc["blockers"])
    if not any(re.search(r"招标|投标|采购|供应商", c["text"]) for c in doc["clauses"]):
        blockers.append("未识别到可审查的招标内容，请确认文件类型及完整性。")
    extra = {"clauses": [{"text": text} for text in supplemental_text(raw)]}
    if extra["clauses"] and next(_locations(extra, pack), None):
        blockers.append(
            "页眉、页脚或注释中存在需核实的条款，请将相关内容纳入正文后复核。"
        )
    if not pack["law"]:
        blockers.append("缺少法规版本，仅进行政策筛查。")
    if facts["regime"] != "applies":
        blockers.append("请核对法规适用范围。")
    if facts["justification"] != "unrelated":
        blockers.append("请核实资格门槛的履约必要性及特别依据。")
    if not facts["safety"] and any("消防" in c["text"] for c in doc["clauses"]):
        blockers.append("请确认现场服务、消防要求及等效证明。")
    if "UNKNOWN" in outcomes.values():
        blockers.append("规则适用条件不完整。")
    if pack["compatibility"] == "CONFLICT":
        blockers.append("规则冲突尚未解决。")
    findings.sort(key=lambda f: (f["ordinal"], f["start"]))
    return dict(
        source=source,
        pack=pack["id"],
        facts=facts,
        observations=findings,
        checked=len(doc["clauses"]),
        blockers=blockers,
        clean=not blockers and all(o["status"] == "supported" for o in findings),
        evaluated=instant.isoformat(),
        evaluations=evaluations,
    )


# Bounded assistant actions never issue the tender or use a later draft as
# generation context. Unsupported instructions have no write path.
def intent(message):
    if not message or re.search(
        r"不要|别再|请勿|无需|仅解释|do not|don.t", message, re.I
    ):
        raise ValueError("UNSUPPORTED_CHAT")
    if re.search(
        r"自动(?:生成|整改|修订|修改)|生成.{0,10}(?:整改|合规|无违规|修订)|generate|auto.correct",
        message,
        re.I,
    ):
        return "generate"
    if re.search(r"重新?审查|再次审查|复审|复核|审查|review|recheck", message, re.I):
        return "review"
    if re.search(r"取消|去掉|删除|去除|移除|改为|替换为|remove|replace", message, re.I):
        return "edit"
    raise ValueError("UNSUPPORTED_CHAT")


def _proposal(finding):
    if finding["status"] != "risk":
        return None
    family = finding["family"]
    text = finding["quote"]
    # Never substitute a whole sentence containing another obligation.
    if re.search(r"[，,、：:]|且|并|同时|小时|分钟|到场|响应|附件|保证金|服务期", text):
        return None
    pattern = next(p for key, _, p, _ in _FAMILIES if key == family)
    hit = pattern.search(text)
    if not hit:
        return None
    prefix = text[: hit.start()].strip()
    suffix = text[hit.end() :].strip("。；; ")
    if not re.fullmatch(
        r"(?:(?:投标人|供应商|投标企业|企业|投标单位|申请人|投标方)(?:的)?|要求|须|必须)*",
        prefix,
    ):
        return None
    if not re.fullmatch(
        r"(?:以上|及以上|方可|注册|的|企业|供应商|参与|参加|投标|报名|资格)*", suffix
    ):
        return None
    end = text[-1] if text[-1] in "。；;" else ""
    if family == "local":
        return "具备本项目履约能力的企业均可参加投标" + end
    return "投标人可通过履约方案或其他等效材料说明其履约能力" + end


def propose(raw, pack, facts, ordinal, message):
    if intent(message) != "edit" or not ordinal:
        raise ValueError("AMBIGUOUS_EDIT")
    review = inspect_document(raw, pack, facts)
    clauses = {c["ordinal"]: c["text"] for c in parse_document(raw)["clauses"]}
    if ordinal not in clauses:
        raise ValueError("AMBIGUOUS_EDIT")
    before = clauses[ordinal]
    direct = re.fullmatch(
        r"(?:将|把)?(?:所选(?:单元格|段落|文字|内容))?(?:替换为|改为)[：:]?[“「](.+)[”」][。]?",
        message.strip(),
    )
    if direct:
        return dict(
            ordinal=ordinal,
            before=before,
            after=direct[1],
            reason="按所选范围替换原文。",
        )
    requested = {
        key
        for key, pattern in [
            ("local", r"注册地|本市|本地|地域|local"),
            ("age", r"成立|年限|age"),
            ("capital", r"资本|资金|capital"),
        ]
        if re.search(pattern, message, re.I)
    }
    choices = [
        f
        for f in review["observations"]
        if f["ordinal"] == ordinal and f["family"] in requested and _proposal(f)
    ]
    if len(choices) != 1 or len(requested) != 1:
        raise ValueError("AMBIGUOUS_EDIT")
    item = choices[0]
    after = (
        before[: item["start"]]
        + _proposal(item)
        + before[item["start"] + len(item["quote"]) :]
    )
    return dict(
        ordinal=ordinal,
        before=before,
        after=after,
        reason=item["reason"] + " " + item["suggestion"],
    )


def correct(raw, pack, facts):
    original = inspect_document(raw, pack, facts)
    grouped = defaultdict(list)
    for item in original["observations"]:
        if replacement := _proposal(item):
            grouped[item["ordinal"]].append((item, replacement))
    clauses = {c["ordinal"]: c["text"] for c in parse_document(raw)["clauses"]}
    changes = []
    edits = {}
    for ordinal, values in grouped.items():
        before = after = clauses[ordinal]
        cursor = 0
        for item, replacement in values:
            start = item["start"] + cursor
            end = start + len(item["quote"])
            if after[start:end] != item["quote"]:
                raise ValueError("AMBIGUOUS_EDIT")
            after = after[:start] + replacement + after[end:]
            changes.append(
                dict(
                    ordinal=ordinal,
                    before=item["quote"],
                    after=replacement,
                    start=start,
                    reason=item["reason"] + " " + item["suggestion"],
                    rules=item["rules"],
                )
            )
            cursor += len(replacement) - len(item["quote"])
        edits[ordinal] = (before, after)
    return (change_text(raw, edits) if edits else raw), changes


def _grounds(pack, ids):
    result = []
    for rule in pack["rules"]:
        if rule["id"] not in ids:
            continue
        if rule["article"]:
            law = pack["law"]
            result.append(law["title"] + "（" + law["edition"] + "）" + rule["title"])
        else:
            c = next(
                row for row in pack["policy"]["cells"] if row["id"] == rule["cell"]
            )
            result.append(
                f"筛查政策 {pack['policy']['file']['name']} 表 {c['table']} 第 {c['row']} 行 第 {c['column']} 列"
            )
    return "\n".join(result)


def annotated_bytes(raw, pack, review, changes=()):
    verify_standard(pack)
    if review["source"] != digest(raw) or review["pack"] != pack["id"]:
        raise ValueError("EXPORT_PIN_MISMATCH")
    notes = defaultdict(list)
    for c in changes:
        if c.get("rules"):
            notes[c["ordinal"], c["start"], c["after"]].append(
                "整改说明 · 原文："
                + c["before"]
                + "\n修改为："
                + c["after"]
                + "\n"
                + c["reason"]
                + "\n"
                + _grounds(pack, c["rules"])
            )
    for f in review["observations"]:
        if f["status"] == "supported":
            continue
        notes[f["ordinal"], f["start"], f["quote"]].append(
            "待核实 · "
            + f["title"]
            + "\n"
            + f["reason"]
            + "\n"
            + f["suggestion"]
            + "\n"
            + _grounds(pack, f["rules"])
        )
    prefix = f"{pack['name']} v{pack['version']} · {NOTICE}\n"
    if not notes:
        first = parse_document(raw)["clauses"][0]
        notes[first["ordinal"], 0, first["text"]].append(
            "本次规则范围内未发现未解决问题。"
            if review["clean"]
            else "仍待核实：" + "、".join(review["blockers"])
        )
    return annotate(
        raw, [(*k, prefix + "\n".join(v)) for k, v in notes.items()], author="Semantier"
    )

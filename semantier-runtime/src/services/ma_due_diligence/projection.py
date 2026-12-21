"""Evidence-linked presentation of one comparison, shared by Chat, Workspace and Desktop."""

from decimal import Decimal

from services.governed_what_if_projection import passes_assessment

from .evidence import PACK, room_evidence
from .finance import CENTS_PER_MILLION
from .screening import Program, evaluate

STATUS = {
    "required": ["Review required", "需审查"],
    "outside": ["No selected trigger", "未触发所选条件"],
    "unknown": ["Unresolved", "待核实"],
    "conflict": ["Conflicting assumptions", "假设冲突"],
    "satisfied": ["Within limits", "符合示例限制"],
}
EU = {
    "2019": ["2019/452", "2019/452"],
    "2019_early": ["2019/452 and early provisions", "2019/452 及新规提前适用条款"],
    "2019_saved": ["2019/452 under Article 30", "第 30 条保留适用 2019/452"],
    "2026": ["2026/1386", "2026/1386"],
    "unknown": STATUS["unknown"],
}
FINANCE = {
    "enterprise": ["Enterprise value", "企业价值"],
    "target_debt": ["Less reported debt", "减去报告债务"],
    "target_cash": ["Add selected cash", "加上所选现金"],
    "equity_value": ["Equity value", "权益价值"],
    "consideration": ["Stake consideration", "本次股权对价"],
    "fees": ["Fees", "费用"],
    "uses": ["Total uses", "资金需求"],
    "raised": ["New equity", "新增权益"],
    "cash_used": ["Buyer cash used", "动用买方现金"],
    "new_debt": ["New borrowings", "新增借款"],
    "liquidity": ["Buyer liquidity", "买方剩余现金"],
    "net_debt": ["Pro forma net debt", "备考净债务"],
    "ebitda": ["Pro forma EBITDA", "备考 EBITDA"],
}
LABELS = {
    "revenue": ["Revenue", "营业收入"],
    "debt": ["Financial debt", "金融债务"],
    "cash": ["Cash and equivalents", "现金及等价物"],
    "ebitda": ["Issuer EBITDA", "发行人 EBITDA"],
    "equity_floor": ["equity floor", "权益下限"],
    "reserve": ["cash reserve", "现金储备"],
    "uses_limit": ["funding cap", "融资上限"],
    "leverage": ["leverage", "杠杆率"],
}
POLICY = ("equity_floor", "uses_limit", "reserve", "leverage")


def discover(pack, terms):
    """Use explicit coverage and focus, never infer policy or a score from the thesis."""
    query = terms["search"].strip().casefold()
    for issuer in pack["issuers"]["issuers"]:
        if terms["region"] not in ("all", issuer["country"]):
            continue
        if terms["focus"] != "any" and terms["focus"] not in issuer["focus"]:
            continue
        if query in " ".join([issuer["id"], issuer["name"], issuer["identifier"]]).casefold():
            yield issuer


def _format(currency, cents):
    if cents is None:
        return "—"
    number = f"{Decimal(cents) / CENTS_PER_MILLION:,.8f}".rstrip("0").rstrip(".")
    return f"{currency} {number}m"


def _financials(issuer, result):
    money, reported, allocation = result["money"], result["reported"], result["allocation"]
    currency = issuer["currency"]
    facts = []
    for key in ("revenue", "debt", "cash", "ebitda"):
        if key not in reported:
            continue
        label = (
            ["Gross cash incl. investments", "含金融投资的现金总额"]
            if key == "cash" and "business" in issuer
            else LABELS[key]
        )
        facts.append(
            dict(
                id=key,
                label=label,
                value=_format(currency, reported[key] * 100),
                source="accounts",
                basis=result["sources"]["accounts"]["pin"],
            )
        )
    lines = [[label, _format(currency, money.get(key))] for key, label in FINANCE.items()]
    ratio = Decimal(money["net_debt"]) / money["ebitda"] if money.get("ebitda", 0) > 0 else None
    lines.append(
        [["Net leverage", "净杠杆率"], f"{ratio:.3f}×" if ratio is not None else ["Unresolved", "待核实"]]
    )
    lines.append([["Debt funding share", "借款融资比例"], f"{Decimal(allocation.residual_bp) / 100}%"])
    note = {
        "yes": [
            "Assume full consolidation on gaining control. Missing target EBITDA leaves leverage open.",
            "假设获得控制权后全额合并。缺少目标 EBITDA 时无法确认杠杆率。",
        ],
        "no": [
            "Minority investment. Target balances and EBITDA stay outside the buyer's accounts.",
            "少数股权投资。目标资产负债和 EBITDA 不并入买方账目。",
        ],
    }.get(result["control"], ["Consolidation depends on control.", "合并范围取决于控制权。"])
    inputs = result["trace"]["observations"]
    return facts, dict(
        consideration=_format(currency, money.get("consideration")),
        lines=lines,
        note=note,
        amounts_in_cents=money,
        equity_bp=inputs["equity"],
        cash_bp=inputs["cash"],
        vertices=[list(point) for point in allocation.vertices],
        accepted=allocation.accepted,
        slice=[
            "Shading tests the 20% equity floor only. Equity runs left to right and cash bottom to top.",
            "阴影仅检验 20% 的权益下限。横轴为权益，纵轴为现金。",
        ],
    )


def _questions(result, contract, terms):
    """Mandatory evidence first, then a low-cost check addressing the stated priority."""
    questions = []

    def ask(key, text, reason, *refs, mandatory=True):
        questions.append(dict(id=key, text=text, reason=reason, sources=list(refs), mandatory=mandatory))

    if "schedule_a" in contract["missing"]:
        ask(
            "schedule_a",
            ["Request the signed Schedule A.", "索取已签署的附表 A。"],
            contract["reason"],
            "contract",
        )
    if result["filing"] == "conflict" or result["control"] == "conflict":
        ask(
            "conflict",
            [
                "Reconcile inconsistent control or classification assumptions.",
                "核实控制权或分类假设中的矛盾。",
            ],
            ["A conflict cannot support a filing conclusion.", "存在冲突时无法得出申报结论。"],
            "cfius" if result["eu"] is None else "de56",
        )
    if result["internal"] == "required":
        ask(
            "mandate",
            ["Revisit the price and funding mix.", "重新核实出价和资金构成。"],
            ["The assumed purchase falls outside the buyer’s limits.", "假设交易超出买方限制。"],
            "mandate",
            "accounts",
        )
    if terms["date"] < "2026-12-17":
        ask(
            "law",
            ["Obtain national rules for the transaction date.", "核实交易日有效的国家规则。"],
            [
                "The selected national snapshot cannot establish earlier law.",
                "所选国家规则快照不能确认早期法律。",
            ],
            "cfius" if result["eu"] is None else "de56",
        )
    if result["eu"] is None:
        if result["filing"] == "required":
            ask(
                "declaration",
                ["Check the mandatory filing route and deadline.", "核实强制申报方式和期限。"],
                [
                    "Confirm the trigger, any exceptions and when completion is proposed.",
                    "确认触发条件、例外及拟交割日期。",
                ],
                "cfius",
            )
        ask(
            "tid",
            [
                "Verify TID activities, technology classifications and license exceptions.",
                "核实 TID 业务、技术分类与许可例外。",
            ],
            [
                "These affect the declaration test. Sector alone is insufficient.",
                "这些因素影响申报判断，仅凭所属行业无法认定。",
            ],
            "cfius",
            "identity",
        )
    else:
        if result["eu"] == "unknown":
            ask(
                "transition",
                ["Confirm screening status on 17 January 2028.", "核实 2028 年 1 月 17 日的审查状态。"],
                ["This determines which EU framework applies.", "该状态决定适用的欧盟框架。"],
                "eu26",
            )
        ask(
            "activity",
            ["Verify §55a activity and attributed voting rights.", "核实第 55a 条业务范围及归属表决权。"],
            ["They determine the selected German notification test.", "两者决定所选德国申报条件是否适用。"],
            "de55a",
            "de56",
            "business",
        )
    ask(
        "controller",
        ["Trace the buyer to its ultimate controller.", "核实买方最终控制人。"],
        [
            "Confirm voting agreements, intermediate companies and state interests.",
            "核对一致行动安排、中间公司与政府权益。",
        ],
        "cfius" if result["eu"] is None else "de56",
    )
    if "ebitda" not in result["money"] and result["control"] == "yes":
        ask(
            "earnings",
            ["Obtain comparable EBITDA.", "获取可比 EBITDA。"],
            ["The consolidated leverage limit depends on it.", "合并杠杆上限取决于该指标。"],
            "accounts",
        )
    if not contract["support"] or "exception" in contract["missing"]:
        ask(
            "agreement",
            contract["reason"],
            ["No reliable consent conclusion.", "尚无可靠的同意条款结论。"],
            contract["source"],
        )
    elif result["control"] == "yes" and not contract["missing"]:
        ask(
            "consent",
            ["Verify consent before a transfer of control.", "核实转让控制权所需的同意。"],
            ["A review cannot replace written consent.", "审阅不能代替书面同意。"],
            "contract",
        )
    if terms["risk"] == "cautious":
        ask(
            "cash",
            ["Check restrictions on usable cash.", "核实可用现金限制。"],
            [
                "One treasury confirmation can change the equity bridge.",
                "财务部门确认一次即可检验权益价值估算。",
            ],
            "accounts",
            mandatory=False,
        )
    else:
        ask(
            "fit",
            ["Check product overlap with the buyer.", "核对与买方产品的重叠。"],
            [
                "Test the capability gap with product lists before a detailed integration study.",
                "先用产品清单验证能力缺口，再考虑深入整合研究。",
            ],
            "business" if result["eu"] else "identity",
            mandatory=False,
        )
    return questions


def _screen(result, contract):
    filing, internal = result["filing"], result["internal"]
    regulatory = filing
    if result["covered"] == "conflict" or (result["covered"] == "unknown" and filing == "outside"):
        regulatory = result["covered"]
    if result["eu"] == "unknown":
        regulatory = "unknown"
    consent = "unknown"
    if contract["support"] and not contract["missing"]:
        if result["control"] == "no":
            consent = "outside"
        elif result["control"] == "yes" and contract["status"] == "reviewed":
            # A review never itself meets a contract condition.
            consent = "required"
    obligations = (regulatory, consent)
    params = dict(complete=True, current=contract["status"] != "stale", internal=internal)
    conditional = tuple("satisfied" if item == "required" else item for item in obligations)
    return dict(
        filing=filing,
        covered=result["covered"],
        eu=result["eu"],
        internal=internal,
        consent=consent,
        passes=passes_assessment(**params, obligations=obligations),
        conditional=passes_assessment(**params, obligations=conditional),
        assessment=dict(**params, obligations=list(obligations)),
    )


def _rows(result, screen, terms, sources, contract):
    rows = []

    def add(key, title, status, detail, *refs):
        rows.append(
            dict(
                id=key,
                title=title,
                status=status,
                detail=detail,
                sources=list(refs),
                pins=[sources[ref]["pin"] for ref in refs],
            )
        )

    votes = terms["pre"] + "% → " + terms["votes"] + "%"
    if screen["eu"] is None:
        add(
            "scope",
            ["CFIUS coverage", "CFIUS 审查范围"],
            STATUS[screen["covered"]],
            [
                f"{votes}. Test foreign control, or a non-control investment with specified rights in an unaffiliated TID business.",
                f"{votes}。检验外国控制权，或对非关联 TID 企业的非控制性投资所附特定权利。",
            ],
            "cfius",
            "usc",
            "identity",
        )
        matched = set(result["trace"]["joined"])
        state = (
            "The assumed state interest reaches the threshold."
            if "us_state" in matched
            else "Check the government ownership chain."
        )
        tech = (
            "The technology test also matters."
            if "us_tech" in matched
            else "Verify the separate technology test."
        )
        state_zh = "假设政府权益达到门槛。" if "us_state" in matched else "需核实政府持股链。"
        tech_zh = "同时触发技术条件。" if "us_tech" in matched else "另行核实技术条件。"
        add(
            "filing",
            ["Mandatory declaration", "强制申报"],
            STATUS[screen["filing"]],
            [
                f"Target {terms['votes']}% (threshold 25%), state {terms['government']}% (49%). {state} {tech} Check exceptions and timing.",
                f"目标表决权 {terms['votes']}%（门槛 25%），政府持股 {terms['government']}%（49%）。{state_zh}{tech_zh}请核实例外与期限。",
            ],
            "cfius",
        )
    else:
        add(
            "framework",
            ["EU framework", "欧盟框架"],
            EU[screen["eu"]],
            [
                f"{terms['date']}. Article 30 preserves certain existing FDI cases. National review remains separate.",
                f"{terms['date']}。第 30 条保留部分既有直接投资案件。成员国审查需单独判断。",
            ],
            "eu26",
            "eu19",
        )
        add(
            "filing",
            ["German filing", "德国申报"],
            STATUS[screen["filing"]],
            [
                f"{votes}. For the selected semiconductor category test 20% initially, then 25%, 40%, 50% and 75%. Check prompt reporting at signing and closing restrictions.",
                f"{votes}。所选半导体类别首次门槛为 20%，增持门槛为 25%、40%、50% 和 75%。核实签约后及时申报及交割限制。",
            ],
            "de56",
            "de55a",
            "de15",
            "business",
        )
        add(
            "scope",
            ["Control and voting agreements", "控制权及投票约定"],
            STATUS[screen["covered"]],
            [
                "Additional control rights may warrant review below the voting threshold. They do not alone establish the selected notification.",
                "未达表决权门槛时，额外控制权仍可能需要审查。仅凭此项不能确定本项申报义务。",
            ],
            "de55",
            "de56",
            "de55a",
        )
    consent = screen["consent"]
    consent_detail = {
        "outside": [
            "The scenario assumes no transfer of control. Test the power actually acquired.",
            "本情景假设不转让控制权。请核实实际取得的权力。",
        ],
        "required": [
            "The reviewed hypothetical terms require written consent. None is recorded.",
            "审阅后的假设条款要求书面同意，尚无已获同意的记录。",
        ],
    }.get(consent, contract["reason"])
    add(
        "consent",
        ["Hypothetical consent", "假设同意条款"],
        STATUS[consent],
        consent_detail,
        contract["source"],
        *(["original"] if "original" in sources else []),
    )
    unresolved = [key for key in POLICY if result["trace"]["outcomes"][key] != "MATCH"]
    detail = [
        "The illustrative reserve, funding, equity and leverage tests pass.",
        "示例现金储备、融资、权益与杠杆测试均通过。",
    ]
    if result["money"]["equity_value"] <= 0:
        detail = [
            "The bridge gives a nonpositive equity value. Recheck the price and liabilities.",
            "估算的权益价值非正，请核对价格与负债。",
        ]
    elif unresolved:
        detail = [
            "Check " + ", ".join(LABELS[key][0] for key in unresolved) + ".",
            "需核实" + "、".join(LABELS[key][1] for key in unresolved) + "。",
        ]
    add(
        "funds",
        ["Buyer limits", "买方限制"],
        ["Outside mandate", "超出示例限制"]
        if screen["internal"] == "required"
        else STATUS[screen["internal"]],
        detail,
        "mandate",
        "accounts",
    )
    add(
        "assessment",
        ["Selected conditions", "所选条件"],
        ["Model passes", "模型通过"] if screen["passes"] else ["Open", "未满足"],
        (
            [
                "Would pass assuming every identified requirement is met. No approval recorded.",
                "假设既知要求均已满足时可通过。未记录任何批准。",
            ]
            if screen["conditional"] and not screen["passes"]
            else ["No clearance. Unmodeled obligations remain open.", "未获得许可，未建模的义务仍待核实。"]
        ),
        "mandate",
        "cfius" if screen["eu"] is None else "de15",
        *(["contract"] if "contract" in sources else []),
    )
    return rows


def compare(program: Program, pack: dict, terms: dict, reviews: dict) -> dict:
    targets = []
    scope = dict(organization_id=program.plan.organization_id, workspace_id=program.plan.workspace_id)
    for issuer in discover(pack, terms):
        entity = issuer["id"]
        result = evaluate(program, issuer, terms)
        contract, contracts = room_evidence(
            pack["room"], entity, terms["version"], as_of=terms["date"], **scope
        )
        previous = reviews.get(entity)
        if previous and previous["basis"] == contract["basis"] and contract["can_review"]:
            contract["review"] = previous
            if previous["rating"] != "open" and previous["answer"] == "required":
                contract.update(
                    status="reviewed",
                    adequacy="reviewed",
                    reason=["Review recorded for these clauses.", "已记录针对这些条款的审阅。"],
                )
            else:
                contract["reason"] = [
                    "The reviewer left the consent question open.",
                    "审阅人尚未确认同意条件。",
                ]
        elif previous:
            contract.update(status="stale", previous=previous, affected=["consent", "timing", "integration"])
        sources = {**contracts, **result["sources"]}
        ids = (
            ("usc", "cfius")
            if issuer["country"] == "US"
            else ("eu19", "eu26", "de55", "de55a", "de56", "de15")
        )
        sources.update({ref: program.sources[ref] for ref in (*ids, "mandate")})
        screen = _screen(result, contract)
        verdict = (
            ["Outside mandate", "超出示例限制"]
            if screen["internal"] == "required"
            else ["Evidence conflict", "证据冲突"]
            if screen["filing"] == "conflict"
            else ["Filing review", "需核实申报"]
            if screen["filing"] == "required"
            else ["Provisionally in scope", "初步符合条件"]
            if screen["passes"]
            else ["Evidence incomplete", "证据不足"]
        )
        facts, finance = _financials(issuer, result)
        counts = contract["coverage"]
        targets.append(
            dict(
                id=entity,
                name=issuer["name"],
                country=issuer["country"],
                identity=issuer["identifier"],
                period=issuer["period"],
                sector=["Semiconductors", "半导体"],
                revenue=facts[0]["value"],
                summary=[
                    f"Assumed purchase from {terms['pre']}% to {terms['votes']}% on {terms['date']}. Verify ownership, classification and exceptions.",
                    f"假设于 {terms['date']} 从 {terms['pre']}% 增持至 {terms['votes']}%。需核实所有权、业务分类和例外。",
                ],
                verdict=verdict,
                screen=screen,
                finance=finance,
                facts=facts,
                contract=contract,
                questions=_questions(result, contract, terms),
                rows=_rows(result, screen, terms, sources, contract),
                sources=list(sources.values()),
                trace=result["trace"],
                coverage=[
                    f"Room gaps · {counts['inaccessible']} inaccessible file, {counts['unreadable_pages']} unreadable page, {counts['ambiguous']} ambiguous route. Tax, sanctions, competition, exports, IP and ESG unassessed.",
                    f"资料室中有 {counts['inaccessible']} 份文件无法访问，{counts['unreadable_pages']} 页无法读取，{counts['ambiguous']} 份分类存疑。未评估税务、制裁、竞争、出口、知识产权和 ESG。",
                ],
            )
        )
    return dict(
        admission="UNADMITTED_DEVELOPMENT_SCENARIO",
        terms=terms,
        controls=pack["controls"],
        targets=targets,
        pack=PACK,
        plan=program.plan.plan_hash,
        assumptions=[
            "Hypothetical share purchase by a non-excepted, non-EU foreign corporation. Assume an unaffiliated buyer, no prior control, vote pooling, fund, air carrier or filing exception. Votes equal economic interests. Model each currency separately.",
            "假设由非例外国的非欧盟外国公司收购股份。买方无关联关系，无既有控制权、共同投票、基金、航空承运人或申报例外情形。表决权与经济权益相同。按各报告币种单独建模。",
        ],
        limits=[
            "Development scenarios using pinned texts. Future dates assume unchanged national rules. No clearance or execution. Other jurisdictions and post-close duties require review.",
            "开发环境情景采用固定版本。未来日期假设各国规则不变。未授予许可或执行交易。其他法域及交割后义务需另行核实。",
        ],
        assurance=[
            "The Lean check covers the equity slice and selected conditions only. It assumes correct scope and inputs. Unknowns cannot pass. No real closing is authorized.",
            "Lean 检查仅覆盖权益范围和所选条件，前提是范围和输入正确。未决条件不能通过，亦不授权实际交割。",
        ],
    )

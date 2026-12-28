"""Versioned DEVELOPMENT advisory profile for the signed Tender review owner.

The built-in regulation and the user's literal screening table have separate
identities, predicates and effects. Neither becomes an institutional activation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from gzip import decompress
from hashlib import sha256
from pathlib import Path
import re

from contracts.evidence_location import SourceIdentity
from contracts.normative_semantics import NormativeSemanticCandidateSetV1, RuleFrameV1
from contracts.ontology_validation import CompiledRulePlanV1
from eos.artifact_hashing import content_hash
from semantier.knowledge_feature_packs.canonical_source_ir_native_adapter import (
    adapt_docx_bytes,
    adapt_pdf_bytes,
)
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref
from semantier.knowledge_feature_packs.evidence_selector_builder import (
    build_evidence_selector,
    evidence_ref_for_block,
)
from services.deterministic_rule_evaluator import DeterministicRuleEvaluator
from services.ontology_rule_plan_compiler import OntologyRulePlanCompiler
from services.tender_dev_preview_service import TenderDevPreviewService
from services.tender_pack_docx import read_policy

_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "plugins/tender_journey/law/bidding-regulation-2019.pdf.gz"
)
_REGULATION = "sha256:2c26c13ca4efe6758e0a72c606e3b336aedb1ae6651d9bd53bbcea5af494645e"
_RELEASE = "cn-tender-regulation-32.2:2019:development:v1"
_PROFILE = "tender-advisory-screening:1"
NOTICE = "DEVELOPMENT / NOT LEGALLY CERTIFIED"


def digest(value):
    return "sha256:" + (
        sha256(value).hexdigest() if isinstance(value, bytes) else content_hash(value)
    )


@lru_cache(maxsize=1)
def _statute(data):
    if digest(data) != _REGULATION:
        raise ValueError("LAW_UNAVAILABLE")
    doc = adapt_pdf_bytes(data, source_identity_ref="source:" + _REGULATION)
    page = doc.blocks[9]
    origin = page.content.index("第三十二条")
    match = re.search(r"合\s*同\s*履\s*行\s*无\s*关[；;]", page.content[origin:])
    if not match:
        raise ValueError("LAW_UNAVAILABLE")
    return doc, page, page.content[origin : origin + match.end()]


def _read_law():
    try:
        return _statute(decompress(_SOURCE.read_bytes()))
    except (OSError, EOFError, ValueError, IndexError) as exc:
        raise ValueError("LAW_UNAVAILABLE") from exc


def law_source():
    _, _, quote = _read_law()
    return dict(
        release=_RELEASE,
        title="中华人民共和国招标投标法实施条例",
        edition="2019 年第三次修订",
        effective="2019-03-02",
        scope="第三十二条第（二）项 · 与履约无关的资格条件（成立年限、注册地、资本门槛）",
        url="https://xzfg.moj.gov.cn/law/download?LawID=339&t=1732243963594&type=pdf#page=10",
        hash=_REGULATION,
        articles=[
            dict(id="article-32-2", label="第三十二条第（二）项 · 第 10 页", text=quote)
        ],
    )


def _evidence(scope, file, document, selections, instant):
    """Resolve the exact native occurrence before compiling even a screening cue."""
    identity = SourceIdentity(
        schemaVersion="semantier.source_identity.v1",
        sourceIdentityRef=document.source_identity_ref,
        organizationId=scope["organization_id"],
        workspaceId=scope["workspace_id"],
        mediaType=document.source_map.mappings[0].source_locators[0].media_type,
        sourceHash=file["hash"],
        originalName=file["name"],
        artifactRef=file["ref"],
        sourceVersion=file["version"],
        supersedesSourceIdentityRef=None,
        createdAt=instant,
    )
    evidence = {}
    for key, (block, quote) in selections.items():
        if not quote or block.content.count(quote) != 1:
            raise ValueError("SOURCE_UNRESOLVED")
        selector = build_evidence_selector(document, block)
        if quote != block.content:
            selector = selector.model_copy(
                update={"exact_quote": quote, "normalized_quote": quote}
            )
        ref = evidence_ref_for_block(
            document,
            block,
            source_identity=identity,
            created_at=instant,
            selector=selector,
        )
        actual = resolve_evidence_ref(ref, document, selector_hash=ref.selector_hash)
        if (
            actual.status != "exact"
            or actual.representation_hash != file["hash"]
            or actual.matched_text != quote
        ):
            raise ValueError("SOURCE_UNRESOLVED")
        evidence[key] = ref
    return evidence


def _compile(scope, source, document, selections, rules, role, instant):
    evidence = _evidence(scope, source, document, selections, instant)
    frames = []
    for rule in sorted(rules, key=lambda r: r["id"]):
        ref = evidence[rule["article"] or rule["cell"]]
        rule["evidence"] = ref.evidence_ref
        refs = (ref.evidence_ref,)
        is_law = role == "law"
        required = (
            ["law.applies", "law.qualification_barrier", "law.unrelated"]
            if is_law
            else ["screen." + rule["cell"]]
        )
        rule["facts"] = required
        frame = dict(
            frame_id=rule["id"],
            frame_kind="rule",
            display_name=rule["title"],
            evidence_refs=refs,
            source_region_refs=(ref.selector.source_element_ref,),
            epistemic_status="FOUND",
            modality="prohibition" if is_law else "obligation",
            actor_ref="actor:tenderer" if is_law else "actor:reviewer",
            object_ref="qualification:unrelated"
            if is_law
            else "screen:" + rule["cell"],
            conditions=[
                dict(
                    predicate_id=rule["id"] + ":" + fact,
                    fact_ref=fact,
                    operator="EQ",
                    expected_value=True,
                    evidence_refs=refs,
                )
                for fact in required
            ],
            consequence="提出与履约无关的条件风险"
            if is_law
            else "核实该政策提示及上下文",
            exception_refs=(),
            scope_refs=(),
            qualification_refs=(),
            temporal_condition_refs=(),
            precedence_refs=(),
        )
        frames.append(RuleFrameV1(**frame, frame_hash=digest(frame)))
    identity = digest(document.model_dump(mode="json"))
    body = dict(
        **scope,
        source_identity_ref=document.source_identity_ref,
        source_hash=source["hash"],
        canonical_source_ir_ref="ir:" + identity,
        canonical_source_ir_hash=identity,
        competency_contract_ref="competency:" + role,
        competency_contract_hash=digest([_PROFILE, role]),
        normative_schema_ref="schema:" + role,
        normative_schema_hash=digest([r["facts"] for r in rules]),
        profile_ref="profile:" + _PROFILE,
        profile_hash=digest(_PROFILE),
        compiler_ref="compiler:" + _PROFILE,
        compiler_hash=digest(Path(__file__).read_bytes()),
        prompt_hash=digest("deterministic"),
        provider_ref="provider:semantier",
        model_ref="model:deterministic",
        config_hash=digest([role, source["hash"]]),
        frames=tuple(frames),
        completeness_state="COMPLETE",
        unresolved_slot_refs=(),
        compiled_at=instant,
    )
    binding = digest(
        {
            **body,
            "compiled_at": instant.isoformat(),
            "frames": [f.model_dump(mode="json") for f in frames],
        }
    )
    candidate = NormativeSemanticCandidateSetV1(
        candidate_set_hash=binding, candidate_set_ref="candidate:" + binding, **body
    )
    compiler = OntologyRulePlanCompiler(
        compiler_ref=body["compiler_ref"], compiler_hash=body["compiler_hash"]
    )
    plan = compiler.compile(
        candidate=candidate,
        validation_contract_ref="validation:" + _PROFILE,
        validation_contract_hash=digest([_PROFILE, source["hash"], rules]),
        competency_refs=("cq:" + role,),
        compiled_at=instant,
    )
    if len(plan.rules) != len(rules) or {r.rule_id for r in plan.rules} != {
        r["id"] for r in rules
    }:
        raise ValueError("INCOMPLETE_PACK")
    return dict(
        role=role,
        plan=plan.model_dump(mode="json"),
        candidate=candidate.model_dump(mode="json"),
        evidence={
            k: v.model_dump(mode="json", by_alias=True) for k, v in evidence.items()
        },
    )


def compile_standard(*, scope, policy, source, name, version, law):
    file = policy["file"]
    if (
        not name.strip()
        or file["workspace"] != scope["workspace_id"]
        or file["tenant"] != scope["organization_id"]
        or file["hash"] != digest(source)
        or read_policy(source)["cells"] != policy["cells"]
    ):
        raise ValueError("INVALID_POLICY")
    instant = datetime.now(timezone.utc)
    plans = []
    rules = []
    statute = None
    if law is not None:
        statute = law_source()
        if law != statute["release"]:
            raise ValueError("LAW_UNAVAILABLE")
        doc, page, quote = _read_law()
        rule = dict(
            id="law:qualification",
            title=statute["articles"][0]["label"],
            article=statute["articles"][0]["id"],
            cell=None,
        )
        rulefile = dict(
            name=statute["title"] + ".pdf",
            hash=_REGULATION,
            ref=law,
            version=statute["edition"],
        )
        plans.append(
            _compile(
                scope,
                rulefile,
                doc,
                {rule["article"]: (page, quote)},
                [rule],
                "law",
                instant,
            )
        )
        rules.append(rule)
    doc = adapt_docx_bytes(source, source_identity_ref=file["ref"])
    blocks = {item.block_id: item for item in doc.blocks}
    locators = {}
    for mapping in doc.source_map.mappings:
        path = mapping.source_locators[0].ordinal_path
        if len(path) == 7 and path[1::2] == ["table", "row", "cell"]:
            locators[tuple(path[2::2])] = blocks[mapping.block_ids[0]]
    selected = {}
    checks = []
    for cell in policy["cells"]:
        block = locators.get((cell["table"], cell["row"], cell["column"]))
        if block is None:
            raise ValueError("SOURCE_UNRESOLVED")
        selected[cell["id"]] = (block, cell["text"])
        checks.append(
            dict(
                id="screen:" + cell["id"],
                title=cell["scenario"],
                article=None,
                cell=cell["id"],
            )
        )
    plans.append(
        _compile(scope, file, doc, selected, checks, "screening_reference", instant)
    )
    rules.extend(checks)
    body = dict(
        name=name.strip(),
        version=version,
        law=statute,
        policy={**policy, "role": "screening_reference"},
        plans=plans,
        rules=rules,
        profile=_PROFILE,
        compatibility="UNKNOWN",
        compiled=instant.isoformat(),
        limitations=[
            NOTICE,
            "敏感词仅作筛查，未获机构采纳。汇总重复提示合并，未建立的法规映射和政策效力保持未知。",
            "仅检查所列条件和政策提示。特殊依据及适用制度须经核实。"
            if law
            else "仅政策筛查，缺少法规依据。",
        ],
    )
    return {**body, "id": "pack:" + digest(body)}


def verify_standard(pack):
    if (
        not pack.get("rules")
        or pack.get("profile") != _PROFILE
        or pack["id"] != "pack:" + digest({k: v for k, v in pack.items() if k != "id"})
    ):
        raise ValueError("PACK_INTEGRITY")
    if pack["law"] is not None and pack["law"] != law_source():
        raise ValueError("LAW_UNAVAILABLE")


def evaluate(bundle, facts, refs, instant):
    """Run the full, frozen plan through the same typed epoch and deterministic owner as Tender DEV."""
    plan = CompiledRulePlanV1.model_validate(bundle["plan"])
    candidate = NormativeSemanticCandidateSetV1.model_validate(bundle["candidate"])
    epoch, observed = TenderDevPreviewService._evaluation_inputs(
        plan=plan,
        candidate=candidate,
        facts=facts,
        target_refs=tuple(refs),
        evaluated_at=instant,
        event_ref="review:" + digest([refs, facts]),
    )
    result = DeterministicRuleEvaluator().evaluate_rules(
        plan=plan,
        execution_epoch=epoch,
        observed_facts=observed,
        target_evidence_refs=tuple(refs),
        evaluated_at=instant,
    )
    return {item.rule_id: item.outcome for item in result.rule_evaluations}, digest(
        result.model_dump(mode="json")
    )

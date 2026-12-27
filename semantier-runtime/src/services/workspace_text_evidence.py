"""Project an immutable Workspace UTF-8 preparation without parsing it again."""

from __future__ import annotations

import csv
from hashlib import sha256
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from contracts.evidence_location import EvidenceRef, ResolvedLocation
from contracts.ontology_building import ArtifactPinV1
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref
from semantier.knowledge_feature_packs.evidence_selector_builder import (
    build_evidence_selector,
    evidence_ref_for_block,
    evidence_ref_pin,
)

if TYPE_CHECKING:
    from agents.auth_session import RequestContext
    from services.workspace_artifact_preparation_service import WorkspaceArtifactPreparationService


class TextSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    canonical_source_ir_pin: ArtifactPinV1 | None = None
    start: int = Field(default=0, strict=True, ge=0)
    end: int | None = Field(default=None, strict=True, gt=0)
    evidence_ref: str | None = None


class TextPassage(BaseModel):
    reference: EvidenceRef = Field(exclude=True)
    selection: TextSelection
    original_name: str
    location: ResolvedLocation
    quote_hash: str


def read_text_evidence(
    owner: WorkspaceArtifactPreparationService, ctx: RequestContext, selection: TextSelection
) -> TextPassage:
    preparation, (identity, document) = owner.resolve_prepared_design_source(
        ctx=ctx, artifact_pin=selection.artifact_pin, preparation_pin=selection.preparation_pin
    )
    ir = preparation.canonical_source_ir_pin
    if (
        ir is None
        or selection.canonical_source_ir_pin not in (None, ir)
        or (identity.organization_id, identity.workspace_id) != (ctx.organization_id, ctx.workspace_id)
    ):
        raise ValueError("ARTIFACT_PIN_MISMATCH")
    if identity.media_type != "text/plain" or len(document.blocks) != 1:
        raise ValueError("UNSUPPORTED_SOURCE_PREPARATION")
    block = document.blocks[0]
    text = block.content
    if not isinstance(text, str) or "sha256:" + sha256(text.encode()).hexdigest() != identity.source_hash:
        raise ValueError("ARTIFACT_HASH_MISMATCH")
    start, end = selection.start, selection.end or len(text)
    if not start < end <= len(text):
        raise ValueError("ARTIFACT_PIN_MISMATCH")
    quote = text[start:end]
    selector = build_evidence_selector(document, block).model_copy(
        update={
            "exact_quote": quote,
            "normalized_quote": " ".join(quote.split()).casefold(),
            "structural_path": ["document", str(start), str(end)],
        }
    )
    ref = evidence_ref_for_block(
        document, block, source_identity=identity, selector=selector, created_at=identity.created_at
    )
    ref.provenance.update(
        start_offset=start,
        end_offset=end,
        canonical_source_ir_ref=ir.artifact_ref,
        canonical_source_ir_hash=ir.artifact_hash,
    )
    evidence_ref_pin(ref)
    if selection.evidence_ref not in (None, ref.evidence_ref):
        raise ValueError("ARTIFACT_PIN_MISMATCH")
    location = resolve_evidence_ref(ref, document, artifact_ref=selection.artifact_pin.artifact_ref)
    if (
        location.status != "exact"
        or location.matched_text != quote
        or location.representation_hash != identity.source_hash
    ):
        raise ValueError("ARTIFACT_PIN_MISMATCH")
    return TextPassage(
        reference=ref,
        selection=selection.model_copy(
            update={
                "canonical_source_ir_pin": ir,
                "end": end,
                "evidence_ref": ref.evidence_ref,
            }
        ),
        original_name=identity.original_name,
        location=location,
        quote_hash="sha256:" + sha256(quote.encode()).hexdigest(),
    )


class TextPreview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    question: str = Field(min_length=1, max_length=12000)
    selections: tuple[TextSelection, ...] = Field(min_length=1, max_length=32)


def selected_passages(
    owner: WorkspaceArtifactPreparationService, ctx: RequestContext, preview: TextPreview
) -> tuple[TextPassage, ...]:
    """Only exact complete originals may be selected for a decision."""
    if not preview.question.strip() or preview.question.lstrip().startswith("/"):
        raise ValueError("ARTIFACT_PIN_MISMATCH")
    selected = []
    seen = set()
    size = 0
    for item in preview.selections:
        if (
            item.artifact_pin in seen
            or item.canonical_source_ir_pin is None
            or item.start != 0
            or item.end is not None
            or item.evidence_ref is not None
        ):
            raise ValueError("ARTIFACT_PIN_MISMATCH")
        seen.add(item.artifact_pin)
        passage = read_text_evidence(owner, ctx, item)
        size += len(passage.reference.selector.exact_quote.encode())
        if size > 256000:
            raise ValueError("INVALID_BYTE_LENGTH")
        selected.append(passage)
    return tuple(selected)


class TextBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str = Field(min_length=1, max_length=200)
    account_id: str = Field(min_length=1)
    capability_revision: str = Field(min_length=1)
    user_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    selections: tuple[TextSelection, ...] = Field(min_length=1, max_length=32)


class OptionCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence: str = Field(min_length=1)
    quote: str | None = Field(default=None, min_length=1, max_length=4096)
    line: int | None = Field(default=None, strict=True)


class AdvisoryOption(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    tradeoff: str = Field(min_length=1)
    citations: list[OptionCitation] = Field(max_length=32)


class CriterionAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    criterion: str = Field(min_length=1)
    verdict: Literal["met", "missed", "unknown", "conflicting"]
    fact: str = Field(min_length=1)


class TextAdvice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recommendation: str = Field(min_length=1)
    next_step: str = Field(min_length=1)
    options: list[AdvisoryOption] = Field(max_length=16)
    uncertainties: list[str]
    assessment: list[CriterionAssessment] | None = Field(default=None, max_length=64)
    lesson: str | None = Field(default=None, min_length=1)
    exception: str | None = Field(default=None, min_length=1)


def _lines(text: str):
    start = 0
    for raw in text.split("\n"):
        yield start, raw.removesuffix("\r")
        start += len(raw) + 1


def _link(evidence: str, start: int, quote: str) -> dict:
    return dict(evidence=evidence, quote=quote, start=start, end=start + len(quote))


def _citation(claim: OptionCitation, text: str, lines: list[tuple[int, str]]) -> dict | None:
    # Lines are one-based within one immutable evidence revision. A supplied
    # quotation must still agree, including case and whitespace.
    base = 0
    if claim.line is not None:
        if not 1 <= claim.line <= len(lines):
            return None
        base, text = lines[claim.line - 1]
    quote = claim.quote if claim.quote is not None else (text if claim.line else "")
    if not quote.strip() or len(quote) > 4096:
        return None
    start = text.find(quote)
    if start < 0 or text.find(quote, start + 1) >= 0:
        return None
    return _link(claim.evidence, base + start, quote)


def _findings(proposed, originals):
    """Compare only explicit equality records. Free prose remains a proposal."""
    missing = {"", "unknown", "n/a", "not recorded", "not observed", "missing", "unavailable"}
    groups = {a.criterion: [] for a in proposed or ()}
    for ref, lines in originals.items():
        if lines[0][1].strip() != "criterion,required,observed":
            continue
        for start, raw in lines[1:]:
            if not raw.strip():
                continue
            try:
                criterion, required, observed = (v.strip() for v in next(csv.reader([raw], strict=True)))
            except (csv.Error, ValueError, StopIteration):
                # A broken record could contradict any other observation.
                return [dict(criterion="Observation records", verdict="unknown",
                             fact="Correct the malformed CSV row before comparing results.",
                             links=[_link(ref, start, raw)])]
            groups.setdefault(criterion, []).append((required, observed, _link(ref, start, raw)))
    findings = []
    for criterion, records in groups.items():
        targets = {r for r, _, _ in records}
        values = {v for _, v, _ in records if v.casefold() not in missing}
        if len(targets) > 1 or len(values) > 1:
            verdict, fact = "conflicting", "Reconcile the different targets or observations."
        elif not criterion or not targets or any(t.casefold() in missing for t in targets) or not values:
            verdict, fact = "unknown", "Supply a named criterion, its required value and a direct observation."
        else:
            target, actual = next(iter(targets)), next(iter(values))
            verdict = "met" if actual == target else "missed"
            fact = f"Required “{target}” · observed “{actual}”"
        findings.append(dict(criterion=criterion, verdict=verdict, fact=fact,
                             links=[link for _, _, link in records]))
    return findings


def project_advice(answer: str, passages: dict[str, TextPassage]) -> dict | None:
    """Keep the answer immutable and project citation integrity separately from support."""
    from pydantic import ValidationError

    try:
        advice = TextAdvice.model_validate_json(answer)
    except ValidationError:
        return None
    texts = {ref: passage.location.matched_text for ref, passage in passages.items()}
    lines = {ref: list(_lines(text)) for ref, text in texts.items()}
    options = []
    for option in advice.options:
        links = []
        for claim in option.citations:
            if claim.evidence in texts:
                link = _citation(claim, texts[claim.evidence], lines[claim.evidence])
                if link:
                    links.append(link)
        options.append(dict(
            name=option.name, tradeoff=option.tradeoff, links=links,
            incomplete=not links or len(links) != len(option.citations),
            support="verbatim" if any(option.tradeoff == link["quote"] for link in links) else "review",
        ))
    return {**advice.model_dump(exclude={"options"}, exclude_none=True), "options": options,
            "findings": _findings(advice.assessment, lines)}

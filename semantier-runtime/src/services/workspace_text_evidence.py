"""Project an immutable Workspace UTF-8 preparation without parsing it again."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING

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
    quote: str = Field(min_length=1, max_length=4096)


class AdvisoryOption(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    tradeoff: str = Field(min_length=1)
    citations: list[OptionCitation] = Field(max_length=32)


class TextAdvice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recommendation: str = Field(min_length=1)
    next_step: str = Field(min_length=1)
    options: list[AdvisoryOption] = Field(max_length=16)
    uncertainties: list[str]


def project_advice(answer: str, passages: dict[str, TextPassage]) -> dict | None:
    """Pin only unambiguous verbatim spans. Preserve unsupported options with a warning."""
    from pydantic import ValidationError

    try:
        advice = TextAdvice.model_validate_json(answer)
    except ValidationError:
        return None
    options = []
    for option in advice.options:
        links = []
        for claim in option.citations:
            passage = passages.get(claim.evidence)
            if passage is None or not claim.quote.strip():
                continue
            text = passage.location.matched_text
            start = text.find(claim.quote)
            if start < 0 or text.find(claim.quote, start + 1) >= 0:
                continue
            links.append(
                dict(evidence=claim.evidence, quote=claim.quote, start=start, end=start + len(claim.quote))
            )
        options.append(
            dict(
                name=option.name,
                tradeoff=option.tradeoff,
                links=links,
                incomplete=not links or len(links) != len(option.citations),
            )
        )
    return dict(
        recommendation=advice.recommendation,
        next_step=advice.next_step,
        uncertainties=advice.uncertainties,
        options=options,
    )

"""Eligibility for an exact prepared provision as a DEV reference."""

from pathlib import Path
import re

from contracts.dev_source_local_schema_eligibility import DevSourceLocalSchemaEligibilityV1
from contracts.evidence_location import EvidenceRef
from contracts.normative_schema import NormativeSchemaContractV1
from eos.artifact_hashing import content_hash
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref
from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_pin
from services.teaching_candidate_scope import require_teaching_scope
from services.uploaded_policy_dev_eligibility import UploadedPolicyDevEligibilityService
from storage.atomic_json_artifact import publish_immutable_json


# The supported native span is one complete article in one block, followed
# by the next article heading. A page ending mid-article cannot qualify.
_ARTICLE_START = re.compile(r"(?m)^[^\S\n]*第[一二三四五六七八九十百千万零〇两0-9]+条")
_SECTION_NUMBERS = "一二三四五六七八九十"
_SECTION_START = re.compile(r"(?m)^([" + _SECTION_NUMBERS + r"])、[^\s\n].*$")


class PublicProvisionDevEligibilityService(UploadedPolicyDevEligibilityService):
    CONTRACT = "public_provision_dev_eligibility.v1"
    PROFILE_SUFFIX = "public_provision_dev_v1"

    def _path(self, digest):
        return self.intents.artifact_root / "public-provision-dev" / (digest.removeprefix("sha256:") + ".json")

    @staticmethod
    def _exact_source_block(identity, document, ref, ir_ref):
        evidence_ref_pin(ref)
        if (ref.organization_id, ref.workspace_id, ref.source_identity_ref) != (
            identity.organization_id, identity.workspace_id, identity.source_identity_ref
        ):
            raise ValueError("DEV_PUBLIC_PROVISION_SCOPE_MISMATCH")
        resolved = resolve_evidence_ref(ref, document, artifact_ref=ir_ref, selector_hash=ref.selector_hash)
        block = next((item for item in document.blocks if item.block_id == ref.provenance.get("source_block_id")), None)
        if resolved.status != "exact" or block is None or not isinstance(block.content, str):
            raise ValueError("DEV_PUBLIC_PROVISION_EXACT_SOURCE_REQUIRED")
        return block.content

    @classmethod
    def _complete_provision(cls, identity, document, ref, ir_ref):
        text = cls._exact_source_block(identity, document, ref, ir_ref)
        starts = [match.start() for match in _ARTICLE_START.finditer(text)]
        quote = ref.selector.exact_quote
        if not quote or sum(text[left:right].strip() == quote for left, right in zip(starts, starts[1:])) != 1:
            raise ValueError("DEV_PUBLIC_PROVISION_COMPLETE_ARTICLE_REQUIRED")
        return quote

    def _reviewed_source(self, identity, document, evidence_ref, ir_ref):
        ref = EvidenceRef.model_validate(evidence_ref)
        return (ref,), self._complete_provision(identity, document, ref, ir_ref)

    def qualify(self, *, context, graph_intent_ref, graph_intent_hash, profile_ref,
                evidence_ref, dimension_coverage, author_ref, rationale, produced_at):
        require_teaching_scope(context, organization_id=self.intents.organization_id,
                               workspace_id=self.intents.workspace_id)
        brief = self.intents.get(graph_intent_ref, graph_intent_hash=graph_intent_hash)
        self.intents.require_compiler_eligible(brief.graph_intent_id)
        binding = brief.source_binding
        identity, document = self.intents.resolve_evidence_source(
            source_identity_ref=binding.source_identity_ref, canonical_source_ir_ref=binding.canonical_source_ir_ref,
            canonical_source_ir_hash=binding.canonical_source_ir_hash)
        self.intents.source_registry._verify_source_artifact(identity)
        refs, quote = self._reviewed_source(identity, document, evidence_ref, binding.canonical_source_ir_ref)
        if set(dimension_coverage) != set(NormativeSchemaContractV1.REQUIRED_DIMENSIONS):
            raise ValueError("DEV_PUBLIC_PROVISION_MATERIAL_COVERAGE_REQUIRED")
        for row in dimension_coverage.values():
            if (set(row) != {"state", "quote", "rationale"} or row["state"] not in {"FOUND", "NONE_EVIDENCED"}
                or not row["quote"] or row["quote"] not in quote or not row["rationale"].strip()
                or (row["state"] == "NONE_EVIDENCED" and row["quote"] != quote)):
                raise ValueError("DEV_PUBLIC_PROVISION_COVERAGE_MISMATCH")
        profile = self.registry.profile_payload(profile_ref)
        profile.update(profile_id=profile_ref + "." + self.PROFILE_SUFFIX,
                       eligibility_contract=self.CONTRACT, development_only=True)
        owner_hash = "sha256:" + content_hash(Path(__file__).read_text())
        record = DevSourceLocalSchemaEligibilityV1.create(dict(
            schema_version="dev_source_local_schema_eligibility.v1", state="DEV_ELIGIBLE",
            development_only=True, independent_legal_review=False, grants_w1_acceptance=False,
            establishes_legal_authority=False, grants_release_admission=False, author_ref=author_ref,
            operator_ref="user:" + context.user_id, reviewer_kind="delegated_ai", rationale=rationale,
            produced_at=produced_at, pins=dict(eligibility_contract=self.CONTRACT,
                source_authority="UNREGISTERED_DEV_REFERENCE", source_version=identity.source_version,
                proposal_graph_intent_ref=brief.graph_intent_id, proposal_graph_intent_hash=brief.graph_intent_hash,
                proposal_source_binding=binding.as_dict(), proposal_ref=brief.graph_intent_id,
                proposal_hash=brief.graph_intent_hash, complete_provision=quote),
            identity_bridge=dict(occurrences=[dict(proposal_evidence=ref.model_dump(mode="json", by_alias=True))
                                               for ref in refs]),
            coupled_actor_refs=(author_ref, "user:" + context.user_id),
            unresolved_states=dict(legal_registration="NOT_ESTABLISHED", legal_effectivity="UNKNOWN",
                                   independent_legal_review="NOT_ESTABLISHED"),
            profile_successor=profile, profile_successor_hash="sha256:" + content_hash(profile),
            dimension_coverage=dimension_coverage, bridge_owner_hash=owner_hash, bridge_contract_hash=owner_hash,
            owner_hash=owner_hash, contract_hash=owner_hash))
        publish_immutable_json(self._path(record.content_hash), record.model_dump(mode="json"),
                               conflict_error="DEV_PUBLIC_PROVISION_IMMUTABLE_CONFLICT")
        return record


class PublicNoticeSectionDevEligibilityService(PublicProvisionDevEligibilityService):
    CONTRACT = "public_notice_section_dev_eligibility.v1"
    PROFILE_SUFFIX = "public_notice_section_dev_v1"

    @classmethod
    def _complete_provision(cls, identity, document, ref, ir_ref):
        text = cls._exact_source_block(identity, document, ref, ir_ref)
        starts = list(_SECTION_START.finditer(text))
        quote = ref.selector.exact_quote
        matches = [left for left, right in zip(starts, starts[1:])
                   if _SECTION_NUMBERS.index(right[1]) == _SECTION_NUMBERS.index(left[1]) + 1
                   and text[left.start():right.start()].strip() == quote]
        if identity.media_type != "text/html" or len(matches) != 1:
            raise ValueError("DEV_PUBLIC_NOTICE_COMPLETE_SECTION_REQUIRED")
        return quote


class PublicDocumentDevEligibilityService(PublicProvisionDevEligibilityService):
    """A complete prepared public original for a scoped DEV representation."""

    CONTRACT = "public_document_dev_eligibility.v1"
    PROFILE_SUFFIX = "public_document_dev_v1"

    def _reviewed_source(self, identity, document, evidence_ref, ir_ref):
        if not isinstance(evidence_ref, tuple):
            raise ValueError("DEV_PUBLIC_DOCUMENT_EVIDENCE_SEQUENCE_REQUIRED")
        refs = tuple(EvidenceRef.model_validate(ref) for ref in evidence_ref)
        expected = tuple(block.block_id for block in document.blocks if isinstance(block.content, str)
                         and block.content.strip())
        if not expected or tuple(ref.provenance.get("source_block_id") for ref in refs) != expected:
            raise ValueError("DEV_PUBLIC_DOCUMENT_COMPLETE_SOURCE_REQUIRED")
        quotes = [self._exact_source_block(identity, document, ref, ir_ref) for ref in refs]
        if any(ref.selector.exact_quote != quote for ref, quote in zip(refs, quotes, strict=True)):
            raise ValueError("DEV_PUBLIC_DOCUMENT_COMPLETE_SOURCE_REQUIRED")
        return refs, "\n".join(quotes)

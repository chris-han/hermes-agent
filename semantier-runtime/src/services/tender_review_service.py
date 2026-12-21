
from storage.hosted_postgres import sql_query,begin_write,in_transaction
"""Exact source documentary review over the existing workspace owners.

Read/replay/export never invokes parsing, retrieval, inference or activation.
"""
import base64
from pathlib import Path
from datetime import datetime, timezone
import json
import re

from contracts.ontology_building import ArtifactPinV1
from contracts.ontology_workbench_context import LifecycleArtifactBindingSetV1
from contracts.tender_review import (
    TenderReviewRecordCommandV1, TenderReviewReportCommandV1,
    TenderReviewRecordV1, TenderReviewReportV1, TenderReviewReportV2, TenderReviewReportV3,
    TenderCandidateReportCommandV1, GovernedFindingSubjectV1,
    TenderAdmittedAdvisoryResultV1,
)
from eos.artifact_hashing import content_hash, canonical_json
from services.workspace_artifact_service import WorkspaceArtifactService
from services.workspace_artifact_preparation_service import WorkspaceArtifactPreparationService
from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_for_block, build_evidence_selectors
from contracts.evidence_location import EvidenceRef
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref


# Source cues suggest a role for review. They confer no applicability or authority.
_DECISION_INTENT_CUES = (
    ("POTENTIAL_CONSTRAINT", re.compile(r"必须|不得(?!分)|投标无效|应当|\b(?:shall|must)\b", re.IGNORECASE)),
    ("ASSUMPTION", re.compile(r"假设|假定|\bassum(?:e|ed|ption)\b", re.IGNORECASE)),
    ("OBJECTIVE", re.compile(r"价格分|低价优先法|得\s*\d+(?:\.\d+)?\s*分|\bscor(?:e|es|ing)\b", re.IGNORECASE)),
    ("PREFERENCE", re.compile(r"优先选择|优先考虑|倾向于|\bprefer(?:red|ence)?\b", re.IGNORECASE)),
)


def decision_intent_candidates(reference_materials):
    """Project exact citation keys and suggested roles from available prepared design text."""
    candidates = []
    for material in reference_materials:
        if material["access_state"] != "AVAILABLE":
            continue
        for citation in material["provisions"]:
            if citation["preparation_purpose"] != "DESIGN_SOURCE":
                continue
            role = next((role for role, cue in _DECISION_INTENT_CUES if cue.search(citation["exact_quote"])), None)
            if role is not None:
                candidates.append({
                    "preparation_hash": citation["preparation_pin"]["artifact_hash"],
                    "evidence_ref": citation["subject"]["evidence_ref"],
                    "role": role,
                })
    return candidates


class TenderReviewService:
    def __init__(self, *, artifact_service, preparation_service, session_ref, journey_service=None, inspection_service=None):
        if not isinstance(artifact_service, WorkspaceArtifactService) or not isinstance(preparation_service, WorkspaceArtifactPreparationService):
            raise TypeError("review requires real artifact and preparation owners")
        if preparation_service._artifacts is not artifact_service or artifact_service._cursors is None:
            raise TypeError("review requires one workspace/cursor owner")
        self._artifacts = artifact_service
        self._preparation = preparation_service
        self._store = artifact_service._store
        self._session = session_ref
        self._journeys = journey_service
        self._inspection = inspection_service

    def _scope(self, ctx):
        scope = self._artifacts._cursors._scope(ctx)
        if scope["session_id"] != self._session:
            raise ValueError("FORBIDDEN_SESSION")
        return scope

    def _compliance_originals(self, *, ctx, target, entries):
        """Freeze source presentation over exact retained IR; never parse or infer."""
        from contracts.tender_legal_compliance import TenderFrozenComplianceDecisionV1
        from storage.graph_intent_brief_store import GraphIntentBriefStore
        _, preparation, identity, document, _ = target
        sources = GraphIntentBriefStore(ctx.workspace_root, organization_id=ctx.organization_id,
            workspace_id=ctx.workspace_id, source_registry=self._preparation._design._knowledge)
        originals = []
        for raw in entries:
            entry = TenderFrozenComplianceDecisionV1.model_validate(raw)
            basis = entry.basis
            targets = [("TENDER", identity, preparation.canonical_source_ir_pin,
                        EvidenceRef.model_validate(evidence), document, None)
                       for evidence in basis.finding.model_dump(mode="json", by_alias=True)["evidenceRefs"]]
            targets.extend(("NORMATIVE", identity, ir, evidence, None, citation)
                for identity, ir, evidence, citation in basis.original_provisions())
            for role, source, ir, evidence, retained, citation in targets:
                status, location = "unavailable", None
                try:
                    if retained is None:
                        resolved_identity, retained = sources.resolve_evidence_source(
                            source_identity_ref=source.source_identity_ref,
                            canonical_source_ir_ref=ir.artifact_ref,
                            canonical_source_ir_hash=ir.artifact_hash)
                        if resolved_identity != source:
                            raise ValueError("COMPLIANCE_SOURCE_IDENTITY_MISMATCH")
                    resolved = resolve_evidence_ref(evidence, retained,
                        artifact_ref=ir.artifact_ref, selector_hash=evidence.selector_hash)
                    status = resolved.status
                    if status in ("exact", "relocated_exact"):
                        location = resolved.location
                except (FileNotFoundError, KeyError, ValueError):
                    # Preserve the exact original identity while disclosing that
                    # the current retained location cannot be resolved.
                    pass
                originals.append(dict(decision=entry.decision.pin().model_dump(mode="json"),
                    role=role, identity=source.model_dump(mode="json", by_alias=True),
                    canonical_source_ir=ir.model_dump(mode="json"),
                    evidence=evidence.model_dump(mode="json", by_alias=True),
                    status=status, location=location, citation=citation))
        return originals

    def _cursor(self, ctx, cursor_ref=None):
        self._scope(ctx)
        if cursor_ref is None:
            rows = self._store._connection.execute(
                sql_query("SELECT cursor_ref FROM workbench_projection_cursors WHERE organization_id=? AND workspace_id=? AND session_id=? AND actor_ref=? LIMIT 2",'SELECT cursor_ref FROM workbench_projection_cursors WHERE organization_id=%s AND workspace_id=%s AND session_id=%s AND actor_ref=%s LIMIT 2'),
                (ctx.organization_id, ctx.workspace_id, self._session, ctx.user_id),
            ).fetchall()
            if len(rows) != 1:
                raise ValueError("CURSOR_REQUIRED")
            cursor_ref = rows[0][0]
        return self._artifacts._cursors.get(ctx=ctx, cursor_ref=cursor_ref)

    def _target(self, ctx, cursor, target_pin=None, preparation_pin=None):
        bindings = self._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
                                   artifact_ref=cursor.runtime_binding_set_pin.artifact_ref, contract_type=LifecycleArtifactBindingSetV1)
        if bindings is None or bindings.binding_set_hash != cursor.runtime_binding_set_pin.artifact_hash:
            raise ValueError("CURSOR_FACT_MISMATCH")
        if not bindings.entries:
            if target_pin is not None:
                raise ValueError("TARGET_NOT_BOUND")
            return None
        entry = bindings.entries[0]
        if entry.state != "ACTIVE" or entry.preparation_pin is None:
            raise ValueError("TARGET_NOT_READY")
        if target_pin is not None and (entry.artifact_pin != target_pin or entry.preparation_pin != preparation_pin):
            raise ValueError("TARGET_PREPARATION_MISMATCH")
        preparation = self._preparation.resolve(ctx=ctx, artifact_pin=entry.artifact_pin, preparation_pin=entry.preparation_pin, purpose="RUNTIME_TARGET")
        artifact = self._artifacts.resolve(ctx=ctx, artifact_pin=entry.artifact_pin)
        if artifact.media_type not in {"application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/pdf"} or preparation.canonical_source_ir_pin is None:
            raise ValueError("DOCUMENT_REVIEW_TARGET_REQUIRED")
        identity, document = self._preparation.resolve_runtime_target(ctx=ctx, artifact_pin=entry.artifact_pin, preparation_pin=entry.preparation_pin)
        return entry, preparation, identity, document, artifact

    @staticmethod
    def _items(identity, document, preparation):
        result = []
        blocks = [block for block in document.blocks if block.block_type in ("paragraph", "cell") and isinstance(block.content, str) and block.content.strip()]
        selectors = build_evidence_selectors(document, blocks)
        for block in blocks:
            evidence = evidence_ref_for_block(document, block, source_identity=identity, created_at=identity.created_at, selector=selectors[block.block_id])
            evidence = evidence.model_copy(update={"provenance": {**evidence.provenance,
                "canonical_source_ir_ref": preparation.canonical_source_ir_pin.artifact_ref,
                "canonical_source_ir_hash": preparation.canonical_source_ir_pin.artifact_hash,
                "source_version": identity.source_version}})
            location = resolve_evidence_ref(evidence, document, artifact_ref=preparation.canonical_source_ir_pin.artifact_ref,
                                            selector_hash=evidence.selector_hash)
            if location.status not in ("exact", "relocated_exact", "block", "text_fallback"):
                continue
            result.append(dict(subject=dict(kind="SOURCE_OCCURRENCE", source_block_ref=block.block_id,
                                           evidence_ref=evidence.evidence_ref, selector_hash=evidence.selector_hash),
                               exact_quote=location.matched_text, resolved_location=location.location,
                               block_type=block.block_type, ordinal=block.ordinal,
                               evidence=evidence.model_dump(mode="json", by_alias=True)))
        from services.tender_scoped_review import cell_paragraph_items

        result.extend(cell_paragraph_items(identity, document, preparation.canonical_source_ir_pin))
        return result

    def _reference_materials(self, ctx, target_pin, projection=None, design_source_set=None,
                            *, bound_only=False, include_unlinked_target_text=True):
        """Available files are not clause links. No parser, evaluation or adoption runs here."""
        if projection is None:
            projection = self._artifacts.list(ctx=ctx)
        bound_sources = {
            (entry.artifact_pin, entry.preparation_pin)
            for entry in (design_source_set.entries if design_source_set is not None else ())
            if entry.state == "ACTIVE" and entry.preparation_pin is not None
        }
        references = []
        for entry in projection.artifacts:
            artifact = entry.artifact
            pin = ArtifactPinV1(artifact_kind="workspace_artifact", artifact_ref=artifact.artifact_ref, artifact_hash=artifact.artifact_hash)
            if pin == target_pin:
                continue
            prepared = [p for p in projection.preparations if p.artifact_pin == pin
                        and any(h.artifact_ref == p.preparation_ref and h.artifact_hash == p.preparation_hash for h in entry.active_preparation_pins)]
            row = dict(artifact_pin=pin.model_dump(mode="json"), original_name=artifact.original_name,
                       access_state=entry.access_state, preparation_status="NOT_PREPARED",
                       relationship="AVAILABLE_UNLINKED", provisions=[])
            for prep in prepared:
                row["preparation_status"] = prep.outcome
                prep_pin = ArtifactPinV1(artifact_kind="workspace_artifact_preparation", artifact_ref=prep.preparation_ref, artifact_hash=prep.preparation_hash)
                is_bound_source = (pin, prep_pin) in bound_sources
                if is_bound_source:
                    row["relationship"] = "BOUND_DESIGN_SOURCE"
                if bound_only and not is_bound_source:
                    continue
                if prep.purpose == "RUNTIME_TARGET" and not is_bound_source and not include_unlinked_target_text:
                    continue
                if entry.access_state != "AVAILABLE" or prep.outcome != "READY" or prep.canonical_source_ir_pin is None:
                    continue
                if design_source_set is not None and not is_bound_source:
                    continue
                try:
                    identity, document = (self._preparation.resolve_design_source(ctx=ctx, artifact_pin=pin, preparation_pin=prep_pin)
                        if prep.purpose == "DESIGN_SOURCE" else self._preparation.resolve_runtime_target(ctx=ctx, artifact_pin=pin, preparation_pin=prep_pin))
                    if not hasattr(document, "blocks"):
                        continue
                    for item in self._items(identity, document, prep):
                        row["provisions"].append(dict(schema_version="tender_supporting_citation.v1",
                            artifact_pin=pin.model_dump(mode="json"), preparation_pin=prep_pin.model_dump(mode="json"), preparation_purpose=prep.purpose,
                            source_identity_ref=identity.source_identity_ref, source_hash=identity.source_hash,
                            source_identity=identity.model_dump(mode="json", by_alias=True),
                            canonical_source_ir_pin=prep.canonical_source_ir_pin.model_dump(mode="json"),
                            subject=item["subject"], evidence=item["evidence"], exact_quote=item["exact_quote"],
                            resolved_location=item["resolved_location"], provision_label="",
                            selection_origin="REVIEWER_SELECTED", applicability="UNKNOWN"))
                except (FileNotFoundError, KeyError, ValueError, PermissionError):
                    row["preparation_status"] = "UNAVAILABLE"
            if bound_only and row["relationship"] != "BOUND_DESIGN_SOURCE":
                continue
            references.append(row)
        return references

    def _validate_supporting_citations(self, ctx, citations, *, design_source_set=None,
                                       target_artifact_pin=None, target_preparation_pin=None):
        # Resolve exact historical preparations, never substitute the current head.
        seen = set()
        for citation in citations or ():
            artifact = self._artifacts.resolve(ctx=ctx, artifact_pin=citation.artifact_pin)
            prep = self._preparation.resolve(ctx=ctx, artifact_pin=citation.artifact_pin,
                preparation_pin=citation.preparation_pin, purpose=citation.preparation_purpose)
            if design_source_set is not None:
                if citation.preparation_purpose == "DESIGN_SOURCE":
                    if not any(entry.state == "ACTIVE"
                               and entry.artifact_pin == citation.artifact_pin
                               and entry.preparation_pin == citation.preparation_pin
                               for entry in design_source_set.entries):
                        raise ValueError("SUPPORTING_CITATION_OUTSIDE_DESIGN_SOURCE_SET")
                elif ((citation.artifact_pin, citation.preparation_pin)
                      != (target_artifact_pin, target_preparation_pin)):
                    raise ValueError("SUPPORTING_CITATION_OUTSIDE_REVIEW_SCOPE")
            identity, document = (self._preparation.resolve_design_source(ctx=ctx, artifact_pin=citation.artifact_pin, preparation_pin=citation.preparation_pin)
                if citation.preparation_purpose == "DESIGN_SOURCE" else self._preparation.resolve_runtime_target(ctx=ctx, artifact_pin=citation.artifact_pin, preparation_pin=citation.preparation_pin))
            item = next((i for i in self._items(identity, document, prep) if i["subject"] == citation.subject.model_dump(mode="json")), None)
            if (item is None or citation.source_identity_ref != identity.source_identity_ref or citation.source_hash != identity.source_hash
                or citation.source_identity != identity.model_dump(mode="json", by_alias=True)
                or citation.canonical_source_ir_pin != prep.canonical_source_ir_pin
                or citation.exact_quote != item["exact_quote"] or citation.evidence != item["evidence"]
                or citation.resolved_location != item["resolved_location"] or citation.provision_label != ""):
                raise ValueError("SUPPORTING_CITATION_MISMATCH")
            key = (citation.preparation_pin.artifact_hash, citation.subject.evidence_ref)
            if key in seen:
                raise ValueError("DUPLICATE_SUPPORTING_CITATION")
            seen.add(key)

    @staticmethod
    def _admitted_advisory_release(store, scope, pin):
        from contracts.normative_schema import NormativeSchemaContractV1
        from contracts.ontology_certification import NormativeAuthorityDependencySetV1
        from services.ontology_admission_service import OntologyAdmissionService

        release = ArtifactPinV1(artifact_kind="ontology_release_bundle",
            artifact_ref=pin.artifact_ref, artifact_hash=pin.artifact_hash)
        try:
            _, _, build, _, _ = OntologyAdmissionService.resolve_admitted_release(
                store=store, **scope, release_pin=release, permit_experimental_advisory=True)
        except ValueError:
            return None
        schema_pins = [p for p in build.child_artifacts if p.artifact_kind == "normative_schema_contract"]
        if len(schema_pins) != 1:
            return None
        schema_pin = schema_pins[0]
        schema = store.get(**scope, artifact_ref=schema_pin.artifact_ref,
                           contract_type=NormativeSchemaContractV1)
        if schema is None or schema.schema_hash != schema_pin.artifact_hash or schema.source_scoped_eligibility_hash is None:
            return None
        pins = [p for p in build.child_artifacts if p.artifact_kind == "normative_authority_dependency_set"]
        if len(pins) != 1:
            return None
        authority = store.get(**scope, artifact_ref=pins[0].artifact_ref,
                              contract_type=NormativeAuthorityDependencySetV1)
        if authority is None or authority.set_hash != pins[0].artifact_hash:
            return None
        return dict(pin=release.model_dump(mode="json"), jurisdiction=authority.jurisdiction,
            rule_sections=sorted({section.stable_locator for dep in authority.dependencies
                for section in dep.sections if "rule_authority" in section.dependency_roles}))

    @classmethod
    def included_law_pack(cls, store, scope):
        descriptor = Path(__file__).resolve().parents[1] / "plugins/tender_journey/default-law-pack.json"
        pack = json.loads(descriptor.read_bytes())
        pin = ArtifactPinV1.model_validate(pack["release_pin"])
        available = cls._admitted_advisory_release(store, scope, pin)
        return {**pack, "status": "AVAILABLE" if available else "UNAVAILABLE",
                "jurisdiction": available["jurisdiction"] if available else None,
                "rule_sections": available["rule_sections"] if available else []}

    @classmethod
    def admitted_advisory_releases(cls, store, scope):
        return [release for pin in store.list_artifact_pins(**scope, schema_version="ontology_release_bundle.v1")
                if (release := cls._admitted_advisory_release(store, scope, pin)) is not None]

    def context(self, *, ctx, cursor_ref=None, journey_ref=None, episode_ref=None, artifact_projection=None,
                include_prior_proposals=False, include_prior_reports=False, include_unlinked_target_text=False):
        cursor = self._cursor(ctx, cursor_ref)
        from services.tender_scoped_review import _design_source_set
        design_source_set = _design_source_set(self, ctx, cursor)
        if (artifact_projection is None
                or artifact_projection.organization_id != ctx.organization_id
                or artifact_projection.workspace_id != ctx.workspace_id
                or artifact_projection.cursor_ref != cursor.cursor_ref
                or artifact_projection.material_context_revision != cursor.revision
                or artifact_projection.material_projection_hash != cursor.projection_basis_hash):
            artifact_projection = self._artifacts.list(ctx=ctx)
        result = dict(context_projection_version="tender_review_context_projection.v3", session_ref=self._session, cursor_ref=cursor.cursor_ref,
                      material_context_revision=cursor.revision, target_artifact_pin=None, preparation_pin=None,
                      source_scope_binding_set_pin=cursor.design_binding_set_pin.model_dump(mode="json"),
                      source_scope_binding_set_revision=design_source_set.revision,
                      source_identity_ref=None, source_hash=None, source_identity=None,
                      canonical_source_ir_pin=None, document_name=None,
                      source_items=[], records=[], reports=[], automatic_status="NOT_SELECTED",
                      limitations=["AUTOMATION_LIVE_UNQUALIFIED", "LEGAL_CORRECTNESS_UNQUALIFIED", "HUMAN_VALUE_UNMEASURED"])
        scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
        result["included_law_pack"] = self.included_law_pack(self._store, scope)
        if include_prior_reports:
            result["prior_reports"] = []
        target = self._target(ctx, cursor)
        if target is None:
            result["status"] = "EMPTY"
            return result
        entry, preparation, identity, document, artifact = target
        result.update(status="READY", target_artifact_pin=entry.artifact_pin.model_dump(mode="json"),
                      preparation_pin=entry.preparation_pin.model_dump(mode="json"), source_identity_ref=identity.source_identity_ref,
                      source_hash=identity.source_hash, source_identity=identity.model_dump(mode="json", by_alias=True),
                      source_version=identity.source_version, canonical_source_ir_pin=preparation.canonical_source_ir_pin.model_dump(mode="json"),
                      document_name=artifact.original_name, media_type=artifact.media_type, source_items=self._items(identity, document, preparation))
        from services.tender_scoped_review import read as read_scoped, source_item_scopes
        from contracts.tender_review import TenderScopedReviewContextV1, TenderScopedReviewContextV2
        source_item_scopes(identity, document, result["source_items"])
        scoped_rows = [*self._rows(ctx, entry.artifact_pin, 'tender_scoped_review_context.v2', 100),
                       *self._rows(ctx, entry.artifact_pin, 'tender_scoped_review_context.v1', 100)]
        result['scoped_reviews'] = []
        result['scoped_reviews_unavailable'] = []
        for row in scoped_rows:
            model = (TenderScopedReviewContextV2
                     if json.loads(row[0]).get('schema_version') == 'tender_scoped_review_context.v2'
                     else TenderScopedReviewContextV1)
            saved = model.model_validate_json(row[0])
            try:
                result['scoped_reviews'].append(
                    read_scoped(self, ctx, saved.pin()).model_dump(mode='json')
                )
            except (ValueError, KeyError, PermissionError) as exc:
                result['scoped_reviews_unavailable'].append(dict(
                    review_pin=saved.pin().model_dump(mode='json'),
                    reason=str(exc),
                ))
        # A direct paragraph Decision has no separate scoped review. Its
        # authenticated session, preparation and signed transcript are the basis.
        session_pins = self._store.list_session_continuation_pins(**scope, session_id=self._session)
        if session_pins:
            from agents.core_decision_context import read_document_decision_result

            bases = []
            for pin in session_pins:
                try:
                    saved_result = read_document_decision_result(
                        ctx, store=self._store, session_id=self._session, basis_pin=pin,
                        preparation_pin=entry.preparation_pin, formation_pin=None,
                        continuation_cursor=(cursor.cursor_ref, cursor.revision),
                    )
                except (KeyError, ValueError):
                    continue
                row = dict(message_id=saved_result.message_id, basis=pin.model_dump(mode="json"))
                if saved_result.continuation is not None:
                    row["same_session_continuation"] = saved_result.continuation.model_dump(mode="json")
                bases.append(row)
            result["clause_decision_bases"] = sorted(bases, key=lambda basis: basis["message_id"], reverse=True)
        result["available_materials"] = self._reference_materials(
            ctx, entry.artifact_pin, artifact_projection, include_unlinked_target_text=include_unlinked_target_text
        )
        result["reference_materials"] = self._reference_materials(
            ctx, entry.artifact_pin, artifact_projection, design_source_set,
            bound_only=True,
        )
        result["decision_intent_candidates"] = decision_intent_candidates(result["reference_materials"])
        result["admitted_advisory_releases"] = self.admitted_advisory_releases(self._store, scope)
        from contracts.tender_review import TenderPocReviewV1
        from services.tender_poc_review import read as read_poc
        result["poc_reviews"] = [read_poc(self, ctx, TenderPocReviewV1.model_validate_json(row[0]).pin()).model_dump(mode="json")
            for row in self._rows(ctx, entry.artifact_pin, "tender_poc_review.v1", 100)]
        from services.tender_professional_review import projection as professional_projection
        unavailable_scoped_refs = [
            {"review_ref": item["review_pin"]["artifact_ref"]}
            for item in result["scoped_reviews_unavailable"]
        ]
        result.update(professional_projection(
            self, ctx, [*result["poc_reviews"], *result["scoped_reviews"], *unavailable_scoped_refs]
        ))
        # Scoped model citations remain source occurrences, never governed findings.
        from contracts.tender_review import TenderScopedAdviceV1
        from services.tender_scoped_review import read as read_scoped_context
        seen = {item['subject']['evidence_ref'] for item in result['source_items']}
        for raw in result['professional_reviews']:
            advice = raw.get('assessment') or {}
            if raw['outcome'] != 'COMPLETE' or advice.get('schema_version') != 'tender_scoped_advice.v1':
                continue
            scoped = read_scoped_context(self, ctx, ArtifactPinV1.model_validate(raw['review_pin']))
            used = {f['source_evidence_ref'] for f in advice['findings']}
            for position in scoped.positions:
                if position.occurrence and position.occurrence.evidence.evidence_ref in used - seen:
                    item = self._native_item(target, position.occurrence.evidence)
                    item['subject']['kind'] = 'SOURCE_OCCURRENCE'
                    if scoped.target_artifact_pin == entry.artifact_pin and scoped.preparation_pin == entry.preparation_pin:
                        paragraph = scoped.scope.model_copy(
                            update={'start': position.position, 'end': position.position}
                        )
                        item['native_scope'] = paragraph.model_dump(mode='json')
                    result['source_items'].append(item)
                    seen.add(position.occurrence.evidence.evidence_ref)

        from services.tender_related_evidence import has_requirement_cue
        for item in result["source_items"]:
            if has_requirement_cue(item["exact_quote"]):
                item["requirement_cue"] = True

        from services.tender_professional_review import correction_projection
        result.update(correction_projection(self,ctx,result["poc_reviews"]))
        from services.tender_documentary_candidate import read_authored_query
        result['authored_queries'] = []
        for item in artifact_projection.artifacts:
            if item.artifact.media_type != 'text/plain' or item.access_state != 'AVAILABLE':
                continue
            pin = ArtifactPinV1(artifact_kind='workspace_artifact', artifact_ref=item.artifact.artifact_ref, artifact_hash=item.artifact.artifact_hash)
            try:
                query = read_authored_query(self, ctx, pin)
            except (ValueError, OSError):
                continue
            result['authored_queries'].append(dict(pin=pin.model_dump(mode='json'), nomination=query.nomination, authorship=query.authorship))
        record_page = self.list_records(ctx=ctx, target_pin=entry.artifact_pin, limit=100)
        result["records"] = record_page["records"]
        result["records_continuation"] = record_page["continuation"]
        result["reports"] = self._list_reports(ctx, entry.artifact_pin)
        if include_prior_proposals:
            result["prior_documentary_proposals"] = self._prior_documentary_proposals(ctx, entry.artifact_pin, identity.source_hash)
        if include_prior_reports:
            result["prior_reports"] = self._list_reports(ctx, entry.artifact_pin, prior_targets=True)
        result["document_decision_contributions"] = self._decision_contributions(scope, result["reports"])
        episode_pin = None
        if (journey_ref is None) != (episode_ref is None):
            raise ValueError("PAIRED_EPISODE_SELECTION_REQUIRED")
        if journey_ref is not None:
            episode = self._episode(ctx, journey_ref=journey_ref, episode_ref=episode_ref, target=target)
            episode_pin = self.episode_pin(episode)
            result["automatic_status"] = "SAVED_NATIVE_EPISODE_LIVE_UNQUALIFIED"
            result["episode_pin"] = episode_pin.model_dump(mode="json")
            result["journey_ref"] = journey_ref
            result["native_candidates"] = []
            result["native_findings"] = []
            for finding in episode.inspection_result.governed_findings:
                frozen_finding = finding.model_dump(mode="json", by_alias=True)
                result["native_findings"].append(frozen_finding)
                for frozen in frozen_finding["evidenceRefs"]:
                    evidence = EvidenceRef.model_validate(dict(frozen))
                    selected = self._native_item(target, evidence)
                    selected["subject"] = dict(kind="GOVERNED_FINDING", **selected["subject"], journey_ref=journey_ref,
                                               episode_pin=episode_pin.model_dump(mode="json"),
                                               finding_pin=dict(artifact_kind="governed_frame_finding", artifact_ref=finding.finding_id, artifact_hash=finding.finding_hash))
                    selected["machine_status"] = finding.decision_status
                    result["native_candidates"].append(selected)
        result["record_head_pins"] = [pin.model_dump(mode="json") for pin in self._task_heads(ctx, entry.artifact_pin, episode_pin=episode_pin)]
        if result.get("clause_decision_bases") and result["record_head_pins"]:
            from services.tender_draft_comparison import project_checks
            project_checks(self, ctx, result)
        result["documentary_report_head_pins"] = [
            pin.model_dump(mode="json")
            for pin in self._task_heads(ctx, entry.artifact_pin, preparation_pin=entry.preparation_pin)
        ]
        return result

    def _get(self, ctx, pin, model):
        self._scope(ctx)
        if pin.artifact_kind != model.KIND:
            raise ValueError("DOCUMENTARY_PIN_MISMATCH")
        value = self._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
                                artifact_ref=pin.artifact_ref, contract_type=model)
        if value is None:
            raise KeyError("DOCUMENTARY_ARTIFACT_NOT_FOUND")
        if value.pin() != pin:
            raise ValueError("DOCUMENTARY_PIN_MISMATCH")
        if value.session_ref != self._session or value.recorded_by != ctx.user_id:
            raise PermissionError("FORBIDDEN_DOCUMENTARY_OWNER")
        return value

    def get_record(self, *, ctx, pin):
        return self._get(ctx, pin, TenderReviewRecordV1)

    def get_report(self, *, ctx, pin):
        self._scope(ctx)
        row = self._store._connection.execute(sql_query("SELECT schema_version FROM ontology_build_artifacts WHERE organization_id=? AND workspace_id=? AND artifact_ref=?",'SELECT schema_version FROM ontology_build_artifacts WHERE organization_id=%s AND workspace_id=%s AND artifact_ref=%s'), (ctx.organization_id, ctx.workspace_id, pin.artifact_ref)).fetchone()
        model = ({'tender_review_report.v3': TenderReviewReportV3,
                  'tender_review_report.v2': TenderReviewReportV2}.get(row[0], TenderReviewReportV1)
                 if row else TenderReviewReportV1)
        return self._get(ctx, pin, model)

    def report_source(self, *, ctx, pin):
        report = self.get_report(ctx=ctx, pin=pin)
        artifact = self._artifacts.resolve(ctx=ctx, artifact_pin=report.target_artifact_pin)
        preparation = self._preparation.resolve(
            ctx=ctx, artifact_pin=report.target_artifact_pin, preparation_pin=report.preparation_pin,
            purpose="RUNTIME_TARGET",
        )
        identity, _ = self._preparation.resolve_runtime_target(
            ctx=ctx, artifact_pin=report.target_artifact_pin, preparation_pin=report.preparation_pin,
        )
        if (identity.source_identity_ref != report.source_identity_ref or identity.source_hash != report.source_hash
                or preparation.canonical_source_ir_pin != report.canonical_source_ir_pin):
            raise ValueError("REPORT_SOURCE_PIN_MISMATCH")
        return dict(
            organization_id=report.organization_id, workspace_id=report.workspace_id, session_ref=report.session_ref,
            report_pin=pin.model_dump(mode="json"), source_identity=identity.model_dump(mode="json", by_alias=True),
            source_identity_ref=report.source_identity_ref, source_hash=report.source_hash,
            target_artifact_pin=report.target_artifact_pin.model_dump(mode="json"),
            preparation_pin=report.preparation_pin.model_dump(mode="json"),
            canonical_source_ir_pin=report.canonical_source_ir_pin.model_dump(mode="json"),
            document_name=artifact.original_name, media_type=artifact.media_type,
        )

    def _rows(self, ctx, target_pin, schema, limit, after="", *, preparation_pin=None, prior_targets=False):
        self._scope(ctx)
        args = (ctx.organization_id, ctx.workspace_id, schema, self._session, ctx.user_id,
                target_pin.artifact_ref, target_pin.artifact_hash)
        if prior_targets:
            tail = sql_query("ORDER BY recorded_at DESC, artifact_ref DESC LIMIT ?",
                             "ORDER BY recorded_at DESC, artifact_ref DESC LIMIT %s")
            args += (limit,)
        elif preparation_pin is None:
            tail = sql_query("AND artifact_ref>? ORDER BY artifact_ref LIMIT ?",
                             "AND artifact_ref>%s ORDER BY artifact_ref LIMIT %s")
            args += (after, limit)
        else:
            if after:
                raise ValueError("INVALID_LIST_FILTER")
            tail = sql_query(
                "AND json_extract(payload_json,'$.preparation_pin.artifact_ref')=? "
                "AND json_extract(payload_json,'$.preparation_pin.artifact_hash')=? "
                "ORDER BY recorded_at DESC, artifact_ref DESC LIMIT ?",
                "AND (payload_json::jsonb #>> '{preparation_pin,artifact_ref}')=%s "
                "AND (payload_json::jsonb #>> '{preparation_pin,artifact_hash}')=%s "
                "ORDER BY recorded_at DESC, artifact_ref DESC LIMIT %s",
            )
            args += (preparation_pin.artifact_ref, preparation_pin.artifact_hash, limit)
        target = sql_query(
            "json_extract(payload_json,'$.target_artifact_pin.artifact_ref')=? "
            "AND json_extract(payload_json,'$.target_artifact_pin.artifact_hash')=?",
            "(payload_json::jsonb #>> '{target_artifact_pin,artifact_ref}')=%s "
            "AND (payload_json::jsonb #>> '{target_artifact_pin,artifact_hash}')=%s",
        )
        if prior_targets:
            target = "NOT (" + target + ")"
        return self._store._connection.execute(
            sql_query("SELECT payload_json FROM ontology_build_artifacts WHERE organization_id=? AND workspace_id=? AND schema_version=? "
            "AND json_extract(payload_json,'$.session_ref')=? AND json_extract(payload_json,'$.recorded_by')=? ",
            "SELECT payload_json FROM ontology_build_artifacts WHERE organization_id=%s AND workspace_id=%s AND schema_version=%s "
            "AND (payload_json::jsonb #>> '{session_ref}')=%s AND (payload_json::jsonb #>> '{recorded_by}')=%s ")
            + "AND " + target + " " + tail, args,
        ).fetchall()

    def list_records(self, *, ctx, target_pin, limit=100, continuation=None):
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100 or target_pin.artifact_kind != "workspace_artifact":
            raise ValueError("INVALID_LIST_FILTER")
        binding = content_hash(dict(scope=self._scope(ctx), target=target_pin.model_dump(mode="json")))
        after = ""
        if continuation:
            try:
                token = json.loads(base64.urlsafe_b64decode(continuation.encode()))
                if set(token) != {"scope", "after"} or token["scope"] != binding or not isinstance(token["after"], str):
                    raise ValueError()
                after = token["after"]
            except (ValueError, TypeError, UnicodeError) as exc:
                raise ValueError("INVALID_CONTINUATION") from exc
        rows = self._rows(ctx, target_pin, "tender_review_record.v1", limit + 1, after)
        records = [TenderReviewRecordV1.model_validate_json(row[0]) for row in rows[:limit]]
        for value in records:
            self.get_record(ctx=ctx, pin=value.pin())
        next_cursor = None
        if len(rows) > limit:
            next_cursor = base64.urlsafe_b64encode(canonical_json(dict(scope=binding, after=records[-1].record_ref)).encode()).decode()
        return dict(records=[record.model_dump(mode="json") for record in records], continuation=next_cursor)

    def _list_reports(self, ctx, target_pin, *, prior_targets=False):
        result = []
        for model, schema in ((TenderReviewReportV1, 'tender_review_report.v1'),
                              (TenderReviewReportV2, 'tender_review_report.v2'),
                              (TenderReviewReportV3, 'tender_review_report.v3')):
            for row in self._rows(ctx, target_pin, schema, 100, prior_targets=prior_targets):
                report = self.get_report(ctx=ctx, pin=model.model_validate_json(row[0]).pin())
                if prior_targets:
                    result.append(dict(report_pin=report.pin().model_dump(mode="json"),
                                       recorded_at=report.model_dump(mode="json", include={"recorded_at"})["recorded_at"]))
                else:
                    result.append(report.model_dump(mode="json"))
        if prior_targets:
            result.sort(key=lambda item: (item["recorded_at"], item["report_pin"]["artifact_ref"]), reverse=True)
        return result

    def _prior_documentary_proposals(self, ctx, target_pin, source_hash):
        proposals = []
        for row in self._rows(ctx, target_pin, "tender_review_report.v1", 100, prior_targets=True):
            candidate = TenderReviewReportV1.model_validate_json(row[0])
            if candidate.episode_pin is not None or candidate.admitted_advisory is not None or candidate.source_hash == source_hash:
                continue
            report = self.get_report(ctx=ctx, pin=candidate.pin())
            for record in report.records:
                if (record.status != "RECORDED" or record.action != "PROPOSE_CHANGE"
                        or not record.proposed_replacement.strip()
                        or (record.target_artifact_pin, record.preparation_pin) !=
                           (report.target_artifact_pin, report.preparation_pin)
                        or record.pin() not in report.review_record_pins):
                    continue
                proposals.append(dict(
                    predecessor_report_pin=report.pin().model_dump(mode="json"),
                    proposal_record_pin=record.pin().model_dump(mode="json"),
                    source_hash=report.source_hash,
                    recorded_at=report.model_dump(mode="json")["recorded_at"],
                    original_quote=record.exact_quote,
                    proposed_replacement=record.proposed_replacement,
                ))
        return proposals

    def _decision_contributions(self, scope, reports):
        from contracts.decision_trajectory_projection import (
            ContinuationWorkingContextFormationV1, SemanticContinuationBasisV1,
        )

        contributions = {}
        for report in reports:
            selection = (report.get("document_decision") or {}).get("selection", {})
            if "formation" not in selection:
                continue
            pin = ArtifactPinV1.model_validate(selection["formation"])
            formation = self._store.get(
                **scope, artifact_ref=pin.artifact_ref, contract_type=ContinuationWorkingContextFormationV1,
            )
            if formation is None or formation.pin() != pin:
                continue
            prefix = scope["workspace_id"] + ":"
            links = []
            for parent_pin in formation.parent_bases:
                parent = self._store.get(
                    **scope, artifact_ref=parent_pin.artifact_ref, contract_type=SemanticContinuationBasisV1,
                )
                if parent is not None and parent.pin() == parent_pin and parent.source_session_id.startswith(prefix):
                    links.append(dict(session_key=parent.source_session_id.removeprefix(prefix),
                                      basis=parent_pin.model_dump(mode="json")))
            contributions[report["report_ref"]] = links
        return contributions

    def _basis(self, ctx, target):
        entry, preparation, identity, _document, _artifact = target
        artifact_pin = preparation.artifact_pin if entry is None else entry.artifact_pin
        preparation_pin = (ArtifactPinV1(artifact_kind="workspace_artifact_preparation",
            artifact_ref=preparation.preparation_ref, artifact_hash=preparation.preparation_hash)
            if entry is None else entry.preparation_pin)
        return dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, session_ref=self._session,
                    task_key="sha256:" + content_hash(dict(session_ref=self._session, target_artifact_pin=artifact_pin.model_dump(mode="json"))),
                    target_artifact_pin=artifact_pin.model_dump(mode="json"), preparation_pin=preparation_pin.model_dump(mode="json"),
                    source_identity_ref=identity.source_identity_ref, source_hash=identity.source_hash,
                    canonical_source_ir_pin=preparation.canonical_source_ir_pin.model_dump(mode="json"), recorded_by=ctx.user_id,
                    recorded_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))

    def _current_draft_proposal(self, *, ctx, cursor_ref, expected_material_context_revision,
                                target_artifact_pin, preparation_pin, proposal_record_pin):
        cursor = self._cursor(ctx, cursor_ref)
        if cursor.revision != expected_material_context_revision:
            raise ValueError("STALE_MATERIAL_CONTEXT")
        target = self._target(ctx, cursor, target_artifact_pin, preparation_pin)
        proposal = self.get_record(ctx=ctx, pin=proposal_record_pin)
        if (proposal.action != "PROPOSE_CHANGE" or proposal.status != "RECORDED"
                or proposal.recorded_by != ctx.user_id
                or (proposal.target_artifact_pin, proposal.preparation_pin) != (target_artifact_pin, preparation_pin)
                or proposal.subject.kind != "SOURCE_OCCURRENCE" or not proposal.proposed_replacement.strip()):
            raise ValueError("DRAFT_PROPOSAL_BINDING_MISMATCH")
        if self._record_head(proposal) != proposal.pin():
            raise ValueError("STALE_REVIEW_HEAD")
        return cursor, target, proposal

    @staticmethod
    def _proposal_position(document, identity, proposal):
        from services.tender_scoped_review import source_item_scopes

        block, = (b for b in document.blocks if b.block_id == proposal.subject.source_block_ref)
        item = dict(subject=proposal.subject.model_dump(mode="json"), block_type=block.block_type,
                    resolved_location=proposal.resolved_location)
        source_item_scopes(identity, document, [item])
        scope = item.get("native_scope")
        if (not scope or scope["kind"] != "DOCX_BODY_PARAGRAPH_RANGE"
                or scope["start"] != scope["end"]):
            raise ValueError("DRAFT_EXACT_PARAGRAPH_REQUIRED")
        return scope["start"]

    def _successor_item(self, original, proposal, identity, document, preparation):
        from services.tender_scoped_review import source_item_scopes

        position = self._proposal_position(original[3], original[2], proposal)
        source = next(b for b in original[3].blocks if b.block_id == proposal.subject.source_block_ref)
        blocks = [b for b in document.blocks if b.block_type == source.block_type
                  and b.structure == source.structure and b.ordinal == source.ordinal]
        if len(blocks) != 1:
            raise ValueError("DRAFT_SUCCESSOR_EXACT_OCCURRENCE_REQUIRED")
        if blocks[0].content.count(proposal.proposed_replacement) != 1:
            raise ValueError("DRAFT_SUCCESSOR_EXACT_OCCURRENCE_REQUIRED")
        candidates = [item for item in self._items(identity, document, preparation)
                      if item["subject"]["source_block_ref"] == blocks[0].block_id
                      and item["exact_quote"] == proposal.proposed_replacement]
        source_item_scopes(identity, document, candidates)
        exact = [item for item in candidates if item.get("native_scope", {}).get("start") == position]
        if len(exact) != 1:
            raise ValueError("DRAFT_SUCCESSOR_EXACT_OCCURRENCE_REQUIRED")
        exact[0].pop("native_scope")
        return exact[0]

    def prepare_exact_draft_successor(self, *, ctx, cursor_ref, expected_material_context_revision,
                                     target_artifact_pin, preparation_pin, proposal_record_pin):
        """Prepare an unbound draft for independent evaluation, never select/apply it."""
        from hashlib import sha256
        from io import BytesIO
        from contracts.ontology_workbench_context import (
            PrepareWorkspaceArtifactCommandV1, UploadWorkspaceArtifactCommandV1,
        )
        from services.tender_review_docx import render_exact_draft_successor
        from storage.workspace_artifact_blob_store import WorkspaceArtifactBlobStore

        inputs = dict(ctx=ctx, cursor_ref=cursor_ref,
            expected_material_context_revision=expected_material_context_revision,
            target_artifact_pin=target_artifact_pin, preparation_pin=preparation_pin,
            proposal_record_pin=proposal_record_pin)
        _, target, proposal = self._current_draft_proposal(**inputs)
        _, _, identity, document, original = target
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if original.media_type != media_type:
            raise ValueError("DRAFT_DOCX_ORIGINAL_REQUIRED")
        blobs = WorkspaceArtifactBlobStore(ctx=ctx, max_bytes=self._artifacts._max_bytes)
        with blobs.exact_get(byte_owner_ref=original.byte_owner_ref, expected_hash=original.content_hash,
                             expected_size=original.byte_size) as source:
            revised = render_exact_draft_successor(document=document, source_bytes=source.read(),
                source_hash=identity.source_hash, source_block_ref=proposal.subject.source_block_ref,
                exact_quote=proposal.exact_quote, replacement=proposal.proposed_replacement,
                native_position=self._proposal_position(document, identity, proposal))
        digest = "sha256:" + sha256(revised).hexdigest()
        key = content_hash(dict(session=self._session, proposal=proposal.pin().model_dump(mode="json"), draft=digest))
        name = "tender-unapplied-draft-" + key + ".docx"
        projected = self._artifacts.list(ctx=ctx)
        existing = [entry.artifact for entry in projected.artifacts if entry.access_state == "AVAILABLE"
                    and entry.artifact.original_name == name and entry.artifact.content_hash == digest]
        self._current_draft_proposal(**inputs)
        if len(existing) > 1:
            raise ValueError("DRAFT_ARTIFACT_AMBIGUOUS")
        if existing:
            draft_pin = ArtifactPinV1(artifact_kind="workspace_artifact", artifact_ref=existing[0].artifact_ref,
                                      artifact_hash=existing[0].artifact_hash)
        else:
            request = "tender-draft-upload:" + key
            draft_pin = self._artifacts.upload(ctx=ctx, command=UploadWorkspaceArtifactCommandV1(
                schema_version="upload_workspace_artifact_command.v1", request_id=request, idempotency_key=request,
                expected_collection_revision=projected.collection_revision, original_name=name,
                declared_media_type=media_type, byte_length=len(revised), byte_hash=digest, ingress="DIRECT",
            ), byte_stream=BytesIO(revised)).artifact_pin
        request = "tender-draft-prepare:" + key
        prepared = self._preparation.prepare(ctx=ctx, command=PrepareWorkspaceArtifactCommandV1(
            schema_version="prepare_workspace_artifact_command.v1", request_id=request, idempotency_key=request,
            artifact_pin=draft_pin, purpose="RUNTIME_TARGET", expected_preparation_pin=None,
            expected_preparation_revision=None, ingress="DIRECT",
        ))
        if prepared.outcome != "READY":
            raise ValueError("DRAFT_SUCCESSOR_NOT_PREPARED")
        self._current_draft_proposal(**inputs)
        return dict(draft_artifact_pin=draft_pin, draft_preparation_pin=prepared.preparation_pin,
                    draft_source_hash=digest, proposal_record_pin=proposal.pin(), target_effect="NONE")


    def capture_official_amendment_date(self, **inputs):
        from services.tender_official_notice_date import capture_owner_binding

        return capture_owner_binding(self, **inputs)

    def continue_verified_draft(self, *, ctx, cursor_ref, expected_material_context_revision,
                                target_artifact_pin, preparation_pin, assertion_id, proposal_record_pin,
                                predecessor_report_pin=None):
        """Continue a signed exact-clause decision without another model call."""
        from services.tender_scoped_review import source_item_scopes

        inputs = dict(ctx=ctx, cursor_ref=cursor_ref,
            expected_material_context_revision=expected_material_context_revision,
            target_artifact_pin=target_artifact_pin, preparation_pin=preparation_pin,
            proposal_record_pin=proposal_record_pin)
        _, target, proposal = self._current_draft_proposal(**inputs)
        _, prepared, identity, original, _ = target
        items = self._items(identity, original, prepared)
        source_item_scopes(identity, original, items)
        exact = [item for item in items if item["subject"] == proposal.subject.model_dump(mode="json")]
        scope = exact[0].get("native_scope") if len(exact) == 1 else None
        if (not scope or scope["kind"] != "DOCX_BODY_PARAGRAPH_RANGE" or scope["start"] != scope["end"]
                or assertion_id != f'paragraph:{scope["start"]}'):
            raise ValueError("DRAFT_PROPOSAL_DECISION_OCCURRENCE_MISMATCH")

        if predecessor_report_pin is not None:
            predecessor = self.get_report(ctx=ctx, pin=predecessor_report_pin)
            if (predecessor.admitted_advisory is not None or predecessor.episode_pin is not None
                    or (predecessor.target_artifact_pin, predecessor.preparation_pin) !=
                       (proposal.target_artifact_pin, preparation_pin)
                    or proposal.pin() not in predecessor.review_record_pins or proposal not in predecessor.records):
                raise ValueError("DOCUMENT_REVISION_PROPOSAL_BINDING_MISMATCH")

        staged = self.prepare_exact_draft_successor(**inputs)
        artifact_pin, draft_prep_pin = staged["draft_artifact_pin"], staged["draft_preparation_pin"]
        draft_prep = self._preparation.resolve(ctx=ctx, artifact_pin=artifact_pin,
                                             preparation_pin=draft_prep_pin, purpose="RUNTIME_TARGET")
        draft_identity, draft = self._preparation.resolve_runtime_target(
            ctx=ctx, artifact_pin=artifact_pin, preparation_pin=draft_prep_pin)
        exact = self._successor_item(target, proposal, draft_identity, draft, draft_prep)
        selection = self._exact_independent_draft_selection(ctx, draft_prep, draft_identity, exact, proposal)
        if predecessor_report_pin is None:
            request = "tender-draft-predecessor:" + content_hash(dict(
                cursor=cursor_ref, revision=expected_material_context_revision,
                proposal=proposal.pin().model_dump(mode="json")))
            predecessor_report_pin = self.save_report(ctx=ctx, command=TenderReviewReportCommandV1(
                request_id=request, idempotency_key=request, target_artifact_pin=target_artifact_pin,
                preparation_pin=preparation_pin, review_record_pins=(proposal.pin(),),
                expected_material_context_revision=expected_material_context_revision,
                episode_pin=None, predecessor_report_pin=None)).pin()
        return self.apply_exact_draft_successor(**inputs, draft_artifact_pin=artifact_pin,
            draft_preparation_pin=draft_prep_pin, admitted_advisory=selection,
            predecessor_report_pin=predecessor_report_pin)

    def _exact_independent_draft_selection(self, ctx, prepared, identity, item, proposal):
        """Find independently retained authority and observations for these exact successor bytes."""
        from contracts.tender_observed_facts_projection import TenderObservedFactsProjectionReceiptV1
        from contracts.tender_review import TenderAdmittedAdvisorySelectionV1
        from services.ontology_admission_service import OntologyAdmissionService
        from services.tender_observed_facts_projection_service import TenderObservedFactsProjectionService

        scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
        rows = self._store._connection.execute(sql_query(
            "SELECT artifact_ref,artifact_hash FROM ontology_build_artifacts "
            "WHERE organization_id=? AND workspace_id=? AND schema_version='tender_observed_facts_projection_receipt.v1' "
            "AND json_extract(payload_json,'$.subject_binding.source_hash')=? "
            "AND json_extract(payload_json,'$.subject_binding.canonical_source_ir.artifact_hash')=? "
            "ORDER BY artifact_ref LIMIT 17",
            "SELECT artifact_ref,artifact_hash FROM ontology_build_artifacts "
            "WHERE organization_id=%s AND workspace_id=%s AND schema_version='tender_observed_facts_projection_receipt.v1' "
            "AND payload_json::jsonb #>> '{subject_binding,source_hash}'=%s "
            "AND payload_json::jsonb #>> '{subject_binding,canonical_source_ir,artifact_hash}'=%s "
            "ORDER BY artifact_ref LIMIT 17"),
            (ctx.organization_id, ctx.workspace_id, identity.source_hash,
             prepared.canonical_source_ir_pin.artifact_hash)).fetchall()
        if not rows:
            raise ValueError("DRAFT_INDEPENDENT_VERIFICATION_UNAVAILABLE")
        if len(rows) > 16:
            raise ValueError("DRAFT_INDEPENDENT_VERIFICATION_AMBIGUOUS")
        projections = []
        gap = "DRAFT_INDEPENDENT_VERIFICATION_UNAVAILABLE"
        for ref, digest in rows:
            projection = self._store.get(**scope, artifact_ref=ref,
                                         contract_type=TenderObservedFactsProjectionReceiptV1)
            if (projection is None or projection.projection_hash != digest or projection.subject_binding is None):
                raise ValueError("DRAFT_INDEPENDENT_VERIFICATION_INVALID")
            binding = projection.subject_binding
            if (binding.source_ref, binding.source_hash, binding.canonical_source_ir) != (
                    identity.source_identity_ref, identity.source_hash, prepared.canonical_source_ir_pin):
                continue
            graph, _, evidence = TenderObservedFactsProjectionService.resolve_subject(
                store=self._store, subject_binding=binding)
            # A native element can contain multiple paragraphs. The verified
            # selector hash includes the native locator and exact structural path.
            if (evidence.selector_hash != item["subject"]["selector_hash"]
                    or evidence.selector.exact_quote != item["exact_quote"]):
                continue
            # Only an exact occurrence can explain a gap. Prefer a more specific
            # gap from an admitted graph regardless of storage order.
            if graph.state != "ADMITTED":
                if gap == "DRAFT_INDEPENDENT_VERIFICATION_UNAVAILABLE":
                    gap = "DRAFT_ADMITTED_CASE_CONTEXT_REQUIRED"
            elif projection.unresolved_fact_refs not in ((), ("fact.document_date",)):
                gap = "DRAFT_QUALIFIED_FACTS_UNAVAILABLE"
            else:
                projections.append(projection)
        if not projections:
            raise ValueError(gap)
        complete, date_only = [], []
        for pin in self._store.list_artifact_pins(**scope, schema_version="ontology_release_bundle.v1"):
            release = ArtifactPinV1(artifact_kind="ontology_release_bundle",
                                    artifact_ref=pin.artifact_ref, artifact_hash=pin.artifact_hash)
            try:
                _, _, build, _, plan = OntologyAdmissionService.resolve_admitted_release(
                    store=self._store, **scope, release_pin=release, permit_experimental_advisory=False)
            except (KeyError, ValueError):
                continue
            schemas = [pin for pin in build.child_artifacts if pin.artifact_kind == "normative_schema_contract"]
            if len(schemas) != 1:
                continue
            for projection in projections:
                if (projection.compiled_plan == ArtifactPinV1(artifact_kind="compiled_rule_plan",
                        artifact_ref=plan.plan_ref, artifact_hash=plan.plan_hash)
                        and projection.normative_schema == schemas[0]):
                    match = (release, projection, schemas[0], plan)
                    (date_only if projection.unresolved_fact_refs else complete).append(match)
        if len(complete) > 1 or (not complete and len(date_only) > 1):
            raise ValueError("DRAFT_INDEPENDENT_VERIFICATION_AMBIGUOUS")
        if complete:
            release, projection, _, _ = complete[0]
        elif date_only:
            from contracts.normative_schema import NormativeSchemaContractV1
            from services.tender_official_notice_date import observation_from_binding, verified_binding_for_target

            release, prior, schema_pin, plan = date_only[0]
            binding = verified_binding_for_target(self, ctx, prepared=prepared, identity=identity,
                                                  occurrence=item["exact_quote"], proposal=proposal)
            if binding is None:
                raise ValueError("DRAFT_QUALIFIED_EFFECTIVITY_UNAVAILABLE:CASE_DOCUMENT_DATE_REQUIRED")
            schema = self._store.get(**scope, artifact_ref=schema_pin.artifact_ref,
                                     contract_type=NormativeSchemaContractV1)
            if schema is None or schema.schema_hash != schema_pin.artifact_hash:
                raise ValueError("DRAFT_INDEPENDENT_VERIFICATION_INVALID")
            date = observation_from_binding(binding=binding, source_identity=identity, schema=schema,
                target=prior.subject_binding.occurrence_evidence, observed_at=prior.frozen_at)
            _, projection = TenderObservedFactsProjectionService().replay_retained(
                store=self._store, plan=plan, schema=schema, projection=prior, observed_facts=None, official_date=date)
            if projection.unresolved_fact_refs:
                raise ValueError("DRAFT_QUALIFIED_FACTS_UNAVAILABLE")
        else:
            raise ValueError("DRAFT_QUALIFIED_AUTHORITY_UNAVAILABLE")
        facts = projection.pin()
        return TenderAdmittedAdvisorySelectionV1(release_pin=release, facts_projection_pin=facts,
                                                target_evidence_ref=item["subject"]["evidence_ref"])

    def evaluate_exact_draft_successor(self, *, ctx, cursor_ref, expected_material_context_revision,
                                      target_artifact_pin, preparation_pin, proposal_record_pin,
                                      draft_artifact_pin, draft_preparation_pin, admitted_advisory):
        """Evaluate the exact unbound revision from currently admitted independent sources."""
        from contracts.tender_review import TenderAdmittedAdvisorySelectionV1

        inputs = dict(ctx=ctx, cursor_ref=cursor_ref,
            expected_material_context_revision=expected_material_context_revision,
            target_artifact_pin=target_artifact_pin, preparation_pin=preparation_pin,
            proposal_record_pin=proposal_record_pin)
        _, original, proposal = self._current_draft_proposal(**inputs)
        staged = self.prepare_exact_draft_successor(**inputs)
        if (staged["draft_artifact_pin"], staged["draft_preparation_pin"]) != (
                draft_artifact_pin, draft_preparation_pin):
            raise ValueError("DRAFT_SUCCESSOR_PIN_MISMATCH")
        selection = TenderAdmittedAdvisorySelectionV1.model_validate(admitted_advisory)
        prepared = self._preparation.resolve(ctx=ctx, artifact_pin=draft_artifact_pin,
            preparation_pin=draft_preparation_pin, purpose="RUNTIME_TARGET")
        identity, document = self._preparation.resolve_runtime_target(ctx=ctx,
            artifact_pin=draft_artifact_pin, preparation_pin=draft_preparation_pin)
        draft = self._artifacts.resolve(ctx=ctx, artifact_pin=draft_artifact_pin)
        exact = self._successor_item(original, proposal, identity, document, prepared)
        if exact["subject"]["evidence_ref"] != selection.target_evidence_ref:
            raise ValueError("DRAFT_ADVISORY_OCCURRENCE_MISMATCH")
        self._verify_official_draft_date(ctx=ctx, prepared=prepared, identity=identity,
            quote=exact["exact_quote"], proposal=proposal, facts_projection_pin=selection.facts_projection_pin)
        advisory = self._evaluate_admitted_advisory(ctx, (None, prepared, identity, document, draft),
                                                    selection, for_draft=True)
        self._current_draft_proposal(**inputs)
        if advisory.get("draft_proof"):
            from services.tender_draft_comparison import retain_check
            retain_check(self, inputs, advisory)
        return dict(**staged, disposition="ELIGIBLE_FOR_SCOPED_DRAFT_ONLY", verification=advisory)


    def apply_exact_draft_successor(self, *, ctx, cursor_ref, expected_material_context_revision,
                                   target_artifact_pin, preparation_pin, proposal_record_pin,
                                   draft_artifact_pin, draft_preparation_pin, admitted_advisory,
                                   predecessor_report_pin):
        """Bind only a verified draft in this signed session, then reopen its native report."""
        from contracts.ontology_workbench_context import BindLifecycleArtifactCommandV1
        from contracts.tender_review import TenderAdmittedAdvisorySelectionV1, TenderDocumentRevisionLinkV1
        from services.lifecycle_artifact_binding_service import LifecycleArtifactBindingService
        from services.ontology_admission_service import OntologyAdmissionService

        inputs = dict(ctx=ctx, cursor_ref=cursor_ref,
            expected_material_context_revision=expected_material_context_revision,
            target_artifact_pin=target_artifact_pin, preparation_pin=preparation_pin,
            proposal_record_pin=proposal_record_pin)
        prior = self.get_report(ctx=ctx, pin=predecessor_report_pin)
        link = TenderDocumentRevisionLinkV1(schema_version="tender_document_revision_link.v1",
            predecessor_report_pin=prior.pin(), proposal_record_pin=proposal_record_pin)
        selection = TenderAdmittedAdvisorySelectionV1.model_validate(admitted_advisory)
        proof = self.evaluate_exact_draft_successor(**inputs, draft_artifact_pin=draft_artifact_pin,
            draft_preparation_pin=draft_preparation_pin, admitted_advisory=selection)
        self._resolve_document_revision_link(ctx=ctx, link=link, successor_pin=draft_artifact_pin,
                                             successor_hash=proof["draft_source_hash"])

        cursor, _, proposal = self._current_draft_proposal(**inputs)
        projected = self._artifacts.list(ctx=ctx)
        if (projected.cursor_ref != cursor.cursor_ref or projected.material_context_revision != cursor.revision
                or projected.material_projection_hash != cursor.projection_basis_hash):
            raise ValueError("STALE_MATERIAL_CONTEXT")
        request = "tender-verified-draft:" + content_hash(dict(proposal=proposal.pin().model_dump(mode="json"),
            prior=prior.pin().model_dump(mode="json"), draft=draft_artifact_pin.model_dump(mode="json"),
            evidence=selection.model_dump(mode="json"), cursor=cursor.cursor_head_hash))

        prepared = self._preparation.resolve(ctx=ctx, artifact_pin=draft_artifact_pin,
            preparation_pin=draft_preparation_pin, purpose="RUNTIME_TARGET")
        draft_identity, draft_document = self._preparation.resolve_runtime_target(ctx=ctx,
            artifact_pin=draft_artifact_pin, preparation_pin=draft_preparation_pin)
        draft = self._artifacts.resolve(ctx=ctx, artifact_pin=draft_artifact_pin)
        detached = (None, prepared, draft_identity, draft_document, draft)
        report = self.save_report(ctx=ctx, command=TenderReviewReportCommandV1(
            request_id=request + ":report", idempotency_key=request + ":report",
            target_artifact_pin=draft_artifact_pin, preparation_pin=draft_preparation_pin,
            review_record_pins=(), expected_material_context_revision=cursor.revision,
            episode_pin=None, predecessor_report_pin=None, document_revision=link,
            admitted_advisory=selection, legal_verification_status="EVALUATED",
        ), detached_verification=(detached, proof["verification"], inputs))
        reopened = self.get_report(ctx=ctx, pin=report.pin())
        if reopened.document_revision != link or reopened.source_hash != proof["draft_source_hash"]:
            raise ValueError("DRAFT_SUCCESSOR_REOPEN_MISMATCH")

        def verify_before_commit():
            if self._record_head(proposal) != proposal.pin():
                raise ValueError("STALE_REVIEW_HEAD")
            OntologyAdmissionService.resolve_admitted_release(store=self._store,
                organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, release_pin=selection.release_pin)

        receipt = LifecycleArtifactBindingService(artifact_service=self._artifacts,
            preparation_service=self._preparation).bind(ctx=ctx, command=BindLifecycleArtifactCommandV1(
                schema_version="bind_lifecycle_artifact_command.v1", request_id=request,
                idempotency_key=request, ingress="DIRECT", artifact_pin=draft_artifact_pin,
                preparation_pin=draft_preparation_pin, lifecycle="RUNTIME", role="TARGET", binding_scope="SESSION",
                expected_collection_revision=projected.collection_revision, cursor_ref=cursor_ref,
                expected_projection_hash=projected.material_projection_hash,
                expected_material_context_revision=cursor.revision,
                expected_binding_set_pin=cursor.runtime_binding_set_pin,
                expected_binding_set_revision=projected.runtime_target.revision, insert_at=None,
                select_after_bind=False, expected_selection_pin=None, expected_selection_revision=None,
            ), verify_before_commit=verify_before_commit)
        changed = self._cursor(ctx, cursor_ref)
        self._target(ctx, changed, draft_artifact_pin, draft_preparation_pin)
        return dict(status="APPLIED_TO_SESSION_DRAFT_ONLY", binding_receipt=receipt,
                    report_pin=reopened.pin(), source_hash=reopened.source_hash,
                    draft_artifact_pin=draft_artifact_pin, draft_preparation_pin=draft_preparation_pin)


    def _document_revision_link(self, *, ctx, command, target):
        link = command.document_revision
        if link is None:
            return None
        return self._resolve_document_revision_link(ctx=ctx, link=link,
            successor_pin=command.target_artifact_pin, successor_hash=target[2].source_hash)

    def _resolve_document_revision_link(self, *, ctx, link, successor_pin, successor_hash):
        predecessor = self.get_report(ctx=ctx, pin=link.predecessor_report_pin)
        proposal = self.get_record(ctx=ctx, pin=link.proposal_record_pin)
        if (predecessor.session_ref != self._session or predecessor.admitted_advisory is not None
                or predecessor.episode_pin is not None or predecessor.target_artifact_pin == successor_pin
                or (predecessor.target_artifact_pin, predecessor.preparation_pin) !=
                    (proposal.target_artifact_pin, proposal.preparation_pin)
                or proposal.pin() != link.proposal_record_pin
                or proposal.status != "RECORDED" or proposal.action != "PROPOSE_CHANGE"
                or not proposal.proposed_replacement.strip()
                or link.proposal_record_pin not in predecessor.review_record_pins
                or proposal not in predecessor.records):
            raise ValueError("DOCUMENT_REVISION_PROPOSAL_BINDING_MISMATCH")
        if predecessor.source_hash == successor_hash:
            raise ValueError("DOCUMENT_REVISION_SUCCESSOR_NOT_CHANGED")
        return link.model_dump(mode="json")

    def save_record(self, *, ctx, command):
        command = TenderReviewRecordCommandV1.model_validate(command.model_dump(mode="json"))
        replay = self._replay(ctx, command, TenderReviewRecordV1)
        if replay is not None:
            return replay
        cursor = self._cursor(ctx, command.cursor_ref)
        target = self._target(ctx, cursor, command.target_artifact_pin, command.preparation_pin)
        entry, preparation, identity, document, _artifact = target
        dev_snapshot = None
        if command.dev_preview_pin is not None:
            from services.tender_dev_preview_service import TenderDevPreviewService
            dev_snapshot = TenderDevPreviewService(self).advisory_snapshot(ctx, command.dev_preview_pin, command, target)
        machine_status = None
        qualification = "SOURCE_DOCUMENTARY_ONLY"
        if command.professional_assessment_pin is not None and isinstance(command.subject, GovernedFindingSubjectV1):
            raise ValueError("SOURCE_ADVICE_REQUIRES_SOURCE_OCCURRENCE")
        if isinstance(command.subject, GovernedFindingSubjectV1):
            episode = self._episode(ctx, journey_ref=command.subject.journey_ref,
                                    episode_ref=command.subject.episode_pin.artifact_ref, target=target)
            if self.episode_pin(episode) != command.subject.episode_pin:
                raise ValueError("EPISODE_PIN_MISMATCH")
            findings = [finding for finding in episode.inspection_result.governed_findings
                        if finding.finding_id == command.subject.finding_pin.artifact_ref
                        and finding.finding_hash == command.subject.finding_pin.artifact_hash]
            if len(findings) != 1 or command.subject.finding_pin.artifact_kind != "governed_frame_finding":
                raise ValueError("FINDING_NOT_IN_EPISODE")
            finding = findings[0]
            evidence = [EvidenceRef.model_validate(dict(frozen)) for frozen in finding.model_dump(mode="json", by_alias=True)["evidenceRefs"]
                        if frozen.get("evidenceRef") == command.subject.evidence_ref]
            if len(evidence) != 1:
                raise ValueError("FINDING_EVIDENCE_NOT_IN_EPISODE")
            item = self._native_item(target, evidence[0])
            machine_status = finding.decision_status
            qualification = "NATIVE_FINDING_LIVE_UNQUALIFIED"
        else:
            if command.professional_assessment_pin is not None:
                from services.tender_professional_review import read_persisted
                from services.tender_scoped_review import read as read_scoped
                from contracts.tender_review import TenderScopedAdviceV1
                if command.professional_assessment_pin.artifact_kind != 'tender_professional_response':
                    raise ValueError('PROFESSIONAL_SUGGESTION_PIN_KIND_MISMATCH')
                advice = read_persisted(self, ctx, command.professional_assessment_pin)
                if (advice.pin() != command.professional_assessment_pin or advice.outcome != 'COMPLETE'
                    or not isinstance(advice.assessment, TenderScopedAdviceV1)
                    or not any(f.source_evidence_ref == command.subject.evidence_ref for f in advice.assessment.findings)):
                    raise ValueError('PROFESSIONAL_SUGGESTION_SUBJECT_MISMATCH')
                scoped = read_scoped(self, ctx, advice.review_pin)
                positions = [p for p in scoped.positions if p.occurrence and p.occurrence.evidence.evidence_ref == command.subject.evidence_ref]
                if len(positions) != 1:
                    raise ValueError('PROFESSIONAL_SUGGESTION_SUBJECT_MISMATCH')
                item = self._native_item(target, positions[0].occurrence.evidence)
            else:
                items = self._items(identity, document, preparation)
                subject = command.subject.model_dump(mode="json")
                matches = [item for item in items if item["subject"] == subject]
                item = matches[0] if len(matches) == 1 else None
        if item is None or (item["subject"]["source_block_ref"], item["subject"]["evidence_ref"], item["subject"]["selector_hash"]) != (command.subject.source_block_ref, command.subject.evidence_ref, command.subject.selector_hash):
            raise ValueError("SOURCE_SUBJECT_MISMATCH")
        self._validate_supporting_citations(ctx, command.supporting_citations)
        fields = command.model_dump(mode="json", exclude={"cursor_ref", "expected_material_context_revision", "target_artifact_pin", "preparation_pin"})
        if dev_snapshot is not None:
            fields['dev_preview_snapshot'] = dev_snapshot
        value = TenderReviewRecordV1.create(**self._basis(ctx, target), **fields, schema_version="tender_review_record.v1",
                                            predecessor_record_pin=fields["expected_head_pin"], exact_quote=item["exact_quote"],
                                            resolved_location=item["resolved_location"], input_qualification=qualification, machine_status=machine_status)

        def verify(*, replay):
            current = self._cursor(ctx, command.cursor_ref)
            if not replay:
                if current.revision != command.expected_material_context_revision:
                    raise ValueError("STALE_MATERIAL_CONTEXT")
                self._target(ctx, current, command.target_artifact_pin, command.preparation_pin)
                self._validate_supporting_citations(ctx, command.supporting_citations)
                if command.dev_preview_pin is not None:
                    TenderDevPreviewService(self).advisory_snapshot(ctx, command.dev_preview_pin, command, target)
        pin = self._store.publish_tender_review(artifact=value, command=command, verify_before_commit=verify)
        return self.get_record(ctx=ctx, pin=pin)

    def _replay(self, ctx, command, model):
        self._scope(ctx)
        request_hash = "sha256:" + content_hash(command.model_dump(mode="json"))
        pins = []
        for alias in ("request:" + command.request_id, "key:" + command.idempotency_key):
            row = self._store._connection.execute(
                sql_query("SELECT request_hash,receipt_ref,receipt_hash FROM workspace_operation_request_index "
                "WHERE organization_id=? AND workspace_id=? AND actor_ref=? AND operation=? AND request_id=?",'SELECT request_hash,receipt_ref,receipt_hash FROM workspace_operation_request_index WHERE organization_id=%s AND workspace_id=%s AND actor_ref=%s AND operation=%s AND request_id=%s'),
                (ctx.organization_id, ctx.workspace_id, ctx.user_id, model.KIND.upper(), alias),
            ).fetchone()
            if row is not None:
                if row[0] != request_hash:
                    raise ValueError("REQUEST_CONFLICT")
                pins.append(ArtifactPinV1(artifact_kind=model.KIND, artifact_ref=row[1], artifact_hash=row[2]))
        if pins:
            if any(pin != pins[0] for pin in pins):
                raise ValueError("REQUEST_CONFLICT")
            return self._get(ctx, pins[0], model)
        return None

    def _record_head(self, record):
        row = self._store._connection.execute(
            sql_query("SELECT record_ref,record_hash FROM tender_review_heads WHERE organization_id=? AND workspace_id=? "
            "AND session_ref=? AND target_ref=? AND target_hash=? AND subject_hash=? AND actor_ref=?",'SELECT record_ref,record_hash FROM tender_review_heads WHERE organization_id=%s AND workspace_id=%s AND session_ref=%s AND target_ref=%s AND target_hash=%s AND subject_hash=%s AND actor_ref=%s'),
            (record.organization_id, record.workspace_id, record.session_ref, record.target_artifact_pin.artifact_ref,
             record.target_artifact_pin.artifact_hash, content_hash(record.subject.model_dump(mode="json")), record.recorded_by),
        ).fetchone()
        return None if row is None else ArtifactPinV1(artifact_kind="tender_review_record", artifact_ref=row[0], artifact_hash=row[1])

    def _verify_official_draft_date(self, *, ctx, prepared, identity, quote, proposal, facts_projection_pin):
        if facts_projection_pin is None:
            return
        from contracts.tender_document_date_observation import TenderDocumentDateObservationV1
        from contracts.tender_observed_facts_projection import TenderObservedFactsProjectionReceiptV1
        from services.tender_official_notice_date import verified_binding_for_target

        scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
        projection = self._store.get(**scope, artifact_ref=facts_projection_pin.artifact_ref,
                                     contract_type=TenderObservedFactsProjectionReceiptV1)
        if projection is None or projection.pin() != facts_projection_pin:
            raise ValueError("DRAFT_INDEPENDENT_VERIFICATION_INVALID")
        for pin in projection.observation_receipts:
            if pin.artifact_kind == "tender_proof_observation":
                from contracts.tender_documentary_evidence import TenderProofObservationV1
                observed = self._store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=TenderProofObservationV1)
                if observed is None or observed.pin() != pin or observed.proposal != proposal.pin():
                    raise ValueError("DRAFT_PROPOSAL_BINDING_MISMATCH")
            if pin.artifact_kind != "tender_document_date_observation":
                continue
            observation = self._store.get(**scope, artifact_ref=pin.artifact_ref,
                                          contract_type=TenderDocumentDateObservationV1)
            if observation is None or observation.pin() != pin:
                raise ValueError("DRAFT_INDEPENDENT_VERIFICATION_INVALID")
            if observation.official_notice_binding is not None:
                binding = verified_binding_for_target(self, ctx, prepared=prepared, identity=identity,
                                                       occurrence=quote, proposal=proposal)
                if binding is None or binding.pin() != observation.official_notice_binding:
                    raise ValueError("DRAFT_QUALIFIED_EFFECTIVITY_UNAVAILABLE")

    def _evaluate_admitted_advisory(self, ctx, target, selection, *, for_draft=False):
        from contracts.normative_schema import NormativeSchemaContractV1, NormativeSchemaProposalEvidenceV1
        from contracts.ontology_paired_evaluation import ObservedFactsV1
        from contracts.ontology_admission import RuntimeExecutionEpochV1
        from contracts.tender_observed_facts_projection import TenderObservedFactsProjectionReceiptV1
        from services.deterministic_rule_evaluator import DeterministicRuleEvaluator
        from services.tender_advisory_execution import tender_advisory_epoch, evaluate_tender_advisory
        from services.normative_schema_production_service import NormativeSchemaProductionService
        from services.ontology_admission_service import OntologyAdmissionService
        from services.tender_observed_facts_projection_service import TenderObservedFactsProjectionService

        scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
        _, prepared, identity, document, _ = target
        occurrence = next((item for item in self._items(identity, document, prepared)
                           if item["subject"]["evidence_ref"] == selection.target_evidence_ref), None)
        if occurrence is None:
            raise ValueError("ADVISORY_TARGET_EVIDENCE_MISMATCH")
        evidence = EvidenceRef.model_validate(occurrence["evidence"])
        resolved = resolve_evidence_ref(evidence, document, artifact_ref=prepared.canonical_source_ir_pin.artifact_ref,
                                        selector_hash=evidence.selector_hash)
        if resolved.status not in {"exact", "relocated_exact"}:
            raise ValueError("ADVISORY_EXACT_TARGET_OCCURRENCE_REQUIRED")
        bundle, _, build, execution, compiled = OntologyAdmissionService.resolve_admitted_release(
            store=self._store, **scope, release_pin=selection.release_pin, permit_experimental_advisory=not for_draft)
        schema_pin, = (pin for pin in build.child_artifacts if pin.artifact_kind == "normative_schema_contract")
        schema, _ = NormativeSchemaProductionService.read_persisted(store=self._store, **scope, schema_pin=schema_pin)
        if not isinstance(schema, NormativeSchemaContractV1) or schema.source_scoped_eligibility_hash is None:
            raise ValueError("ADVISORY_EXACT_SOURCE_SCHEMA_REQUIRED")
        receipt = self._store.get(**scope, artifact_ref=schema.proposal_evidence_ref,
                                  contract_type=NormativeSchemaProposalEvidenceV1)
        context = json.loads(receipt.input_text)
        NormativeSchemaProductionService.source_evidence(context)
        formal = OntologyAdmissionService.experimental_reference_pin(self._store, scope, build)
        experimental = {}
        if formal is not None:
            dependency, = context["legal_source_context"]["authority"]["dependencies"]
            experimental = dict(experimental_reference_pin=formal,
                experimental_source_hash=dependency["source_content_hash"],
                experimental_source_review_hash=dependency["experimental_review_hash"])
        required = TenderObservedFactsProjectionService.required_fact_refs(compiled)
        facts = {}
        proof = None
        dispositions = []
        if selection.facts_projection_pin is not None:
            pin = selection.facts_projection_pin
            projection = self._store.get(**scope, artifact_ref=pin.artifact_ref,
                                         contract_type=TenderObservedFactsProjectionReceiptV1)
            compiled_pin = ArtifactPinV1(artifact_kind="compiled_rule_plan",
                artifact_ref=compiled.plan_ref, artifact_hash=compiled.plan_hash)
            if (projection is None or projection.pin() != pin or projection.compiled_plan != compiled_pin
                    or projection.normative_schema != schema_pin or projection.subject_binding is None
                    or projection.subject_binding.occurrence_evidence not in projection.target_evidence
                    or projection.required_fact_refs != required):
                raise ValueError("ADVISORY_FACT_PROJECTION_MISMATCH")
            binding = projection.subject_binding
            _, _, observed_occurrence = TenderObservedFactsProjectionService.resolve_subject(
                store=self._store, subject_binding=binding)
            if ((binding.source_ref, binding.source_hash, binding.canonical_source_ir) !=
                    (identity.source_identity_ref, identity.source_hash, prepared.canonical_source_ir_pin)
                    or observed_occurrence.selector_hash != evidence.selector_hash
                    or observed_occurrence.selector.exact_quote != occurrence["exact_quote"]):
                raise ValueError("ADVISORY_FACT_SUBJECT_MISMATCH")
            retained = self._store.get(**scope, artifact_ref=projection.observed_facts.artifact_ref,
                                       contract_type=ObservedFactsV1)
            if (retained is None or retained.facts_hash != projection.observed_facts.artifact_hash
                    or set(retained.facts) != set(required) - set(projection.unresolved_fact_refs)
                    or tuple(retained.evidence_refs) != tuple(pin.artifact_ref for pin in projection.target_evidence)):
                raise ValueError("ADVISORY_OBSERVED_FACTS_MISMATCH")
            definitions = {fact.fact_ref: fact for fact in schema.fact_definitions or ()}
            if any(ref not in definitions or not definitions[ref].accepts_value(value)
                    for ref, value in retained.facts.items()):
                raise ValueError("ADVISORY_OBSERVED_FACT_TYPE_MISMATCH")
            if projection.projector.artifact_kind == "tender_proof_projector":
                if not for_draft:
                    raise ValueError("DOCUMENTARY_HYPOTHESIS_DRAFT_ONLY")
                from services.tender_documentary_evidence import replay_proof_review

                proof = replay_proof_review(self, ctx, projection, retained, selection.release_pin,
                                            prepared, identity, document, schema, compiled)
            facts = retained.facts
            fact_evidence_refs = retained.evidence_refs
        else:
            fact_evidence_refs = ()
        candidate_pin, = (pin for pin in build.child_artifacts
                          if pin.artifact_kind == "normative_semantic_candidate_set")
        from services.normative_semantic_production_service import NormativeSemanticProductionService
        candidate = NormativeSemanticProductionService.read_persisted(
            store=self._store, **scope, candidate_pin=candidate_pin)
        epoch_inputs = dict(
            plan=compiled, release_ref=bundle.release_bundle_ref,
            canonical_source_ir_hash=candidate.canonical_source_ir_hash,
        )
        pin = selection.execution_epoch_pin
        if pin is None:
            epoch = tender_advisory_epoch(**epoch_inputs, evaluated_at=datetime.now(timezone.utc))
        else:
            epoch = self._store.get(**scope, artifact_ref=pin.artifact_ref,
                                    contract_type=RuntimeExecutionEpochV1)
            if epoch is None or epoch.pin() != pin:
                raise ValueError("TENDER_ADVISORY_EPOCH_PIN_MISMATCH")

        evaluated_at = epoch.business_effective_at
        observed = ObservedFactsV1.create(organization_id=ctx.organization_id,
            workspace_id=ctx.workspace_id, facts=facts,
            evidence_refs=tuple(sorted(set(fact_evidence_refs) | {selection.target_evidence_ref})),
            frozen_at=evaluated_at)
        evaluated = evaluate_tender_advisory(
            epoch=epoch, observed=observed, target_evidence_ref=selection.target_evidence_ref, **epoch_inputs,
        )
        self._store.put_many((observed, epoch))
        if for_draft:
            # This is a scoped internal draft assessment, not legal publication.
            # Require completed registered-source evidence, never an Advisor/Judge score or an aggregate NO_MATCH.
            from contracts.ontology_certification import NormativeAuthorityDependencySetV1
            from eos.legal_corpus_store import LegalCorpusStore
            from services.ontology_certification_successor_service import OntologyCertificationSuccessorService
            from services.tender_decision_verification_service import TenderDecisionVerificationService

            if selection.facts_projection_pin is None or not required or set(required) != set(facts):
                raise ValueError("DRAFT_QUALIFIED_FACTS_UNAVAILABLE")
            if proof is None:
                TenderObservedFactsProjectionService().replay_retained(
                    store=self._store, plan=compiled, schema=schema, projection=projection, observed_facts=retained)
            from contracts.semantic_kernel import ContextGraph

            context_pin = projection.subject_binding.context_graph
            case_graph = self._store.get(**scope, artifact_ref=context_pin.artifact_ref, contract_type=ContextGraph)
            if case_graph is None or case_graph.pin() != context_pin or case_graph.state != "ADMITTED":
                raise ValueError("DRAFT_ADMITTED_CASE_CONTEXT_REQUIRED")
            authorities = [p for p in build.child_artifacts if p.artifact_kind == "normative_authority_dependency_set"]
            if len(authorities) != 1:
                raise ValueError("DRAFT_QUALIFIED_AUTHORITY_UNAVAILABLE")
            authority_pin = authorities[0]
            authority = self._store.get(**scope, artifact_ref=authority_pin.artifact_ref,
                                       contract_type=NormativeAuthorityDependencySetV1)
            if authority is None or authority.set_hash != authority_pin.artifact_hash:
                raise ValueError("DRAFT_QUALIFIED_AUTHORITY_UNAVAILABLE")
            OntologyCertificationSuccessorService().verify_authority_dependencies(
                authority=authority, legal_store=LegalCorpusStore(self._preparation._design._knowledge._db_path))
            if proof is not None:
                # The proposal is hypothetical. Never populate the historical document-date field.
                gaps = TenderDecisionVerificationService.calendar_effectivity_gaps(
                    value=proof.assumed_day.isoformat(), authority=authority)
            else:
                gaps = TenderDecisionVerificationService.case_effectivity_gaps(facts=facts, authority=authority)
            if gaps:
                raise ValueError("DRAFT_QUALIFIED_EFFECTIVITY_UNAVAILABLE:" + ",".join(gaps))
            evaluator = DeterministicRuleEvaluator()
            for rule in compiled.rules:
                if rule.source_modality not in {"obligation", "prohibition"} or not rule.disposition_effects:
                    raise ValueError("DRAFT_EXPLICIT_NORM_DISPOSITION_REQUIRED")
                disposition = evaluator._scoped_disposition_from_evaluation(candidate=candidate, plan=compiled,
                    rule_id=rule.rule_id, observed_facts=observed, context_pin=projection.subject_binding.context_graph,
                    evaluation=evaluated)
                if disposition["proposed_outcome"] != "NO_VIOLATION_IN_SCOPE":
                    raise ValueError("DRAFT_SCOPED_VERIFICATION_NOT_AFFIRMATIVE")
                if proof is not None:
                    dispositions.append({k: disposition[k] for k in ("rule_id", "proposed_outcome", "reason_code")})
            if not compiled.rules:
                raise ValueError("DRAFT_EXPLICIT_NORM_DISPOSITION_REQUIRED")

        draft_proof = None
        if proof is not None:
            from services.tender_draft_comparison import changed_outcomes
            draft_proof = dict(observation=proof, dispositions=dispositions, facts_projection=projection.pin(),
                changes=changed_outcomes(epoch_inputs=epoch_inputs, epoch=epoch, observed=observed,
                    target_evidence_ref=selection.target_evidence_ref, candidate=candidate,
                    context_pin=context_pin, evaluator=evaluator))
        outcomes = {item.outcome for item in evaluated.rule_evaluations}
        return TenderAdmittedAdvisoryResultV1(release_pin=selection.release_pin, execution_epoch_pin=epoch.pin(),
            draft_proof=draft_proof,
            certified_execution_pin=ArtifactPinV1(
            artifact_kind="certified_semantic_execution_plan", artifact_ref=execution.execution_plan_ref,
            artifact_hash=execution.execution_plan_hash), compiled_plan_pin=ArtifactPinV1(
            artifact_kind="compiled_rule_plan", artifact_ref=compiled.plan_ref, artifact_hash=compiled.plan_hash),
            target_evidence=occurrence, legal_sections=tuple(context["legal_source_context"]["sections"]),
            facts_projection_pin=selection.facts_projection_pin, unknown_fact_refs=tuple(sorted(set(required) - facts.keys())),
            rule_evaluations=tuple(item.model_dump(mode="json") for item in evaluated.rule_evaluations),
            justifications=evaluated.justifications,
            diagnostic_summary="MATCH" if "MATCH" in outcomes else "UNKNOWN" if "UNKNOWN" in outcomes else "NO_MATCH",
            authority_scope="EXPERIMENTAL_ARTICLE33_ADVISORY" if formal else "BOUNDED_INTERNAL_ADVISORY",
            platform_warning="ADVISORY_NOT_A_LEGAL_FINDING", **experimental).model_dump(mode="json")

    def save_report(self, *, ctx, command, detached_verification=None):
        candidate_command = isinstance(command, TenderCandidateReportCommandV1)
        command_model = TenderCandidateReportCommandV1 if candidate_command else TenderReviewReportCommandV1
        command = command_model.model_validate(command.model_dump(mode="json"))
        if candidate_command and command.document_revision is not None:
            raise ValueError('DOCUMENT_REVISION_CANDIDATE_REPORT_UNSUPPORTED')
        report_model = (TenderReviewReportV3 if command.document_revision is not None else
                        TenderReviewReportV2 if candidate_command else TenderReviewReportV1)
        replay = self._replay(ctx, command, report_model)
        if replay is not None:
            return replay
        cursor = self._cursor(ctx)
        predecessor = (None if command.predecessor_report_pin is None
                       else self.get_report(ctx=ctx, pin=command.predecessor_report_pin))
        if predecessor is not None and predecessor.target_artifact_pin != command.target_artifact_pin:
            raise ValueError("REPORT_INPUT_TASK_MISMATCH")
        report_cursor = cursor
        if command.historical_material_context_revision is not None:
            if cursor.revision != command.expected_material_context_revision:
                raise ValueError("STALE_MATERIAL_CONTEXT")
            if command.historical_material_context_revision >= cursor.revision:
                raise ValueError("HISTORICAL_REPORT_REVISION_REQUIRED")
            if (predecessor.preparation_pin != command.preparation_pin
                    or predecessor.episode_pin is not None or predecessor.admitted_advisory is not None):
                raise ValueError("HISTORICAL_REPORT_PREDECESSOR_MISMATCH")
            report_cursor = self._artifacts._cursors.get_revision(
                ctx=ctx, cursor_ref=cursor.cursor_ref, revision=command.historical_material_context_revision,
            )
            if report_cursor.runtime_binding_set_pin == cursor.runtime_binding_set_pin:
                raise ValueError("HISTORICAL_REPORT_TARGET_REQUIRED")
        if detached_verification is None:
            target = self._target(ctx, report_cursor, command.target_artifact_pin, command.preparation_pin)
        else:
            target, _advisory, draft_inputs = detached_verification
            if (command.document_revision is None or command.admitted_advisory is None or predecessor is not None
                    or command.episode_pin is not None or command.document_decision is not None
                    or target[1].artifact_pin != command.target_artifact_pin
                    or target[1].preparation_hash != command.preparation_pin.artifact_hash):
                raise ValueError("DRAFT_REPORT_SCOPE_MISMATCH")
            self._current_draft_proposal(**draft_inputs)
        document_revision = self._document_revision_link(ctx=ctx, command=command, target=target)
        records = tuple(self.get_record(ctx=ctx, pin=pin) for pin in command.review_record_pins)
        for record in records:
            if record.target_artifact_pin != command.target_artifact_pin or record.preparation_pin != command.preparation_pin:
                raise ValueError("REPORT_INPUT_TASK_MISMATCH")
        for record in records:
            if record.dev_preview_pin is not None:
                from services.tender_dev_preview_service import TenderDevPreviewService
                TenderDevPreviewService(self).advisory_snapshot(ctx, record.dev_preview_pin, record, target)
        if command.episode_pin is not None and any(r.dev_preview_pin for r in records):
            raise ValueError('DEV_ADVISORY_CANNOT_ENTER_NATIVE_FINDINGS')
        subjects = [content_hash(record.subject.model_dump(mode="json")) for record in records]
        if len(subjects) != len(set(subjects)):
            raise ValueError("REPORT_CONFLICTING_SUBJECT_HEADS")
        episode = None
        if command.episode_pin is not None:
            episode = self._episode(ctx, episode_ref=command.episode_pin.artifact_ref, target=target)
            if self.episode_pin(episode) != command.episode_pin:
                raise ValueError("EPISODE_PIN_MISMATCH")
        for record in records:
            if isinstance(record.subject, GovernedFindingSubjectV1) and record.subject.episode_pin != command.episode_pin:
                raise ValueError("REPORT_EPISODE_MISMATCH")
        inventory = [] if episode is None else [dict(artifact_kind="governed_frame_finding", artifact_ref=finding.finding_id, artifact_hash=finding.finding_hash)
                                               for finding in episode.inspection_result.governed_findings]
        reviewed = {(record.subject.finding_pin.artifact_ref, record.subject.finding_pin.artifact_hash)
                    for record in records if isinstance(record.subject, GovernedFindingSubjectV1) and record.status == "RECORDED"}
        unreviewed = [pin for pin in inventory if (pin["artifact_ref"], pin["artifact_hash"]) not in reviewed]
        compliance = []
        if episode is not None:
            from pydantic import TypeAdapter
            from services.tender_legal_compliance_service import TenderLegalComplianceService
            compliance = TypeAdapter(list).dump_python(list(
                TenderLegalComplianceService.read_episode(store=self._store, episode=episode)), mode="json")
        from contracts.tender_legal_compliance import freeze_assessment_selection
        selections = [item.model_dump(mode="json") for item in freeze_assessment_selection(inventory=inventory, entries=compliance)]
        extra = {}
        previous_findings = ()
        if command.include_document_coverage or command.external_amendment:
            from services.tender_report_lifecycle import documentary_snapshot
            extra, previous_findings = documentary_snapshot(self, ctx, command, target, records)
        if document_revision is not None:
            extra["document_revision"] = document_revision
            extra["legal_verification_status"] = command.legal_verification_status
        if command.admitted_advisory is not None:
            if episode is not None or candidate_command or records:
                raise ValueError("ADVISORY_REPORT_SCOPE_MISMATCH")
            extra["admitted_advisory"] = (self._evaluate_admitted_advisory(ctx, target, command.admitted_advisory)
                if detached_verification is None else detached_verification[1])
        if command.document_decision is not None:
            if episode is not None or candidate_command or command.admitted_advisory is not None:
                raise ValueError("DOCUMENT_DECISION_REPORT_SCOPE_MISMATCH")
            from agents.core_decision_context import read_document_decision_result

            selection = command.document_decision
            saved_result = read_document_decision_result(
                ctx, store=self._store, session_id=self._session, basis_pin=selection.continuation_basis,
                preparation_pin=command.preparation_pin, formation_pin=selection.formation,
            )
            checks = saved_result.claim_checks
            if checks is not None:
                from services.tender_scoped_review import verify_related_report

                verify_related_report(target, records, checks)
            extra["document_decision"] = dict(
                **({"claim_checks": checks.model_dump(mode="json")} if checks is not None else {}),
                selection=selection.model_dump(mode="json"), message_id=saved_result.message_id,
                answer=saved_result.answer, evidence=[pin.model_dump(mode="json") for pin in saved_result.evidence],
                unresolved_questions=list(saved_result.unresolved_questions),
            )
        if candidate_command:
            if cursor.revision != command.expected_material_context_revision or cursor.cursor_ref != command.cursor_ref:
                raise ValueError('STALE_MATERIAL_CONTEXT')
            from services.tender_documentary_candidate import prepare_candidate, attach_candidate
            prepared_candidate = prepare_candidate(self, ctx, command, target)
            packet = self._invoke_candidate_query(ctx, prepared_candidate[0].request)
            extra['documentary_candidates'] = [attach_candidate(command, prepared_candidate, packet).model_dump(mode='json')]
        report_schema = ("tender_review_report.v3" if report_model is TenderReviewReportV3 else
                         "tender_review_report.v2" if candidate_command else "tender_review_report.v1")
        projection_schema = ("tender_review_report_projection.v3" if report_model is TenderReviewReportV3 else
                             "tender_review_report_projection.v2" if candidate_command else "tender_review_report_projection.v1")
        revision_limitations = {
            "UNAVAILABLE_NO_ELIGIBLE_LAW_PACK": "LEGAL_AUTOMATION_UNAVAILABLE_NO_ELIGIBLE_LAW_PACK",
            "UNSUPPORTED": "LEGAL_AUTOMATION_UNSUPPORTED",
        }
        if command.document_decision is not None:
            coverage, analysis_limit = "DOCUMENT_DECISION_PROPOSED", "DOCUMENT_REVIEW_ADVISORY"
        elif command.admitted_advisory is not None:
            coverage, analysis_limit = "ADMITTED_SOURCE_SCOPED_ADVISORY", "BOUNDED_INTERNAL_ADVISORY"
        elif episode is not None:
            coverage, analysis_limit = "NATIVE_CANDIDATE_SCOPE_LIVE_UNQUALIFIED", "AUTOMATION_LIVE_UNQUALIFIED"
        elif any(record.professional_assessment_pin for record in records):
            coverage = "SOURCE_GROUNDED_ADVICE_RECORDED_NATIVE_INSPECTION_NOT_RUN"
            analysis_limit = "MODEL_ADVICE_UNVERIFIED_NATIVE_INSPECTION_NOT_RUN"
        else:
            coverage, analysis_limit = "MANUAL_RECORDED_SCOPE_AUTOMATION_NOT_RUN", "AUTOMATION_NOT_RUN"
        limitations = [analysis_limit, "LEGAL_CORRECTNESS_UNQUALIFIED", "HUMAN_VALUE_UNMEASURED",
                       "INCOMPLETE_SOURCE_REVIEW_INVENTORY"]
        if revision_limit := revision_limitations.get(command.legal_verification_status):
            limitations.append(revision_limit)
        if any(record.dev_preview_pin for record in records):
            limitations.extend(("DEVELOPMENT / NOT LEGALLY CERTIFIED", "DEV_EVALUATION_UNKNOWN_IS_NOT_UNLAWFUL_CONDUCT"))
        value = report_model.create(**self._basis(ctx, target), **extra, schema_version=report_schema,
                                            request_id=command.request_id, idempotency_key=command.idempotency_key,
                                            review_record_pins=[pin.model_dump(mode="json") for pin in command.review_record_pins],
                                            records=[record.model_dump(mode="json") for record in records],
                                            predecessor_report_pin=None if command.predecessor_report_pin is None else command.predecessor_report_pin.model_dump(mode="json"),
                                            episode_pin=None if episode is None else command.episode_pin.model_dump(mode="json"),
                                            native_context_pin=None if episode is None else self._inspection_pin(episode.inspection_context, "runtime_semantic_inspection_context.v1"),
                                            native_result_pin=None if episode is None else self._inspection_pin(episode.inspection_result, "runtime_semantic_inspection_result.v1"),
                                            native_basis_snapshot=None if episode is None else dict(docx_projection_policy="tender_native_report_docx.v2", findings=[finding.model_dump(mode="json", by_alias=True) for finding in episode.inspection_result.governed_findings],
                                                                                                  source_regions=[region.model_dump(mode="json") for region in episode.inspection_context.source_regions],
                                                                                                  compliance_decisions=compliance,
                                                                                                  compliance_selection=selections,
                                                                                                  compliance_originals=self._compliance_originals(ctx=ctx, target=target, entries=compliance)),
                                            native_finding_inventory=inventory, unreviewed_finding_pins=unreviewed,
                                            coverage=coverage, limitations=limitations,
                                            projection_version=projection_schema)

        def verify(*, replay):
            current = self._cursor(ctx, cursor.cursor_ref)
            if not replay:
                if current.revision != command.expected_material_context_revision:
                    raise ValueError("STALE_MATERIAL_CONTEXT")
                if detached_verification is None:
                    self._target(ctx, report_cursor, command.target_artifact_pin, command.preparation_pin)
                else:
                    self._current_draft_proposal(**detached_verification[2])
                    self._preparation.resolve(ctx=ctx, artifact_pin=command.target_artifact_pin,
                        preparation_pin=command.preparation_pin, purpose="RUNTIME_TARGET")
                for record in (*records, *previous_findings):
                    if self._record_head(record) != record.pin():
                        raise ValueError("STALE_REVIEW_HEAD")
                if command.admitted_advisory is None and {pin.artifact_ref for pin in self._task_heads(ctx, command.target_artifact_pin, episode_pin=command.episode_pin, preparation_pin=command.preparation_pin)} != {pin.artifact_ref for pin in command.review_record_pins}:
                    raise ValueError("REPORT_INCOMPLETE_MANIFEST")
        pin = self._store.publish_tender_review(artifact=value, command=command, verify_before_commit=verify)
        return self.get_report(ctx=ctx, pin=pin)

    def _invoke_candidate_query(self, ctx, request):
        import threading
        if threading.current_thread() is not threading.main_thread():
            raise ValueError('NATIVE_MAIN_THREAD_REQUIRED')
        from services.source_text_query_service import SourceTextQueryService
        from contracts.knowledge_classification import RuntimeContextDTO
        from agents.hermes_boundary_provider import SemantierExecutionBoundaryProvider
        actor = RuntimeContextDTO(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
            actor_id=ctx.user_id, session_id=self._session)
        boundary = SemantierExecutionBoundaryProvider().for_workspace_actor(actor, source="tender-documentary")
        root = ctx.workspace_root.parent.parent
        db = self._preparation._design._extraction._db_path
        service = SourceTextQueryService(runtime_root=root, db_path=db, authority_resolver=self._artifacts._authority)
        return service.invoke(request, actor_context=actor, boundary=boundary)

    def export_report(self, *, ctx, pin):
        # Wire digest is independent of the canonical self-bearing artifact hash.
        return canonical_json(self.get_report(ctx=ctx, pin=pin).model_dump(mode="json")).encode("utf-8")


    def download_revision_draft(self, *, ctx, report_pin):
        """Return only the exact retained DOCX for this evaluated successor."""
        from storage.workspace_artifact_blob_store import WorkspaceArtifactBlobStore

        report = self.get_report(ctx=ctx, pin=report_pin)
        if (report.schema_version != "tender_review_report.v3" or not report.document_revision
                or not report.admitted_advisory or report.legal_verification_status != "EVALUATED"):
            raise ValueError("EVALUATED_DRAFT_REVISION_REQUIRED")
        self.report_source(ctx=ctx, pin=report_pin)
        artifact = self._artifacts.resolve(ctx=ctx, artifact_pin=report.target_artifact_pin)
        if (artifact.content_hash != report.source_hash or
                artifact.media_type != "application/vnd.openxmlformats-officedocument.wordprocessingml.document"):
            raise ValueError("DRAFT_DOCX_SOURCE_MISMATCH")
        blobs = WorkspaceArtifactBlobStore(ctx=ctx, max_bytes=self._artifacts._max_bytes)
        with blobs.exact_get(byte_owner_ref=artifact.byte_owner_ref, expected_hash=report.source_hash,
                             expected_size=artifact.byte_size) as source:
            return source.read()

    def export_native_docx(self, *, ctx, report_pin):
        """Publish only from the exact frozen native report, through workspace custody."""
        from hashlib import sha256
        from io import BytesIO
        from contracts.tender_review import TenderReviewDocxDerivativeV1
        from storage.workspace_artifact_blob_store import WorkspaceArtifactBlobStore
        from services.tender_review_docx import render_native_report_docx
        report = self.get_report(ctx=ctx, pin=report_pin)
        if any((record.dev_preview_snapshot or {}).get("combined_context") for record in report.records):
            raise ValueError("DUAL_SOURCE_EXPORT_NOT_SUPPORTED")
        artifact = self._artifacts.resolve(ctx=ctx, artifact_pin=report.target_artifact_pin)
        if artifact.media_type != "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            raise ValueError("DOCX_ORIGINAL_REQUIRED")
        identity, document = self._preparation.resolve_runtime_target(ctx=ctx,
            artifact_pin=report.target_artifact_pin, preparation_pin=report.preparation_pin)
        if (identity.source_identity_ref, identity.source_hash) != (report.source_identity_ref, report.source_hash):
            raise ValueError("REPORT_SOURCE_PIN_MISMATCH")
        blobs = WorkspaceArtifactBlobStore(ctx=ctx, max_bytes=self._artifacts._max_bytes)
        with blobs.exact_get(byte_owner_ref=artifact.byte_owner_ref, expected_hash=artifact.content_hash,
                             expected_size=artifact.byte_size) as source:
            rendered, manifest = render_native_report_docx(report=report, document=document, source_bytes=source.read(), incremental=True)
        digest = sha256(rendered).hexdigest()
        byte_ref = f"artifacts/workspace-originals/sha256/{digest[:2]}/{digest}"
        fields = {name: getattr(report, name) for name in (
            "organization_id", "workspace_id", "session_ref", "task_key", "target_artifact_pin",
            "preparation_pin", "source_identity_ref", "source_hash", "canonical_source_ir_pin",
            "recorded_by", "recorded_at", "documentary_status")}
        # Retain the report timestamp and actor: retries do not create successor opinions.
        from pydantic import TypeAdapter
        fields = TypeAdapter(dict).dump_python(fields, mode="json")
        derivative = TenderReviewDocxDerivativeV1.create(**fields,
            schema_version="tender_review_docx_derivative.v1", report_pin=report_pin.model_dump(mode="json"),
            request_id="native-docx:v6:" + report.report_hash[7:], idempotency_key="native-docx:v6:" + report.report_hash[7:],
            content_hash="sha256:" + digest, byte_size=len(rendered), byte_owner_ref=byte_ref,
            projection_manifest=manifest)
        self._scope(ctx)
        stage = blobs.stage(byte_stream=BytesIO(rendered), expected_hash=derivative.content_hash,
            expected_size=derivative.byte_size, original_name="annotated-tender.docx",
            declared_media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        try:
            self._scope(ctx)
            if blobs.publish(stage=stage, artifact_ref=derivative.derivative_ref) != byte_ref:
                raise ValueError("NATIVE_DOCX_BYTE_OWNER_MISMATCH")
            self._store.put(derivative)
        finally:
            blobs.discard_stage(stage_ref=stage.stage_ref)
        return derivative

    def download_native_docx(self, *, ctx, pin):
        """Read the retained derivative; never rerun its projection on download."""
        from contracts.tender_review import ADMITTED_ADVISORY_DOCX_POLICY, TenderReviewDocxDerivativeV1
        from services.tender_review_docx import admitted_advisory_docx_binding
        from storage.workspace_artifact_blob_store import WorkspaceArtifactBlobStore
        derivative = self._get(ctx, pin, TenderReviewDocxDerivativeV1)
        report = self.get_report(ctx=ctx, pin=derivative.report_pin)
        if derivative.projection_manifest.get('native_projection_policy') == 'tender_documentary_opinion_docx.v3':
            expected_projections = [dict(record_pin=r.pin().model_dump(mode='json'),
                preview_pin=r.dev_preview_pin.model_dump(mode='json'), projection=r.dev_preview_snapshot['missing_basis'])
                for r in report.records if r.dev_preview_snapshot and r.dev_preview_snapshot.get('missing_basis') is not None]
            if derivative.projection_manifest.get('missing_basis_projections') != expected_projections:
                raise ValueError('NATIVE_DOCX_MISSING_BASIS_MANIFEST_MISMATCH')
        expected_decisions = [
            raw["decision"] for raw in (report.native_basis_snapshot or {}).get("compliance_decisions", ())]
        from contracts.semantic_kernel import DecisionRecord
        expected_pins = [DecisionRecord.model_validate(raw).pin().model_dump(mode="json") for raw in expected_decisions]
        if report.admitted_advisory is not None:
            expected_policy = ADMITTED_ADVISORY_DOCX_POLICY
            if derivative.projection_manifest.get('admitted_advisory_binding') != admitted_advisory_docx_binding(report):
                raise ValueError('ADVISORY_DOCX_REPORT_BINDING_MISMATCH')
        elif derivative.projection_manifest.get("comment_writer_version") in {"native_ooxml_comments.v3", "native_ooxml_comments.v4"}:
            if report.episode_pin is not None:
                expected_policy = "tender_native_report_docx.v3"
            elif any(r.dev_preview_snapshot and r.dev_preview_snapshot.get("missing_basis") is not None
                     for r in report.records):
                expected_policy = "tender_documentary_opinion_docx.v3"
            else:
                expected_policy = "tender_documentary_opinion_docx.v2"
        else:
            default_policy = ("tender_documentary_opinion_docx.v1" if report.episode_pin is None and report.records
                              else "tender_native_report_docx.v1")
            expected_policy = (report.native_basis_snapshot or {}).get("docx_projection_policy", default_policy)
        if ((derivative.target_artifact_pin, derivative.preparation_pin, derivative.source_hash,
             derivative.source_identity_ref, derivative.canonical_source_ir_pin) != (
            report.target_artifact_pin, report.preparation_pin, report.source_hash,
            report.source_identity_ref, report.canonical_source_ir_pin)
            or derivative.projection_manifest.get("decision_pins") != expected_pins
            or derivative.projection_manifest.get("native_projection_policy") != expected_policy):
            raise ValueError("NATIVE_DOCX_REPORT_BINDING_MISMATCH")
        blobs = WorkspaceArtifactBlobStore(ctx=ctx, max_bytes=self._artifacts._max_bytes)
        with blobs.exact_get(byte_owner_ref=derivative.byte_owner_ref, expected_hash=derivative.content_hash,
                             expected_size=derivative.byte_size) as stream:
            return derivative, stream.read()

    @staticmethod
    def episode_pin(episode):
        return ArtifactPinV1(artifact_kind="tender_journey_inspection_episode", artifact_ref=episode.transition_id,
                             artifact_hash="sha256:" + content_hash(episode.model_dump(mode="json")))

    @staticmethod
    def _inspection_pin(artifact, kind):
        ref_field, hash_field = ("context_ref", "context_hash") if kind.split(".")[0].endswith("context") else ("result_ref", "result_hash")
        return dict(artifact_kind=kind, artifact_ref=getattr(artifact, ref_field), artifact_hash=getattr(artifact, hash_field))

    def _episode(self, ctx, *, episode_ref, target, journey_ref=None):
        self._scope(ctx)
        if self._journeys is None or self._inspection is None:
            raise ValueError("NATIVE_EPISODE_NOT_SELECTED")
        head = self._journeys._store.get_session_journey(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
                                                        actor_ref="user:" + ctx.user_id, session_ref=self._session)
        if head is None or journey_ref is not None and head.journey_id != journey_ref:
            raise ValueError("EPISODE_SESSION_MISMATCH")
        episode = self._journeys.resolve_inspection_episode(ctx=ctx, journey_id=head.journey_id, transition_id=episode_ref,
                                                           inspection_service=self._inspection, authority_resolver=self._artifacts._authority)
        _entry, preparation, identity, _document, _artifact = target
        result = episode.inspection_result
        if (result.source_identity_ref, result.source_hash, result.canonical_source_ir_ref, result.canonical_source_ir_hash) != (
            identity.source_identity_ref, identity.source_hash, preparation.canonical_source_ir_pin.artifact_ref, preparation.canonical_source_ir_pin.artifact_hash):
            raise ValueError("EPISODE_SOURCE_MISMATCH")
        return episode

    @staticmethod
    def _native_item(target, evidence):
        _entry, preparation, identity, document, _artifact = target
        if evidence.source_identity_ref != identity.source_identity_ref or (evidence.organization_id, evidence.workspace_id) != (identity.organization_id, identity.workspace_id):
            raise ValueError("FINDING_SOURCE_MISMATCH")
        location = resolve_evidence_ref(evidence, document, artifact_ref=preparation.canonical_source_ir_pin.artifact_ref,
                                        selector_hash=evidence.selector_hash)
        if location.status not in ("exact", "relocated_exact"):
            raise ValueError("SOURCE_SUBJECT_MISMATCH")
        return dict(subject=dict(source_block_ref=evidence.provenance.get("source_block_id"),
                                 evidence_ref=evidence.evidence_ref, selector_hash=evidence.selector_hash),
                    exact_quote=location.matched_text, resolved_location=location.location,
                    evidence=evidence.model_dump(mode="json", by_alias=True))


    def _task_heads(self, ctx, target_pin, *, episode_pin=None, preparation_pin=None):
        rows = self._store._connection.execute(
            sql_query("SELECT record_ref,record_hash FROM tender_review_heads WHERE organization_id=? AND workspace_id=? AND session_ref=? "
            "AND target_ref=? AND target_hash=? AND actor_ref=? ORDER BY record_ref",'SELECT record_ref,record_hash FROM tender_review_heads WHERE organization_id=%s AND workspace_id=%s AND session_ref=%s AND target_ref=%s AND target_hash=%s AND actor_ref=%s ORDER BY record_ref'),
            (ctx.organization_id, ctx.workspace_id, self._session, target_pin.artifact_ref, target_pin.artifact_hash, ctx.user_id),
        ).fetchall()
        pins = tuple(ArtifactPinV1(artifact_kind="tender_review_record", artifact_ref=row[0], artifact_hash=row[1]) for row in rows)
        # Context keeps every actual head for optimistic review CAS/history. A
        # report manifest is complete only within its exact preparation version.
        records = ((pin, self.get_record(ctx=ctx, pin=pin)) for pin in pins)
        return tuple(pin for pin, record in records
                     if (preparation_pin is None or record.preparation_pin == preparation_pin)
                     and (not isinstance(record.subject, GovernedFindingSubjectV1)
                          or record.subject.episode_pin == episode_pin))

"""Authenticated documentary review; no endpoint runs an inspection or activates law."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import sys
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agents.route_policy import RouteAuthorizationClass
from agents.webapi.deps import require_route_authorization
from contracts.ontology_building import ArtifactPinV1
from contracts.tender_review import TenderReviewRecordCommandV1, TenderReviewReportCommandV1, TenderCandidateReportCommandV1
from contracts.runtime_context_reconstruction import ARTIFACT_SCHEMA_REGISTRY
from eos.artifact_hashing import canonical_json, content_hash
from services.tender_review_service import TenderReviewService
from services.runtime_errors import RuntimeContextError

router = APIRouter(tags=["tender-review"])


def _query(request, allowed, required=()):
    values = request.query_params
    if set(values) - set(allowed) or any(len(values.getlist(key)) != 1 for key in values) or any(not values.get(key) for key in required):
        raise HTTPException(400, "INVALID_QUERY")
    return dict(values)


@contextmanager
def _owner(request, *, cursor_ref=None, native=False, adoption=False):
    from agents.webapi.ontology_workbench_context_routes import _workbench_owner_context
    from services.workspace_artifact_service import WorkspaceArtifactService
    from services.workspace_artifact_preparation_service import WorkspaceArtifactPreparationService, KnowledgeDesignSourcePreparationAdapter
    from storage.knowledge_extraction_store import KnowledgeExtractionStore
    from storage.workbench_projection_cursor_store import WorkbenchProjectionCursorStore
    ctx = require_route_authorization(request, authorization_class=RouteAuthorizationClass.SELF_ONLY,
                                       route_hint=f"{request.method} {request.url.path}")
    sessions = request.headers.getlist("X-Workbench-Session-Ref")
    if len(sessions) != 1 or not sessions[0].strip():
        raise HTTPException(401, "AUTHORITY_CONTEXT_REQUIRED")
    owners = None
    extraction = None
    journey = None
    try:
        owners = _workbench_owner_context(ctx=ctx, session_locator=sessions[0], channel="web")
        cursors = WorkbenchProjectionCursorStore(build_store=owners.build_store, authority_resolver=owners.authority_resolver,
                                                 session_resolver=owners.session_resolver, session_ref=owners.session_ref)
        artifacts = WorkspaceArtifactService(build_store=owners.build_store, authority_resolver=owners.authority_resolver,
                                             max_bytes=int(os.environ.get("SEMANTIER_WORKSPACE_ARTIFACT_MAX_BYTES", "20971520")),
                                             cursor_store=cursors, cursor_ref=cursor_ref)
        extraction = KnowledgeExtractionStore(owners.source_registry._db_path)
        preparation = WorkspaceArtifactPreparationService(artifact_service=artifacts,
            design_adapter=KnowledgeDesignSourcePreparationAdapter(artifact_service=artifacts,
                knowledge_store=owners.source_registry, extraction_store=extraction))
        inspection = None
        if native:
            from services.tender_journey_service import TenderJourneyService
            from agents.webapi.tender_document_review_routes import _runtime_semantic_inspection_service
            journey = TenderJourneyService(ctx.workspace_root)
            inspection = _runtime_semantic_inspection_service(ctx, read_only=True)
        service = TenderReviewService(artifact_service=artifacts, preparation_service=preparation, session_ref=owners.session_ref,
                                       journey_service=journey, inspection_service=inspection)
        if adoption:
            from services.tender_owner_adoption_service import TenderOwnerAdoptionService
            from storage.graph_intent_brief_store import GraphIntentBriefStore
            service._adoption_service = TenderOwnerAdoptionService(
                store=owners.build_store, authority_resolver=owners.authority_resolver,
                intent_store=GraphIntentBriefStore(ctx.workspace_root, organization_id=str(ctx.organization_id),
                    workspace_id=str(ctx.workspace_id), source_registry=owners.source_registry))
            service._adoption_actor = owners.actor_context
        yield ctx, service
    except HTTPException:
        raise
    except (RuntimeContextError, PermissionError) as exc:
        raise HTTPException(403, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, "DOCUMENTARY_ARTIFACT_NOT_FOUND") from exc
    except ValidationError as exc:
        raise HTTPException(400, "INVALID_DOCUMENTARY_REQUEST") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    finally:
        if journey is not None:
            journey.close()
        if extraction is not None:
            extraction._conn.close()
        if owners is not None:
            owners.build_store.close()
            owners.source_registry.close()


def _pin(kind, ref, digest):
    try:
        return ArtifactPinV1(artifact_kind=kind, artifact_ref=ref, artifact_hash=digest)
    except ValidationError as exc:
        raise HTTPException(400, "INVALID_DOCUMENTARY_PIN") from exc


def _artifact_registrations_by_kind():
    from storage import ontology_build_store
    from contracts import ontology_admission
    models_by_schema = {}
    modules = [ontology_build_store, ontology_admission]
    modules.extend(module for name, module in tuple(sys.modules.items())
                   if name.startswith("contracts.") and module is not None)
    for module in modules:
        for candidate in vars(module).values():
            if not isinstance(candidate, type) or not issubclass(candidate, BaseModel):
                continue
            field = candidate.model_fields.get("schema_version")
            schema = getattr(field, "default", None)
            if isinstance(schema, str):
                bucket = models_by_schema.setdefault(schema, [])
                if candidate not in bucket:
                    bucket.append(candidate)
    result = {}
    for schema, (ref_field, hash_field) in ontology_build_store._IDENTITY_FIELDS.items():
        candidates = [model for model in models_by_schema.get(schema, ())
                     if model.model_fields.get("schema_version") is not None]
        if len(candidates) != 1:
            continue
        registered = ARTIFACT_SCHEMA_REGISTRY.get(schema)
        kind = registered.artifact_kind if registered is not None else schema.rsplit(".v", 1)[0]
        result.setdefault(kind, []).append((schema, candidates[0], ref_field, hash_field))
    return result


def _pack_pins(value):
    if isinstance(value, dict):
        if {"artifact_kind", "artifact_ref", "artifact_hash"} <= value.keys():
            try:
                yield ArtifactPinV1.model_validate({
                    "artifact_kind": value["artifact_kind"],
                    "artifact_ref": value["artifact_ref"],
                    "artifact_hash": value["artifact_hash"],
                })
            except ValidationError:
                pass
        for child in value.values():
            yield from _pack_pins(child)
    elif isinstance(value, list):
        for child in value:
            yield from _pack_pins(child)


def _artifact_pin(artifact):
    schema = getattr(artifact, "schema_version", "")
    field = _artifact_registrations_by_schema().get(schema)
    if field is None:
        return None
    kind, _, ref_field, hash_field = field
    return ArtifactPinV1(
        artifact_kind=kind,
        artifact_ref=getattr(artifact, ref_field),
        artifact_hash=getattr(artifact, hash_field),
    )


def _artifact_registrations_by_schema():
    return {schema: (kind, model, ref_field, hash_field)
            for kind, registrations in _artifact_registrations_by_kind().items()
            for schema, model, ref_field, hash_field in registrations}


def _published_knowledge_pack(store, *, organization_id, workspace_id, release_pin):
    """Build a bounded portable closure from one already-admitted exact release."""
    from services.ontology_admission_service import OntologyAdmissionService

    bundle, decision, manifest, execution, compiled = OntologyAdmissionService.resolve_admitted_release(
        store=store, organization_id=organization_id, workspace_id=workspace_id,
        release_pin=release_pin, permit_experimental_advisory=True,
    )
    by_kind = _artifact_registrations_by_kind()
    queue = [release_pin] + [pin for pin in map(_artifact_pin, (bundle, decision, manifest, execution, compiled))
                             if pin is not None]
    seen = set()
    artifacts = []
    total_bytes = 0
    scope = dict(organization_id=organization_id, workspace_id=workspace_id)
    while queue:
        pin = queue.pop(0)
        identity = (pin.artifact_kind, pin.artifact_ref, pin.artifact_hash)
        if identity in seen:
            continue
        seen.add(identity)
        if len(seen) > 256:
            raise HTTPException(413, "KNOWLEDGE_PACK_ARTIFACT_LIMIT")
        matches = by_kind.get(pin.artifact_kind, ())
        resolved = []
        for _, model, ref_field, hash_field in matches:
            try:
                artifact = store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=model)
            except ValidationError:
                continue
            if artifact is None:
                continue
            payload = artifact.model_dump(mode="json")
            if (payload.get(ref_field) == pin.artifact_ref
                    and payload.get(hash_field) == pin.artifact_hash):
                resolved.append((model, ref_field, hash_field, artifact, payload))
        if len(resolved) != 1:
            continue
        model, ref_field, hash_field, artifact, payload = resolved[0]
        if (payload.get(ref_field) != pin.artifact_ref or payload.get(hash_field) != pin.artifact_hash):
            raise HTTPException(409, "KNOWLEDGE_PACK_ARTIFACT_PIN_MISMATCH")
        encoded = canonical_json(payload).encode("utf-8")
        total_bytes += len(encoded)
        if total_bytes > 12 * 1024 * 1024:
            raise HTTPException(413, "KNOWLEDGE_PACK_SIZE_LIMIT")
        artifacts.append({"artifact_kind": pin.artifact_kind, "artifact_ref": pin.artifact_ref,
                          "artifact_hash": pin.artifact_hash, "schema_version": payload.get("schema_version"),
                          "payload": payload})
        queue.extend(item for item in _pack_pins(payload)
                     if (item.artifact_kind, item.artifact_ref, item.artifact_hash) not in seen)
    payload = {
        "schema_version": "tender_knowledge_pack.v1",
        "release_pin": release_pin.model_dump(mode="json"),
        "artifacts": sorted(artifacts, key=lambda item: (item["artifact_kind"], item["artifact_ref"])),
    }
    package_hash = content_hash(canonical_json(payload))
    return {**payload, "package_hash": package_hash}


async def _read_knowledge_pack(request):
    from agents.webapi.ontology_workbench_context_routes import _unique_json_object
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > 16 * 1024 * 1024:
            raise HTTPException(413, "KNOWLEDGE_PACK_SIZE_LIMIT")
    try:
        value = json.loads(body, object_pairs_hook=_unique_json_object)
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(400, "INVALID_KNOWLEDGE_PACK") from exc
    if not isinstance(value, dict) or set(value) != {"schema_version", "release_pin", "artifacts", "package_hash"}:
        raise HTTPException(400, "INVALID_KNOWLEDGE_PACK")
    if value.get("schema_version") != "tender_knowledge_pack.v1" or not isinstance(value.get("artifacts"), list):
        raise HTTPException(400, "INVALID_KNOWLEDGE_PACK")
    if not isinstance(value.get("release_pin"), dict):
        raise HTTPException(400, "INVALID_KNOWLEDGE_PACK")
    package_hash = value.get("package_hash")
    payload = {key: value[key] for key in ("schema_version", "release_pin", "artifacts")}
    if not isinstance(package_hash, str) or content_hash(canonical_json(payload)) != package_hash:
        raise HTTPException(400, "KNOWLEDGE_PACK_HASH_MISMATCH")
    return value


def _install_knowledge_pack(store, *, organization_id, workspace_id, package):
    from contracts.normative_semantics import NormativeSemanticCandidateSetV1
    from contracts.ontology_admission import RuntimeExecutionEpochV1
    from services.tender_advisory_execution import TENDER_ADVISORY_EVENT_PREFIX, tender_advisory_epoch

    pin_data = package.get("release_pin")
    if not isinstance(pin_data, dict) or set(pin_data) != {"artifact_kind", "artifact_ref", "artifact_hash"}:
        raise HTTPException(400, "INVALID_KNOWLEDGE_PACK_RELEASE")
    pin = _pin(pin_data["artifact_kind"], pin_data["artifact_ref"], pin_data["artifact_hash"])
    registrations = _artifact_registrations_by_kind()
    imported, identities = [], set()
    release_present = False
    for entry in package["artifacts"]:
        if (not isinstance(entry, dict)
                or set(entry) != {"artifact_kind", "artifact_ref", "artifact_hash", "schema_version", "payload"}
                or not isinstance(entry["payload"], dict)):
            raise HTTPException(400, "INVALID_KNOWLEDGE_PACK_ARTIFACT")
        matches = [item for item in registrations.get(entry["artifact_kind"], ())
                   if item[0] == entry["schema_version"]]
        if len(matches) != 1:
            raise HTTPException(400, "UNSUPPORTED_KNOWLEDGE_PACK_ARTIFACT")
        _, model, ref_field, hash_field = matches[0]
        if (entry["schema_version"] == "tender_official_notice_date_binding.v1"
                or (entry["schema_version"] == "tender_document_date_observation.v1"
                    and entry["payload"].get("official_notice_binding") is not None)):
            raise HTTPException(409, "OFFICIAL_TENDER_DATE_BINDING_SERVER_OWNED")
        try:
            artifact = model.model_validate(entry["payload"])
        except ValidationError as exc:
            raise HTTPException(400, "INVALID_KNOWLEDGE_PACK_ARTIFACT") from exc
        if (isinstance(artifact, RuntimeExecutionEpochV1)
                and artifact.business_event_ref.startswith(TENDER_ADVISORY_EVENT_PREFIX)):
            raise HTTPException(409, "TENDER_ADVISORY_EPOCH_SERVER_OWNED")
        canonical = artifact.model_dump(mode="json")
        if canonical != entry["payload"]:
            raise HTTPException(400, "KNOWLEDGE_PACK_ARTIFACT_HASH_MISMATCH")
        if (canonical.get(ref_field) != entry["artifact_ref"]
                or canonical.get(hash_field) != entry["artifact_hash"]):
            raise HTTPException(400, "KNOWLEDGE_PACK_ARTIFACT_PIN_MISMATCH")
        identity = (entry["artifact_kind"], entry["artifact_ref"], entry["artifact_hash"])
        if identity in identities:
            raise HTTPException(400, "DUPLICATE_KNOWLEDGE_PACK_ARTIFACT")
        identities.add(identity)
        release_present = release_present or identity == (pin.artifact_kind, pin.artifact_ref, pin.artifact_hash)
        imported.append(artifact)
    if len(imported) > 256 or not release_present:
        raise HTTPException(400, "KNOWLEDGE_PACK_RELEASE_MISSING")
    org, workspace = str(organization_id), str(workspace_id)
    for artifact in imported:
        payload = artifact.model_dump(mode="json")
        scope = payload.get("scope") if isinstance(payload.get("scope"), dict) else payload
        artifact_org = scope.get("organization_id", scope.get("organizationId"))
        artifact_workspace = scope.get("workspace_id", scope.get("workspaceId"))
        if ((artifact_org is not None and str(artifact_org) != org)
                or (artifact_workspace is not None and str(artifact_workspace) != workspace)):
            raise HTTPException(403, "KNOWLEDGE_PACK_TENANT_SCOPE_MISMATCH")
    store.put_many(tuple(imported))
    from services.ontology_admission_service import OntologyAdmissionService

    bundle, decision, build, _, compiled = OntologyAdmissionService.resolve_admitted_release(
        store=store, organization_id=org, workspace_id=workspace,
        release_pin=pin, permit_experimental_advisory=True,
    )
    execution = {}
    candidate_pins = [item for item in build.child_artifacts
                      if item.artifact_kind == "normative_semantic_candidate_set"]
    if candidate_pins:
        candidate_pin, = candidate_pins
        candidate = store.get(
            organization_id=org, workspace_id=workspace, artifact_ref=candidate_pin.artifact_ref,
            contract_type=NormativeSemanticCandidateSetV1,
        )
        compiled_candidate = (compiled.candidate_set_ref, compiled.candidate_set_hash)
        if (candidate is None
                or (candidate.candidate_set_ref, candidate.candidate_set_hash) != compiled_candidate
                or (candidate_pin.artifact_ref, candidate_pin.artifact_hash) != compiled_candidate):
            raise HTTPException(409, "TENDER_ADVISORY_CANDIDATE_PIN_MISMATCH")
        epoch = tender_advisory_epoch(
            plan=compiled, release_ref=bundle.release_bundle_ref,
            canonical_source_ir_hash=candidate.canonical_source_ir_hash, evaluated_at=datetime.now(timezone.utc),
        )
        store.put_many((epoch,))
        execution["execution_epoch"] = epoch.model_dump(mode="json")
    return {
        "schema_version": "tender_knowledge_pack_install.v1",
        **execution,
        "release_pin": pin.model_dump(mode="json"),
        "package_hash": package["package_hash"],
        "admission_decision": decision.decision,
        "compiled_plan_pin": {"artifact_kind": "compiled_rule_plan", "artifact_ref": compiled.plan_ref,
                              "artifact_hash": compiled.plan_hash},
        "activation_state": bundle.activation_state,
        "runtime": "shared-semantier-runtime",
        "verified": True,
    }


def _signed_law_pack_scope(request, *, route_hint):
    from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path

    _query(request, ())
    ctx = require_route_authorization(request, authorization_class=RouteAuthorizationClass.SELF_ONLY,
                                       route_hint=route_hint)
    if not ctx.organization_id or not ctx.workspace_id:
        raise HTTPException(409, "WORKSPACE_ORGANIZATION_REQUIRED")
    store = OntologyBuildStore(ontology_build_store_path(ctx.workspace_root))
    scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
    return store, scope


@router.get("/api/tender-review/default-law-pack")
def tender_default_law_pack(request: Request):
    store, scope = _signed_law_pack_scope(request, route_hint="/api/tender-review/default-law-pack")
    return TenderReviewService.included_law_pack(store, scope)


@router.get("/api/tender-review/admitted-law-packs")
def tender_admitted_law_packs(request: Request):
    store, scope = _signed_law_pack_scope(request, route_hint="/api/tender-review/admitted-law-packs")
    return {"items": TenderReviewService.admitted_advisory_releases(store, scope)}


@router.get("/api/tender-review/published-packs/{release_ref}/download")
def download_published_tender_knowledge_pack(release_ref: str, request: Request):
    query = _query(request, ("hash",), ("hash",))
    pin = _pin("ontology_release_bundle", release_ref, query["hash"])
    with _owner(request) as (ctx, service):
        package = _published_knowledge_pack(
            service._store, organization_id=str(ctx.organization_id),
            workspace_id=str(ctx.workspace_id), release_pin=pin,
        )
    raw = canonical_json(package)
    filename = "tender-knowledge-pack-" + pin.artifact_hash.removeprefix("sha256:")[:16] + ".json"
    return Response(raw, media_type="application/vnd.semantier.tender-knowledge-pack+json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"',
                 "Cache-Control": "no-store", "ETag": f'"{package["package_hash"]}"'})


@router.post("/api/tender-review/published-packs/import", status_code=201)
async def import_published_tender_knowledge_pack(request: Request):
    package = await _read_knowledge_pack(request)
    with _owner(request) as (ctx, service):
        return _install_knowledge_pack(
            service._store, organization_id=ctx.organization_id,
            workspace_id=ctx.workspace_id, package=package,
        )

async def _command(request, model, *, max_bytes=262144, query_fields=()):
    from agents.webapi.ontology_workbench_context_routes import _unique_json_object
    _query(request, query_fields)
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > max_bytes:
            raise HTTPException(400, "REQUEST_TOO_LARGE")
    try:
        return model.model_validate(json.loads(body, object_pairs_hook=_unique_json_object))
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(400, "INVALID_DOCUMENTARY_REQUEST") from exc


@router.get("/api/tender-review/context")
def context(request: Request):
    expansions = ("include_prior_proposals", "include_prior_reports", "include_unlinked_target_text")
    query = _query(request, ("cursor_ref", "journey_ref", "episode_ref", *expansions))
    if any(key in query and query[key] != "1" for key in expansions):
        raise HTTPException(400, "INVALID_QUERY")
    if "episode_ref" in query and "journey_ref" not in query:
        raise HTTPException(400, "PAIRED_EPISODE_SELECTION_REQUIRED")
    with _owner(request, cursor_ref=query.get("cursor_ref"), native="journey_ref" in query, adoption=True) as (ctx, service):
        # This initializes cursor genesis when needed and supplies the context's
        # material projection when its cursor revision remains current.
        artifact_projection = service._artifacts.list(ctx=ctx)
        journey = None
        episode_ref = query.get("episode_ref")
        if query.get("journey_ref"):
            head = service._journeys._store.get_session_journey(organization_id=str(ctx.organization_id),
                workspace_id=str(ctx.workspace_id), actor_ref="user:" + str(ctx.user_id), session_ref=service._session)
            if head is None or head.journey_id != query["journey_ref"]:
                raise ValueError("EPISODE_SESSION_MISMATCH")
            journey = service._journeys.project(head).model_dump(mode="json")
            if episode_ref is None and head.current_phase == "REVIEW_RESULTS":
                episode_ref = head.latest_transition_id
        result = service.context(ctx=ctx, cursor_ref=query.get("cursor_ref"), artifact_projection=artifact_projection,
            journey_ref=query.get("journey_ref") if episode_ref else None, episode_ref=episode_ref,
            include_unlinked_target_text=query.get("include_unlinked_target_text") == "1",
            include_prior_proposals=query.get("include_prior_proposals") == "1",
            include_prior_reports=query.get("include_prior_reports") == "1")
        if journey is not None:
            result["native_journey"] = journey
        result["owner_adoptions"] = _adoption_entries(service)
        try:
            service._adoption_service.authority.require_current_owner(actor_context=service._adoption_actor)
            result["owner_adoption_allowed"] = True
        except (RuntimeContextError, PermissionError):
            result["owner_adoption_allowed"] = False
        result["requested_session_ref"] = request.headers["X-Workbench-Session-Ref"]
        return result


@router.post("/api/tender-review/records", status_code=201)
async def save_record(request: Request):
    command = await _command(request, TenderReviewRecordCommandV1)
    with _owner(request, cursor_ref=command.cursor_ref, native=command.subject.kind == "GOVERNED_FINDING") as (ctx, service):
        return service.save_record(ctx=ctx, command=command).model_dump(mode="json")


@router.get("/api/tender-review/records")
def records(request: Request):
    query = _query(request, ("target_artifact_ref", "target_artifact_hash", "limit", "continuation"), ("target_artifact_ref", "target_artifact_hash"))
    try:
        limit = int(query.get("limit", "100"))
        if not 1 <= limit <= 100:
            raise ValueError()
    except ValueError as exc:
        raise HTTPException(400, "INVALID_LIST_LIMIT") from exc
    pin = _pin("workspace_artifact", query["target_artifact_ref"], query["target_artifact_hash"])
    with _owner(request) as (ctx, service):
        return service.list_records(ctx=ctx, target_pin=pin, limit=limit, continuation=query.get("continuation"))


@router.get("/api/tender-review/records/{record_ref}")
def record(record_ref: str, request: Request):
    query = _query(request, ("hash",), ("hash",))
    pin = _pin("tender_review_record", record_ref, query["hash"])
    with _owner(request) as (ctx, service):
        return service.get_record(ctx=ctx, pin=pin).model_dump(mode="json")


@router.post("/api/tender-review/reports", status_code=201)
async def save_report(request: Request):
    command = await _command(request, TenderReviewReportCommandV1)
    with _owner(request, native=command.episode_pin is not None) as (ctx, service):
        return service.save_report(ctx=ctx, command=command).model_dump(mode="json")


@router.post("/api/tender-review/draft-successors", status_code=201)
async def tender_verified_draft_successor(request: Request):
    from agents.model_gateway.auth import csrf
    from contracts.tender_review import TenderDraftSuccessorCommandV1
    from starlette.concurrency import run_in_threadpool

    csrf(request)
    command = await _command(request, TenderDraftSuccessorCommandV1)

    def work():
        with _owner(request, cursor_ref=command.cursor_ref) as (ctx, service):
            common = dict(ctx=ctx, cursor_ref=command.cursor_ref,
                expected_material_context_revision=command.expected_material_context_revision,
                target_artifact_pin=command.target_artifact_pin, preparation_pin=command.preparation_pin,
                proposal_record_pin=command.proposal_record_pin)
            if command.operation == "PREPARE":
                return service.prepare_exact_draft_successor(**common)
            if command.operation == "CAPTURE_OFFICIAL_AMENDMENT_DATE":
                return service.capture_official_amendment_date(**common,
                    draft_artifact_pin=command.draft_artifact_pin, draft_preparation_pin=command.draft_preparation_pin,
                    publisher_urls=command.official_sources, project_id=command.official_project_id)
            if command.operation == "CONTINUE_VERIFIED":
                from agents.core_decision_context import read_document_decision_result

                retained = read_document_decision_result(ctx, store=service._store, session_id=service._session,
                    basis_pin=command.decision_basis_pin, preparation_pin=command.preparation_pin,
                    formation_pin=None,
                    continuation_cursor=(command.cursor_ref, command.expected_material_context_revision))
                selection = retained.continuation
                if selection is None:
                    raise ValueError("DRAFT_PROTECTED_DECISION_CONTEXT_CHANGED")
                try:
                    return service.continue_verified_draft(**common, assertion_id=selection.assertion_ids[0],
                        predecessor_report_pin=command.predecessor_report_pin)
                except ValueError as exc:
                    from fastapi.responses import JSONResponse

                    reason = str(exc).split(":", 1)[0]
                    if reason in {
                        "DRAFT_RECHECK_EVIDENCE_CHANGED", "DOCUMENTARY_REVIEW_REPLAY_MISMATCH",
                        "DOCUMENTARY_REVIEW_OPERATION_MISMATCH", "ISSUER_COMPARATOR_RECORD_MISMATCH",
                        "ISSUER_NOTICE_REPLAY_MISMATCH", "DOCUMENTARY_RECEIPT_PIN_MISMATCH",
                        "DOCUMENTARY_REVIEW_DAY_MISMATCH", "DOCUMENTARY_PARAGRAPH_MISMATCH",
                    }:
                        reason = "DRAFT_INDEPENDENT_VERIFICATION_INVALID"
                    if reason not in {
                        "DRAFT_INDEPENDENT_VERIFICATION_UNAVAILABLE", "DRAFT_INDEPENDENT_VERIFICATION_AMBIGUOUS",
                        "DRAFT_INDEPENDENT_VERIFICATION_INVALID", "DRAFT_QUALIFIED_AUTHORITY_UNAVAILABLE",
                        "DRAFT_ADMITTED_CASE_CONTEXT_REQUIRED", "DRAFT_ARTIFACT_AMBIGUOUS",
                        "OFFICIAL_TENDER_DATE_BINDING_AMBIGUOUS", "OFFICIAL_TENDER_DATE_CONFLICT",
                        "DRAFT_QUALIFIED_FACTS_UNAVAILABLE", "DRAFT_QUALIFIED_EFFECTIVITY_UNAVAILABLE",
                        "DRAFT_EXPLICIT_NORM_DISPOSITION_REQUIRED", "DRAFT_SCOPED_VERIFICATION_NOT_AFFIRMATIVE",
                    }:
                        raise
                    return JSONResponse(dict(status="NOT_APPLIED", reason=reason))
            return service.apply_exact_draft_successor(**common, draft_artifact_pin=command.draft_artifact_pin,
                draft_preparation_pin=command.draft_preparation_pin, admitted_advisory=command.admitted_advisory,
                predecessor_report_pin=command.predecessor_report_pin)
    return await run_in_threadpool(work)


@router.post("/api/tender-review/candidate-reports", status_code=201)
async def save_candidate_report(request: Request):
    # Deliberately async/direct: native SIGALRM cannot run in FastAPI's worker pool.
    command = await _command(request, TenderCandidateReportCommandV1)
    with _owner(request, cursor_ref=command.cursor_ref, native=command.episode_pin is not None) as (ctx, service):
        return service.save_report(ctx=ctx, command=command).model_dump(mode="json")


@router.get("/api/tender-review/reports/{report_ref}")
def report(report_ref: str, request: Request):
    query = _query(request, ("hash", "include_source"), ("hash",))
    if "include_source" in query and query["include_source"] != "1":
        raise HTTPException(400, "INVALID_QUERY")
    pin = _pin("tender_review_report", report_ref, query["hash"])
    with _owner(request) as (ctx, service):
        if "include_source" in query:
            return service.report_source(ctx=ctx, pin=pin)
        return service.get_report(ctx=ctx, pin=pin).model_dump(mode="json")


@router.get("/api/tender-review/reports/{report_ref}/export")
def export(report_ref: str, request: Request):
    query = _query(request, ("hash", "format"), ("hash",))
    if "format" in query and query["format"] != "draft":
        raise HTTPException(400, "INVALID_QUERY")
    pin = _pin("tender_review_report", report_ref, query["hash"])
    with _owner(request) as (ctx, service):
        if query.get("format") == "draft":
            raw = service.download_revision_draft(ctx=ctx, report_pin=pin)
            filename = "tender-draft-" + pin.artifact_hash.removeprefix("sha256:")[:16] + ".docx"
            return Response(raw, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"})
        raw = service.export_report(ctx=ctx, pin=pin)
        filename = "tender-review-" + pin.artifact_hash.removeprefix("sha256:")[:16] + ".json"
        return Response(raw, media_type="application/json", headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"})


@router.post("/api/tender-review/docx", status_code=201)
async def publish_docx(request: Request):
    pin = await _command(request, ArtifactPinV1)
    with _owner(request) as (ctx, service):
        return service.export_native_docx(ctx=ctx, report_pin=pin).model_dump(mode="json")


@router.get("/api/tender-review/docx/{derivative_ref}/download")
def download_docx(derivative_ref: str, request: Request):
    query = _query(request, ("hash",), ("hash",))
    pin = _pin("tender_review_docx_derivative", derivative_ref, query["hash"])
    with _owner(request) as (ctx, service):
        derivative, raw = service.download_native_docx(ctx=ctx, pin=pin)
        filename = "tender-review-" + derivative.content_hash[7:23] + ".docx"
        return Response(raw,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"})


class _AdoptCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proposal_pin: ArtifactPinV1
    request_id: str = Field(min_length=1, max_length=200)


class _RevokeCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    adoption_pin: ArtifactPinV1
    expected_head_pin: ArtifactPinV1
    request_id: str = Field(min_length=1, max_length=200)


class _ProposeCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_pin: ArtifactPinV1
    plan_pin: ArtifactPinV1
    rule_ref: str = Field(min_length=1)
    canonical_pattern_ref: str = Field(min_length=1)
    context_pin: ArtifactPinV1
    ontology_pin: ArtifactPinV1


def _adoption_entries(service):
    return [{key: value.model_dump(mode="json", by_alias=True) if hasattr(value, "model_dump") else value
             for key, value in entry.items()}
            for entry in service._adoption_service.list(actor_context=service._adoption_actor)]


@router.post("/api/tender-review/owner-adoption-proposals", status_code=201)
async def propose_owner_adoption(request: Request):
    command = await _command(request, _ProposeCommand)
    with _owner(request, adoption=True) as (_ctx, service):
        return service._adoption_service.propose(actor_context=service._adoption_actor,
            **{key: getattr(command, key) for key in type(command).model_fields}).model_dump(mode="json", by_alias=True)


@router.post("/api/tender-review/owner-adoptions", status_code=201)
async def adopt_owner_bundle(request: Request):
    command = await _command(request, _AdoptCommand)
    with _owner(request, adoption=True) as (_ctx, service):
        return service._adoption_service.adopt(actor_context=service._adoption_actor,
            proposal_pin=command.proposal_pin, request_id=command.request_id,
            recorded_at=datetime.now(timezone.utc)).model_dump(mode="json", by_alias=True)


@router.post("/api/tender-review/owner-adoptions/revoke", status_code=201)
async def revoke_owner_bundle(request: Request):
    command = await _command(request, _RevokeCommand)
    with _owner(request, adoption=True) as (_ctx, service):
        return service._adoption_service.revoke(actor_context=service._adoption_actor,
            adoption_pin=command.adoption_pin, expected_head_pin=command.expected_head_pin,
            request_id=command.request_id, recorded_at=datetime.now(timezone.utc)).model_dump(mode="json", by_alias=True)


@router.post("/api/tender-review/poc-reviews", status_code=201)
async def create_poc_review(request: Request):
    from contracts.tender_review import TenderPocReviewCommandV1
    from services.tender_poc_review import create
    from starlette.concurrency import run_in_threadpool
    command = await _command(request, TenderPocReviewCommandV1)
    def work():
        with _owner(request, cursor_ref=command.cursor_ref) as (ctx, service):
            return create(service, ctx, command).model_dump(mode="json")
    return await run_in_threadpool(work)


@router.get("/api/tender-review/poc-reviews/{review_ref}")
def get_poc_review(review_ref: str, request: Request):
    from services.tender_poc_review import read
    query = _query(request, ("hash",), ("hash",))
    with _owner(request) as (ctx, service):
        return read(service, ctx, _pin("tender_poc_review", review_ref, query["hash"])).model_dump(mode="json")


@router.post('/api/tender-review/professional-reviews',status_code=201)
async def create_professional_review(request: Request):
    from agents.model_gateway.auth import csrf
    csrf(request)
    from contracts.tender_review import (
        TenderDocumentDecisionContextCommandV1, TenderProfessionalEntryCommandV1, TenderRelatedEvidenceCommandV1,
        TenderScopedReviewCommandV2, TenderScopedProfessionalCommandV1,
    )
    from starlette.concurrency import run_in_threadpool
    command=(await _command(request,TenderProfessionalEntryCommandV1)).root
    def work():
        with _owner(request,cursor_ref=command.cursor_ref) as (ctx,service):
            if isinstance(command, TenderRelatedEvidenceCommandV1):
                from services.tender_scoped_review import preview_related
                return preview_related(service, ctx, command)
            if isinstance(command,TenderDocumentDecisionContextCommandV1):
                from services.tender_scoped_review import form_document_context
                return form_document_context(service,ctx,command).model_dump(mode='json')
            if isinstance(command,TenderScopedReviewCommandV2):
                from services.tender_scoped_review import create
                return create(service,ctx,command).model_dump(mode='json')
            from agents.tender_professional_model import generate
            if isinstance(command, TenderScopedProfessionalCommandV1):
                from services.tender_professional_review import create_scoped
                value = create_scoped(service, ctx, command, generate)
                payload = value.model_dump(mode="json")
                from contracts.tender_review import TenderProfessionalRequestV1
                receipt = service._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
                    artifact_ref=value.request_pin.artifact_ref, contract_type=TenderProfessionalRequestV1)
                payload['request_receipt'] = receipt.model_dump(mode='json')
                return payload
            from services.tender_professional_review import create
            return create(service,ctx,review_pin=command.review_pin,cursor_ref=command.cursor_ref,
                expected_material_context_revision=command.expected_material_context_revision,generator=generate).model_dump(mode='json')
    return await run_in_threadpool(work)


@router.get('/api/tender-review/professional-reviews/{response_ref}')
def get_professional_review(response_ref: str, request: Request):
    from services.tender_professional_review import read_persisted
    query = _query(request, ("hash",), ("hash",))
    with _owner(request) as (ctx, service):
        if response_ref.startswith('tender-scoped-review-context:'):
            from services.tender_scoped_review import read
            pin = _pin("tender_scoped_review_context", response_ref, query["hash"])
            return read(service, ctx, pin, historical=True).model_dump(mode="json")
        pin = _pin("tender_professional_response", response_ref, query["hash"])
        return read_persisted(service, ctx, pin, historical=True).model_dump(mode="json")


@router.post('/api/tender-review/professional-corrections',status_code=201)
async def create_professional_correction(request: Request):
    from agents.model_gateway.auth import csrf
    from contracts.tender_review import TenderProfessionalCorrectionCommandV1
    from services.tender_professional_review import create_correction
    from starlette.concurrency import run_in_threadpool
    csrf(request)
    command=await _command(request,TenderProfessionalCorrectionCommandV1)
    def work():
        with _owner(request,cursor_ref=command.cursor_ref) as (ctx,service):
            return create_correction(service,ctx,command).model_dump(mode='json')
    return await run_in_threadpool(work)


@router.get('/api/tender-review/professional-corrections/{correction_ref}')
def get_professional_correction(correction_ref: str,request: Request):
    from services.tender_professional_review import read_correction
    query=_query(request,('hash',),('hash',))
    with _owner(request) as (ctx,service):
        return read_correction(service,ctx,_pin('tender_professional_correction',correction_ref,query['hash'])).model_dump(mode='json')


@router.get("/api/tender-review/dev-models")
def dev_models(request: Request):
    _query(request, ())
    from services.tender_dev_preview_service import TenderDevPreviewService
    with _owner(request) as (ctx, service):
        return TenderDevPreviewService(service).catalog(ctx)


@router.get("/api/tender-review/dev-previews")
def dev_previews(request: Request):
    query = _query(request, ("preview_ref", "hash"))
    if query and set(query) != {"preview_ref", "hash"}:
        raise HTTPException(422, "EXACT_DEV_PREVIEW_PIN_REQUIRED")
    from services.tender_dev_preview_service import TenderDevPreviewService
    with _owner(request) as (ctx, service):
        owner = TenderDevPreviewService(service)
        if query:
            pin = _pin("tender_dev_preview", query["preview_ref"], query["hash"])
            return owner.reopen(ctx, pin).model_dump(mode="json")
        return owner.history(ctx)


@router.post("/api/tender-review/dev-previews", status_code=201)
async def evaluate_dev_preview(request: Request):
    from agents.model_gateway.auth import csrf
    csrf(request)
    from contracts.tender_dev_preview import TenderDevPreviewCommandV1
    from services.tender_dev_preview_service import TenderDevPreviewService
    command = await _command(request, TenderDevPreviewCommandV1)
    with _owner(request, cursor_ref=command.cursor_ref) as (ctx, service):
        return TenderDevPreviewService(service).evaluate(ctx, command).model_dump(mode='json')


@router.post("/api/tender-review/dev-scenario-comparison")
async def compare_dev_scenarios(request: Request):
    from agents.model_gateway.auth import csrf
    from contracts.tender_dev_preview import TenderScenarioComparisonV1
    from services.tender_dev_preview_service import TenderDevPreviewService
    from services.tender_scenario_comparison import replay_comparison
    from starlette.concurrency import run_in_threadpool

    csrf(request)
    command = await _command(request, TenderScenarioComparisonV1)

    def work():
        with _owner(request) as (ctx, service):
            owner = TenderDevPreviewService(service)
            return replay_comparison(owner, ctx, command, include_priority_options=True)[0]

    return await run_in_threadpool(work)


@router.get("/api/tender-review/dev-scenario-comparison")
def saved_dev_scenarios(request: Request):
    from services.tender_dev_preview_service import TenderDevPreviewService
    from services.tender_scenario_comparison import list_comparisons, reopen_comparison

    query = _query(request, ("comparison_ref", "hash"))
    if query and set(query) != {"comparison_ref", "hash"}:
        raise HTTPException(422, "EXACT_TENDER_COMPARISON_PIN_REQUIRED")
    with _owner(request) as (ctx, service):
        owner = TenderDevPreviewService(service)
        if query:
            pin = _pin("tender_scenario_comparison", query["comparison_ref"], query["hash"])
            return reopen_comparison(owner, ctx, pin).model_dump(mode="json")
        return list_comparisons(owner, ctx)


@router.post("/api/tender-review/dev-scenario-comparison/save", status_code=201)
async def save_dev_scenarios(request: Request):
    from agents.model_gateway.auth import csrf
    from contracts.tender_dev_preview import SaveTenderScenarioComparisonV1
    from services.tender_dev_preview_service import TenderDevPreviewService
    from services.tender_scenario_comparison import save_comparison
    from starlette.concurrency import run_in_threadpool

    csrf(request)
    command = await _command(request, SaveTenderScenarioComparisonV1)

    def work():
        with _owner(request) as (ctx, service):
            return save_comparison(TenderDevPreviewService(service), ctx, command).model_dump(mode="json")

    return await run_in_threadpool(work)


@router.get("/api/tender-review/dev-model-execution")
def dev_model_execution(request: Request):
    query = _query(request, ("model_ref","model_hash","binding_hash"), ("model_ref","model_hash","binding_hash"))
    from services.tender_dev_preview_service import TenderDevPreviewService
    from services.tender_native_dev_execution import build_dev_knowledge_pack
    with _owner(request) as (ctx, service):
        plan, binding = TenderDevPreviewService(service).model(ctx, _pin("compiled_rule_plan",query["model_ref"],query["model_hash"]))
        if binding["binding_hash"] != query["binding_hash"]:
            raise HTTPException(409,"DEV_PREVIEW_STALE_BINDING")
        return build_dev_knowledge_pack(plan, binding)


@router.get('/api/tender-review/dev-policy-candidates')
def dev_policy_candidates(request: Request):
    _query(request, ())
    from services.tender_policy_dev_service import TenderPolicyDevService
    with _owner(request) as (ctx,service):
        return TenderPolicyDevService(service).catalog(ctx)


@router.post('/api/tender-review/dev-policy-compilations',status_code=201)
async def compile_dev_policy(request: Request):
    from agents.model_gateway.auth import csrf
    csrf(request)
    from contracts.tender_policy_dev import TenderPolicyCompileCommandV1
    from services.tender_policy_dev_service import TenderPolicyDevService
    command=await _command(request,TenderPolicyCompileCommandV1)
    with _owner(request) as (ctx,service):
        return TenderPolicyDevService(service).compile(ctx,command)


class TenderDevJudgeCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_pin: ArtifactPinV1
    rule_ref: str = Field(min_length=1, max_length=240)
    review_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,100}$")
    legal_evidence: list[dict] = Field(min_length=1, max_length=16)
    citation_mode: Literal["exact_quote", "source_span", "structured_source_span",
                           "structured_source_span_v2", "structured_source_span_v3",
                           "structured_source_span_v4"] = "exact_quote"


@router.post("/api/tender-review/dev-judge-reviews", status_code=201)
async def review_dev_model(request: Request):
    from agents.model_gateway.auth import csrf
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured
    from services.tender_dev_preview_service import TenderDevPreviewService
    from services.tender_wingman_judge import assess_tender_candidate
    from storage.graph_intent_brief_store import GraphIntentBriefStore

    csrf(request)
    command = await _command(request, TenderDevJudgeCommand)
    with _owner(request) as (ctx, service):
        if not scoped_development_sessiondb_configured():
            raise HTTPException(503, "PROTECTED_DEVELOPMENT_WINMAN_REQUIRED")
        preview = TenderDevPreviewService(service)
        plan, binding = preview.model(ctx, command.model_pin)
        rules = [rule for rule in binding["rules"] if rule["rule_id"] == command.rule_ref]
        if len(rules) != 1:
            raise HTTPException(404, "DEV_JUDGE_RULE_NOT_FOUND")
        sources = GraphIntentBriefStore(
            ctx.workspace_root, organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
            source_registry=service._preparation._design._knowledge,
        )
        evidence = []
        for item in binding["source_evidence"]:
            ref = dict(item["evidence"])
            ref["provenance"] = {
                **ref["provenance"], "canonical_source_ir_ref": item["canonical_source_ir"]["artifact_ref"],
                "canonical_source_ir_hash": item["canonical_source_ir"]["artifact_hash"],
            }
            evidence.append(ref)
        candidate = {"plan_ref": plan.plan_ref, "plan_hash": plan.plan_hash,
                     "rule": rules[0], "fact_definitions": binding["fact_definitions"]}
        include_companions = command.citation_mode in {"structured_source_span_v3", "structured_source_span_v4"}
        if include_companions or command.citation_mode == "structured_source_span_v2":
            candidate = preview.judge_candidate(plan, binding, rules[0], include_companions=include_companions)
        return await assess_tender_candidate(
            ctx, session_key=request.headers["X-Workbench-Session-Ref"],
            review_id=command.review_id, source_store=sources, request=request,
            citation_mode=command.citation_mode,
            evidence_refs=[*evidence, *command.legal_evidence],
            policy_refs=tuple(ref["evidenceRef"] for ref in evidence)
            if binding.get("source_authority") == "UNADOPTED_REFERENCE" else (),
            scope={"purpose": "Tender source and selected-rule advisory review" if include_companions
                   else "Tender platform-policy advisory review"},
            candidate=candidate,
        )


@router.get("/api/tender-review/history")
def review_history(request: Request, response: Response):
    from psycopg.errors import InsufficientPrivilege
    from agents.webapi.ontology_workbench_context_routes import (
        OntologyBuildStore, ontology_build_store_path, RuntimeAuthorityResolver, _PROVIDER_REGISTRY,
    )
    from services.tender_review_history import review_history as discover

    ctx = require_route_authorization(request, authorization_class=RouteAuthorizationClass.SELF_ONLY,
                                      route_hint=f"{request.method} {request.url.path}")
    args = _query(request, ("q", "cursor"))
    if len(args.get("q", "")) > 256 or len(args.get("cursor", "")) > 128:
        raise HTTPException(400, "INVALID_QUERY")
    response.headers["Cache-Control"] = "private, no-store"
    store = None
    try:
        store = OntologyBuildStore(ontology_build_store_path(ctx.workspace_root))
        authority = RuntimeAuthorityResolver(graph_intent_store=None, ontology_build_store=store,
            runtime_context_store=None, authority_store=None, provider_registry=_PROVIDER_REGISTRY)
        return discover(ctx=ctx, store=store, authority=authority, query=args.get("q", ""), cursor=args.get("cursor"))
    except (RuntimeContextError, PermissionError, InsufficientPrivilege) as exc:
        raise HTTPException(403, "ACCESS_DENIED") from exc
    except ValueError as exc:
        if str(exc) == "INVALID_CONTINUATION":
            raise HTTPException(400, "INVALID_CONTINUATION") from exc
        raise
    finally:
        if store is not None:
            store.close()


@router.get("/api/tender-review/custom-review/catalogue")
def custom_pack_catalogue(request: Request, response: Response):
    """Discover only the current signed actor's authorized review sessions."""
    from agents.webapi.ontology_workbench_context_routes import (
        OntologyBuildStore, ontology_build_store_path, RuntimeAuthorityResolver, _PROVIDER_REGISTRY,
    )
    from services.tender_pack_service import catalogue
    _query(request, ())
    ctx = require_route_authorization(request, authorization_class=RouteAuthorizationClass.SELF_ONLY,
                                      route_hint=f"{request.method} {request.url.path}")
    response.headers["Cache-Control"] = "private, no-store"
    store = OntologyBuildStore(ontology_build_store_path(ctx.workspace_root))
    try:
        authority = RuntimeAuthorityResolver(graph_intent_store=None, ontology_build_store=store,
            runtime_context_store=None, authority_store=None, provider_registry=_PROVIDER_REGISTRY)
        return catalogue(ctx, store, authority)
    except (RuntimeContextError, PermissionError) as exc:
        raise HTTPException(403, "ACCESS_DENIED") from exc
    except ValueError as exc:
        raise HTTPException(409, "CATALOGUE_UNAVAILABLE") from exc
    finally:
        store.close()


@contextmanager
def _custom_review(request):
    import re
    from services.tender_pack_service import TenderPackService
    case_id = request.query_params.get("case", "0" * 32)
    if not re.fullmatch(r"[a-f0-9]{32}", case_id):
        raise HTTPException(400, "INVALID_CASE")
    with _owner(request) as (ctx, review):
        try:
            yield TenderPackService(ctx, review, case_id)
        except (RuntimeContextError, PermissionError) as exc:
            if isinstance(exc, PermissionError) and exc.errno is not None:
                raise HTTPException(503, "ARTIFACT_STORE_UNAVAILABLE") from exc
            raise HTTPException(403, "ACCESS_DENIED") from exc
        except OSError as exc:
            raise HTTPException(503, "ARTIFACT_STORE_UNAVAILABLE") from exc
        except ValueError as exc:
            code = str(exc) if re.fullmatch(r'[A-Z_0-9]{1,100}', str(exc)) else 'INVALID_DOCUMENTARY_REQUEST'
            raise HTTPException(409, code) from exc


@router.get("/api/tender-review/custom-review")
def custom_review(request: Request, response: Response):
    _query(request, ("case",))
    response.headers["Cache-Control"] = "private, no-store"
    with _custom_review(request) as service:
        return service.read()


@router.post("/api/tender-review/custom-review")
async def custom_review_action(request: Request, response: Response):
    from starlette.concurrency import run_in_threadpool
    from agents.model_gateway.auth import csrf
    from contracts.tender_pack import TenderPackCommandV1
    csrf(request)
    command = await _command(request, TenderPackCommandV1, max_bytes=16 * 1024 * 1024 + 8192, query_fields=("case",))
    response.headers["Cache-Control"] = "private, no-store"

    def execute():
        with _custom_review(request) as service:
            return service.run(command)
    return await run_in_threadpool(execute)


@router.get("/api/tender-review/custom-review/project-deliveries")
def custom_review_project_deliveries(request: Request, response: Response):
    query = _query(request, ("case", "limit"))
    raw = query.get("limit", "50")
    if not raw.isascii() or not raw.isdigit() or not 1 <= int(raw) <= 100:
        raise HTTPException(400, "INVALID_LIMIT")
    response.headers["Cache-Control"] = "private, no-store"
    with _custom_review(request) as service:
        return service.project_deliveries(int(raw))


@router.post("/api/tender-review/custom-review/reference")
async def custom_review_reference(request: Request, response: Response):
    from starlette.concurrency import run_in_threadpool
    from agents.model_gateway.auth import csrf
    from contracts.tender_pack import TenderPackReferenceCommandV1
    csrf(request)
    command = await _command(request, TenderPackReferenceCommandV1, max_bytes=16 * 1024 * 1024 + 8192, query_fields=("case",))
    response.headers["Cache-Control"] = "private, no-store"

    def execute():
        with _custom_review(request) as service:
            return service.attach_reference(command)
    return await run_in_threadpool(execute)


@router.get("/api/tender-review/custom-review/reference")
def custom_review_reference_bytes(request: Request):
    from services.tender_pack_service import MIME, digest
    query = _query(request, ("case", "ref", "hash"), required=("ref", "hash"))
    with _custom_review(request) as service:
        data = service.project_reference_bytes(query["ref"], query["hash"])
    return Response(content=data, media_type=MIME, headers={
        "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
        "Content-Disposition": 'attachment; filename="reference.docx"', "X-Content-SHA256": digest(data),
    })


@router.post("/api/tender-review/custom-review/export")
async def custom_review_export(request: Request, response: Response):
    from starlette.concurrency import run_in_threadpool
    from agents.model_gateway.auth import csrf
    from contracts.tender_pack import TenderPackExportCommandV1
    csrf(request)
    command = await _command(request, TenderPackExportCommandV1, query_fields=("case",))
    response.headers["Cache-Control"] = "private, no-store"

    def execute():
        with _custom_review(request) as service:
            return service.export(command.revision, command.report, command.format)
    return await run_in_threadpool(execute)


@router.get("/api/tender-review/custom-review/export")
def custom_review_retained_export(request: Request):
    from services.tender_pack_service import digest
    query = _query(request, ("case", "revision", "report", "format"), required=("revision", "report", "format"))
    with _custom_review(request) as service:
        data, media_type = service.download_export(query["revision"], query["report"], query["format"])
    extension = "json" if media_type == "application/json" else "docx"
    return Response(content=data, media_type=media_type, headers={
        "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
        "Content-Disposition": f'attachment; filename="tender.{extension}"', "X-Content-SHA256": digest(data),
    })


@router.get("/api/tender-review/custom-review/file")
def custom_review_file(request: Request):
    from services.tender_pack_service import MIME, digest
    query = _query(request, ("ref", "report", "case"), required=("ref",))
    with _custom_review(request) as service:
        data = service.file(query["ref"], query.get("report"))
    return Response(content=data, media_type=MIME, headers={
        "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
        "Content-Disposition": 'attachment; filename="tender.docx"', "X-Content-SHA256": digest(data),
    })

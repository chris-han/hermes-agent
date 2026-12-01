"""Authenticated EvidenceRef resolution and regrounding seam."""

import os
from pathlib import Path

from runtime_paths import sqlite_db_path
from storage.graph_intent_brief_store import GraphIntentBriefStore
from storage import hosted_postgres
from storage.knowledge_builder_store import KnowledgeBuilderStore, SOURCE_VERSION_IR_PREFIX
from storage.project_continuity_fence import project_fence_enabled

from fastapi import APIRouter, HTTPException, Request

from agents.auth_session import request_context_from_request
from agents.route_policy import RouteAuthorizationClass
from agents.webapi.deps import require_route_authorization
from contracts.canonical_source_ir import CanonicalSourceDocument
from contracts.evidence_location import EvidenceRef, EvidenceSelector
from services.runtime_errors import RuntimeContextError
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref
from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_for_block, verify_version_evidence

router = APIRouter(tags=["evidence"])


def _ctx(request: Request):
    return require_route_authorization(request, authorization_class=RouteAuthorizationClass.TENANT_MEMBER,
                                        route_hint="evidence resolver")


def _parse_document(body: dict) -> CanonicalSourceDocument:
    raw = body.get("canonical_source_document") or body.get("canonicalSourceDocument")
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="canonical source document required")
    return CanonicalSourceDocument.model_validate(raw)


def _source_registry(ctx):
    db_path = Path(os.environ.get(
        "SEMANTIER_EOS_DB_PATH", str(sqlite_db_path("eos.db", ".semantier/eos.db")),
    ))
    if not hosted_postgres.enabled() and not db_path.is_file():
        raise ValueError("governed knowledge source store not found")
    return KnowledgeBuilderStore(db_path, workspace_root=ctx.workspace_root)


def _reject_successor_caller_document(ctx, ref):
    if not project_fence_enabled() or not ref.source_identity_ref.startswith("governed-source:"):
        return
    registry = _source_registry(ctx)
    try:
        _, identity = registry.resolve_source_identity_lineage(
            source_identity_ref=ref.source_identity_ref, organization_id=ctx.organization_id,
            workspace_id=ctx.workspace_id,
        )
        if identity.supersedes_source_identity_ref:
            raise ValueError("governed successor Evidence requires an owner binding")
    finally:
        registry.close()


@router.post("/api/evidence/resolve")
async def resolve_evidence(request: Request):
    if project_fence_enabled():
        # Evidence reads only need live identity and scope. Dataset context can
        # acquire the Source mutation lock while a publication is uncommitted.
        ctx = request_context_from_request(request, include_dataset_context=False)
        if not ctx.authenticated:
            raise HTTPException(status_code=401, detail="Authentication required")
        if not ctx.organization_id or ctx.membership_status != "active":
            raise HTTPException(status_code=403, detail="Active tenant membership required")
    else:
        ctx = _ctx(request)
    try:
        body = await request.json()
        ref = EvidenceRef.model_validate(body.get("evidence_ref") or body.get("evidenceRef"))
        if ref.organization_id != ctx.organization_id or ref.workspace_id != ctx.workspace_id:
            raise HTTPException(status_code=403, detail="evidence reference is outside the active tenant/workspace")
        artifact_ref = body.get("artifact_ref") or body.get("artifactRef")
        ir_ref = str(ref.provenance.get("canonical_source_ir_ref") or "")
        version_ir = ir_ref.startswith(SOURCE_VERSION_IR_PREFIX)
        if ref.source_identity_ref.startswith("governed-source:kbs_receivables_"):
            from agents.business_answers import native_service
            with native_service(ctx) as service:
                source = service.get_source_by_identity(ctx=ctx, source_identity_ref=ref.source_identity_ref)
                if ref not in source.evidence:
                    raise HTTPException(status_code=409, detail="Evidence reference does not match the pinned native source")
                document = source.canonical_source_ir
                artifact_ref = source.byte_owner_ref
        elif not version_ir and (body.get("canonical_source_document") or body.get("canonicalSourceDocument")):
            _reject_successor_caller_document(ctx, ref)
            document = _parse_document(body)
        else:
            source_registry = _source_registry(ctx)
            try:
                store = GraphIntentBriefStore(
                    ctx.workspace_root, organization_id=ctx.organization_id,
                    workspace_id=ctx.workspace_id, source_registry=source_registry,
                )
                identity, document = store.resolve_evidence_source(
                    source_identity_ref=ref.source_identity_ref,
                    canonical_source_ir_ref=ir_ref,
                    canonical_source_ir_hash=str(ref.provenance.get("canonical_source_ir_hash") or ""),
                    **({"request": request, "evidence_provenance": ref.provenance} if version_ir else {}),
                )
                if version_ir:
                    verify_version_evidence(ref, document, identity)
                if ref.provenance.get("source_hash") not in (None, identity.source_hash):
                    raise ValueError("evidence source hash mismatch")
                if ref.provenance.get("source_version", identity.source_version) != identity.source_version:
                    raise ValueError("evidence source version mismatch")
                source_registry._verify_source_artifact(identity)
                artifact_ref = identity.artifact_ref
            finally:
                source_registry.close()
        supplied_selector_hash = body.get("selector_hash") or body.get("selectorHash")
        location = resolve_evidence_ref(ref, document, artifact_ref=artifact_ref,
                                       selector_hash=supplied_selector_hash or ref.selector_hash)
        return location.model_dump(mode="json", by_alias=True)
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        if isinstance(exc, PermissionError) or (isinstance(exc, RuntimeContextError) and exc.code in {"FORBIDDEN_ACTOR", "FORBIDDEN_SCOPE"}):
            raise HTTPException(status_code=403, detail="Evidence access denied") from exc
        return {"schemaVersion": "semantier.resolved_location.v1", "status": "unresolved", "error": str(exc)}


@router.post("/api/evidence/reground")
async def reground_evidence(request: Request):
    ctx = _ctx(request)
    try:
        body = await request.json()
        old = EvidenceRef.model_validate(body.get("evidence_ref") or body.get("evidenceRef"))
        document = _parse_document(body)
        selector = EvidenceSelector.model_validate(body.get("new_selector") or body.get("newSelector"))
        block_id = str(body.get("source_block_id") or body.get("sourceBlockId") or "")
        block = next((item for item in document.blocks if item.block_id == block_id), None)
        if block is None:
            raise ValueError("source block required and must be present in canonical document")
        if selector.selector_hash() != old.selector_hash:
            # The explicit human selector is authoritative only after it points at this block.
            if selector.source_element_ref and selector.source_element_ref != (old.provenance.get("source_locator") or {}).get("nativeId"):
                pass
        source = body.get("source_identity") or body.get("sourceIdentity")
        if not isinstance(source, dict):
            raise ValueError("source identity required")
        from contracts.evidence_location import SourceIdentity
        source_identity = SourceIdentity.model_validate(source)
        if source_identity.source_identity_ref != old.source_identity_ref or source_identity.organization_id != ctx.organization_id \
                or source_identity.workspace_id != ctx.workspace_id:
            raise ValueError("reground source identity is outside the active tenant/source")
        ref = evidence_ref_for_block(document, block, source_identity=source_identity,
                                     evidence_role=old.evidence_role, selector=selector)
        location = resolve_evidence_ref(ref, document, artifact_ref=source.get("artifactRef"))
        return {"evidenceRef": ref.model_dump(mode="json", by_alias=True), "resolvedLocation": location.model_dump(mode="json", by_alias=True)}
    except Exception as exc:
        return {"status": "unresolved", "error": str(exc)}


def resolve_chat_evidence_selection(ctx, session_key: str, raw):
    """Resolve request-scoped session-upload hints against native source owners.

    Publication is deliberately UNKNOWN: source registration and a caller's
    requested cutoff do not establish historical publication provenance.
    """
    from agents.webapi.session_routes import _resolve_workspace_runtime_session_id
    from runtime_paths import workspace_session_runs_root_from_hermes_home
    from semantier.knowledge_feature_packs.canonical_source_ir_adapter import resolve_unique_mapping
    from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_pin

    if not isinstance(raw, list) or not raw:
        raise HTTPException(status_code=400, detail='source_evidence_context must be a nonempty list')
    session = _resolve_workspace_runtime_session_id(ctx, session_key)
    if not session:
        raise HTTPException(status_code=404, detail='Session not found')
    uploads = workspace_session_runs_root_from_hermes_home(Path(ctx.hermes_home), session).parent / 'uploads'
    db_path = Path(os.environ.get('SEMANTIER_EOS_DB_PATH', str(sqlite_db_path('eos.db', '.semantier/eos.db'))))
    if not db_path.is_file():
        raise HTTPException(status_code=409, detail='source registry unavailable')
    registry = KnowledgeBuilderStore(db_path, workspace_root=ctx.workspace_root)
    selected = []
    try:
        graph = GraphIntentBriefStore(ctx.workspace_root, organization_id=ctx.organization_id,
            workspace_id=ctx.workspace_id, source_registry=registry)
        seen = set()
        for item in raw:
            ref = EvidenceRef.model_validate(item)
            evidence_ref_pin(ref)
            if (ref.organization_id, ref.workspace_id) != (ctx.organization_id, ctx.workspace_id):
                raise ValueError('source scope mismatch')
            if ref.evidence_role != 'source' or ref.evidence_ref in seen:
                raise ValueError('unsupported or duplicate evidence reference')
            seen.add(ref.evidence_ref)
            identity_ref = ref.source_identity_ref
            if not identity_ref.startswith('session-upload:'):
                raise ValueError('session source identity required')
            source_session, sep, digest = identity_ref.removeprefix('session-upload:').rpartition(':sha256:')
            if not sep or _resolve_workspace_runtime_session_id(ctx, source_session) != session:
                raise ValueError('source belongs to another session')
            identity, document = graph.resolve_evidence_source(source_identity_ref=identity_ref,
                canonical_source_ir_ref=str(ref.provenance.get('canonical_source_ir_ref') or ''),
                canonical_source_ir_hash=str(ref.provenance.get('canonical_source_ir_hash') or ''))
            candidate = Path(ctx.workspace_root) / identity.artifact_ref
            if candidate.is_symlink():
                raise ValueError('session source must not be a symlink')
            path = registry._verify_source_artifact(identity)
            if (identity.source_hash != 'sha256:' + digest or not identity.source_version
                    or path.parent != uploads.resolve() or path.is_symlink()):
                raise ValueError('session source bytes or version mismatch')
            if ref.provenance.get('source_hash') != identity.source_hash:
                raise ValueError('source hash mismatch')
            block_id = ref.provenance.get('source_block_id')
            matches = [block for block in document.blocks if block.block_id == block_id]
            if len(matches) != 1 or not isinstance(matches[0].content, str):
                raise ValueError('source block unavailable')
            block = matches[0]
            locator = resolve_unique_mapping(document, block.block_id)
            expected = evidence_ref_for_block(document, block, source_identity=identity,
                evidence_role=ref.evidence_role, selector=ref.selector, created_at=identity.created_at)
            expected_provenance = dict(expected.provenance)
            expected_provenance.update(canonical_source_ir_ref=ref.provenance.get('canonical_source_ir_ref'),
                canonical_source_ir_hash=ref.provenance.get('canonical_source_ir_hash'))
            if ref.provenance != expected_provenance or ref.provenance.get('source_locator') != locator.model_dump(mode='json', by_alias=True):
                raise ValueError('source provenance mismatch')
            quote = ref.selector.exact_quote
            if not quote or block.content.count(quote) != 1:
                raise ValueError('quote missing or ambiguous')
            location = resolve_evidence_ref(ref, document, artifact_ref=identity.artifact_ref,
                selector_hash=ref.selector_hash)
            if location.status != 'exact' or location.matched_text != quote:
                raise ValueError('source evidence does not resolve exactly')
            selected.append({'evidenceRef':ref.evidence_ref, 'sourceIdentityRef':identity_ref,
                'sourceHash':identity.source_hash, 'sourceVersion':identity.source_version,
                'selectorHash':ref.selector_hash, 'quote':quote, 'sourceText':block.content,
                'sourceStatus':'SOURCE_REGISTERED', 'temporalStatus':'PUBLICATION_UNKNOWN', 'reference':expected.model_copy(update={'provenance':expected_provenance}).model_dump(mode='json', by_alias=True)})
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=409, detail='source selection could not be verified') from exc
    finally:
        registry.close()
    return selected


def resolve_chat_source_page_images(ctx, session_key: str, raw):
    """Render registered current-session PDF pages; clients select, never supply pixels.

    The fixed 144dpi full-page render is pinned by a caller's expected digest.
    No image registry or derived source authority is created.
    """
    import base64
    import hashlib
    import re
    import pymupdf
    from agents.webapi.session_routes import _resolve_workspace_runtime_session_id
    from runtime_paths import workspace_session_runs_root_from_hermes_home
    from contracts.knowledge_classification import RuntimeContextDTO
    from services.runtime_context_transition_service import RuntimeAuthorityResolver

    RuntimeAuthorityResolver.require_current_actor(actor_context=RuntimeContextDTO(
        organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, actor_id=ctx.user_id),
        authorization_class='WORKSPACE_LOCAL')
    if not isinstance(raw, list) or not 1 <= len(raw) <= 2:
        raise HTTPException(400, 'source_page_images requires 1–2 registered PDF selections')
    session = _resolve_workspace_runtime_session_id(ctx, session_key)
    if not session:
        raise HTTPException(404, 'Session not found')
    uploads = (workspace_session_runs_root_from_hermes_home(Path(ctx.hermes_home), session).parent / 'uploads').resolve()
    db_path = Path(os.environ.get('SEMANTIER_EOS_DB_PATH', str(sqlite_db_path('eos.db', '.semantier/eos.db'))))
    if not db_path.is_file():
        raise HTTPException(409, 'source registry unavailable')
    registry = KnowledgeBuilderStore(db_path, workspace_root=ctx.workspace_root)
    parts, records, seen, total_bytes = [], [], set(), 0
    try:
        for item in raw:
            if not isinstance(item, dict) or set(item) != {'sourceIdentityRef', 'sourceHash', 'sourceVersion', 'pages'}:
                raise ValueError('only registered source identity, version, pages and render hashes are accepted')
            ref = item['sourceIdentityRef']
            if not isinstance(ref, str) or not ref.startswith('session-upload:'):
                raise ValueError('session source identity required')
            source_session, sep, digest = ref.removeprefix('session-upload:').rpartition(':sha256:')
            if not sep or not re.fullmatch('[0-9a-f]{64}', digest) or _resolve_workspace_runtime_session_id(ctx, source_session) != session:
                raise ValueError('source session mismatch')
            _lineage, identity = registry.resolve_source_identity_lineage(source_identity_ref=ref,
                organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
            if (identity is None or identity.media_type != 'application/pdf' or not identity.source_version
                    or (item['sourceHash'], item['sourceVersion']) != (identity.source_hash, identity.source_version)
                    or identity.source_hash != 'sha256:' + digest):
                raise ValueError('source version mismatch')
            path = registry._verify_source_artifact(identity)
            if path.parent != uploads or path.is_symlink():
                raise ValueError('source outside current session uploads')
            source_bytes = path.read_bytes()
            if hashlib.sha256(source_bytes).hexdigest() != digest:
                raise ValueError('source bytes changed')
            pages = item['pages']
            if not isinstance(pages, list) or not 1 <= len(pages) <= 2 or len(records) + len(pages) > 2:
                raise ValueError('at most two pages per turn')
            with pymupdf.open(stream=source_bytes, filetype='pdf') as document:
                for selection in pages:
                    if not isinstance(selection, dict) or set(selection) != {'pageNumber', 'renderSha256'}:
                        raise ValueError('page selection requires pageNumber and renderSha256 only')
                    n = selection['pageNumber']
                    if type(n) is not int or not 1 <= n <= len(document) or (ref, n) in seen:
                        raise ValueError('invalid or duplicate page')
                    seen.add((ref, n))
                    page = document[n-1]
                    if page.rect.width * page.rect.height * 4 > 16_000_000:
                        raise ValueError('page dimensions exceed image limit')
                    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                    image = pixmap.tobytes('png');image_hash = hashlib.sha256(image).hexdigest()
                    total_bytes += len(image)
                    if total_bytes > 16_000_000 or selection['renderSha256'] != image_hash:
                        raise ValueError('image hash or size mismatch')
                    parts.append({'type':'image_url', 'image_url':{'url':'data:image/png;base64,' + base64.b64encode(image).decode('ascii')}})
                    records.append({'sourceIdentityRef':ref, 'sourceHash':identity.source_hash,
                        'sourceVersion':identity.source_version, 'pageNumber':n,
                        'sourceLocator':f'pdf:page:{n}', 'renderSha256':image_hash,
                        'mime':'image/png', 'width':pixmap.width, 'height':pixmap.height,
                        'dpi':144, 'sourceBBox':list(page.rect)})
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(409, 'source page images could not be verified') from exc
    finally:
        registry.close()
    return parts, records

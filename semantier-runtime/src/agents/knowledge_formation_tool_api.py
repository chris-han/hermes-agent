"""Authenticated native tool for semantic-first, non-graph knowledge formation."""

from __future__ import annotations

import io
from contextlib import ExitStack
from pathlib import PurePosixPath
from urllib.parse import quote, unquote

from pydantic import BaseModel, ConfigDict, Field

from agents.auth_session import RequestContext
from agents.governed_tool_context import resolve_authenticated_tool_context
from contracts.canonical_source_ir import CanonicalSourceDocument
from contracts.ontology_workbench_context import (
    PrepareWorkspaceArtifactCommandV1,
    UploadWorkspaceArtifactCommandV1,
)


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FormKnowledgeCandidateRequest(_Closed):
    request_id: str = Field(min_length=1)
    upload_ref: str = Field(min_length=1)
    upload_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class ReadKnowledgeCandidateRequest(_Closed):
    candidate_ref: str = Field(pattern=r"^semantic-knowledge-candidate:[0-9a-f]{64}$")
    candidate_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class FormedSemanticStatementRequest(_Closed):
    text: str = Field(min_length=1)
    source_block_ids: list[str] = Field(min_length=1)


class PersistFormedKnowledgeRequest(_Closed):
    source_candidate_ref: str = Field(pattern=r"^semantic-knowledge-candidate:[0-9a-f]{64}$")
    source_candidate_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    semantic_statements: list[FormedSemanticStatementRequest] = Field(min_length=1)
    unresolved_uncertainties: list[str] = Field(min_length=1)


def _ready_design_preparation(projection, artifact_pin):
    """Return only the active reusable source preparation for an exact artifact."""
    entry = next(
        (
            item
            for item in projection.artifacts
            if item.artifact.artifact_ref == artifact_pin.artifact_ref
            and item.artifact.artifact_hash == artifact_pin.artifact_hash
        ),
        None,
    )
    if entry is None or entry.access_state != "AVAILABLE":
        return None
    active = {
        (pin.artifact_ref, pin.artifact_hash)
        for pin in entry.active_preparation_pins
        if pin.artifact_kind == "workspace_artifact_preparation"
    }
    return next(
        (
            item
            for item in projection.preparations
            if item.artifact_pin == artifact_pin
            and item.purpose == "DESIGN_SOURCE"
            and item.outcome == "READY"
            and (item.preparation_ref, item.preparation_hash) in active
        ),
        None,
    )


class KnowledgeFormationToolAPI:
    def __init__(self, *, context: RequestContext, session_ref: str):
        if not isinstance(context, RequestContext) or not context.authenticated or not context.organization_id:
            raise ValueError("AUTHENTICATED_REQUEST_CONTEXT_REQUIRED")
        if not session_ref:
            raise ValueError("AUTHENTICATED_SESSION_REQUIRED")
        self._context = context
        self._session_ref = session_ref

    @staticmethod
    def _owners(ctx, session_ref):
        from agents.webapi.ontology_workbench_context_routes import _workbench_owner_context

        return _workbench_owner_context(
            ctx=ctx, session_locator=session_ref, channel="chat"
        )

    @staticmethod
    def _artifacts(owners):
        import os
        from services.workspace_artifact_service import WorkspaceArtifactService
        from storage.workbench_projection_cursor_store import WorkbenchProjectionCursorStore

        maximum = int(os.environ.get("SEMANTIER_WORKSPACE_ARTIFACT_MAX_BYTES", "20971520"))
        cursors = WorkbenchProjectionCursorStore(
            build_store=owners.build_store,
            authority_resolver=owners.authority_resolver,
            session_resolver=owners.session_resolver,
            session_ref=owners.session_ref,
        )
        return WorkspaceArtifactService(
            build_store=owners.build_store,
            authority_resolver=owners.authority_resolver,
            max_bytes=maximum,
            cursor_store=cursors,
        )

    @staticmethod
    def _preparation(owners, artifacts, stack):
        from services.workspace_artifact_preparation_service import (
            KnowledgeDesignSourcePreparationAdapter,
            WorkspaceArtifactPreparationService,
        )
        from storage.knowledge_extraction_store import KnowledgeExtractionStore

        extraction = KnowledgeExtractionStore(owners.source_registry._db_path)
        stack.callback(extraction._conn.close)
        return WorkspaceArtifactPreparationService(
            artifact_service=artifacts,
            design_adapter=KnowledgeDesignSourcePreparationAdapter(
                artifact_service=artifacts,
                knowledge_store=owners.source_registry,
                extraction_store=extraction,
            ),
        )

    def invoke(self, *, operation: str, payload: dict) -> dict:
        if operation == "read":
            request = ReadKnowledgeCandidateRequest.model_validate(payload)
            from services.semantic_knowledge_candidate_service import SemanticKnowledgeCandidateService

            candidate = SemanticKnowledgeCandidateService(self._context.workspace_root).read(
                organization_id=self._context.organization_id,
                workspace_id=self._context.workspace_id,
                **request.model_dump(),
            )
            return {"candidate": candidate.model_dump(mode="json")}
        if operation == "persist_formed":
            request = PersistFormedKnowledgeRequest.model_validate(payload)
            from services.semantic_knowledge_candidate_service import SemanticKnowledgeCandidateService

            service = SemanticKnowledgeCandidateService(self._context.workspace_root)
            source = service.read(
                organization_id=self._context.organization_id,
                workspace_id=self._context.workspace_id,
                candidate_ref=request.source_candidate_ref,
                candidate_hash=request.source_candidate_hash,
            )
            candidate = service.refine(
                organization_id=self._context.organization_id,
                workspace_id=self._context.workspace_id,
                actor_ref="user:" + self._context.user_id,
                session_ref=self._session_ref,
                source_candidate=source,
                semantic_statements=[item.model_dump() for item in request.semantic_statements],
                unresolved_uncertainties=request.unresolved_uncertainties,
            )
            return {"candidate": candidate.model_dump(mode="json")}
        if operation != "form":
            raise ValueError("KNOWLEDGE_FORMATION_OPERATION_UNSUPPORTED")
        request = FormKnowledgeCandidateRequest.model_validate(payload)
        return self._form(request)

    def _form(self, request: FormKnowledgeCandidateRequest) -> dict:
        from agents.webapi.ontology_workbench_context_routes import _temporal_upload_boundary
        from agents.workspace_uploads import read_document_workspace_upload
        from services.semantic_knowledge_candidate_service import SemanticKnowledgeCandidateService

        ctx = self._context
        with ExitStack() as stack:
            owners = self._owners(ctx, self._session_ref)
            stack.callback(owners.source_registry.close)
            stack.callback(owners.build_store.close)
            artifacts = self._artifacts(owners)
            projection = artifacts.list(ctx=ctx)
            boundary, _ = _temporal_upload_boundary(
                ctx=ctx, session_ref=owners.session_ref
            )
            upload_ref = unquote(request.upload_ref, encoding="utf-8", errors="strict")
            if quote(upload_ref, safe="/") != request.upload_ref:
                raise ValueError("UPLOAD_REF_NONCANONICAL")
            content = read_document_workspace_upload(
                boundary=boundary,
                upload_ref=upload_ref,
                upload_hash=request.upload_hash,
                max_bytes=artifacts._max_bytes,
            )
            path = PurePosixPath(upload_ref)
            media_type = {
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ".pdf": "application/pdf",
                ".html": "text/html",
                ".htm": "text/html",
                ".txt": "text/plain",
            }.get(path.suffix.lower())
            if media_type is None:
                raise ValueError("UNSUPPORTED_SOURCE_MEDIA_TYPE")
            upload = artifacts.upload(
                ctx=ctx,
                command=UploadWorkspaceArtifactCommandV1(
                    schema_version="upload_workspace_artifact_command.v1",
                    request_id=request.request_id + ".upload",
                    idempotency_key=request.request_id + ".upload",
                    ingress="CHAT",
                    expected_collection_revision=projection.collection_revision,
                    original_name=path.name,
                    declared_media_type=media_type,
                    byte_length=len(content),
                    byte_hash=request.upload_hash,
                ),
                byte_stream=io.BytesIO(content),
            )
            current = artifacts.list(ctx=ctx)
            prepared = _ready_design_preparation(current, upload.artifact_pin)
            if prepared is None:
                preparation_service = self._preparation(owners, artifacts, stack)
                result = preparation_service.prepare(
                    ctx=ctx,
                    command=PrepareWorkspaceArtifactCommandV1(
                        schema_version="prepare_workspace_artifact_command.v1",
                        request_id=request.request_id + ".prepare",
                        idempotency_key=request.request_id + ".prepare",
                        ingress="CHAT",
                        artifact_pin=upload.artifact_pin,
                        purpose="DESIGN_SOURCE",
                        expected_preparation_pin=None,
                        expected_preparation_revision=None,
                    ),
                )
                current = artifacts.list(ctx=ctx)
                prepared = next(
                    item
                    for item in current.preparations
                    if item.preparation_ref == result.preparation_pin.artifact_ref
                )
            if prepared.outcome != "READY":
                raise ValueError(prepared.failure_code or "SOURCE_PREPARATION_FAILED")
            ir_path = ctx.workspace_root / prepared.canonical_source_ir_pin.artifact_ref
            document = CanonicalSourceDocument.model_validate_json(
                ir_path.read_text(encoding="utf-8")
            )
            candidate = SemanticKnowledgeCandidateService(ctx.workspace_root).form(
                organization_id=ctx.organization_id,
                workspace_id=ctx.workspace_id,
                actor_ref="user:" + ctx.user_id,
                session_ref=owners.session_ref,
                source_identity_pin=prepared.source_identity_pin,
                canonical_source_ir_pin=prepared.canonical_source_ir_pin,
                document=document,
                formed_at=prepared.prepared_at,
            )
            return {
                "artifact_receipt": upload.model_dump(mode="json"),
                "preparation": prepared.model_dump(mode="json"),
                "candidate": candidate.model_dump(mode="json"),
            }


def authenticated_tool_api() -> KnowledgeFormationToolAPI:
    from gateway.session_context import get_session_env

    context = resolve_authenticated_tool_context()
    if context is None:
        raise ValueError("AUTHENTICATED_REQUEST_CONTEXT_REQUIRED")
    return KnowledgeFormationToolAPI(
        context=context, session_ref=get_session_env("HERMES_SESSION_ID", "")
    )

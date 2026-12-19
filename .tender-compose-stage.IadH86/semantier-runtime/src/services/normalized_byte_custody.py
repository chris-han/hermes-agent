"""Development-only custody of the exact bytes of a governed Source representation."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat

from agents.auth_session import request_context_from_request
from eos.artifact_hashing import canonical_json
from storage.hosted_postgres import connect_authority
from storage.knowledge_builder_store import KnowledgeBuilderStore
from storage.knowledge_extraction_store import KnowledgeExtractionStore
from storage.project_continuity_fence import acquire_project_fence, require_project_fence
from storage.workspace_artifact_blob_store import WorkspaceArtifactBlobStore

_MAX_BYTES = 16 * 1024 * 1024
_PIN_REF = re.compile(r"normalized-custody:v1:([0-9a-f]{64}):([1-9][0-9]{0,4})")
_MAX_MANIFEST = 16384


class _NormalizedBytes(WorkspaceArtifactBlobStore):
    _collection = "normalized-source-custody"


class _CustodyManifests(WorkspaceArtifactBlobStore):
    # Byte writers cannot manufacture authority metadata by choosing their payload.
    _collection = "normalized-source-pins"


def _context(request):
    require_project_fence()
    ctx = request_context_from_request(request, include_dataset_context=False)
    if not (ctx.authenticated and ctx.membership_status == "active"
            and ctx.organization_id and ctx.workspace_id and ctx.user_id):
        raise PermissionError("CUSTODY_ACCESS_DENIED")
    return ctx


def _scope(ctx):
    return {"organization_id": ctx.organization_id, "workspace_id": ctx.workspace_id}


def _recheck(request, ctx):
    current = _context(request)
    if (_scope(current), current.user_id) != (_scope(ctx), ctx.user_id):
        raise PermissionError("CUSTODY_ACCESS_DENIED")


def _sha(data: bytes) -> str:
    return "sha256:" + sha256(data).hexdigest()


class NormalizedByteCustody:
    """Internal owner interface. Callers supply the authenticated gateway request."""

    def __init__(self, eos_path: Path):
        self._eos_path = eos_path

    def _resolve_source(self, ctx, source_ref, *, current=False):
        with closing(KnowledgeBuilderStore(self._eos_path, workspace_root=ctx.workspace_root)) as registry:
            try:
                lineage, source = registry.resolve_source_identity_lineage(
                    **_scope(ctx), source_identity_ref=source_ref, require_current_scope=True,
                )
                if current and source != registry.resolve_current_source_identity(
                    **_scope(ctx), lineage_id=lineage,
                ):
                    raise ValueError("source is not current")
            except ValueError as exc:
                raise PermissionError("CUSTODY_SOURCE_DENIED") from exc
        return lineage, source

    @staticmethod
    def _publish(owner, data, digest, name, media_type):
        stage = owner.stage(byte_stream=BytesIO(data), expected_hash=digest,
                            expected_size=len(data), original_name=name,
                            declared_media_type=media_type)
        try:
            return owner.publish(stage=stage, artifact_ref=digest)
        finally:
            owner.discard_stage(stage_ref=stage.stage_ref)

    def _active_edge(self, ctx, representation_ref, *, source_connection=None):
        if source_connection is not None:
            return KnowledgeExtractionStore.read_active_source_representation(
                source_connection, **_scope(ctx), artifact_ref=representation_ref,
            )
        extraction = KnowledgeExtractionStore(self._eos_path)
        try:
            return extraction.resolve_active_source_representation(
                **_scope(ctx), artifact_ref=representation_ref,
            )
        finally:
            extraction._conn.close()

    def capture(self, request, *, source_ref: str, representation_ref: str,
                representation_hash: str, expected_sha256: str) -> str:
        ctx = _context(request)
        lineage, source = self._resolve_source(ctx, source_ref, current=True)
        edge = self._active_edge(ctx, representation_ref)
        if (edge["lineage_id"] != lineage or edge["relation_kind"] != "normalized_from"
                or edge["content_hash"] != representation_hash
                or "sha256:" + edge["original_content_hash"] != source.source_hash
                or "sha256:" + edge["artifact_content_hash"] != expected_sha256):
            raise ValueError("CUSTODY_REPRESENTATION_MISMATCH")
        owner = _NormalizedBytes(ctx=ctx, max_bytes=_MAX_BYTES)
        # Read the registered workspace file by descriptor with the existing
        # owner containment checks. No caller-supplied file path is accepted.
        artifact_path = edge["artifact_path"]
        if Path(artifact_path).suffix.lower() not in {".md", ".markdown"}:
            raise ValueError("CUSTODY_MARKDOWN_REQUIRED")
        with owner._parent(artifact_path) as (parent, name):
            with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                                   dir_fd=parent), "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("CUSTODY_MARKDOWN_REQUIRED")
                data = stream.read(_MAX_BYTES + 1)
        if len(data) > _MAX_BYTES or _sha(data) != expected_sha256:
            raise ValueError("CUSTODY_BYTES_CHANGED")
        _recheck(request, ctx)
        pin = {
            **_scope(ctx),
            "source_ref": source_ref,
            "source_version": source.source_version,
            "source_hash": source.source_hash,
            "lineage": lineage,
            "representation_id": edge["representation_id"],
            "representation_ref": representation_ref,
            "representation_hash": representation_hash,
            "sha256": expected_sha256,
            "size": len(data),
        }
        manifest = canonical_json(pin).encode("utf-8")
        if len(manifest) > _MAX_MANIFEST:
            raise ValueError("CUSTODY_MANIFEST_TOO_LARGE")
        self._publish(owner, data, expected_sha256, "normalized.md", "text/markdown")
        manifest_hash = _sha(manifest)
        manifests = _CustodyManifests(ctx=ctx, max_bytes=_MAX_MANIFEST)
        # Gate the durable pin against the current owner state. The subsequent
        # caller must check this state again under its own commit fence.
        with connect_authority("eos", self._eos_path) as connection:
            connection.execute("BEGIN")
            acquire_project_fence(connection, ctx.organization_id)
            _recheck(request, ctx)
            if (lineage, source) != self._resolve_source(ctx, source_ref, current=True):
                raise PermissionError("CUSTODY_SOURCE_DENIED")
            if edge != self._active_edge(ctx, representation_ref):
                raise ValueError("CUSTODY_REPRESENTATION_MISMATCH")
            self._publish(manifests, manifest, manifest_hash, "custody.txt", "text/plain")
        return f"normalized-custody:v1:{manifest_hash[7:]}:{len(manifest)}"

    @staticmethod
    def _read(owner, digest, size):
        try:
            with owner.exact_get(byte_owner_ref=owner._published_ref(owner._digest(digest)),
                                 expected_hash=digest, expected_size=size) as stream:
                data = stream.read(size + 1)
        except FileNotFoundError as exc:
            raise FileNotFoundError("CUSTODY_MISSING") from exc
        except (OSError, ValueError) as exc:
            raise ValueError("CUSTODY_INTEGRITY") from exc
        # Verify exactly the snapshot returned to the caller.
        if len(data) != size or _sha(data) != digest:
            raise ValueError("CUSTODY_INTEGRITY")
        return data

    def exact_read(self, request, *, custody_ref: str, expected_sha256: str,
                   require_current: bool = False, expected_source_ref: str | None = None,
                   source_connection=None) -> bytes:
        ctx = _context(request)
        match = _PIN_REF.fullmatch(custody_ref)
        if match is None or int(match[2]) > _MAX_MANIFEST:
            raise ValueError("CUSTODY_INVALID_REF")
        owner = _NormalizedBytes(ctx=ctx, max_bytes=_MAX_BYTES)
        manifests = _CustodyManifests(ctx=ctx, max_bytes=_MAX_MANIFEST)
        pin = json.loads(self._read(manifests, "sha256:" + match[1], int(match[2])))
        if any(pin[key] != value for key, value in _scope(ctx).items()):
            raise PermissionError("CUSTODY_ACCESS_DENIED")
        if expected_source_ref is not None and pin["source_ref"] != expected_source_ref:
            raise PermissionError("CUSTODY_SOURCE_DENIED")
        lineage, source = self._resolve_source(ctx, pin["source_ref"], current=require_current)
        if (lineage, source.source_version, source.source_hash) != (
            pin["lineage"], pin["source_version"], pin["source_hash"],
        ):
            raise PermissionError("CUSTODY_SOURCE_DENIED")
        if pin["sha256"] != expected_sha256:
            raise ValueError("CUSTODY_INTEGRITY")
        if require_current:
            edge = self._active_edge(ctx, pin["representation_ref"], source_connection=source_connection)
            if (edge["representation_id"], edge["content_hash"]) != (
                pin["representation_id"], pin["representation_hash"],
            ):
                raise ValueError("CUSTODY_REPRESENTATION_MISMATCH")
        data = self._read(owner, expected_sha256, pin["size"])
        _recheck(request, ctx)
        return data

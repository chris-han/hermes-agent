"""Replay the signed actor's immutable Tender events against their exact file pins."""

from __future__ import annotations

from base64 import b64decode
from collections import defaultdict
from contextlib import contextmanager
from copy import copy, deepcopy
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4

from contracts.artifact_pin import ArtifactPinV1
from contracts.knowledge_classification import RuntimeContextDTO
from contracts.ontology_workbench_context import (
    PrepareWorkspaceArtifactCommandV1,
    UploadWorkspaceArtifactCommandV1,
    WorkspaceArtifactPreparationV1,
)
from contracts.tender_pack import TenderPackEventV1, TenderProjectFileReferenceV1
from fastapi import HTTPException
from services import runtime_session_service as sessions
from services.runtime_errors import RuntimeContextError
from services.teaching_candidate_scope import require_teaching_scope
from services.tender_pack_compiler import (
    compile_standard,
    digest,
    law_source,
    verify_standard,
)
from services.tender_pack_docx import change_text, parse_document, read_policy
from services.tender_pack_review import (
    annotated_bytes,
    correct,
    inspect_document,
    intent,
    propose,
)
from storage.workspace_artifact_blob_store import WorkspaceArtifactBlobStore

MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_OPERATION = "tender_pack_event.v1"
_EXPORT_OPERATION = "tender_pack_export.v1"
_EXPORT_FORMATS = {"annotated_docx": MIME, "review_json": "application/json"}
_REFERENCE_FORMATS = {"generated_docx": MIME, **_EXPORT_FORMATS}


def _scope(ctx):
    scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
    require_teaching_scope(ctx, **scope)
    return scope


def _events(ctx, store, authority):
    scope = _scope(ctx)
    actor = RuntimeContextDTO(**scope, actor_id=ctx.user_id)
    authority.require_current_actor(
        actor_context=actor, authorization_class="WORKSPACE_LOCAL"
    )
    resolver = sessions.GovernedRuntimeSessionResolver(
        authority_resolver=authority, request_context=ctx
    )
    visible = {}
    events = defaultdict(list)
    for pin in store.list_operation_results(
        **scope,
        actor_ref=ctx.user_id,
        operation=_OPERATION,
        artifact_kind="tender_pack_event",
    ):
        event = store.get(
            **scope, artifact_ref=pin.artifact_ref, contract_type=TenderPackEventV1
        )
        if not event or event.pin() != pin or event.recorded_by != ctx.user_id:
            raise ValueError("PACK_EVENT_INTEGRITY")
        session = event.session_ref
        if session not in visible:
            try:
                visible[session] = (
                    resolver.resolve(
                        actor_context=actor,
                        session_ref=session,
                        authorization_class="WORKSPACE_LOCAL",
                    )
                    == session
                )
            except RuntimeContextError as e:
                if e.code not in ("SESSION_NOT_FOUND", "FORBIDDEN_SESSION"):
                    raise
                visible[session] = False
        if visible[session]:
            events[(session, event.case_id)].append(event)
    for group in events.values():
        group.sort(key=lambda e: e.version)
        previous = None
        for version, event in enumerate(group, 1):
            if event.version != version or event.previous != previous:
                raise ValueError("PACK_EVENT_HISTORY")
            previous = event.artifact_hash
    return events


def _standards(events):
    return {
        event.standard["id"]: event.standard
        for group in events.values()
        for event in group
        if event.standard
    }


def catalogue(ctx, store, authority):
    events = _events(ctx, store, authority)
    standards = _standards(events)
    cases = []
    for (session, case_id), group in sorted(
        events.items(), key=lambda pair: pair[1][-1].recorded_at, reverse=True
    ):
        name = ""
        detail = ""
        for event in group:
            if event.policy:
                name = event.policy["file"]["name"]
            pack = event.standard or standards.get(event.reuse)
            if pack:
                name = f"{pack['name']} · v{pack['version']}"
            if event.revision:
                file = event.revision["file"]
                detail = f"{file['name']} · {file['version']}"
        if name:
            cases.append(
                dict(
                    session=session,
                    caseId=case_id,
                    name=name,
                    detail=detail,
                    updated=group[-1].recorded_at,
                )
            )
    try:
        law = law_source()
    except ValueError:
        law = None
    return dict(
        cases=cases,
        law=law,
        packs=[
            {k: p[k] for k in ("id", "name", "version")}
            for p in sorted(
                standards.values(), key=lambda p: p["compiled"], reverse=True
            )
        ],
    )


def _replay(history, standards):
    """A run is appended only to the revision it evaluated, even on history reads."""
    state = dict(version=0, policy=None, pack=None, revisions=[], current=None)
    for event in history:
        if event.policy:
            state["policy"] = event.policy
        if event.standard or event.reuse:
            pack = event.standard or standards.get(event.reuse)
            if not pack:
                raise ValueError("SOURCE_UNAVAILABLE")
            state.update(pack=pack, policy=pack["policy"])
        if event.revision:
            state["revisions"].append({**event.revision, "reviews": []})
            state["current"] = event.revision["id"]
        if event.report:
            r = _revision(state, event.report["revision"])
            if (
                r["file"]["hash"] != event.report["source"]
                or event.report["pack"] != state["pack"]["id"]
            ):
                raise ValueError("PACK_EVENT_INTEGRITY")
            r["reviews"].append(event.report)
        state["version"] = event.version
    return state


def _revision(state, ref):
    for r in state["revisions"]:
        if r["id"] == ref:
            return r
    raise ValueError("REVISION_UNAVAILABLE")


def _public(state):
    """Keep evaluator internals and storage capabilities on the server."""
    value = deepcopy(state)
    if value["pack"]:
        value["pack"].pop("plans", None)
        value["pack"]["policy"]["file"].pop("pins", None)
    if value["policy"]:
        value["policy"]["file"].pop("pins", None)
    for revision in value["revisions"]:
        revision["file"].pop("pins", None)
        for report in revision["reviews"]:
            report.pop("evaluations", None)
    return value


def _actionable(report):
    return {
        (item["family"], item["ordinal"], item["title"]): item["title"]
        for item in report["observations"]
        if item["status"] != "supported"
    }


def _report(state, revision, raw, facts, channel):
    report = inspect_document(raw, state["pack"], facts)
    parent = revision["parent"]
    history = []
    while parent:
        prior = _revision(state, parent)
        if prior["reviews"]:
            history.append(prior["reviews"][-1])
        parent = prior["parent"]
    previous = history[0] if history else None
    before = _actionable(previous) if previous else {}
    now = _actionable(report)
    ever = {key for past in history for key in _actionable(past)}
    report.update(
        channel=channel,
        revision=revision["id"],
        previous=previous["id"] if previous else None,
        resolved=[title for key, title in before.items() if key not in now],
        reopened=[
            title for key, title in now.items() if key not in before and key in ever
        ],
    )
    return dict(**report, id="report:" + digest(report))


def _changes(parent, parsed, reason):
    previous = {c["ordinal"]: c["text"] for c in parent["clauses"]}
    current = {c["ordinal"]: c["text"] for c in parsed["clauses"]}
    return [
        dict(
            ordinal=i,
            before=previous.get(i, ""),
            after=current.get(i, ""),
            reason=reason,
        )
        for i in sorted(previous.keys() | current.keys())
        if previous.get(i) != current.get(i)
    ]


def _assert_delivery_intake_project(ctx, *, source_session, source_case, target_session, target_case):
    """Require current actual native project and task ownership for both sessions."""
    from agents.webapi.project_folder_routes import authorize_tender_delivery_intake
    try:
        return authorize_tender_delivery_intake(ctx,source_session,target_session)
    except (PermissionError, ValueError):
        raise ValueError("PROJECT_BINDING_UNAVAILABLE") from None
    except Exception as error:
        from fastapi import HTTPException
        if isinstance(error, HTTPException):
            raise ValueError("PROJECT_BINDING_UNAVAILABLE") from None
        raise


@contextmanager
def _native_intake_fence(ctx, source_session, target_session):
    """Hold the actual production native Project/task writer fence over the effect.

    Orthogonal to the separate opt-in DEV semantic ProjectContinuity fence.
    Both current native task bindings are rechecked on the same live connection
    before receipt lookup/replay, publication and return.
    """
    from agents.webapi.project_folder_routes import fenced_native_delivery_intake
    with fenced_native_delivery_intake(ctx,source_session,target_session) as verify:
        yield verify


class TenderPackService:
    def __init__(self, ctx, review, case_id):
        self.case_id = case_id
        self.ctx = ctx
        self.review = review
        self.scope = _scope(ctx)
        self.session = review._scope(ctx)["session_id"]
        self.artifacts = review._artifacts
        self.store = review._store
        self.events = _events(ctx, self.store, self.artifacts._authority)
        self.history = self.events[self.session, self.case_id]
        self.standards = _standards(self.events)
        self.state = _replay(self.history, self.standards)

    def _verify_sources(self):
        """Check current availability before exposing retained text or verdicts."""
        if self.state["pack"]:
            verify_standard(self.state["pack"])
        if self.state["policy"]:
            self._bytes(self.state["policy"]["file"])
        for revision in self.state["revisions"]:
            self._bytes(revision["file"])

    def _delivery(self, event):
        """Project a retained generated file from its existing committed event.

        This is a scoped receipt, not a filesystem location, authorization
        capability or newly generated annotated/report download.
        """
        if event.action != "generate":
            return None
        revision, report = event.revision, event.report
        if not revision or revision["kind"] != "generated" or not report:
            raise ValueError("PACK_EVENT_INTEGRITY")
        file = revision["file"]
        artifact = ArtifactPinV1.model_validate(file["pins"][0])
        if (
            artifact.artifact_kind != "workspace_artifact"
            or report["revision"] != revision["id"]
            or report["source"] != file["hash"]
            or event.session_ref != self.session
            or event.case_id != self.case_id
        ):
            raise ValueError("PACK_EVENT_INTEGRITY")
        return dict(
            kind="generated_docx",
            receipt_ref=event.artifact_ref,
            source_hash=file["hash"],
            session=self.session,
            case=self.case_id,
            event_ref=event.artifact_ref,
            event_hash=event.artifact_hash,
            revision=revision["id"],
            report=report["id"],
            artifact_ref=artifact.artifact_ref,
            artifact_hash=artifact.artifact_hash,
            source_ref=file["ref"],
            content_hash=file["hash"],
            name=file["name"],
            version=file["version"],
        )

    def _export_binding(self, revision_id, report_id, format):
        if format not in _EXPORT_FORMATS:
            raise ValueError("EXPORT_FORMAT_UNAVAILABLE")
        revision = _revision(self.state, revision_id)
        report = next((r for r in revision["reviews"] if r["id"] == report_id), None)
        event = next((e for e in self.history if e.report
                      and e.report["id"] == report_id
                      and e.report["revision"] == revision_id), None)
        if (not event or not report or not self.state["pack"]
                or report["source"] != revision["file"]["hash"]
                or report["pack"] != self.state["pack"]["id"]):
            raise ValueError("EXPORT_PIN_MISMATCH")
        binding = dict(**self.scope, actor=self.ctx.user_id, session=self.session, case=self.case_id,
                       event_ref=event.artifact_ref, event_hash=event.artifact_hash, revision=revision_id,
                       report=report_id, source_ref=revision["file"]["ref"], source_hash=revision["file"]["hash"],
                       format=format, policy="custom-tender-export.v1")
        return event, revision, report, binding

    def _export_operation(self, binding):
        request_hash = digest(binding)
        return dict(**self.scope, actor_ref=self.ctx.user_id, operation=_EXPORT_OPERATION,
                    request_id="export:" + request_hash, request_hash=request_hash)

    def _export_receipt(self, binding, revision, pin):
        artifact = self.artifacts.resolve(ctx=self.ctx, artifact_pin=pin)
        kind = binding["format"]
        if artifact.media_type != _EXPORT_FORMATS[kind]:
            raise ValueError("EXPORT_PIN_MISMATCH")
        return dict(kind=kind, receipt_ref="export:" + digest(binding),
                    session=self.session, case=self.case_id,
                    event_ref=binding["event_ref"], event_hash=binding["event_hash"],
                    revision=binding["revision"], report=binding["report"],
                    artifact_ref=pin.artifact_ref, artifact_hash=pin.artifact_hash,
                    source_ref=binding["source_ref"], source_hash=binding["source_hash"],
                    content_hash=artifact.content_hash, name=artifact.original_name,
                    version=revision["file"]["version"])

    def _retained_export(self, binding, revision):
        pin = self.store.get_operation_result(**self._export_operation(binding), artifact_kind="workspace_artifact")
        return (pin, self._export_receipt(binding, revision, pin)) if pin else (None, None)

    def export(self, revision_id, report_id, format):
        self._verify_sources()
        _, revision, report, binding = self._export_binding(revision_id, report_id, format)
        _, receipt = self._retained_export(binding, revision)
        if receipt is not None:
            return dict(state=self._projection(), delivery=receipt)
        file = revision["file"]
        if format == "annotated_docx":
            raw = annotated_bytes(self._bytes(file), self.state["pack"], report,
                                  revision["changes"] if revision["kind"] == "generated" else ())
            extension = "-annotated.docx"
        else:
            public_report = deepcopy(report)
            public_report.pop("evaluations", None)
            payload = dict(schema_version="tender_custom_report_export.v1", case_id=self.case_id,
                           session_ref=self.session, revision_id=revision_id, source_ref=file["ref"],
                           source_hash=file["hash"], document_name=file["name"], version=file["version"],
                           pack_id=report["pack"], report=public_report)
            raw = (json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                   + "\n").encode("utf-8")
            extension = "-review.json"
        # Exact bytes are deterministic; the existing scoped collection dedups
        # concurrent/equal-byte uploads. The operation result binds one retained
        # artifact to the exact report, source revision and export policy.
        request_id = "tender-export-upload:" + uuid4().hex
        projection = self.artifacts.list(ctx=self.ctx)
        command = UploadWorkspaceArtifactCommandV1(
            schema_version="upload_workspace_artifact_command.v1",
            request_id=request_id, idempotency_key=request_id, ingress="DIRECT",
            expected_collection_revision=projection.collection_revision,
            original_name=Path(file["name"]).stem[:180] + "-" + file["version"] + extension,
            declared_media_type=_EXPORT_FORMATS[format], byte_length=len(raw), byte_hash=digest(raw),
        )
        pin = self.artifacts.upload(ctx=self.ctx, command=command, byte_stream=BytesIO(raw),
                                    generated_json=format == "review_json").artifact_pin
        winner = self.store.put_many_with_operation_result(
            artifacts=(), **self._export_operation(binding), result_pin=pin,
            verify_before_commit=lambda: self.review._scope(self.ctx),
        )
        receipt = self._export_receipt(binding, revision, winner)
        if receipt["content_hash"] != digest(raw):
            raise ValueError("EXPORT_PIN_MISMATCH")
        return dict(state=self._projection(), delivery=receipt)

    def download_export(self, revision_id, report_id, format):
        self._verify_sources()
        _, revision, _, binding = self._export_binding(revision_id, report_id, format)
        pin, receipt = self._retained_export(binding, revision)
        if not pin:
            raise ValueError("EXPORT_NOT_RETAINED")
        artifact = self.artifacts.resolve(ctx=self.ctx, artifact_pin=pin)
        blobs = WorkspaceArtifactBlobStore(ctx=self.ctx, max_bytes=self.artifacts._max_bytes)
        with blobs.exact_get(byte_owner_ref=artifact.byte_owner_ref,
                             expected_hash=receipt["content_hash"], expected_size=artifact.byte_size) as stream:
            return stream.read(), artifact.media_type

    def project_deliveries(self, limit=50):
        """Explicit project-scoped browse, not a workspace-wide artifact list."""
        _assert_delivery_intake_project(self.ctx,source_session=self.session,source_case=self.case_id,
                                       target_session=self.session,target_case=self.case_id)
        result = []
        # Existing events are already catalogued for this exact signed actor.
        # Revalidate each candidate session through the native project owner;
        # never expose names or identifiers from a denied project.
        candidates = sorted(
            ((history[-1].recorded_at, session, case, history)
             for (session, case), history in self.events.items()
             if history and (session,case)!=(self.session,self.case_id)),
            key=lambda item: item[:3], reverse=True)
        checked = {}
        for _,session,case,history in candidates[:256]:
            if session not in checked:
                try:
                    _assert_delivery_intake_project(self.ctx,source_session=session,source_case=case,
                                                   target_session=self.session,target_case=self.case_id)
                    checked[session]=True
                except (ValueError,PermissionError):
                    checked[session]=False
            if not checked[session]:
                continue
            source=copy(self)
            source.session,source.case_id,source.history=session,case,history
            try:
                source.state=_replay(history,self.standards)
                source._verify_sources()
                projection=source._projection(deliveries_only=True)
            except (ValueError,FileNotFoundError,PermissionError,RuntimeContextError):
                continue
            result.extend(projection["deliveries"])
            if len(result)>limit:
                break
        # Recheck target and each actual returned source under current native
        # authority before responding; no stale mixed-project projection.
        _assert_delivery_intake_project(self.ctx,source_session=self.session,source_case=self.case_id,
                                       target_session=self.session,target_case=self.case_id)
        for session,case in {(r["session"],r["case"]) for r in result[:limit]}:
            _assert_delivery_intake_project(self.ctx,source_session=session,source_case=case,
                                           target_session=self.session,target_case=self.case_id)
        return dict(deliveries=result[:limit],limited=len(result)>limit or len(candidates)>256)

    def _reference_operation(self, kind):
        if kind not in _REFERENCE_FORMATS:
            raise ValueError("REFERENCE_FORMAT_UNAVAILABLE")
        # Fixed target task namespace; bounded independent of submitted path/name.
        return "tender_pack_reference.v1:" + digest([self.session, self.case_id]) + ":" + kind

    def _resolve_reference(self, event_pin, kind, *, verify_project=None):
        """Reauthorize source and read exact retained bytes; never generate output."""
        if event_pin.artifact_kind != "tender_pack_event" or kind not in _REFERENCE_FORMATS:
            raise ValueError("REFERENCE_PIN_MISMATCH")
        found = [(session, case, history, event) for (session, case), history in self.events.items()
                 for event in history if event.pin() == event_pin]
        if len(found) != 1:
            raise ValueError("REFERENCE_UNAVAILABLE")
        session, case, history, event = found[0]
        if verify_project is None:
            _assert_delivery_intake_project(self.ctx, source_session=session, source_case=case,
                                            target_session=self.session, target_case=self.case_id)
        else:
            verify_project()
        source = copy(self)
        source.session, source.case_id, source.history = session, case, history
        source.state = _replay(history, self.standards)
        source._verify_sources()
        if kind == "generated_docx":
            receipt = source._delivery(event)
        else:
            if not event.report:
                raise ValueError("REFERENCE_UNAVAILABLE")
            _, revision, _, binding = source._export_binding(event.report["revision"], event.report["id"], kind)
            _, receipt = source._retained_export(binding, revision)
        if receipt is None:
            raise ValueError("REFERENCE_UNAVAILABLE")
        pin = ArtifactPinV1(artifact_kind="workspace_artifact", artifact_ref=receipt["artifact_ref"],
                            artifact_hash=receipt["artifact_hash"])
        artifact = self.artifacts.resolve(ctx=self.ctx, artifact_pin=pin)
        if (artifact.media_type != _REFERENCE_FORMATS[kind] or artifact.content_hash != receipt["content_hash"]):
            raise ValueError("REFERENCE_PIN_MISMATCH")
        # resolve() checks byte-owner exact size/hash using existing BlobStore.
        return receipt

    def _references(self):
        rows, unavailable = [], 0
        for kind in _REFERENCE_FORMATS:
            pins = self.store.list_operation_results(
                **self.scope, actor_ref=self.ctx.user_id, operation=self._reference_operation(kind),
                artifact_kind="tender_pack_event")
            seen = set()
            for pin in pins:
                key = pin.artifact_ref, pin.artifact_hash
                if key in seen:
                    continue
                seen.add(key)
                try:
                    receipt = self._resolve_reference(pin, kind)
                except (ValueError, FileNotFoundError, PermissionError, RuntimeContextError):
                    # Never return stale/unauthorized source IDs, filenames or pins.
                    unavailable += 1
                    continue
                rows.append(dict(role="reference_only", delivery=receipt))
        for pin in self.store.list_operation_results(
                **self.scope, actor_ref=self.ctx.user_id, operation=self._project_reference_operation(),
                artifact_kind="tender_project_file_reference"):
            try:
                rows.append(self._project_reference(pin))
            except HTTPException as error:
                if error.status_code not in (403, 404, 409):
                    raise
                unavailable += 1
            except (ValueError, FileNotFoundError, PermissionError, RuntimeContextError):
                unavailable += 1
        return rows, unavailable

    def _project_reference_operation(self):
        return "tender_pack_project_file_reference.v1:" + digest([self.session, self.case_id])

    @staticmethod
    def _project_reference_expected(claim):
        return dict(logical_project_id=claim.logical_project_id,
                    project_binding_revision=claim.project_binding_revision,
                    source_task_revision=claim.task_binding_revision,
                    target_task_revision=claim.task_binding_revision)

    def _project_reference(self, pin, verify_project=None):
        from agents.webapi.project_folder_routes import require_project_task
        row = self.store.get(**self.scope, artifact_ref=pin.artifact_ref,
                             contract_type=TenderProjectFileReferenceV1)
        if (not row or row.pin() != pin or row.recorded_by != self.ctx.user_id
                or row.session_ref != self.session or row.case_id != self.case_id
                or row.organization_id != self.ctx.organization_id or row.workspace_id != self.ctx.workspace_id):
            raise ValueError("REFERENCE_PIN_MISMATCH")
        claim = row.project_input
        def authorize():
            if verify_project is not None:
                verify_project.task_receipt(self._project_reference_expected(claim))
            else:
                task = require_project_task(self.ctx, claim.logical_project_id, self.session,
                                            claim.project_binding_revision)
                if task["revision"] != claim.task_binding_revision:
                    raise ValueError("PROJECT_TASK_STALE")
        authorize()
        artifact = self.artifacts.resolve(ctx=self.ctx, artifact_pin=row.snapshot_pin)
        if (artifact.media_type != MIME or artifact.byte_size != row.byte_size
                or artifact.content_hash != claim.content_hash):
            raise ValueError("REFERENCE_PIN_MISMATCH")
        authorize()
        return dict(role="reference_only", project_file=dict(
            receipt_ref=row.artifact_ref, receipt_hash=row.artifact_hash, name=row.name,
            **claim.model_dump(mode="json"), byte_size=row.byte_size,
            artifact_ref=row.snapshot_pin.artifact_ref, artifact_hash=row.snapshot_pin.artifact_hash,
            recorded_at=row.recorded_at, source_kind="selected_byte_snapshot"))

    def project_reference_bytes(self, receipt_ref, receipt_hash):
        pin = ArtifactPinV1(artifact_kind="tender_project_file_reference", artifact_ref=receipt_ref,
                            artifact_hash=receipt_hash)
        # Exact receipt must have been attached to this actor/task, never a
        # generic WorkspaceArtifact lookup or bearer link.
        if pin not in self.store.list_operation_results(
                **self.scope, actor_ref=self.ctx.user_id, operation=self._project_reference_operation(),
                artifact_kind="tender_project_file_reference"):
            raise ValueError("REFERENCE_UNAVAILABLE")
        selected = self._project_reference(pin)["project_file"]
        artifact_pin = ArtifactPinV1(artifact_kind="workspace_artifact", artifact_ref=selected["artifact_ref"],
                                     artifact_hash=selected["artifact_hash"])
        artifact = self.artifacts.resolve(ctx=self.ctx, artifact_pin=artifact_pin)
        blobs = WorkspaceArtifactBlobStore(ctx=self.ctx, max_bytes=self.artifacts._max_bytes)
        with blobs.exact_get(byte_owner_ref=artifact.byte_owner_ref,
                             expected_hash=selected["content_hash"], expected_size=selected["byte_size"]) as stream:
            raw = stream.read()
        if self._project_reference(pin)["project_file"] != selected or digest(raw) != selected["content_hash"]:
            raise ValueError("REFERENCE_PIN_MISMATCH")
        return raw

    def _attach_project_file_reference(self, command):
        claim = command.project_input
        raw = b64decode(command.file.data, validate=True)
        if digest(raw) != claim.content_hash:
            raise ValueError("PROJECT_FILE_PIN_MISMATCH")
        parse_document(raw)  # bounded validated DOCX; never uses the result for review
        selected = claim.model_dump(mode="json")
        identity = digest([self.session, self.case_id, selected, command.file.name, len(raw)])
        request_hash = digest([identity, "selected_byte_snapshot"])
        operation = dict(**self.scope, actor_ref=self.ctx.user_id, operation=self._project_reference_operation(),
                         request_id=identity, request_hash=request_hash)
        with _native_intake_fence(self.ctx, self.session, self.session) as owner:
            def verify():
                owner.task_receipt(self._project_reference_expected(claim))
                self.review._scope(self.ctx)
            verify()
            winner = self.store.get_operation_result(**operation, artifact_kind="tender_project_file_reference")
            if winner is None:
                upload_id = "tender-reference-upload:" + uuid4().hex
                upload = UploadWorkspaceArtifactCommandV1(
                    schema_version="upload_workspace_artifact_command.v1", request_id=upload_id,
                    idempotency_key=upload_id, ingress="DIRECT",
                    expected_collection_revision=self.artifacts.list(ctx=self.ctx).collection_revision,
                    original_name=command.file.name, declared_media_type=MIME, byte_length=len(raw),
                    byte_hash=claim.content_hash)
                snapshot = self.artifacts.upload(ctx=self.ctx, command=upload,
                                                 byte_stream=BytesIO(raw)).artifact_pin
                row = TenderProjectFileReferenceV1.record(
                    **self.scope, session_ref=self.session, case_id=self.case_id, recorded_by=self.ctx.user_id,
                    recorded_at=datetime.now(timezone.utc).isoformat(), project_input=selected,
                    name=command.file.name, byte_size=len(raw), snapshot_pin=snapshot.model_dump(mode="json"))
                def verify_effect():
                    verify()
                    artifact = self.artifacts.resolve(ctx=self.ctx, artifact_pin=snapshot)
                    if (artifact.content_hash != claim.content_hash or artifact.byte_size != len(raw)
                            or artifact.media_type != MIME):
                        raise ValueError("REFERENCE_PIN_MISMATCH")
                winner = self.store.put_many_with_operation_result(
                    artifacts=(row,), **operation, result_pin=row.pin(), verify_before_result=verify_effect,
                    verify_before_commit=verify_effect)
            verify()
            reference = self._project_reference(winner, verify_project=owner)
        # Do not nest a native owner reader beneath the native writer lease.
        # A concurrent revoke after accepted attachment hides its descriptor.
        state = self._projection()
        if reference not in state["references"]:
            raise ValueError("REFERENCE_UNAVAILABLE")
        return dict(state=state, reference=reference)

    def attach_reference(self, command):
        # A reference does not mutate target head/version or reviewed source.
        # The expected version guards a stale Canvas selection.
        if command.version != self.state["version"]:
            raise ValueError("STALE_VERSION")
        self._verify_sources()
        if command.project_input is not None:
            return self._attach_project_file_reference(command)
        offered = command.delivery.model_dump(mode="json")
        event_pin = ArtifactPinV1(artifact_kind="tender_pack_event", artifact_ref=offered["event_ref"],
                                  artifact_hash=offered["event_hash"])
        kind = offered["kind"]

        # This native writer lease serializes root/task rebind/revocation.
        # No DEV fence flag or organization-wide substitute is used for this
        # separate native project operation; existing DEV semantic fence is
        # unchanged in its own services/store path.
        with _native_intake_fence(self.ctx, offered["session"], self.session) as verify_project:
            def verify():
                verify_project()
                self.review._scope(self.ctx)
                if self._resolve_reference(event_pin, kind, verify_project=verify_project) != offered:
                    raise ValueError("REFERENCE_PIN_MISMATCH")
            verify()
            identity = digest([self.session, self.case_id, kind, event_pin.model_dump(mode="json")])
            request_hash = digest([identity, offered])
            winner = self.store.put_many_with_operation_result(
                artifacts=(), **self.scope, actor_ref=self.ctx.user_id,
                operation=self._reference_operation(kind), request_id=identity,
                request_hash=request_hash, result_pin=event_pin,
                verify_before_result=verify, verify_before_commit=verify)
            if winner != event_pin:
                raise ValueError("REFERENCE_PIN_MISMATCH")
            verify()
            return dict(state=self._projection(), reference=dict(role="reference_only", delivery=offered))

    def _projection(self, *, deliveries_only=False):
        deliveries = [receipt for event in self.history
                      if (receipt := self._delivery(event)) is not None]
        seen = set()
        unavailable = []
        for event in self.history:
            if not event.report:
                continue
            report_id, revision_id = event.report["id"], event.report["revision"]
            if (report_id, revision_id) in seen:
                continue
            seen.add((report_id, revision_id))
            for format in _EXPORT_FORMATS:
                _, revision, _, binding = self._export_binding(revision_id, report_id, format)
                try:
                    _, receipt = self._retained_export(binding, revision)
                except (ValueError, FileNotFoundError):
                    unavailable.append(dict(report=report_id, revision=revision_id, kind=format,
                                            reason="RETAINED_EXPORT_UNAVAILABLE"))
                    continue
                if receipt:
                    deliveries.append(receipt)
        if deliveries_only:
            return dict(deliveries=deliveries)
        references, references_unavailable = self._references()
        result = dict(**_public(self.state), deliveries=deliveries, references=references,
                      references_unavailable=references_unavailable)
        if unavailable:
            result["delivery_unavailable"] = unavailable
        return result

    def read(self):
        self._verify_sources()
        return self._projection()

    def _verify_project_input(self, cmd):
        claim = cmd.project_input
        if claim is None:
            return
        verifier = getattr(self, "_active_intake_project", None)
        if verifier is None:
            raise ValueError("PROJECT_BINDING_UNAVAILABLE")
        verifier.task_receipt({
            "logical_project_id":claim.logical_project_id,
            "project_binding_revision":claim.project_binding_revision,
            "source_task_revision":claim.task_binding_revision,
            "target_task_revision":claim.task_binding_revision,
        })

    def _input(self, cmd):
        if cmd.file is not None:
            raw=b64decode(cmd.file.data, validate=True)
            if cmd.project_input:
                self._verify_project_input(cmd)
                if digest(raw)!=cmd.project_input.content_hash:
                    raise ValueError("PROJECT_FILE_PIN_MISMATCH")
                # This is the UI selection locator, not a separate immutable
                # source proof. Canonical material identity remains the exact
                # owner-retained file/hash; the current task binding is verified.
                provenance=dict(kind="project_file_selection",**cmd.project_input.model_dump(mode="json"))
                return raw,cmd.file.name,None,provenance
            return raw,cmd.file.name,None,None
        offered = cmd.delivery.model_dump(mode="json")
        verifier = getattr(self, "_active_intake_project", None)
        if verifier is None:
            raise ValueError("PROJECT_BINDING_UNAVAILABLE")
        verifier()
        # _events resolves actual signed actor session access and exact event chain.
        # A stale or forged client receipt never becomes a read capability.
        history = self.events.get((offered["session"], offered["case"]), ())
        event = next((e for e in history if e.artifact_ref == offered["event_ref"]
                      and e.artifact_hash == offered["event_hash"]), None)
        if not event:
            raise ValueError("DELIVERY_UNAVAILABLE")
        source = copy(self)
        source.session, source.case_id = offered["session"], offered["case"]
        source.history = history
        source.state = _replay(history, self.standards)
        source._verify_sources()
        if offered["kind"] == "generated_docx":
            expected = source._delivery(event)
        elif offered["kind"] == "annotated_docx":
            _, rev, _, binding = source._export_binding(
                offered["revision"], offered["report"], offered["kind"])
            _, expected = source._retained_export(binding, rev)
        else:
            raise ValueError("DOCX_SIZE_OR_TYPE")
        if expected != offered:
            raise ValueError("DELIVERY_PIN_MISMATCH")
        pin = ArtifactPinV1(artifact_kind="workspace_artifact",
                            artifact_ref=offered["artifact_ref"], artifact_hash=offered["artifact_hash"])
        artifact = self.artifacts.resolve(ctx=self.ctx, artifact_pin=pin)
        if (artifact.media_type != MIME or artifact.content_hash != offered["content_hash"]
                or artifact.byte_size > 12 * 1024 * 1024):
            raise ValueError("DOCX_SIZE_OR_TYPE")
        blobs = WorkspaceArtifactBlobStore(ctx=self.ctx, max_bytes=self.artifacts._max_bytes)
        with blobs.exact_get(byte_owner_ref=artifact.byte_owner_ref,
                             expected_hash=artifact.content_hash, expected_size=artifact.byte_size) as stream:
            raw = stream.read()
        return raw, offered["name"], pin, offered

    def _retain(self, raw, name, version, purpose, *, exact_pin=None, imported_from=None):
        """Use the existing workspace collection, preparation and verified blob owners."""
        ctx = self.ctx
        def fields():
            ref = "custom-tender:" + uuid4().hex
            return dict(request_id=ref, idempotency_key=ref, ingress="DIRECT")

        if exact_pin is not None:
            artifact = self.artifacts.resolve(ctx=ctx, artifact_pin=exact_pin)
            if (artifact.content_hash != digest(raw) or artifact.byte_size != len(raw)
                    or artifact.media_type != MIME):
                raise ValueError("DELIVERY_PIN_MISMATCH")
            pin = exact_pin
        else:
            projection = self.artifacts.list(ctx=ctx)
            command = UploadWorkspaceArtifactCommandV1(
                schema_version="upload_workspace_artifact_command.v1",
                expected_collection_revision=projection.collection_revision,
                original_name=name,
                declared_media_type=MIME,
                byte_length=len(raw),
                byte_hash=digest(raw),
                **fields(),
            )
            pin = self.artifacts.upload(
                ctx=ctx, command=command, byte_stream=BytesIO(raw)
            ).artifact_pin
        ready = next(
            (
                p
                for p in self.artifacts.list(ctx=ctx).preparations
                if p.artifact_pin == pin and p.purpose == purpose
            ),
            None,
        )
        prior = (
            None
            if not ready
            else ArtifactPinV1(
                artifact_kind="workspace_artifact_preparation",
                artifact_ref=ready.preparation_ref,
                artifact_hash=ready.preparation_hash,
            )
        )
        if ready and ready.outcome == "READY":
            prepared = prior
        else:
            result = self.review._preparation.prepare(
                ctx=ctx,
                command=PrepareWorkspaceArtifactCommandV1(
                    schema_version="prepare_workspace_artifact_command.v1",
                    artifact_pin=pin,
                    purpose=purpose,
                    expected_preparation_pin=prior,
                    expected_preparation_revision=ready.revision if ready else None,
                    **fields(),
                ),
            )
            if result.outcome != "READY":
                raise ValueError("PREPARATION_UNAVAILABLE")
            prepared = result.preparation_pin
        identity = self.artifacts._get(
            ctx, prepared, WorkspaceArtifactPreparationV1, "preparation_hash"
        )
        file = dict(
            name=name,
            version=version,
            ref=identity.source_identity_pin.artifact_ref,
            hash=digest(raw),
            tenant=ctx.organization_id,
            workspace=ctx.workspace_id,
            nativeOrdinals=[c["ordinal"] for c in parse_document(raw)["clauses"]],
            pins=[
                p.model_dump(mode="json")
                for p in (pin, prepared, identity.canonical_source_ir_pin)
            ],
        )
        if imported_from is not None:
            file["imported_from"] = imported_from
        if self._bytes(file) != raw:
            raise ValueError("SOURCE_UNAVAILABLE")
        return file

    def _bytes(self, file):
        pin, prepared, ir = (ArtifactPinV1.model_validate(p) for p in file["pins"])
        source = self.artifacts._get(
            self.ctx, prepared, WorkspaceArtifactPreparationV1, "preparation_hash"
        )
        if (
            source.artifact_pin != pin
            or source.outcome != "READY"
            or source.canonical_source_ir_pin != ir
            or source.source_identity_pin.artifact_ref != file["ref"]
        ):
            raise ValueError("SOURCE_UNAVAILABLE")
        artifact = self.artifacts.resolve(ctx=self.ctx, artifact_pin=pin)
        if artifact.content_hash != file["hash"]:
            raise ValueError("SOURCE_UNAVAILABLE")
        blobs = WorkspaceArtifactBlobStore(
            ctx=self.ctx, max_bytes=self.artifacts._max_bytes
        )
        with blobs.exact_get(
            byte_owner_ref=artifact.byte_owner_ref,
            expected_hash=file["hash"],
            expected_size=artifact.byte_size,
        ) as stream:
            return stream.read()

    def file(self, ref, report_id):
        state = self.state
        if not report_id and state["policy"] and state["policy"]["file"]["ref"] == ref:
            return self._bytes(state["policy"]["file"])
        for revision in state["revisions"]:
            if revision["file"]["ref"] != ref:
                continue
            if not report_id:
                return self._bytes(revision["file"])
            report = next(
                (r for r in revision["reviews"] if r["id"] == report_id), None
            )
            if report:
                verify_standard(state["pack"])
                self._bytes(state["policy"]["file"])
                return annotated_bytes(
                    self._bytes(revision["file"]),
                    state["pack"],
                    report,
                    revision["changes"] if revision["kind"] == "generated" else (),
                )
        raise ValueError("SOURCE_UNAVAILABLE")

    def _version(self, name):
        return (
            max(
                (p["version"] for p in self.standards.values() if p["name"] == name),
                default=0,
            )
            + 1
        )

    def _new_revision(self, raw, name, kind, *, parent=None, changes=None, reason="", exact_pin=None, imported_from=None):
        parsed = parse_document(raw)
        if not parent:
            try:
                read_policy(raw)
            except ValueError as exc:
                if str(exc) != "INVALID_POLICY":
                    raise
            else:
                raise ValueError("TARGET_REQUIRED")
        if parent and changes is None:
            changes = _changes(parent, parsed, reason)
        version = "v" + str(len(self.state["revisions"]) + 1)
        file = self._retain(raw, name, version, "RUNTIME_TARGET", exact_pin=exact_pin, imported_from=imported_from)
        record = dict(
            file=file,
            parent=parent["id"] if parent else None,
            kind=kind,
            author=self.ctx.user_id,
            clauses=parsed["clauses"],
            comments=parsed["comments"],
            changes=changes or [],
        )
        return dict(
            **record, id="revision:" + digest([self.session, self.case_id, record])
        )

    def _process(self, cmd):
        op = cmd.operation
        state = self.state
        pack = state["pack"]
        if op in ("policy", "compile", "reuse"):
            if pack:
                raise ValueError("PACK_ALREADY_BOUND")
            if op == "reuse":
                saved = self.standards.get(cmd.pack)
                if not saved:
                    raise ValueError("PACK_UNAVAILABLE")
                verify_standard(saved)
                self._bytes(saved["policy"]["file"])
                return op, dict(reuse=cmd.pack)
            if op == "policy":
                raw, name, pin, provenance = self._input(cmd)
                rows = read_policy(raw)
                file = self._retain(
                    raw, name, "v" + str(state["version"] + 1), "DESIGN_SOURCE",
                    exact_pin=pin, imported_from=provenance,
                )
                return op, dict(
                    policy={**rows, "file": file, "role": "screening_reference"}
                )
            if not state["policy"]:
                raise ValueError("POLICY_REQUIRED")
            standard = compile_standard(
                scope=self.scope,
                policy=state["policy"],
                name=cmd.name,
                law=cmd.law,
                source=self._bytes(state["policy"]["file"]),
                version=self._version(cmd.name.strip()),
            )
            return op, dict(standard=standard)
        if not pack:
            raise ValueError("PACK_REQUIRED")
        if op == "upload":
            if state["revisions"]:
                raise ValueError("ORIGINAL_ALREADY_BOUND")
            content, name, pin, provenance = self._input(cmd)
            return op, dict(
                revision=self._new_revision(content, name, "original",
                                            exact_pin=pin, imported_from=provenance)
            )
        revision = _revision(state, cmd.revision)
        raw = self._bytes(revision["file"])
        if op == "offline":
            content, name, pin, provenance = self._input(cmd)
            incoming = digest(content)
            if incoming == revision["file"]["hash"]:
                raise ValueError("UNCHANGED_COPY")
            known_copy = any(r["file"]["hash"] == incoming for r in state["revisions"])
            if not cmd.branch and (revision["id"] != state["current"] or known_copy):
                raise ValueError("BRANCH_REQUIRED")
            return op, dict(
                revision=self._new_revision(
                    content,
                    name,
                    "offline",
                    parent=revision,
                    reason="离线工作副本",
                    exact_pin=pin, imported_from=provenance,
                )
            )
        facts = cmd.facts.model_dump(mode="json") if cmd.facts else None
        if op == "chat":
            op = intent(cmd.message)
        if op != "save" or cmd.message:
            verify_standard(pack)
            self._bytes(pack["policy"]["file"])
        if op == "edit":
            return op, dict(
                proposal=propose(raw, pack, facts, cmd.ordinal, cmd.message)
            )
        if op == "save":
            clause = next(
                (c for c in revision["clauses"] if c["ordinal"] == cmd.ordinal), None
            )
            if not clause:
                raise ValueError("AMBIGUOUS_EDIT")
            reason = "直接修改"
            if cmd.message:
                proposed = propose(raw, pack, facts, cmd.ordinal, cmd.message)
                if proposed["after"] != cmd.text:
                    raise ValueError("PROPOSAL_CHANGED")
                reason = proposed["reason"]
            updated = change_text(raw, {cmd.ordinal: (clause["text"], cmd.text)})
            return op, dict(
                revision=self._new_revision(
                    updated,
                    revision["file"]["name"],
                    "chat" if cmd.message else "direct",
                    parent=revision,
                    reason=reason,
                )
            )
        channel = "Chat" if cmd.operation == "chat" else "Button"
        if op == "review":
            return op, dict(report=_report(state, revision, raw, facts, channel))
        if op != "generate":
            raise ValueError("UNSUPPORTED_CHAT")
        # A generation request receives only the selected pack, explicit facts
        # and original bytes. A user's later manual branch is never its input.
        original = state["revisions"][0]
        updated, changes = correct(self._bytes(original["file"]), pack, facts)
        generated = self._new_revision(
            updated,
            original["file"]["name"],
            "generated",
            parent=original,
            changes=changes,
        )
        report = _report(
            state, generated, self._bytes(generated["file"]), facts, channel
        )
        return op, dict(
            revision=generated,
            report=report,
            download=bool(
                cmd.message
                and any(
                    k in cmd.message.lower()
                    for k in ("导出", "下载", "export", "download")
                )
            ),
        )

    def run(self, cmd):
        if cmd.delivery is None and cmd.project_input is None:
            return self._run(cmd)
        source_session=cmd.delivery.session if cmd.delivery is not None else self.session
        with _native_intake_fence(self.ctx, source_session, self.session) as verify_project:
            self._active_intake_project = verify_project
            try:
                verify_project()
                self._verify_project_input(cmd)
                result = self._run(cmd)
                self._verify_project_input(cmd)
                verify_project()
                return result
            finally:
                self._active_intake_project = None

    def _run(self, cmd):
        command_data = cmd.model_dump(mode="json")
        # Existing event request hashes must still match a retry of pre-U18 commands.
        if cmd.delivery is None:
            command_data.pop("delivery", None)
        if cmd.project_input is None:
            command_data.pop("project_input",None)
        request_hash = digest(command_data)
        prior = next(
            (event for event in self.history if event.request_id == cmd.request_id),
            None,
        )
        if prior:
            if cmd.delivery is not None or cmd.project_input is not None:
                self._active_intake_project()
                self._verify_project_input(cmd)
            if prior.command_hash != request_hash:
                raise ValueError("REQUEST_CONFLICT")
            self._verify_sources()
            return self._result(prior)
        if cmd.version != self.state["version"]:
            raise ValueError("STALE_VERSION")
        self._verify_sources()
        op, fields = self._process(cmd)
        if op == "edit":
            return dict(state=_public(self.state), **fields)
        event = TenderPackEventV1.record(
            **self.scope,
            session_ref=self.session,
            case_id=self.case_id,
            recorded_by=self.ctx.user_id,
            recorded_at=datetime.now(timezone.utc).isoformat(),
            version=cmd.version + 1,
            previous=self.history[-1].artifact_hash if self.history else None,
            request_id=cmd.request_id,
            command_hash=request_hash,
            action=op,
            **fields,
        )

        def verify():
            self.review._scope(self.ctx)
            if cmd.delivery is not None or cmd.project_input is not None:
                self._active_intake_project()
                self._verify_project_input(cmd)
            if event.standard:
                # Reject a competing version for the same name under the publication lock.
                for pin in self.store.list_operation_results(
                    **self.scope,
                    actor_ref=self.ctx.user_id,
                    operation=_OPERATION,
                    artifact_kind="tender_pack_event",
                ):
                    if pin == event.pin():
                        continue
                    sibling = self.store.get(
                        **self.scope,
                        artifact_ref=pin.artifact_ref,
                        contract_type=TenderPackEventV1,
                    )
                    if (
                        sibling
                        and sibling.standard
                        and all(
                            sibling.standard[k] == event.standard[k]
                            for k in ("name", "version")
                        )
                    ):
                        raise ValueError("STALE_PACK_VERSION")

        # One writer per case version. The request hash binds a retry to
        # identical bytes, expected parent, selected pack, facts and operation.
        pin = self.store.put_many_with_operation_result(
            artifacts=(event,),
            **self.scope,
            actor_ref=self.ctx.user_id,
            operation=_OPERATION,
            request_id=digest([self.session, self.case_id, event.version]),
            request_hash=request_hash,
            result_pin=event.pin(),
            verify_before_commit=verify,
            verify_before_result=verify if cmd.delivery is not None or cmd.project_input is not None else None,
        )
        winner = self.store.get(
            **self.scope, artifact_ref=pin.artifact_ref, contract_type=TenderPackEventV1
        )
        if (
            not winner
            or winner.pin() != pin
            or (winner.session_ref, winner.case_id) != (self.session, self.case_id)
            or winner.recorded_by != self.ctx.user_id
        ):
            raise ValueError("PACK_EVENT_INTEGRITY")
        self.history.append(winner)
        self.state = _replay(self.history, self.standards)
        return self._result(winner)

    def _result(self, event):
        result = dict(state=self._projection())
        if (receipt := self._delivery(event)) is not None:
            result["delivery"] = receipt
        if event.download:
            result["download"] = event.report["id"]
        return result

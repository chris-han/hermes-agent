"""Read-only discovery of recorded Tender tasks. Never opens a workbench context."""

from datetime import timezone

from pydantic import ValidationError

from agents.session_mode import SessionMode, workspace_session_mode
from contracts.knowledge_classification import RuntimeContextDTO
from contracts.ontology_workbench_context import LifecycleArtifactBindingSetV1, WorkspaceArtifactV1
from contracts.tender_review import (
    TenderReviewRecordV1,
    TenderReviewReportV1,
    TenderReviewReportV2,
    TenderReviewReportV3,
)
from eos.artifact_hashing import content_hash
from services import runtime_session_service as sessions
from services.runtime_errors import RuntimeContextError
from storage.hosted_postgres import sql_query

_MODELS = {
    model.model_fields["schema_version"].annotation.__args__[0]: model
    for model in (
        TenderReviewRecordV1,
        TenderReviewReportV1,
        TenderReviewReportV2,
        TenderReviewReportV3,
    )
}
_PAGE_SIZE = 20


def _title(ctx, session):
    if workspace_session_mode() is SessionMode.LOCAL:
        _, home = sessions.resolve_workspace_paths(ctx.workspace_id)
        detail = sessions.get_workspace_session_detail(home, session)
    else:
        from agents.sessiondb_dev_selector import open_workspace_session_db

        db = open_workspace_session_db(ctx, read_only=True)
        try:
            detail = db.get_session(session)
        finally:
            db.close()
    return str((detail or {}).get("title") or "").strip()


def _subject(report):
    location = {}
    if report.admitted_advisory:
        location = report.admitted_advisory.target_evidence.get("resolved_location") or {}
    if not location and report.records:
        location = report.records[0].resolved_location
    path = location.get("structuralPath") if isinstance(location, dict) else None
    if not isinstance(path, list):
        return ""
    labels = [
        f"{key.title()} {number}"
        for key, number in zip(path, path[1:])
        if key in ("table", "row", "cell") and type(number) is int
    ]
    if labels:
        return " · ".join(labels)
    return f"Block {path[0]}" if path and type(path[0]) is int else ""


def _current(store, scope, session, user):
    rows = store._connection.execute(
        sql_query(
            "SELECT revision,runtime_binding_set_ref,runtime_binding_set_hash FROM workbench_projection_cursors "
            "WHERE organization_id=? AND workspace_id=? AND session_id=? AND actor_ref=? LIMIT 2",
            "SELECT revision,runtime_binding_set_ref,runtime_binding_set_hash FROM workbench_projection_cursors "
            "WHERE organization_id=%s AND workspace_id=%s AND session_id=%s AND actor_ref=%s LIMIT 2",
        ),
        (scope["organization_id"], scope["workspace_id"], session, user),
    ).fetchall()
    if len(rows) == 1:
        revision, ref, digest = rows[0]
        binding = store.get(**scope, artifact_ref=ref, contract_type=LifecycleArtifactBindingSetV1)
        if binding and binding.binding_set_hash == digest and len(binding.entries) == 1:
            entry = binding.entries[0]
            return revision, entry.artifact_pin, entry.preparation_pin
    return None, None, None


def _records(store, ctx):
    columns = (
        "SELECT schema_version,artifact_ref,artifact_hash,payload_json FROM ontology_build_artifacts "
        "WHERE organization_id=? AND workspace_id=? AND schema_version IN (?,?,?,?) AND "
    )
    rows = store._connection.execute(
        sql_query(
            columns + "json_extract(payload_json,'$.recorded_by')=?",
            columns.replace("?", "%s") + "(payload_json::jsonb #>> '{recorded_by}')=%s",
        ),
        (ctx.organization_id, ctx.workspace_id, *_MODELS, ctx.user_id),
    )
    for schema, ref, digest, payload in rows.fetchall():
        try:
            value = _MODELS[schema].model_validate_json(payload)
        except ValidationError:
            continue
        pin = value.pin()
        if (
            value.organization_id,
            value.workspace_id,
            value.recorded_by,
            pin.artifact_ref,
            pin.artifact_hash,
        ) == (ctx.organization_id, ctx.workspace_id, ctx.user_id, ref, digest):
            yield value


def review_history(*, ctx, store, authority, query: str, cursor: str | None) -> dict:
    scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
    actor = RuntimeContextDTO(**scope, actor_id=ctx.user_id)
    authority.require_current_actor(actor_context=actor, authorization_class="WORKSPACE_LOCAL")
    resolver = sessions.GovernedRuntimeSessionResolver(authority_resolver=authority, request_context=ctx)
    query = query.strip().casefold()
    tasks = {}
    visible = {}
    for value in _records(store, ctx):
        session = value.session_ref
        if session not in visible:
            visible[session] = None
            try:
                canonical = resolver.resolve(
                    actor_context=actor, session_ref=session, authorization_class="WORKSPACE_LOCAL"
                )
            except RuntimeContextError as exc:
                if exc.code in ("SESSION_NOT_FOUND", "FORBIDDEN_SESSION"):
                    continue
                raise
            if canonical == session:
                visible[session] = (_title(ctx, session), _current(store, scope, session, ctx.user_id))
        if visible[session] is None:
            continue
        label, (revision, target, preparation) = visible[session]
        current = (target, preparation) == (value.target_artifact_pin, value.preparation_pin)
        saved = value.recorded_at.astimezone(timezone.utc).isoformat(timespec="microseconds")
        if value.task_key not in tasks:
            doc = store.get(
                **scope,
                artifact_ref=value.target_artifact_pin.artifact_ref,
                contract_type=WorkspaceArtifactV1,
            )
            if (
                not doc
                or doc.artifact_hash != value.target_artifact_pin.artifact_hash
                or doc.content_hash != value.source_hash
            ):
                continue
            if query not in doc.original_name.casefold() and query not in label.casefold():
                continue
            tasks[value.task_key] = dict(
                task=value.task_key,
                session=session,
                document=doc.original_name,
                label=label,
                revision=None,
                activity=saved,
                reports=[],
            )
        row = tasks[value.task_key]
        row["activity"] = max(saved, row["activity"])
        if current:
            row["revision"] = revision
        if isinstance(value, TenderReviewReportV1):
            row["reports"].append(
                dict(
                    ref=value.report_ref,
                    hash=value.report_hash,
                    saved=saved,
                    revision=None,
                    subject=_subject(value),
                )
            )
    # A draft can only resume against the current material. Historical reports carry their own pins.
    tasks = {key: row for key, row in tasks.items() if row["reports"] or row["revision"] is not None}
    ordered = sorted(tasks.values(), key=lambda r: (r["activity"], r["task"]), reverse=True)

    def token(row):
        return content_hash(
            dict(**scope, user=ctx.user_id, query=query, task=row["task"], activity=row["activity"])
        )

    if cursor is not None:
        index = next((i for i, row in enumerate(ordered) if token(row) == cursor), None)
        if index is None:
            raise ValueError("INVALID_CONTINUATION")
        ordered = ordered[index + 1 :]
    items = ordered[:_PAGE_SIZE]
    for row in items:
        row["reports"].sort(key=lambda r: (r["saved"], r["ref"]), reverse=True)
    return dict(items=items, **({"next": token(items[-1])} if len(ordered) > _PAGE_SIZE else {}))
